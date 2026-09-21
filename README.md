# GPU Watcher

Rust 编写的 Linux NVIDIA GPU 等待与训练监督工具。完整需求见 [RPD](docs/RPD.md)。

**当前为 P3 阶段版本：NVML 监控、选卡、等待和 tracing 工具日志已接入，尚不能启动训练。** 达标后仍明确提示训练执行尚未接入并返回 `1`。训练输出的 tracing 转发及独立日志组件已完成验证，实际子进程接线在 P4 完成，Bark 在 P5 接入。

## 构建与检查

```bash
cargo build --locked
cargo test --locked
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
```

当前仅支持 Linux，运行时需要可加载的 `libnvidia-ml.so.1` 和 GPU 访问权限。已在本机 WSL2、RTX 4060 Laptop GPU、驱动 616.92 上完成只读验证；实验室服务器兼容性及完整训练验收仍待后续阶段。

## 配置与调用

将 [gpu-watcher.example.toml](gpu-watcher.example.toml) 复制为当前目录的 `gpu-watcher.toml`，修改所需卡数、每卡最低剩余显存和 Bark URL。资源要求持久化在文件中，不通过 CLI 逐次传入。

```bash
gpu-watcher --name experiment-a -- python train.py
gpu-watcher --config /srv/settings/gpu-watcher.toml --name experiment-b -- torchrun --nproc_per_node=2 train.py
```

- `--` 是必需分隔符，之后的参数原样保留，不隐式调用 shell。
- `--name` 可选，省略时使用训练命令的文件名。
- 缺省读取 `./gpu-watcher.toml`；配置相对路径从调用工作目录解析。
- 配置中的相对日志路径以配置文件所在目录为基准；训练保持调用工作目录。
- 不配置 `gpu.devices` 表示全部 GPU；指定后只查询这些候选卡。设备不存在、重复编号、编号/UUID 指向同一卡或候选数不足均直接报错。
- 候选范围按 TOML 解析，不受启动工具时已有的 `CUDA_VISIBLE_DEVICES` 限制。候选身份在启动时固定，采样按 UUID 查找。
- 显存与利用率必须同时达标；所有候选卡本轮查询成功后，按剩余显存、利用率、编号依次排序，选择恰好所需数量。
- `gpu.count` 和 `gpu.min_free_memory_mib` 必填；计算利用率上限默认 `10%`，轮询间隔默认 `1` 秒，等待超时默认不设置。
- 字段拼写、类型、正数范围、单位换算和溢出会被检查。TOML 错误仅显示类别和位置，避免把含有 Bark 密钥的原文带入诊断。

示例中的 2 张卡和 20 GiB 不是隐式默认值，应按训练实际需求修改。默认配置文件和日志目录已加入 Git 忽略规则。

## 当前运行行为

- 首轮立即采样，之后按间隔检查；慢查询不会重叠执行，也不会突发补跑全部漏掉的轮次。
- 任一候选卡的必需状态读取失败，立即以工具故障退出；不把失败值当作零，也不重试查询。
- 等待超时返回 `124`；等待中的 SIGINT / SIGTERM 分别返回 `130` / `143`。
- 配置或候选范围错误返回 `2`；驱动/查询故障返回 `1`。
- 本阶段选卡成功仍返回 `1`，因为训练执行尚未接入，不能被当成训练成功。

## 日志

- 常规工具事件通过 tracing 同时显示在终端，并写入 `<logging.directory>/tool/watcher.jsonl`。
- JSONL 和普通终端文本均使用 `tracing-subscriber` 内置 formatter；任务名、运行 ID 和格式版本位于标准 `span` 对象内，事件字段位于顶层。
- 工具日志按大小轮转，默认每文件 10 MiB，最多 5 个 JSONL 文件，包含当前文件；固定的 `watcher.lock` 用于进程间同步，不计入日志文件数量。
- 共享工具日志目录的实例应使用相同轮转参数；需要不同保留策略时使用不同目录。
- 训练日志组件为每次训练创建唯一目录，保存 `training.jsonl`；从不自动清理、截断或轮转训练文件。
- stdout/stderr 经 tracing 转发，终端保留原始输出，文件补充时间、任务名、运行标识、来源流和序号。非 UTF-8 数据用 Base64 字段完整保存。
- 读取片段有大小上限，无换行内容也会及时记录；缓冲区满时反压，不丢弃训练输出。
- 创建、写入、轮转或最终同步失败会反馈给监督入口，命令以工具故障退出；日志未初始化或已经损坏时使用 stderr 兜底。

当前 CLI 只实际创建工具日志，选卡成功也不会伪造训练目录或开始记录。训练组件通过字节流、文件和故障注入测试验证，等待 P4 接入真实训练子进程。

普通测试不要求 GPU。需要 GPU 权限的只读验证单独执行：

```bash
cargo test --locked --offline --test nvml_live -- --ignored --nocapture
```

该测试不启动训练、不发送通知，只读取 NVML，并向自己创建的等待进程发送取消信号。

## 阶段追踪

实施顺序与验收依据见 [RPD 第 12 节](docs/RPD.md#12-实施与交付追踪)。P1、P2 分别已提交为 `1b3b2f2`、`1aa8bd4`；[P3 阶段记录](docs/phases/P3.md) 列明本阶段实现、验证和剩余边界，P3 已获审核，接下来进入 P4。
