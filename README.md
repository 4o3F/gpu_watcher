# GPU Watcher

Rust 编写的 Linux NVIDIA GPU 等待与训练监督工具。完整需求见 [RPD](docs/RPD.md)。

**当前为 P4 阶段版本：已能等待 GPU、启动一次训练、保存双路输出并监督进程退出。** 环境变量、工作目录、取消和日志收尾已接入。Bark 尚未实现，将在 P5 接入，因此当前版本不会发送通知。

## 构建与检查

```bash
cargo build --locked
cargo test --locked
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
```

当前仅支持 Linux，运行时需要可加载的 `libnvidia-ml.so.1`、GPU 访问权限和正常的 `/proc`。已在本机 WSL2、RTX 4060 Laptop GPU、驱动 616.92 上完成 NVML 读取与 CPU 脚本启动/取消验证；实验室服务器及真实模型训练验收仍待 P7。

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
- 达标后先建立可写且已同步的训练日志，再启动命令一次；不自动重试训练。
- 按选卡顺序设置子进程 `CUDA_VISIBLE_DEVICES`；父环境未设置 `PYTHONUNBUFFERED` 时补充 `1`，其余环境继承。
- 训练成功返回 `0`，普通非零退出码透传；用户取消返回 `130` / `143`，日志或监督故障返回 `1`。
- 取消时向独立训练进程组转发信号，默认等待 30 秒，再强杀和回收本次训练后代；独立会话的孤儿 worker 也会回收。
- 主命令应等待实际训练工作完成；若 launcher 先退出而留下运行中的 worker，工具清理残留并报告工具故障。
- stdin 按原文件描述符继承，已验证文件输入；不提供 PTY/交互式终端作业控制，命令应非交互运行。

## 日志

- 常规工具事件通过 tracing 同时显示在终端，并写入 `<logging.directory>/tool/watcher.jsonl`。
- JSONL 和普通终端文本均使用 `tracing-subscriber` 内置 formatter；任务名、运行 ID 和格式版本位于标准 `span` 对象内，事件字段位于顶层。
- 工具日志按大小轮转，默认每文件 10 MiB，最多 5 个 JSONL 文件，包含当前文件；固定的 `watcher.lock` 用于进程间同步，不计入日志文件数量。
- 共享工具日志目录的实例应使用相同轮转参数；需要不同保留策略时使用不同目录。
- 训练日志组件为每次训练创建唯一目录，保存 `training.jsonl`；从不自动清理、截断或轮转训练文件。
- stdout/stderr 经 tracing 转发，终端保留原始输出，文件补充时间、任务名、运行标识、来源流和序号。非 UTF-8 数据用 Base64 字段完整保存。
- 读取片段有大小上限，无换行内容也会及时记录；缓冲区满时反压，不丢弃训练输出。
- 创建、写入、轮转或最终同步失败会反馈给监督入口，命令以工具故障退出；日志未初始化或已经损坏时使用 stderr 兜底。

只有成功创建子进程才记录 `run_started`。主进程结束后仍排空 stdout/stderr，回收后代并同步日志；退出码零也不能遮盖日志故障。日志失败时先停止训练，再走不依赖 logger 的诊断路径。

普通测试不要求 GPU，进程场景需要系统 `python3`。需要 GPU 权限的集成验证单独执行：

```bash
cargo test --locked --offline --test nvml_live -- --ignored --nocapture
```

该测试只读 GPU，执行临时 CPU 脚本并向测试自己的进程发送信号，不运行深度学习、不分配 GPU 显存或发送通知。

## 阶段追踪

实施顺序与验收依据见 [RPD 第 12 节](docs/RPD.md#12-实施与交付追踪)。P1/P2/P3 已分别提交为 `1b3b2f2`、`1aa8bd4`、`6f5c012`；[P4 阶段记录](docs/phases/P4.md) 列明实现、验证和边界，P4 已获审核，接下来进入 P5。
