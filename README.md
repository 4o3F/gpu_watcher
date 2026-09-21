# GPU Watcher

Rust 编写的 Linux NVIDIA GPU 等待与训练监督工具。完整需求见 [RPD](docs/RPD.md)。

**当前为 P1 阶段版本：只提供 CLI、TOML 校验和结果类型，尚不能监控 GPU 或启动训练。** 有效配置会得到明确的阶段提示并返回 `1`；配置或参数错误返回 `2`。不会发送 Bark 通知或创建运行日志。

## 构建与检查

```bash
cargo build --locked
cargo test --locked
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
```

当前仅支持 Linux。最低 Rust/驱动兼容版本和真实 GPU 验收会在后续阶段记录。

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
- 不配置 `gpu.devices` 表示全部 GPU；显式空列表、重复编号或格式错误会被拒绝。设备存在性和编号/UUID 别名检查属于 P2。
- `gpu.count` 和 `gpu.min_free_memory_mib` 必填；计算利用率上限默认 `10%`，轮询间隔默认 `1` 秒，等待超时默认不设置。
- 字段拼写、类型、正数范围、单位换算和溢出会被检查。TOML 错误仅显示类别和位置，避免把含有 Bark 密钥的原文带入诊断。

示例中的 2 张卡和 20 GiB 不是隐式默认值，应按训练实际需求修改。默认配置文件和日志目录已加入 Git 忽略规则。

## 阶段追踪

实施顺序与验收依据见 [RPD 第 12 节](docs/RPD.md#12-实施与交付追踪)。[P1 阶段记录](docs/phases/P1.md) 已列明实现、验证证据与未完成边界；P1 已获审核，接下来进入 P2。
