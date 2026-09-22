# GPU Watcher

Rust 编写的 Linux NVIDIA GPU 等待与训练监督工具：按 TOML 中的显存、利用率和卡数要求选择 GPU，设置 `CUDA_VISIBLE_DEVICES`，执行一次训练，并保存完整输出、发送异步 Bark 通知。

**P1–P6 已提交，实现与本地验证已完成。** 本机 CPU 脚本、只读 GPU 和本地 HTTP 已验证；真实环境验收按用户决定免执行，详见 [P7 记录](docs/phases/P7.md)。

## 快速开始

在本项目目录安装，需要 Rust/Cargo 和系统 C/C++ 编译工具链：

```bash
cargo install --path . --locked
gpu-watcher --help
```

运行机器需要 NVIDIA 驱动、可加载的 `libnvidia-ml.so.1`、GPU 查询权限和可用的 `/proc`。将 [示例配置](gpu-watcher.example.toml) 复制到训练目录为 `gpu-watcher.toml`，修改所需卡数、每卡空闲显存阈值和 Bark URL，再在已激活训练环境的 tmux 窗口中运行：

```bash
gpu-watcher --name experiment-a -- python train.py
gpu-watcher --config /srv/settings/gpu-watcher.toml --name experiment-b -- torchrun --nproc_per_node=2 train.py
```

第二个示例要求配置 `gpu.count = 2`。`--` 后的命令参数原样传递，不隐式执行 shell；训练保留调用工作目录，配置中的相对日志路径以配置文件路径的父目录为基准。

## 运行约定

- 默认检查全部本机 GPU，也可通过 `gpu.devices` 限制候选范围。显存与利用率须同时达标，按剩余显存降序、利用率升序、物理编号升序选择恰好所需数量。
- 首轮立即检查，默认每秒轮询；单轮达标便准备日志并启动。任一候选状态读取失败立即报错，不当作空闲，也不继续重试查询。
- 仅观测和启动，不预留 GPU 或协调其他任务；一次调用只执行一次训练，失败不自动重试。
- 为子进程设置选中 GPU 的 UUID 列表；未设置 `PYTHONUNBUFFERED` 时补充 `1`。stdin 继承，不提供 PTY，训练应非交互且保持前台。
- stdout/stderr 经 tracing 实时转发，使用内置 formatter 保存 JSONL。每次训练独立目录，永不自动轮转或清理；工具日志默认每文件 10 MiB、总共 5 个。
- `Ctrl-C` / SIGTERM 取消等待或停止训练；默认 30 秒后强杀残留后代。输出仍需排空并同步；日志故障会终止训练并报告工具故障。
- Bark 通知统一使用 `timeSensitive` 级别，覆盖开始、成功、失败、取消、工具故障和等待超时；端点并发、单端点 FIFO。单次请求最多 2 秒、最多重试一次，所有端点共享默认 5 秒最终收尾预算；通知失败不改变训练退出码。

完整的安装、tmux 操作、全部配置键、退出码、日志还原和故障排查见 [使用说明](docs/usage.md)。设计依据见 [RPD](docs/RPD.md)。

## GitHub Actions 构建

[构建工作流](.github/workflows/build.yml) 在 push、pull request 或手动触发时，在 Ubuntu 24.04 运行器内使用 Ubuntu 22.04 容器和 Rust stable 原生编译 Linux x86_64 GNU release binary。上传前检查 glibc 需求不高于 `2.35`，并在该容器内运行 `--help` / `--version`。

构建成功后，在对应 Actions 运行的 Artifacts 中下载 `gpu-watcher-x86_64-unknown-linux-gnu`，解压后运行：

```bash
chmod +x gpu-watcher
./gpu-watcher --help
```

产物保留 14 天，兼容基线为 Ubuntu 22.04 / glibc 2.35。运行仍需 NVIDIA 驱动；下载使用说明见 [使用说明](docs/usage.md#下载-actions-产物)。

## 开发检查

```bash
bash scripts/check.sh
```

该入口依次执行 fmt、Clippy、普通测试和 release 构建，不运行被忽略的真实 GPU 测试。测试需要系统 `python3` 和本地回环端口权限；所有通知都发往测试自己的接收器。已缓存依赖时可使用 `CARGO_NET_OFFLINE=true bash scripts/check.sh`。

独立执行只读 GPU 集成验证：

```bash
cargo test --locked --test nvml_live -- --ignored --nocapture
```

该组只查询 GPU、运行临时 CPU 脚本和发送本地 HTTP 请求，不运行深度学习、不分配 GPU 显存。检查层次与 AC-01–AC-20 证据见 [验证说明](docs/validation.md)。

## 阶段追踪

P1–P6 提交分别为 `1b3b2f2`、`1aa8bd4`、`6f5c012`、`2ea1ef6`、`6e5d43a`、`0d32b89`。[P6 阶段记录](docs/phases/P6.md) 列明交付与验证；P7 按用户决定免执行，AC-20 保留未验证状态。
