# 验证与验收证据

本文件将可重复的本地检查与实验室实际验收分开。用户已决定免执行真实环境测试，见 [P7 记录](phases/P7.md)；下列现场验证边界保留，但不作为本轮待办。需求原文和 REQ 到 AC 的关系见 [RPD](RPD.md)，P6 的执行环境与结果见 [阶段记录](phases/P6.md)。

## 常规检查入口

在 Linux 上准备 Rust（含 rustfmt、Clippy）、C/C++ 编译工具链和系统 Python 3，允许测试绑定 `127.0.0.1`。运行：

```bash
bash scripts/check.sh
```

脚本可从其他工作目录通过绝对路径调用；它会先进入仓库根目录，再依次执行：

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --all-targets --locked
python3 -m unittest discover -s python/tests
cargo build --release --locked
```

任何一步失败即非零退出，锁文件不自动更新。离线且已缓存依赖时使用 `CARGO_NET_OFFLINE=true bash scripts/check.sh`。缺依赖、禁止监听端口、缺少 Python/C 编译器等环境错误需先处理，不能当作验证通过。

普通套件不要求 GPU。[预热模式测试](../tests/warm.rs) 同样按场景使用独立子进程，以假 GPU 数据源、[假 torch](../tests/fixtures/fake_torch/torch/__init__.py) 和真实的内嵌 `gpu_watcher_boot` 端到端运行；[Python 测试](../python/tests/test_gpu_watcher_boot.py) 以模拟控制器验证训练侧协议。[进程测试](../tests/process.rs) 在独立子进程中验证 subreaper、信号和进程树，避免测试进程本身被取消或误回收；[HTTP 接收器](../tests/support/mod.rs) 只使用本地端口，不读取用户的真实 Bark 配置。

## GitHub Actions 二进制构建

[Build Linux binary](../.github/workflows/build.yml) 在 Ubuntu 24.04 运行器上使用 Rust stable，安装 `x86_64-unknown-linux-gnu` 目标、固定版本的 Zig 0.13.0 和 cargo-zigbuild 0.20.1，执行 `cargo zigbuild --release --locked --target x86_64-unknown-linux-gnu.2.17`。产物路径为 `target/x86_64-unknown-linux-gnu/release/gpu-watcher`，上传后的 artifact 名称为 `gpu-watcher-x86_64-unknown-linux-gnu`，保留 14 天。触发方式为 push、pull request 和手动运行。

工作流先执行 `bash scripts/check-glibc.sh target/x86_64-unknown-linux-gnu/release/gpu-watcher 2.17`，检查 ELF 中所需 glibc 版本不超过 `2.17`，再在运行器上执行 `--version` / `--help`。随后将产物目录只读挂载到 Ubuntu 18.04 容器（glibc 2.27），执行相同的启动检查，并运行 `ldd`；动态依赖包含 `not found` 时检查失败。普通测试仍使用上面的本地检查入口。该工作流只验证构建与启动，不访问 GPU 或发送 Bark。

旧版 Ubuntu 24.04 原生构建产物引用 `GLIBC_2.38`/`GLIBC_2.39`，曾在 Ubuntu 22.04 复现启动失败。此前的 Ubuntu 22.04 容器构建产物最高需求为 `GLIBC_2.34`，已通过该用户态内的启动和动态依赖检查。当前改用 cargo-zigbuild 将兼容基线降至 `2.17`。2026-12-10 的 Actions 运行 48455156980 通过：最高需求 GLIBC_2.17，Ubuntu 18.04 容器内启动成功且无缺失依赖；该产物已在实验室服务器（Ubuntu 22.04）上以真实 NVML 和 torch 复跑预热模式单卡场景并通过。

## GPU 集成检查

需要可访问 NVIDIA 驱动和至少一张有少量空闲显存的整卡，单独运行：

```bash
cargo test --locked --test nvml_live -- --ignored --nocapture
```

4 个用例读取 NVML，运行 CPU-only Python 脚本，并检查本地 HTTP 通知。它们验证 UUID 环境/cwd、一次启动、物理卡别名拒绝、等待取消和运行中取消；不验证 CUDA 上下文实际看到的设备映射、训练显存分配或真实 Bark 手机送达。

## AC 证据索引

以下名称可以用 `cargo test --locked <测试名片段>` 定位；真实 GPU 测试仍需显式 `--ignored`。`process_lifecycle` 是一个测试入口，包含 18 个独立进程场景。

| AC | 实现 / 自动化证据 | 验证层次与保留项 |
| --- | --- | --- |
| AC-01 | [CLI 测试](../tests/cli.rs)；[参数边界](../src/cli.rs) `preserves_the_command_boundary_and_arguments`；[进程测试](../tests/process.rs) 的 environment / failure 场景 | 真实命令、参数、stdin、一次启动；帮助/版本无配置副作用 |
| AC-02 | [配置测试](../src/config.rs) `loads_required_fields_with_documented_defaults`、`rejects_missing_required_fields_and_unknown_keys_at_all_levels`；CLI 默认/显式路径 | 静态解析和真实 CLI；`example_and_rpd_configuration_are_identical` 校验示例与 RPD TOML 一致 |
| AC-03 | [GPU 测试](../src/gpu.rs) `explicit_scope_never_enumerates_resolves_or_samples_excluded_cards`、别名/缺失设备测试；[NVML 集成](../tests/nvml_live.rs) | 候选范围、父 CUDA mask、子进程 UUID 环境已验证；CUDA 内逻辑编号实际效果未现场验证 |
| AC-04 | GPU `threshold_boundaries_are_inclusive_and_both_conditions_are_required`、`orders_by_memory_then_utilization_then_index_and_takes_exact_count` | 模拟指标、边界、确定性排序 |
| AC-05 | [等待测试](../src/wait.rs) `starts_immediately_and_returns_on_the_first_qualifying_poll`、轮询/超时/慢查询测试 | 可控时钟与模拟查询，无稳定等待、无重叠突发轮询 |
| AC-06 | 进程 failure 场景、NVML `real_nvml_selection_launches_once_with_selected_cuda_devices`；[主流程](../src/main.rs) 等待返回后进入监督 | 实际一次启动和非零不重试；GPU 轮询停止由流程结构保证 |
| AC-07 | GPU `checks_all_candidates_before_selecting_even_when_enough_are_already_available`、`invalid_metrics_are_errors_instead_of_idle_readings`；等待 `sample_failures_are_returned_immediately_without_retry`；主流程 `gpu_failed` 分支与 [通知测试](../tests/notifications.rs) | 模拟查询故障与通知组件分别验证；CLI GPU 错误/超时有本地接收证据；未模拟真实驱动在已运行 CLI 中途掉线 |
| AC-08 | 进程 environment 场景；NVML 选卡分离 work/settings；配置 `resolves_log_paths_without_changing_cwd_or_creating_directories` | 文件系统和真实子进程 |
| AC-09 | 进程 environment_missing / environment_zero / environment_empty；[命令构造测试](../src/process/mod.rs) | 默认 Python 无缓冲、显式值和其余环境继承 |
| AC-10 | [日志测试](../src/logging/mod.rs) `partial_output_is_visible_before_eof_without_a_newline`；进程 output 场景 | EOF 前输出、双管道超过容量、stderr 不自动判失败；具体训练框架缓冲未现场验证 |
| AC-11 | [解码测试](../src/logging/output.rs)；日志 `routes_complete_training_output_and_lifecycle_through_tracing`；进程 output 场景 | UTF-8 边界、CR/LF、二进制、无换行尾部、序号和按流字节还原 |
| AC-12 | 日志 `large_training_logs_are_never_rotated_or_deleted_and_names_cannot_escape`、`bounded_queue_applies_backpressure_without_blocking_the_async_executor_or_losing_output`；[文件测试](../src/logging/files.rs) `training_creation_never_reuses_or_truncates_an_existing_directory` | 独立目录、保留与反压；长时间真实训练未现场验证 |
| AC-13 | 文件轮转、缩小预算、超大事件分片测试；[跨进程测试](../tests/logging_process.rs) | 真实文件系统、四进程并发轮转，数量/大小上限与 JSONL 完整性 |
| AC-14 | 日志创建/追加/最终 sync 故障注入；进程 prepare_error / logging_fault；CLI `logging_initialization_failure_stops_before_gpu_wait_or_training` | 故障覆盖结果、停止进程、独立通知通道；最终工具 sync 故障与迟到通知更正分别由组件验证 |
| AC-15 | 进程 prior_cancel / cancel_int / cancel_term / force_tree / force_session_tree / force_closed_pipes；NVML 等待和运行取消 | 实际信号、尾部输出、独立会话后代回收；tmux 与真实 torchrun 未现场验证 |
| AC-16 | 通知 `json_post_preserves_endpoint_unicode_order_and_selected_gpus`、`all_terminal_results_have_distinct_semantics_and_no_false_start`、多端点测试；进程生命周期接收 | 本地 HTTP 各事件、任务/GPU/时间/结果与内容隔离；真实服务/手机未现场验证 |
| AC-17 | 通知 `endpoints_progress_independently_and_share_one_shutdown_budget`、重试/超时/迟到更正；进程 failure / notification_failure | 共同时限、不阻塞实际命令、失败不改 `42` / `0` 退出码 |
| AC-18 | [结果测试](../src/outcome.rs)；进程 failure / signal_exit / 取消；日志最终 sync 故障 | 结果分类、退出码、尾部输出和训练日志独立记录；磁盘已损坏时不保证最后记录可落盘 |
| AC-19 | 配置 `protects_secrets_in_parse_errors_debug_output_and_error_sources`；通知传输/HTTP 错误、重定向与恶意正文；CLI `http_failure_diagnostics_are_logged_without_endpoint_or_response_secrets` | 配置、网络错误边界和 tracing 诊断；不发送真实 key 进行测试 |
| AC-20 | 按用户决定免执行，未验证 | Linux 实验室服务器、SSH/tmux、真实 CUDA 训练和手机 Bark 到达；不标为通过 |
| AC-21 | [warm 测试](../tests/warm.rs) `single_ok`（放行前 `CUDA_VISIBLE_DEVICES` 为空、放行后为所选 UUID）；默认模式全部既有测试未改动且通过 | 子进程集成；假 GPU |
| AC-22 | warm `torchrun_like_ok`、`single_process_multi_gpu`、`gpus_ready_late`（报到前不采样 GPU）；[warm.rs](../src/warm.rs) 协议测试 | 每 rank 设备与共享 UUID 列表经假 torch 日志验证；真实 CUDA 见 AC-28 |
| AC-23 | warm `retry_then_ok`、`torchrun_like_retry`（启动器先结束整组的竞态）；Python abort/失败测试 | 两代独立代号、训练代码只执行一次、只发一次开始通知 |
| AC-24 | Python `test_silent_watcher_never_keeps_memory_beyond_hold_timeout`、abort/断开测试；控制器端预留回复期限 | 训练侧与控制器侧时限分别验证；真实显存释放见 AC-28 |
| AC-25 | warm `early_exit`、`fatal_cuda_initialized`、`never_checks_in`、`layout_mismatch` | 工具故障 / 配置错误、只有一代、报到前不访问 GPU、进程树回收 |
| AC-26 | warm `cancel_while_waiting`、`wait_timeout`；全部场景检查 worker（含独立会话后代）回收与私有目录删除 | Linux 进程组集成 |
| AC-27 | Python 19 项测试（两种写法、单独运行不做任何事、写入不缓冲）；warm 场景验证 `PYTHONPATH` 注入并保留继承值 | `-I`/`-E` 失败提示由文档说明；DataLoader spawn 兼容性已在 AC-28 实验室验收中通过 |
| AC-28 | [P8.3 记录](phases/P8.md#p83实验室验收ac-28) | 实验室服务器（8×RTX 4090）上以 release 二进制和真实 torch 验证：写法 1 单卡、写法 2 加 DataLoader spawn、torchrun 两卡 DDP；预热与等卡并行，选卡到全部预留完成 ≤ 0.39 s，训练期间未新增显存段，无残留进程或目录。整组重建未在真实 GPU 上复现，由自动化测试覆盖 |

## 原 P7 现场验收范围

以下保留原定现场验收范围，供未来重新要求实测时使用；本轮按用户决定免执行，不再等待目标环境或真实端点配置：

| 项目 | 需保留的证据 |
| --- | --- |
| 目标环境 | Linux/驱动/GPU 型号与 UUID、构建产物版本、Python/训练框架版本；Bark URL/key 不进入共享记录 |
| 资源判断与启动 | 忙碌等待到达标启动的时间、选卡快照、训练实际逻辑编号/UUID 与 gpu.count 的对应关系 |
| 训练日志 | 真实训练期间终端实时性、stdout/stderr 尾部、完整训练日志路径及最终结果 |
| tmux 与取消 | 分离/重新连接期间任务继续，Ctrl-C 后 launcher/worker 均结束、日志完成收尾 |
| Bark 到达 | 开始、成功、失败、取消或工具故障的手机实际显示与对应任务，不暴露 key |
| 已知限制 | 最低目标系统兼容性、MIG 排除、长期磁盘容量与任务竞争行为 |

组件测试、本机 WSL 集成和现场验收的结论分别保留；用户免执行不等于实测通过，AC-20 维持未验证状态。
