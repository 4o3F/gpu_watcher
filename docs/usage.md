# GPU Watcher 使用说明

## 安装

目前仅支持 Linux NVIDIA 整卡。运行机器需要可加载的 `libnvidia-ml.so.1`、读取 GPU 状态的权限、可用的 `/proc` 和可写日志目录。训练环境由用户准备；GPU Watcher 自身不依赖 Python、PyTorch 或 CUDA Toolkit 来编译。

### 下载 Actions 产物

在仓库 Actions 页打开成功的 **Build Linux binary** 运行，下载 `gpu-watcher-x86_64-unknown-linux-gnu` artifact 并解压。其中的 `gpu-watcher` 是 release binary；首次使用设置可执行权限：

```bash
chmod +x gpu-watcher
./gpu-watcher --version
./gpu-watcher --help
```

Actions artifact 的文件权限不会保留，因此这里显式执行 `chmod`。[upload-artifact 说明](https://github.com/actions/upload-artifact#permission-loss)

该产物在 Ubuntu 24.04 运行器上使用 cargo-zigbuild 构建，目标为 Linux x86_64 GNU，glibc 兼容基线为 `2.17`。CI 检查 ELF 版本需求，并在运行器和 Ubuntu 18.04 容器（glibc 2.27）内验证 `--version` / `--help` 启动，同时检查容器内动态依赖是否齐全。运行仍依赖 NVIDIA 驱动；不包含驱动或训练环境。工作流不会访问 GPU、运行训练或发送 Bark 消息，也不自动创建 GitHub Release。产物保留 14 天。

旧版 Ubuntu 24.04 构建产物可能要求 `GLIBC_2.38` 或 `GLIBC_2.39`，不能在 Ubuntu 22.04 上启动。遇到该报错应使用此兼容性修复之后重新构建的产物；也可按下节在目标服务器本机编译。

### 从源码安装

在本项目目录执行：

```bash
cargo install --path . --locked
gpu-watcher --version
gpu-watcher --help
```

使用 Rust/Cargo 和系统 C/C++ 编译工具链构建；当前验证版本为 Rust/Cargo 1.98.1，尚未声明最低 Rust 版本。HTTPS 依赖的 AWS-LC 在普通 Linux 构建中需要 C/C++ 编译器。[上游构建要求](https://aws.github.io/aws-lc-rs/requirements/linux.html)

Cargo 默认安装至 `$HOME/.cargo/bin`；若设置了安装根目录，则使用该目录下的 `bin`，并把它加入 `PATH`。也可仅构建后直接运行：

```bash
cargo build --release --locked
./target/release/gpu-watcher --help
```

离线构建需事先缓存锁文件中的依赖，此时可加 `--offline`。本机源码构建使用本机 glibc；需要向 glibc 较旧的服务器分发时，应使用上述以 glibc 2.17 为基线的 Actions 产物。

## 在训练目录中运行

从仓库复制 [示例配置](../gpu-watcher.example.toml) 到训练目录，命名为 `gpu-watcher.toml`。将资源要求和 Bark URL 改成实际值；示例的 2 张卡、每卡 20 GiB 只是示例，Bark key 是占位符。

在 SSH 会话中创建 tmux 会话，然后进入训练目录，激活平时使用的 Python/Conda 环境：

```bash
tmux new-session -s gpu-training
```

在该 tmux 窗口内：

```bash
cd /srv/experiments/my-training
gpu-watcher --name experiment-a -- python train.py --epochs 100
```

如果配置放在其他目录：

```bash
gpu-watcher --config /srv/settings/gpu-watcher.toml --name experiment-b -- torchrun --nproc_per_node=2 train.py
```

`torchrun` 示例要求配置中的 `gpu.count = 2`；工具不会生成或修改训练命令的进程数参数。命令必须保持前台并等待其 worker 完成；后台启动后直接退出的 launcher 会被判为监督故障，残留训练进程会被清理。

使用 tmux 默认按键 `Ctrl-B` 后按 `D` 分离，训练继续运行；重新 SSH 登录后用 `tmux attach-session -t gpu-training` 返回。[tmux 官方说明](https://github.com/tmux/tmux/wiki/Getting-Started#attaching-and-detaching)

要取消本次等待或训练，在工具所在窗口按 `Ctrl-C`。工具转发信号至本次训练，默认给 30 秒清理时间，随后强杀仍存活的训练后代，再排空输出并同步日志。`SIGTERM` 同样按取消处理。工具的正常收尾路径是 SIGINT/SIGTERM；直接关闭 tmux pane 或使用 SIGKILL 不属于这一保证。

## 命令行边界

| 写法 | 行为 |
| --- | --- |
| `--config PATH` | 默认读取调用目录的 `./gpu-watcher.toml`，该参数覆盖路径 |
| `--name NAME` | 日志与通知的任务名；缺省取命令文件名；显式名称不能全为空白或含控制字符 |
| `-- COMMAND [ARGS...]` | 必需的分隔符；后续参数原样传给训练命令，包括后续 `--name`、`--help` 和空参数 |
| `--help` / `--version` | 打印并退出，不读取配置、不检查 GPU、不发送通知 |

工具不隐式执行 shell。需要 shell 语法时，显式提供 shell，并用 `exec` 让最终训练占据 launcher 进程，例如：

```bash
gpu-watcher --name experiment-c -- bash -c 'exec python train.py --dataset "data/train set"'
```

stdin 按原文件描述符继承；工具不提供 PTY 或交互式作业控制。stdout/stderr 被管道接管，依赖 TTY 检测的进度条可能改变显示。训练缓冲由训练程序自身决定；父环境未设置 `PYTHONUNBUFFERED` 时，工具为子进程设置 `1`，已设置的 `0` 或空字符串会保留。

## TOML 配置参考

配置在启动时读取一次，不热加载。所有资源阈值都保存在 TOML，CLI 不接受资源阈值参数。未知字段、错误类型和超出支持范围的数值均报错。

| 配置键 | 必填 / 默认值 | 约束与含义 |
| --- | --- | --- |
| `gpu.count` | 必填 | 正整数，恰好选择这个数量 |
| `gpu.min_free_memory_mib` | 必填 | 每卡最低空闲显存，正整数 MiB；1 MiB = 1,048,576 字节 |
| `gpu.max_utilization_percent` | `10` | 整数 `0..100`，GPU 计算利用率上限 |
| `gpu.devices` | 省略时全部本机 GPU | 非空数组；元素为非负整数物理编号或完整 `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` UUID；不接受缩写、重复、MIG 标识 |
| `watch.poll_interval_secs` | `1` | 正数秒，支持小数 |
| `watch.timeout_secs` | 省略时无限等待 | 正数秒，包含 GPU 初始化/查询时间；不包含训练运行时间 |
| `process.termination_grace_secs` | `30` | 取消或故障时从首次发送终止信号到强杀的宽限期，正数秒 |
| `logging.directory` | `"logs"` | 非空路径；相对路径以传入配置路径的父目录为基准，绝对路径保持不变 |
| `logging.tool.max_file_size_mib` | `10` | 每个受管工具日志文件的最大体积，正整数 MiB |
| `logging.tool.max_files` | `5` | 工具日志文件总数，包含当前文件，正整数 |
| `notifications.bark_urls` | 必填 | 至少一个完整 HTTP(S) Bark 端点，例如 `https://api.day.app/<key>`；支持多个端点 |
| `notifications.shutdown_grace_secs` | `5` | 所有端点共同的最终通知收尾预算，正数秒 |
| `warm` | 省略时不启用 | 存在 `[warm]` 段即启用预热占卡模式，见下节 |
| `warm.reserve_memory_mib` | `gpu.min_free_memory_mib - 1024` | 每卡由训练进程预留的显存，正整数 MiB；`min_free_memory_mib ≤ 1024` 时必须显式填写 |
| `warm.small_pool_mib` | `256` | 每卡额外预留给 PyTorch 小块池（单次 ≤ 1 MiB）的显存，非负整数；须满足 `reserve_memory_mib + small_pool_mib < min_free_memory_mib` |
| `warm.prewarm_modules` | `["torch"]` | `-m gpu_watcher_boot` 写法在报到前导入的模块；点分 Python 模块名，可为空数组 |
| `warm.checkin_timeout_secs` | `900` | 每一代启动后，全部 worker 必须在此时间内报到，正数秒 |
| `warm.hold_timeout_secs` | `120` | 持有显存后双方等待对方的上限，正数秒 |

实际候选卡必须存在；同一卡的编号和 UUID 同时列出也算重复。候选数少于 `gpu.count` 会立即报错，不会一直等待。配置未指定候选时不受父进程 `CUDA_VISIBLE_DEVICES` 限制；指定候选时只检查这些卡。

已有其他进程的 GPU 只要达标也可选中；工具不识别其他任务是否属于深度学习。显存和利用率阈值均包含等号，两者必须同时达标。每轮成功读取全部候选卡后，按剩余显存降序、利用率升序、物理编号升序选卡。首轮立即查询，后续按间隔执行，单轮达标便准备日志和启动训练；不加稳定窗口，不预留 GPU，不处理其他任务抢卡竞态。

选卡 UUID 按选择顺序写入子进程 `CUDA_VISIBLE_DEVICES`。例如物理卡 3、1 被选中后，训练使用其可见列表中的逻辑编号 0、1，不能继续把物理编号当作训练设备编号。[CUDA 设备编号规则](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices)

训练 cwd 始终是启动工具的目录。例如从 `/srv/train-a` 使用 `/srv/settings/watch.toml` 且 `logging.directory = "logs"`，训练仍在 `/srv/train-a`，日志位于 `/srv/settings/logs`。建议使用配置绝对路径消除调用位置歧义。

## 预热占卡模式

默认模式在选中 GPU 后才启动训练命令，Python 启动和 `import torch` 期间，卡可能被他人占用。在配置中加入 `[warm]` 段后，工具改为：

1. 立即启动训练命令，此时子进程的 `CUDA_VISIBLE_DEVICES` 为空字符串，看不到任何 GPU；
2. 训练进程完成导入等准备后，通过 `gpu_watcher_boot` 向工具报到；
3. 全部进程报到后，工具才按常规阈值和排序选卡，并把同一份 UUID 列表发给所有进程；
4. 每个进程设置可见设备，在 PyTorch 缓存分配器中预留显存，再向工具确认；
5. 全部确认后放行，训练继续执行。任一进程预留失败（例如卡在这期间被占用）时，工具结束整棵进程树，重新启动命令（新的一代）并继续等卡。

`gpu_watcher_boot` 是工具内嵌的纯 Python 模块（只依赖标准库和 torch），运行时自动加入子进程 `PYTHONPATH` 的最前面，训练环境无需安装。有两种写法：

```python
# 写法 1：在自己的训练代码中调用（推荐）
import torch, gpu_watcher_boot
dataset = build_dataset()        # 不使用 CUDA 的准备工作放在前面，与等卡并行
model = build_model()
gpu_watcher_boot.acquire()       # 阻塞到 GPU 已分配、显存已预留
model.cuda()
```

```bash
gpu-watcher --name exp -- python train.py
gpu-watcher --name exp -- torchrun --nproc-per-node=2 train.py

# 写法 2：不修改代码，包装原入口（适合第三方仓库）
gpu-watcher --name exp -- python -m gpu_watcher_boot train.py --lr 1e-4
gpu-watcher --name exp -- python -m gpu_watcher_boot -m llamafactory.cli train cfg.yaml
gpu-watcher --name exp -- torchrun --nproc-per-node=2 -m gpu_watcher_boot train.py
```

注意事项：

- 不在 gpu-watcher 下运行时，`acquire()` 什么也不做，脚本可照常单独运行。
- 写法 1 中 `acquire()` 之前的代码会在每一代重新执行，必须可重复执行，且不得使用 CUDA；`acquire()` 检测到 torch 已初始化 CUDA 会报错退出且不重试。
- 进程布局只能是一个进程使用全部选中卡（`LOCAL_WORLD_SIZE` 未设置或为 1），或每张卡一个进程（`LOCAL_WORLD_SIZE == gpu.count`，按 `LOCAL_RANK` 使用 `cuda:LOCAL_RANK`）。
- 预留覆盖默认 stream 上的大块分配和小块池；在其他 stream 上分配或调用 `torch.cuda.empty_cache()` 时，PyTorch 会先释放缓存再重新申请，期间可能失去这部分显存。NCCL、CUDA context 等不经过 PyTorch 分配器的显存不在预留之内，默认预留量为此留出 1024 MiB。
- 使用 `python -I` / `-E` 会忽略 `PYTHONPATH`，模块无法导入，表现为报到前进程退出。
- 进程在 `warm.checkin_timeout_secs` 内未报到、预热阶段自行退出、或报告不可重试错误时，按工具故障结束（退出码 1），不重试。`watch.timeout_secs` 计时到放行为止，包含所有代。
- "训练开始"通知和训练日志中的 `run_started` 在放行时产生；每一代启动记为 `warm_generation_started`，放行前的输出也保存在同一份训练日志中。

设计细节见 [warm-mode.md](warm-mode.md)。

## 查阅日志

默认日志目录结构：

```text
logs/
  tool/
    watcher.jsonl
    watcher.1.jsonl
    watcher.2.jsonl
    watcher.3.jsonl
    watcher.4.jsonl
    watcher.lock
  training/
    <UTC时间>-<处理后的任务名>-<run_id>/
      training.jsonl
```

归档按需创建，`watcher.jsonl` 为当前工具日志，编号 1 是较新的归档。默认最多 5 个 JSONL 文件、每个 10 MiB；固定锁文件不计入文件数。超大工具事件会保存成 `tool_record_fragment` 分片。多个实例共用日志根目录时应使用相同轮转参数。

每次准备训练生成唯一目录，训练日志从不自动清理、截断或轮转。日志准备失败会阻止训练启动；可执行文件不存在等 spawn 故障可能留下包含准备记录的目录，但没有虚假的 `run_started`。

```bash
tail -f /srv/settings/logs/tool/watcher.jsonl
```

`training.jsonl` 包含 `run_prepared`、`gpu_selected`、`run_started`、`output`、`run_finished`。公共字段在 `span` 中：`task_name`、`run_id`、`schema_version`；训练序号、来源流、结果等事件字段在顶层。所有正常 JSONL 和普通终端文本使用 tracing 内置 formatter。

`output` 按读取片段记录，不保证一条 JSON 对应一整行。文本使用 `encoding = "utf-8"`；非 UTF-8 内容用 `bytes_base64` 保存原字节。`sequence` 是工具观察顺序，只承诺同一来源流顺序，不声称知道两条流在训练内部的绝对先后顺序。

用 Python 3 从某次训练日志还原完整 stdout；还原 stderr 时将参数 `stdout` 改为 `stderr`，并使用另一输出文件：

```bash
python3 - /path/to/training.jsonl stdout > restored.stdout <<'PY'
import base64
import json
import sys

path, stream = sys.argv[1:]
if stream not in {"stdout", "stderr"}:
    raise SystemExit("stream must be stdout or stderr")
with open(path, encoding="utf-8") as log:
    for line in log:
        record = json.loads(line)
        if record.get("event") != "output" or record.get("stream") != stream:
            continue
        if record["encoding"] == "base64":
            data = base64.b64decode(record["bytes_base64"], validate=True)
        elif record["encoding"] == "utf-8":
            data = record["message"].encode("utf-8")
        else:
            raise ValueError("unknown output encoding")
        sys.stdout.buffer.write(data)
PY
```

还原结果保留回车、换行、无换行尾部和二进制字节。最终结果查看 `event = "run_finished"` 的 `outcome` / `exit_code` / `elapsed_secs`。工具日志或训练日志发生 I/O 故障时结果改为工具故障；末尾可能没有完整记录，保留既有文件并结合 stderr/Bark 诊断。文件存在本身不能证明训练成功。

## Bark 通知和退出结果

工具向配置的完整 URL 发送 JSON POST，所有事件统一带上 `level = "timeSensitive"`（时效性通知），无需新增 TOML 配置。[Bark API 参数](https://github.com/Finb/bark-server/blob/master/docs/API_V2.md)

请求不拼接训练输出到 URL。开始事件仅在创建进程成功后入队；终态在清理进程、排空输出和同步训练日志后入队。GPU/运行中日志故障立即提交故障通知，不等进程清理结束。端点并行发送，同一端点保持 FIFO；通知不阻塞训练启动。

单次请求包含读取正文最多 2 秒；传输错误、HTTP 429/5xx 最多间隔 250 ms 重试一次。其余 HTTP 错误、无效响应或应用拒绝不重试，也不跟随重定向。HTTP 200 且响应 `code = 200` 才视作端点接受。

通知不包含主机名、完整命令、环境或训练输出。发送失败只记录端点序号、尝试次数和错误类别；诊断在任务收尾时写入工具日志，logger 不可用则走 stderr。日志初始化失败仍尝试通知；无法解析配置或建立异步运行时则只能 stderr 报错。

共同收尾期限从最终事件入队时开始，默认 5 秒，不包含训练进程终止宽限期和前面的输出排空。通知错误不覆盖训练退出码；日志本身的错误仍会覆盖结果。若工具日志最后关闭时才失败，工具在原预算的剩余时间内尝试补发故障更正。

| 最终结果 | CLI 退出码 |
| --- | --- |
| 训练成功 | `0` |
| 训练普通非零退出 | 透传训练退出码 |
| 训练非用户主动的信号终止 | `128 + 信号编号`，分类为训练失败 |
| 用户 SIGINT / SIGTERM 取消 | `130` / `143`，分类为取消 |
| 等待 GPU 超时 | `124` |
| CLI、TOML 或候选范围错误 | `2` |
| 驱动、GPU 查询、进程监督或日志故障 | `1` |

训练程序自己也可能返回 `1`、`2`、`124` 等值，须结合日志中的 `outcome` 和通知分类判断。HTTP 成功不保证手机展示；有限重试可能重复推送，不提供断网后持久化补发或训练自动重试。

## 常见问题

| 现象 | 检查方式 |
| --- | --- |
| `gpu-watcher` 找不到 | 检查 Cargo 安装目录是否在当前 shell 的 `PATH`，或使用二进制绝对路径 |
| 配置解析错误 | 按 stderr 的类别与行列位置核对示例；不显示原始 TOML 是为了避免回显 Bark key |
| `initialize NVML` / GPU 状态错误 | 检查服务器驱动、`nvidia-smi` 和当前用户 GPU 权限；本工具会报错退出，不把未知状态视为可用 |
| 一直等待 | 核对候选范围、每卡剩余显存/利用率以及所需卡数；条件未满足时不会超额共享 |
| `cannot start training` | 在同一 cwd/环境核对可执行文件和路径；工具不激活 Conda，不隐式使用 shell |
| 无输出或进度条变化 | 核对训练自身缓冲和 TTY 行为；已显式设置的 `PYTHONUNBUFFERED` 不会被工具覆盖 |
| 日志故障导致训练停止 | 检查目录权限、磁盘空间、挂载和控制台管道；不要用会提前关闭管道的消费者截断训练输出 |
| Bark 未到达 | 任务收尾后查 `notification_failed` / `notification_deadline`；在自己的配置中核对端点，普通日志不会打印 key |

本机 CPU 脚本、只读 GPU 和本地 HTTP 的证据见 [验证说明](validation.md)。真实实验室服务器、tmux、CUDA 训练和手机通知到达未现场验证；用户已决定本轮免执行该部分，见 [P7 记录](phases/P7.md)。
