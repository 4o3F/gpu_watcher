# 预热占卡模式（方案 A）：需求与设计

| 属性 | 内容 |
| --- | --- |
| 文档版本 | 0.1（设计草案） |
| 日期 | 2026-12-10 |
| 关联 | [RPD](RPD.md) REQ-021–REQ-028、AC-21–AC-28；阶段 P8 |
| 状态 | 设计已确认（D1–D5，2026-12-10）；P8.1–P8.2 已实现，见 [P8 记录](phases/P8.md) |
| 证据 | 2026-12-09/10 在实验室服务器（8×RTX 4090，驱动 595.91.07，torch 2.10.0+cu129）完成的单卡与 torchrun 两卡 POC，见第 3 节 |

本文定义一种可选运行模式：GPU 达标前就启动训练命令并完成 Python 预热，选卡后由训练进程自身立即占住显存，再在同一解释器中执行训练入口。默认模式（达标后才启动命令）保持不变。

## 1. 背景与目标

### 1.1 要解决的问题

现有流程在选卡后才启动训练命令。从选卡到训练真正申请显存之间，要经历 Python 解释器启动、`import torch`、建模和数据准备；POC 实测仅冷盘 `import torch` 就需要 50–248 秒。共享服务器上，这段时间足以让卡被他人占用，训练随后 OOM。

### 1.2 目标

1. **隐藏冷启动**：耗时导入在等卡期间完成。
2. **真实占用**：以 CUDA 分配实际成功作为"取得资源"的依据，而不是 NVML 的一次读数。
3. **无跨进程交接**：显存由最终训练进程自己分配并保存在 PyTorch 缓存分配器中，不经过 holder 进程释放再申请。
4. **接入成本低**：自己的训练代码加一行 `acquire()` 调用；第三方仓库可以不改代码，只修改启动命令。
5. **共享环境礼仪**：多卡一次凑齐才占用；占卡等待有上限；进程退出即释放；不产生无人认领的占位。

### 1.3 不包含

- 多机训练的跨节点协调。
- 非 PyTorch 框架（JAX、TensorFlow 等）的预留实现。
- 用 CUDA VMM IPC、`LD_PRELOAD` 拦截、holder 进程、CRIU 或 MPS 实现的占位；选型理由见第 2 节。
- 保证训练全程不 OOM。预留只覆盖 PyTorch 缓存分配器可复用的部分，见第 10 节。
- 改变默认模式的任何行为。

## 2. 方案选型摘要

| 方向 | 结论 |
| --- | --- |
| holder 进程占位，按 NVML 用量逐块释放 | 否决：NVML 观测滞后，PyTorch 单次大块分配会直接 OOM |
| 在训练进程内占位，但不预热 | 否决：`CUDA_VISIBLE_DEVICES` 只在 CUDA 初始化时读取，占位失败后无法换卡 |
| holder 加脚本内手动交接 | 不采用：需要改脚本，存在交接空档，多 rank 协调复杂 |
| CUDA VMM IPC 加 `MemPool` | 暂缓：是唯一真正零空档的 holder 方案，但复杂度高，与 `expandable_segments` 冲突，`use_mem_pool` 只作用于当前线程 |
| `LD_PRELOAD` 拦截驱动分配 | 不采用：PyTorch 和 NCCL 通过 `cudaGetDriverEntryPointByVersion` 取函数指针，可以绕过拦截；在分配器锁内同步等待有死锁风险；仍有释放后的竞争窗口 |
| forkserver / CRIU / MPS / 排他计算模式 | 不采用：与 torchrun 进程模型冲突，或需要 root，或无法约束其他用户 |
| **方案 A：预热 worker、同进程占卡、换卡时重建 worker** | **采用**：没有 holder，没有跨进程交接；"占卡后无法换卡"的限制由重建 worker 解决 |

原始调研记录：codex（技术可行性，附 PyTorch v2.9.1 / NCCL v2.28.9-1 源码出处）和 antigravity（集成体验与开源工具调研），保存在本地任务目录，未纳入仓库。

## 3. POC 证据

POC 使用 Python 控制器模拟 watcher，并非正式实现。测试卡上同时有他人作业运行，时延数据含噪声。

### 3.1 单卡（预留 6 GiB）

| 指标 | 冷盘 | 热盘 |
| --- | --- | --- |
| 预热 `import torch`（不初始化 CUDA） | 49.6 s / 248.6 s | 1.3–2.8 s |
| 选卡 → 预留完成（含 CUDA context 创建） | 3.2 s / 7.6 s | 0.23–0.34 s |

`import torch` 之后 `torch.cuda.is_initialized()` 为 `False`。预热不会绑定设备，这是本方案的前提。

预留命中情况：在 worker 中把分配器上限设为"预留量 + 256 MiB"，模拟卡上其余显存已被他人占满。

| 负载 | 结果 |
| --- | --- |
| 普通 Transformer 训练 | 大块分配全部来自预留；小块池新增 34 MiB |
| 单张量（预留的 70%）、多个 256 MiB 张量、8192² 矩阵乘 | 预留完全满足，或只新增一个 2 MiB 段 |
| 2 万个小于 1 MiB 的张量 | 小块池独立于预留；超过上限后 PyTorch 释放预留并重试，未崩溃 |
| 在另一个 stream 上分配 | 缓存块绑定 stream，不能复用；PyTorch 释放预留后重试，未崩溃 |
| 训练代码调用 `empty_cache()` | 预留被归还驱动（符合预期） |

### 3.2 torchrun 两卡（每卡预留 2 GiB）

| 场景 | 结果 |
| --- | --- |
| 正常流程 | 两个 rank 预热 36.6 s（冷盘）后，统一选中 GPU 4、5（跨 NUMA，无 P2P）；从选卡到两个 rank 全部预留成功 0.86 s；NCCL DDP 训练 30 步，`all_reduce` 结果正确 |
| rank 1 注入预留失败 | torchrun 自动结束 rank 0；控制器回收整组，第二代 3.2 s 预热、0.33 s 预留，训练成功 |

### 3.3 POC 暴露、本设计必须规避的缺陷

- 第一次运行时，`socket.makefile("rw", buffering=1)` 不按行刷新，`RUN` 消息滞留在缓冲区，双方死锁约 13 小时，两张卡各被占 2.4 GiB。协议层的每次写入都必须显式刷新，占卡后的每次等待都必须有时限（REQ-025）。

## 4. 需求

编号接续 [RPD](RPD.md) 第 2 节。

| 编号 | 需求 | 验收 |
| --- | --- | --- |
| REQ-021 | 提供可选的预热占卡模式；未启用时所有既有行为保持不变 | AC-21、AC-28 |
| REQ-022 | 预热模式下，训练命令在 GPU 等待开始时启动；在收到选卡结果前，训练进程看不到任何 GPU（`CUDA_VISIBLE_DEVICES` 为空字符串） | AC-21 |
| REQ-023 | 所有 worker 报到并预热完成后，才允许按既有阈值和排序选卡；选中后，同一份 UUID 列表下发给所有 worker，由 worker 在本进程内申请预留显存 | AC-22 |
| REQ-024 | 多卡全有或全无：任一 worker 预留失败或超时，即回收整组进程，以新一代 worker 重新预热和等待；在全部 worker 确认预留成功之前，`acquire()` 不返回（`-m` 写法下即不执行训练入口） | AC-23 |
| REQ-025 | 占卡后的任何等待都有上限：worker 持有显存时等待控制指令超时即自行退出；watcher 等待预留回复也有期限。不得出现无人认领的占卡 | AC-24 |
| REQ-026 | 预热阶段进程组自行退出、启动模块报告不可重试的错误（如预热阶段已初始化 CUDA、缺少 torch），或报到信息不一致时，按工具故障结束，不重试；已产生的输出完整保留 | AC-25 |
| REQ-027 | 取消和等待超时在报到、等待、预留、放行各阶段都能正确收尾，不残留进程或显存；等待超时计时到全部 worker 放行为止 | AC-26 |
| REQ-028 | 训练侧模块 `gpu_watcher_boot` 为纯 Python 实现（不使用 PyO3），随工具分发，不要求在训练环境中安装额外的包，只依赖 Python 标准库和 torch。它提供两种写法：在训练代码中调用 `acquire()`，或以 `-m gpu_watcher_boot` 包装原入口；未在 gpu-watcher 下运行时，`acquire()` 不做任何操作 | AC-27 |

对 REQ-002"一次调用只启动一次训练，不自动重试"的修订：预热模式在放行之前可以重建 worker 进程组，不视为重试训练。`-m` 写法下，放行前只运行过启动模块和预热导入；`acquire()` 写法下，调用之前的用户代码会随每一代重新执行，因此这部分代码必须可以重复执行且不使用 CUDA（见 5.3 节）。放行之后，与默认模式一样，不再重试。

## 5. 使用方式

### 5.1 配置

存在 `[warm]` 段即启用预热模式（决策 D1）。

```toml
[warm]
# 每张卡由训练进程预留的显存，必须小于 gpu.min_free_memory_mib。
# 省略时取 min_free_memory_mib - 1024，为 CUDA context 和 NCCL 等不经过 PyTorch 分配器的用量留出余量。
# reserve_memory_mib = 19456
# 额外预留给小块池（单次 ≤ 1 MiB 的分配）的显存，默认 256；0 表示不预留。
small_pool_mib = 256
# 预热阶段导入的模块，默认只有 torch；不得包含会初始化 CUDA 的模块。
prewarm_modules = ["torch"]
# 全部 worker 必须在此时间内报到，否则视为启动错误。
checkin_timeout_secs = 900
# 持有显存后等待控制指令的上限；watcher 等待预留回复使用同一期限。
hold_timeout_secs = 120
```

校验规则：`reserve_memory_mib` 必须为正数且小于 `min_free_memory_mib`；`small_pool_mib` 为非负整数；时间字段沿用现有的正数秒规则；未知字段报错。

### 5.2 训练侧写法（D2 已确认）

协调、日志、通知和进程清理仍由 CLI 负责，训练命令照常用 `gpu-watcher -- ...` 启动。训练进程一侧使用纯 Python 模块 `gpu_watcher_boot`，有两种写法，底层使用同一套协议。

**写法 1：在训练代码中调用 `acquire()`（推荐用于自己的代码）**

```python
import torch, gpu_watcher_boot
dataset = build_dataset()      # 读数据、在 CPU 上建模型等放在前面，与等卡同时进行
model = build_model()
gpu_watcher_boot.acquire()     # 阻塞：报到 → 等待选卡 → 设置可见设备 → 预留显存 → 等待放行
model.cuda()
```

```bash
gpu-watcher --name exp -- python train.py --lr 1e-4
gpu-watcher --name exp -- torchrun --nproc-per-node=2 train.py
```

这种写法除了 `import torch`，还能把数据准备、在 CPU 上建模型等工作和等卡并行。脚本不在 gpu-watcher 下运行时（环境中没有 `GPU_WATCHER_SOCKET`），`acquire()` 直接返回，不做任何操作，脚本可以照常单独运行。

**写法 2：`-m gpu_watcher_boot`（用于不便修改的第三方仓库）**

```bash
gpu-watcher --name exp -- python -m gpu_watcher_boot train.py --lr 1e-4
gpu-watcher --name exp -- python -m gpu_watcher_boot -m llamafactory.cli train cfg.yaml
gpu-watcher --name exp -- torchrun --nproc-per-node=2 -m gpu_watcher_boot train.py
```

启动模块先导入 `prewarm_modules`，然后调用 `acquire()`，放行后用 `runpy` 在同一解释器中执行原脚本或模块。

**分发方式**：模块不需要在训练环境中安装。watcher 把内嵌的 `gpu_watcher_boot.py` 写入本次运行的私有目录，并把该目录加到子进程 `PYTHONPATH` 的最前面。用户使用 `python -I`/`-E` 时 `PYTHONPATH` 会失效，模块无法导入：写法 2 表现为预热阶段进程退出（REQ-026）；写法 1 表现为导入错误。文档中给出提示。

不采用 PyO3：训练侧只需要收发少量 JSON、设置环境变量、调用 torch，纯 Python 就足够。使用 PyO3 需要按 Python 版本和平台构建 wheel，并在每个训练环境中安装，收益与成本不相称。

### 5.3 写法 1 的约束

- `acquire()` 之前的代码会在每一代重新执行，必须可以重复执行，例如不能留下写了一半的预处理文件、不能重复登记实验记录。
- `acquire()` 之前不得使用 CUDA。`acquire()` 会检查 torch 的 CUDA 初始化状态，发现已初始化就报告 `fatal`；但检查不到第三方库直接调用 CUDA 的情况。
- 每个进程只能调用一次 `acquire()`。在 gpu-watcher 下运行却始终没有调用 `acquire()` 的进程，会在 `checkin_timeout_secs` 后按报到超时处理（REQ-026）。

## 6. 运行流程

```text
初始化 ─ 建立私有目录与 socket、写入启动模块、建立训练日志、进入进程所有权作用域
  │
  ├─ 启动第 g 代进程组（CUDA_VISIBLE_DEVICES=""，GPU_WATCHER_SOCKET，GPU_WATCHER_GENERATION=g）
  │     worker：执行 acquire() 之前的代码（写法 2 为导入 prewarm_modules）→ 检查 CUDA 未初始化 → HELLO
  │
  ├─ 全部 worker 报到 ─ 与 GPU 轮询并行；报到完成前即使达标也不选卡
  │
  ├─ 达标选卡 ─ 向全部 worker 下发 GO（UUID 列表、预留量）
  │     worker：设置可见设备 → 初始化 CUDA → 预留显存 → RESERVED / FAILED
  │
  ├─ 全部 RESERVED ─→ RUN ─→ acquire() 返回，训练继续；发送开始通知，进入既有"运行"状态（输出、取消、收尾均沿用默认模式）
  │
  └─ 任一 FAILED 或超时 ─→ ABORT ─→ 终止并回收整个进程树 ─→ 退避一个轮询间隔 ─→ 启动第 g+1 代
```

### 6.1 worker 数量与设备分配

- worker 在 HELLO 中报告 `RANK`、`LOCAL_RANK` 和 `LOCAL_WORLD_SIZE`（单进程时缺省为 0/0/1）。
- 期望的 worker 数量以第一个 HELLO 报告的 `LOCAL_WORLD_SIZE` 为准。所有 HELLO 必须一致，`LOCAL_RANK` 不得重复，否则按 REQ-026 结束。
- `LOCAL_WORLD_SIZE` 只能为 1 或等于 `gpu.count`。为 1 时，该进程在全部选中卡上预留；等于 `gpu.count` 时，每个 rank 只在 `cuda:LOCAL_RANK` 上预留。
- 所有 worker 看到同一份 UUID 列表，与 torchrun 的常规用法一致。不为每个 rank 单独设置可见设备。

### 6.2 预留方法

worker 在目标设备上依次执行：

1. 分配一个 `reserve_memory_mib` 大小的张量；
2. 分配 `small_pool_mib` 对应数量的 1 MiB 张量，每个 2 MiB 小块段容纳两个；
3. 同步后释放这些张量。

显存因此保留在 PyTorch 缓存分配器中，供后续训练分配复用。worker 会记录预留前后的 `torch.cuda.memory_stats()`，放行时写入工具日志，便于判断训练是否用上了预留。

### 6.3 放行后的晚到报到

torchrun 弹性重启（`--max-restarts`>0）会在放行后产生新的 worker。对同一代的晚到 HELLO，watcher 直接回复原 UUID 列表的 GO，收到 RESERVED 后立即 RUN，不再做整组协调。这是尽力而为，不保证重启后仍能取得显存（见决策 D5）。

## 7. 控制协议

- 传输：Unix 域 stream socket，位于权限为 0700 的私有临时目录；路径通过 `GPU_WATCHER_SOCKET` 传给子进程。一个 worker 一条连接。
- 编码：每行一个 JSON 对象，UTF-8，以 `\n` 结尾。**每次写入都显式 flush**。
- 代号：每代分配一个随机代号，通过 `GPU_WATCHER_GENERATION` 传入；HELLO 携带的代号与当前代不符时，直接关闭该连接。

| 方向 | 消息 | 字段 |
| --- | --- | --- |
| worker → watcher | `hello` | `generation`、`rank`、`local_rank`、`local_world_size`、`pid`、`prewarm_secs` |
| watcher → worker | `go` | `uuids`、`reserve_mib`、`small_pool_mib`、`hold_timeout_secs` |
| worker → watcher | `reserved` | `secs`、`memory_stats` 摘要 |
| worker → watcher | `failed` | `kind`（`oom` / `cuda_error` / `fatal`）、`message` |
| watcher → worker | `run` / `abort` | — |

- `fatal` 表示不可重试的错误，例如预热阶段 CUDA 已初始化、torch 不可用、设备编号越界。watcher 按 REQ-026 结束，不再启动下一代。
- worker 发出 `reserved` 后，若在 `hold_timeout_secs` 内没有收到 `run` 或 `abort`，或连接断开，立即以非零码退出。进程退出时 CUDA 显存随之释放。
- watcher 在 `checkin_timeout_secs` 内等待全部 HELLO，在 `hold_timeout_secs` 内等待全部预留回复。

## 8. 对既有组件的改动

| 组件 | 改动 |
| --- | --- |
| `config.rs` | 新增可选的 `[warm]` 段及校验 |
| `process` | 拆分"进入所有权作用域"和"启动一代进程"：作用域在第 1 代之前进入，跨代保持。每代被 ABORT 后，必须确认子进程列表为空才能启动下一代。现有的终止、宽限期、强杀和回收逻辑在每代复用 |
| `process/linux.rs` | `ChildScope::enter` 仍要求进入时没有子进程；预热模式在启动任何 worker 之前进入作用域，因此不冲突 |
| `wait.rs` | 等待逻辑可以与 worker 报到并行运行；`Ready` 必须在全部报到之后才会被采用。等待超时覆盖到 RUN 为止 |
| 新增 `warm.rs` | 协议、代管理、报到与预留的状态机；与 GPU 数据源和进程边界之间使用可替换的接口，便于测试 |
| 新增 `python/gpu_watcher_boot.py` | 纯 Python 训练侧模块：`acquire()` 和 `-m` 入口；通过 `include_str!` 编入二进制 |
| 日志 | 训练日志目录在第 1 代启动时创建，所有代的输出写入同一份训练日志；代切换、选卡、预留结果和放行写入工具日志。训练 JSONL 格式不变 |
| 通知 | `selected` 和 `started` 在 RUN 时发送；被 ABORT 的代不发通知；REQ-026 的故障发送 fault 通知 |
| 退出结果 | 预热阶段失败归入工具故障（退出码 1），日志和通知中给出具体原因 |

## 9. 故障与超时矩阵

| 情况 | 处理 | 是否重试 |
| --- | --- | --- |
| 报到前进程组自行退出 | 工具故障，保留输出 | 否 |
| 报到超时 | 工具故障，终止进程组 | 否 |
| HELLO 不一致或 `LOCAL_WORLD_SIZE` 非法 | 配置故障，终止进程组 | 否 |
| `failed` 类型为 `fatal` | 工具故障，终止进程组 | 否 |
| `failed` 类型为 `oom` / `cuda_error`，或预留回复超时 | ABORT 整组，退避后启动下一代 | 是，直到等待超时或取消 |
| 放行前收到取消 | 终止进程组，结果为取消 | — |
| 放行前等待超时 | 终止进程组，结果为等待超时（124） | — |
| 放行后 | 与默认模式相同 | 否 |
| watcher 异常退出 | 连接断开后，已占卡的 worker 立即退出；尚在预热的 worker 在读取下一条指令时发现断开并退出 | — |

## 10. 风险与限制

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 小块分配、非默认 stream 分配、`empty_cache()` 无法复用预留 | PyTorch 会先释放缓存再重新申请，期间存在进程内的极短窗口 | 单独预留小块池；在文档中说明其余情况 |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 预留行为未验证 | 实现阶段做实测；结论记入验证说明 |
| `prewarm_modules` 中的第三方库提前初始化 CUDA | worker 被绑到错误的可见设备 | 启动模块检查后报告 `fatal`；该检查只覆盖 torch 的初始化状态，文档中说明 |
| NCCL、cuBLAS handle、CUDA context 不经过 PyTorch 分配器 | 实际占用略高于预留量 | 默认预留量留出 1024 MiB 余量 |
| 预热占用 CPU 和内存 | 等卡期间每个 rank 常驻一个 Python 进程 | 文档中说明 |
| 写法 1 中 `acquire()` 之前的代码随每一代重复执行 | 有副作用的代码会被执行多次 | 文档中要求这部分代码可以重复执行（5.3 节） |
| 写法 2 的 `runpy` 与 DataLoader 的 spawn 多进程 | 子进程能否正确解析 `__main__` 中的定义尚未实测 | P8.3 补测；不通过时在文档中建议改用写法 1 |
| 多机 | 不支持 | 后续另行设计 |

## 11. 验收场景

| 编号 | 场景与通过标准 | 验证层次 |
| --- | --- | --- |
| AC-21 | 预热模式下，命令在选卡前启动且看不到 GPU；未配置 `[warm]` 时行为与现状逐项一致 | 子进程集成（假 worker） |
| AC-22 | 单进程多卡和多 rank 两种形态下，全部 worker 收到同一份 UUID 列表，各自在正确设备上预留；报到完成前达标不会触发选卡 | 协议与状态机测试；真实 GPU |
| AC-23 | 任一 worker 预留失败或超时：整组回收，下一代重新预热；旧代消息被丢弃；放行前 `acquire()` 不返回，写法 2 的训练入口从未执行 | 故障注入 |
| AC-24 | watcher 停止响应、连接断开或未发送 RUN：占卡 worker 在时限内退出并释放显存 | 故障注入；真实 GPU |
| AC-25 | 预热进程提前退出、报到超时、HELLO 不一致、`fatal` 错误均按工具故障结束，不重试，输出完整保留 | 子进程集成 |
| AC-26 | 在报到、等待、预留、放行各阶段取消或等待超时，均无残留进程，退出码符合约定 | Linux 进程组集成 |
| AC-27 | 模块无需安装即可导入；`acquire()` 和 `-m` 两种写法均可用；未在 gpu-watcher 下运行时 `acquire()` 不做任何操作；所有协议写入均已 flush；使用 `-I`/`-E` 时给出可理解的失败信息；写法 2 与 DataLoader spawn 多进程兼容 | Python 单元测试；子进程集成；真实 GPU |
| AC-28 | 在实验室服务器上复测单卡和 torchrun 两卡：时延、预留命中、DDP 训练、失败重建 | 真实环境验收 |

自动化测试使用不依赖 GPU 的假 worker（实现同一协议的 Python 或 Rust 测试程序）；需要真实 GPU 的场景标记为显式运行，与现有 `tests/nvml_live.rs` 的方式一致。

## 12. 实施拆分

每一步单独审核和提交。

| 步骤 | 内容 | 完成条件 |
| --- | --- | --- |
| P8.1 | 配置 `[warm]`、训练侧模块（`acquire()` 与 `-m` 入口）和协议定义；Python 端单元测试 | 配置校验与训练侧模块测试通过 |
| P8.2 | `process` 拆分作用域与分代启动；`warm.rs` 状态机；接入 `main`、日志与通知 | AC-21 至 AC-27 自动化测试通过，默认模式回归通过 |
| P8.3 | 实验室服务器验收，补充 `usage.md` 和 `validation.md` | AC-28 有实测记录 |

## 13. 决策记录

| 编号 | 决策 | 结论 | 备选 |
| --- | --- | --- | --- |
| D1 | 启用方式 | **已确认（2026-12-10）**：TOML 中存在 `[warm]` 段即启用 | — |
| D2 | 训练侧接入方式 | **已确认（2026-12-10）**：CLI 负责协调；训练侧为纯 Python 模块，同时提供 `acquire()` 和 `-m gpu_watcher_boot` 两种写法；不使用 PyO3，工具不改写命令 | — |
| D3 | 默认预留量 | **已确认（2026-12-10）**：`min_free_memory_mib - 1024`，小块池 256 MiB | — |
| D4 | REQ-002 修订 | **已确认（2026-12-10）**：放行前可无限次重建 worker，直到等待超时或取消 | — |
| D5 | 放行后的弹性重启 | **已确认（2026-12-10）**：尽力复用原卡，不做整组协调 | — |
