# HPCGame 2026 — Kernel Design Trial

HPCGame 2026 Kernel Design Trial 学习记录。使用 KDT-DSL 在模拟的 KDT-TPU 上实现与优化算子，重点学习 **Tiling、Instruction Scheduling、Software Pipelining、Buffer Management** 以及计算单元利用率分析。

本仓库记录自己的实现、性能优化过程和相关思考，而不仅仅是最终答案。

- 原始题目：[interestingLSY/hpcgame2026.kernel-design-trial](https://github.com/interestingLSY/hpcgame2026.kernel-design-trial)
- 题面与硬件规格：[statement.md](https://github.com/interestingLSY/hpcgame2026.kernel-design-trial/blob/master/statement.md)
- 算子实现：`my_kdt_kernels.py`

## Progress

| Task | Operator | Main techniques | Status |
| :--- | :--- | :--- | :--- |
| 1 | Vector Addition | Triple-buffered inputs, double-buffered output | Full score (10/10) |
| 2 | Matrix Multiplication | Output stationary, tiled GEMM, double buffering | Full score target reached (20/20) |
| 3 | Fine-grained Scaled Matmul | — | TODO |
| 4 | Flash Attention | — | TODO |

目前完成前两题，按满分目标计为 **30/100**。Task 2 已通过本地评测，具体周期数尚未记录在本文中。

## Getting Started

```bash
git clone --recurse-submodules git@github.com:Okazaki-Yumemi/hpcgame2026kernel.git
cd hpcgame2026kernel

conda create -n kdt python=3.11 -y
conda activate kdt

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ./upstream/kdt-compiler
```

如果已经克隆仓库但没有初始化子模块：

```bash
git submodule update --init --recursive
```

运行评测：

```bash
python upstream/judger/judger.py --kernel-impl-path my_kdt_kernels.py --task 1
python upstream/judger/judger.py --kernel-impl-path my_kdt_kernels.py --task 2
```

KDT-TPU 由 CPU 模拟，因此不需要 CUDA 或实际 GPU。

## 0. KDT-TPU Execution Model

KDT-TPU 是一种简化的 GPU/加速器架构。其执行模型决定了本题的优化方式：

- **Job / SM**：每个 Job 分配给一个 SM；同一个 SM 上的不同 Job 串行执行，不能跨 Job 构建流水线。
- **SPM (Scratchpad Memory)**：每个 SM 独立拥有容量有限的显式管理存储空间。计算在 SPM 内进行，需显式执行 Load/Store。
- **ISU (Instruction Scheduling Unit)**：每周期最多发射一条指令，顺序发射、允许独立指令重叠执行。如果当前指令因数据依赖而阻塞，后续指令也不能提前发射。
- **VXM (Vector Execution Unit)**：每周期处理 128 个 FP32 元素。
- **MXM (Matrix Execution Unit)**：每周期处理 2048 个矩阵乘法计算项。矩阵块的 M、N、K 维度分别向上补齐到 128、128、16 的整数倍。
- **Load/Store**：固定访存延迟 $L_{mem}$，与 Tile 大小无关；模拟器不设访存带宽瓶颈。

依赖关系：

| Hazard | Full name | Example |
| :--- | :--- | :--- |
| RAW | Read After Write | Load A 完成后才能使用 A |
| WAR | Write After Read | Add 读取 A 时不能覆盖 A；Store 读取 C 时不能覆盖 C |
| WAW | Write After Write | 两次写入同一缓冲区必须保持顺序 |

优化的基本目标是让瓶颈计算单元尽可能连续工作，通过合理的 Job 划分、缓冲区分配和指令调度隐藏其他操作的延迟。

---

## 1. Task 1 — Vector Addition

### 1.1 Problem

给定两个 FP32 向量 $a,b\in\mathbb{R}^N$，计算 $c=a+b$。保证 N 为 16384 的整数倍。

| Hardware | Specification |
| :--- | :--- |
| SM | 1 |
| SPM | 128 KiB |
| Memory latency | 50 cycles |
| VXM throughput | 128 elements/cycle |

主要优化目标为第二个测试点：$N=1048576$，满分阈值为 11000 cycles。

实际评测接口：`task_args['N']`，`io_tensors['a']`、`io_tensors['b']`、`io_tensors['c']`（小写）。注意题面示例使用的 `vec_size` 并非实际评测键名。

### 1.2 Baseline — Independent Jobs

首先将向量切分成大小为 8192 的 Tile，每个 Job 独立执行一次 Load A、Load B、Add 和 Store C。

SPM 总共可以存储 $128\times1024/4=32768$ 个 FP32 元素。三个独立 Tile 占用：

$$
3\times8192\times4=96\ \mathrm{KiB}
$$

两条独立的 Load 可以重叠，但 Add 必须等待输入，Store 又必须等待 Add 的输出。

```text
Job 0: [ Load A/B ][ Add ][ Store C ]
Job 1:                              [ Load A/B ][ Add ][ Store C ]
```

每个 Tile 的 Add 耗时 $8192/128=64$ cycles。单 Job 实测耗时 166 cycles，共 128 个 Job，因此第二个测试点耗时：

$$
T=128\times166=21248\ \text{cycles}
$$

初始 Task 1 得分为 5.8/10。瓶颈并不是 VXM 本身，而是每个 Job 都要独立承担访存延迟。

### 1.3 Software Pipelining & Double Buffering

只有一个 SM，因此可以将所有 Tile 放在同一个 Job 内，通过循环实现跨 Tile 的流水线。首先让上一轮 Store 和下一轮 Load 重叠，再尝试让当前 Add 和下一轮 Load 重叠。

为了避免下一轮 Load 覆盖当前 Add 正在读取的输入，将 Tile 大小减至 4096，并为 A、B 分配双缓冲。C 最终也采用双缓冲，避免 Store 尚未完成时下一轮 Add 覆盖输出。

关键指令顺序：

```text
Add(current) -> Load(next A) -> Load(next B) -> Store(current)
```

如果将 Store 放在下一轮 Load 之前，ISU 会在 Store 等待当前 Add 完成时阻塞，无法提前发射 Load。

此阶段记录的性能为 **13394 cycles**。不过，4096 个元素的 Add 只需要 32 cycles，而一次 Load 需要 50 cycles；一轮预取仍不足以完全隐藏访存延迟。

### 1.4 Final Design — Triple-buffered Inputs

观察到两轮 Add 的理论耗时为 $2\times32=64$ cycles，大于 50 cycles 的访存延迟，因此考虑将预取距离增加至两个 Tile。

最终采用三个 A 缓冲区、三个 B 缓冲区、两个 C 缓冲区，每个 Tile 大小为 4096。SPM 分配如下：

| Buffer | Count | Size per buffer | Total |
| :--- | ---: | ---: | ---: |
| A | 3 | 16 KiB | 48 KiB |
| B | 3 | 16 KiB | 48 KiB |
| C | 2 | 16 KiB | 32 KiB |
| **Total** | **8** | | **128 KiB** |

在进入主循环前预加载 Tile 0 和 Tile 1。第 i 轮计算 Tile i，同时预取 Tile i+2，最后将当前结果写回全局内存。

```text
Prologue: Load(A[0], B[0]), Load(A[1], B[1])

Iteration i:
    Add(A_buf[i % 3], B_buf[i % 3], C_buf[i % 2])
    Load(A[i+2], B[i+2]) -> A/B_buf[(i+2) % 3]  # if in bounds
    Store(C_buf[i % 2]) -> C[i]
```

A/B 与 C 的循环周期不同，完整缓冲区调度以 $\operatorname{lcm}(3,2)=6$ 次迭代为周期。当前实现使用六个显式分支。

| i mod 6 | Compute A/B buffer | Prefetch A/B buffer | Output C buffer |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 2 | 0 |
| 1 | 1 | 0 | 1 |
| 2 | 2 | 1 | 0 |
| 3 | 0 | 2 | 1 |
| 4 | 1 | 0 | 0 |
| 5 | 2 | 1 | 1 |

这里 C 的双缓冲仍限制稳态吞吐。从一次 Add 开始到对应 Store 完成，至少需要 $32+50=82$ cycles，而同一个 C 缓冲区每两轮复用一次。于是平均每 Tile 的稳态周期下界约为：

$$
T_{\mathrm{steady}}\ge\max\left(32,\frac{32+50}{2}\right)=41
$$

第二个测试点共有 256 个 Tile，稳态估算为 $256\times41=10496$ cycles。实际运行还存在流水线启动、收尾及指令调度开销。

### 1.5 Performance

以下周期数均为第二个测试点的记录，理论下界和满分阈值除外。

| Implementation | Cycles | Speedup vs. baseline |
| :--- | ---: | ---: |
| Independent Jobs | 21248 | 1.00× |
| Double-buffered Pipeline | 13394 | 1.59× |
| Triple-buffered Pipeline | **10581** | **2.01×** |
| Full-score threshold | 11000 | — |
| Ideal VXM lower bound | 8192 | — |

最终达到满分要求，相比 Baseline 减少约 50.2% 的执行周期；有效 VXM 利用率为 $8192/10581\approx77.4\%$。

### 1.6 Lessons Learned

- 增加缓冲区数量并不自动提高性能，必须同步增加预取距离。三缓冲却只加载 i+1，本质上仍是一轮预取。
- 预取只需要加载尚未驻留的数据，避免重复 Load。
- 输入和输出缓冲区的索引应分别管理。将 C 的双缓冲绑定到 `i % 3` 会导致连续复用同一个 C 缓冲区，引入 WAR stall。
- Prologue 和 Epilogue 同样是正确性的一部分：预加载 Tile 0/1 时不要重复加载 Tile 0，最后两轮不能越界预取。
- 判断预取是否越界、实际切片位置以及目标缓冲区，必须使用同一个逻辑 Tile ID。

---

## 2. Task 2 — Matrix Multiplication

### 2.1 Problem

给定 FP32 矩阵 $A\in\mathbb{R}^{M\times K}$ 和 $B\in\mathbb{R}^{K\times N}$，计算 $C=AB$。保证 M、N、K 均为 512 的整数倍。

| Hardware | Specification |
| :--- | :--- |
| SM | 32 |
| SPM per SM | 384 KiB |
| Memory latency | 1000 cycles |
| MXM throughput | 2048 multiply-accumulate terms/cycle |

| Test case | (M, N, K) | Full-score threshold |
| :--- | :--- | ---: |
| 1 | (512, 1024, 2560) | 23272 |
| 2 | (2048, 512, 3072) | 54613 |

实际评测接口为 `task_args['M']`、`task_args['N']`、`task_args['K']`，以及 `io_tensors['A']`、`io_tensors['B']`、`io_tensors['C']`（注意大写）。

### 2.2 Tile Size Selection

最初考虑将 A 切成 $64\times512$，B 切成 $512\times64$，以增大 K 方向的分块。但这忽略了 MXM 的硬件对齐约束。

对于分块大小 $(B_M,B_N,B_K)$，一次矩阵乘法的执行周期为：

$$
T_{\mathrm{MXM}}=\left\lceil\frac{\operatorname{pad}(B_M,128)\operatorname{pad}(B_N,128)\operatorname{pad}(B_K,16)}{2048}\right\rceil
$$

其中 `pad(x, p)` 表示将 x 向上补齐为 p 的整数倍。

如果取 $B_M=B_N=64$，硬件仍按照 $128\times128$ 的大小执行计算，只有 25% 的计算项有效。因此优先取 $B_M=B_N=128$，既避免 Padding，也让两个测试点的 Job 数量恰好为 32 的整数倍。

接下来推导 $B_K$。采用 A、B 双缓冲以及 C 单缓冲，SPM 容量约束为：

$$
2(B_MB_K+B_KB_N)+B_MB_N\le\frac{384\times1024}{4}=98304
$$

代入 $B_M=B_N=128$：

$$
512B_K+16384\le98304\implies B_K\le160
$$

另一方面，一次 Matmul 应尽可能覆盖下一轮的 Load：

$$
T_{\mathrm{MXM}}=\frac{128\times128\times B_K}{2048}=8B_K\gtrsim1000
$$

考虑硬件对齐、指令发射开销和整除条件，最终选择：

$$
\boxed{B_M=B_N=B_K=128}
$$

此时每条 Matmul 需要 1024 cycles，能够覆盖下一轮两条 Load 的延迟（两条 Load 可以重叠）。

SPM 中共保留 A0、A1、B0、B1、C 五个 $128\times128$ FP32 Tile：

$$
5\times128^2\times4=320\ \mathrm{KiB}
$$

还剩 64 KiB 空间。

### 2.3 Job Mapping

采用 Output Stationary 策略，每个 Job 独立负责 C 的一个 $128\times128$ 区域。M、N 维度用于空间并行，K 维度在 Job 内串行累加，避免跨 Job 归约。

```python
num_col_blocks = N // BN
num_jobs = (M // BM) * num_col_blocks

start_row = (job_id // num_col_blocks) * BM
start_col = (job_id % num_col_blocks) * BN
```

| Test case | Output tile grid | Jobs | Jobs per SM |
| :--- | :--- | ---: | ---: |
| 1 | 4 × 8 | 32 | 1 |
| 2 | 16 × 4 | 64 | 2 |

两个测试点均能充分利用 32 个 SM，并且不存在由 Job 数量造成的尾部负载不均衡。

### 2.4 Output Stationary & Double Buffering

对于一个输出块，沿 K 维度执行分块矩阵乘法：

$$
C_{\mathrm{tile}}=\sum_{i=0}^{K/B_K-1} A_iB_i
$$

每个 Job 维护一个始终驻留在 SPM 中的 C 累加器，以及两组交替复用的 A、B 输入缓冲区。第 i 轮切片对应：

```python
start_k = i * BK
A_tile = A[start_row:start_row+BM, start_k:start_k+BK]
B_tile = B[start_k:start_k+BK, start_col:start_col+BN]
C_tile = C[start_row:start_row+BM, start_col:start_col+BN]
```

KDT-DSL 支持 `kdt.matmul(a, b, out, accumulate=True)`，将矩阵乘法直接累加到 C 中，无须额外的 VXM Add 指令。C 累加器初始值为 0，且仅在所有 K Tile 计算完成后 Store 一次。

```text
Prologue: Load(A0, B0)

Iteration i:
    MXM(A[i % 2], B[i % 2], C, accumulate=True)
    Load(A_next, B_next) -> A/B[(i+1) % 2]  # if in bounds

Epilogue: Store(C)
```

理想流水线时序：

```text
Load 0 : [ 1000 ]
MXM  0 :         [ 1024 ]
Load 1 :          [1000]
MXM  1 :                 [ 1024 ]
Load 2 :                  [1000]
MXM  2 :                         [ 1024 ]
...                                          [ Store C ]
```

与 Task 1 不同，这里 C 不需要双缓冲：它是同一个输出块的累加器，在 K 循环中没有 Store 操作，也就不存在输出缓冲区的 Store-Add WAR 冲突。Matmul 之间的累加依赖不会额外阻塞已按顺序运行的 MXM。

### 2.5 Performance Analysis

在没有 Padding 和负载不均衡的情况下，32 个 MXM 的理论计算下界为：

$$
T_{\min}=\frac{MNK}{32\times2048}
$$

假设输入双缓冲完全隐藏稳态访存延迟，每个 Job 只需额外承担首轮 Load 和末尾 Store。计入两条初始 Load 的发射间隔，预计单 Job 耗时约为：

$$
T_{\mathrm{job}}\approx1002+\frac{K}{128}\times1024+1000
$$

| Metric | Test case 1 | Test case 2 |
| :--- | ---: | ---: |
| K iterations per Job | 20 | 24 |
| Ideal MXM lower bound | 20480 | 49152 |
| Full-score threshold | 23272 | 54613 |
| Predicted cycles | 22482 | 53156 |
| Predicted MXM utilization | 91.1% | 92.5% |
| Evaluation | Passed | Passed |

本地评测已通过。表中的周期和利用率是根据执行模型推导的预测值，而非实测值；实际周期等待后续补录。评测器本身会直接输出 MXM 的 MFU。

### 2.6 Lessons Learned

- 先根据硬件计算粒度和 SM 数量确定 M/N 分块，再根据 SPM 容量和访存延迟确定 K 分块，可以显著减少试错。
- 大 K Tile 不一定更好；它必须与双缓冲容量、MXM 的计算时间以及输入矩阵尺寸同时匹配。
- Job 的二维映射基于 C 的列分块数 `N // BN`，而不是 `K // BK`。
- A 的切片使用 M/K 坐标，B 使用 K/N 坐标，C 使用 M/N 坐标。尤其不要将 `start_row` 或 `start_col` 当成 K 方向的偏移。
- 当前迭代计算 Tile i 时，预取的必须是 Tile i+1，而不是反复加载首个 K Tile。
- 在本模拟模型中，Load 的成本主要体现为固定延迟而不是带宽；不要将真实 GPU 的访存合并等优化假设直接套用到这里。

---

## 3. Task 3 — Fine-grained Scaled Matmul

TODO.

## 4. Task 4 — Flash Attention

TODO.

## Takeaways

前两题的核心都是让计算单元持续工作，但各自的最优缓冲策略取决于不同的生命周期与延迟比例：

| | Vector Add | Matmul |
| :--- | :--- | :--- |
| Bottleneck unit | VXM | MXM |
| Tile compute latency | 32 cycles | 1024 cycles |
| Load/Store latency | 50 cycles | 1000 cycles |
| Input buffering | Triple | Double |
| Output buffering | Double | Single accumulator |
| Key optimization | Increase prefetch distance | Match compute and memory latency |

相比单纯尝试不同的 Tile 大小，更值得学习的是：**先构建性能模型，确定容量、依赖和计算吞吐约束，再设计流水线，并通过实际评测验证预测。**
