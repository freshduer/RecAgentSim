# RecAgentSim Studio 前端功能全解与实战教程

> 本文档面向 `RecAgentSim (Rec-Vidur) Visual Blueprint Studio`（默认入口 `http://localhost:8000`），逐区域拆解前端页面上**每个按钮、面板、参数与图表的含义**，并提供 **4 套可直接照着操作的实战教程**，同时解释常见现象（例如：**为什么一加 GR-OneRec，Goodput QPS 会变成一条直线、延迟一直上涨**）与**硬件校准/合理性边界**。

---

## 一、快速启动 Studio

在仓库根目录执行：

```bash
# 1. 启动后端 + 内置静态前端（单端口，无需额外起 Vite）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/uvicorn rec_sim.api.server:app --host 0.0.0.0 --port 8000

# 2. 若修改了 studio_ui/ 源码，重新打包前端：
cd studio_ui && npm run build
```

浏览器打开 `http://<你的机器IP>:8000` 即可进入 Studio。点击顶部导航栏最右侧的 **`? Guide`** 按钮可随时在页面内呼出速查弹窗。

---

## 二、页面五大区域全解

Studio 页面采用经典五分区工作台布局：

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. 顶部工具栏 (Top Toolbar) + 实时进度/ETA 条 + Fleet & Nodes 抽屉       │
├──────────────┬───────────────────────────────────────┬──────────────────┤
│ 2. 左侧配置栏 │ 3. 中央 DAG 拓扑画布 (Blueprint Canvas)│ 4. 右侧属性检视器 │
│  - 组件实例库 │  - 拖拽节点 / 节点连线                 │  - 实例 4D 参数  │
│  - 负载与SLA  │  - GPU 型号徽章 & 实时健康绿/黄/红灯   │  - 异构 GPU Mix  │
│  - Trace上传  │  - 选中节点即在右侧展开参数            │  - 一键诊断修复  │
├──────────────┴───────────────────────────────────────┴──────────────────┤
│ 5. 底部诊断与分析面板 (Bottom Diagnostics)                               │
│  KPI卡片 | 延迟分解(Stage/Physics) | Capacity & Bottlenecks | 物理机视图 │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### 1. 顶部工具栏（Top Toolbar）

| 控件 | 作用说明 |
| :--- | :--- |
| **Preset 下拉菜单** | 一键加载 8 个预置拓扑模板（含 16-GPU Agentic+GR 最优解、0-LLM 纯工业搜推漏斗、800GB 超大表 Hybrid HBM Cache、**Preset #8 异构混合 GPU 集群 `2×A100 + 4×RTX4090 + 4×V100S`** 等）。 |
| **`Fleet & Nodes` 抽屉按钮** | 展开物理集群硬件配置抽屉，支持 **Fixed Fleet（固定集群严格装箱）** 与 **Auto-Provision（自动按需扩容）** 两种模式，并可配置**异构 GPU 节点组（Heterogeneous GPU Node Groups）**与查看每台物理机 4D 水位（GPU / HBM / CPU / Host DRAM）。 |
| **`Run Simulation`（蓝色主按钮）** | 调用异步仿真接口 `/api/simulate_async`，在当前拓扑与负载下跑全链路离散事件仿真（DES）。运行中顶部会弹出**实时进度条（Live Progress & ETA Ribbon）**，显示当前阶段、百分比、已耗时和预计剩余秒数（ETA）。 |
| **`Find Max Capacity`（紫色按钮）** | 调用 `/api/capacity_probe_async`，自动做**双向自适应探测**：若当前 QPS 轻松满足 SLA，会向上倍增（最高可达 `64×` / `20,000 QPS`）直到压垮 SLA；若当前 QPS 已经爆表（如加了高延迟 GR-OneRec），会自动向下折半（最低至 `0.5 QPS`）找到真实吞吐拐点，随后二分精测最大可持续 QPS。运行中实时展示**已完成点数 / 预计总点数 / 剩余点数 / 最新探测 QPS / ETA**。 |
| **`Right-Size`（绿色按钮）** | 在满足目标 QPS 与 SLA 的前提下，自动搜索更优的副本数/分片数/硬件配比，弹窗展示 **Resource BOM Diff（增减多少卡、多少 CPU 核、多少内存、成本变化）**，可一键 `Apply` 应用到画布。 |
| **`Compare (A/B)`** | 把当前拓扑定为 Baseline 或与预置 Baseline 并排对比，直接计算 `p99 变化%`、`Goodput 变化%`、`Hit@10 变化(pp)`、`成本变化%`。 |
| **`Auto-Plan`** | 面向 Agentic 双流场景的全局架构搜索器，给定总 GPU 预算自动枚举最优卡配比（LLM / GR / DLRM）与 Early-Exit 策略。 |
| **`Export YAML` / `? Guide`** | 导出当前蓝图的标准 YAML 配置；打开前端内置速查指南。 |

#### `Fleet & Nodes` 抽屉详解（含异构 GPU 集群）
- **Fixed Fleet vs Auto-Provision**：
  - `Fixed Fleet`：严格受限于你填入的物理机器数和卡数，**绝不偷偷加机器**；如果模型需求超限（比如卡不够、单副本申请 GPU 数超过单机 `gpus_per_node`、或指定的 GPU 型号在集群中不存在），会直接标红 `Unschedulable` 并给出确切缺口。
  - `Auto-Provision`：自动计算最少需要几台 GPU/CPU 物理机来承接当前蓝图。
- **Heterogeneous GPU Node Groups（异构 GPU 节点组）**：
  - 点击 **`+ Add GPU Group`** 可添加多组不同型号的 GPU 节点（如 Group 1: `1×2 A100-80GB`，Group 2: `2×2 RTX4090-24GB`，Group 3: `1×4 V100S-32GB`）。
  - 系统对每种型号采用**真实独立 HBM 容量**（`24 / 32 / 48 / 80 GB`）与**负载特异加速比**（`RTX4090-24GB` 与 `V100S-32GB` 来自 Slurm 实测校准；`L40S-48GB` 与 `A100-80GB` 明确标注为参考先验）。
- **Zero-CPU-Node 混部**：将 `CPU Nodes` 设为 `0` 时，ANN、Feature Store、Control Plane、Feed Cache 会自动混部到 GPU 物理机的空闲 CPU 核与 Host DRAM 上，受该物理机真实 CPU/内存上限约束。

---

### 2. 左侧配置栏（Left Sidebar）

1. **Component Palette（多实例组件库）**：
   - 点击 **`+ Add`** 向画布添加任意数量的组件实例，包括：`Small-LLM Pool`（对话主干，**可全部关闭以进入 0-LLM 纯搜推模式**）、`ANN Vector Search`、`Feature Store`、`Coarse Ranker`、`DLRM Fine Ranker`（可建多个，如 CTR + CVR）、`GR-OneRec (SID)`、`Reranker`、`Custom Stage`。
2. **Workload & SLA（负载与延迟目标）**：
   - **LC Chat QPS / Feed Rec QPS**：控制低延迟对话流与推荐 Feed 流到达速率（支持最高 `20,000 QPS`）。当画布无启用的 `Small-LLM` 时，自动切换为 **0-LLM Pure RecSys Mode**。
   - **SLA 目标（`LC E2E p99`、`LC TTFT p99`、`Feed E2E p99`）**：决定 Goodput 口径（只有 `E2E <= SLA` 的完成请求才计入 Goodput）以及 `Find Max Capacity` 的判定红线。
   - **Arrival Pattern & Burstiness**：支持 Poisson、Burst 突刺，或直接**上传真实 CSV / JSONL 请求 Trace** 进行逐请求回放。
   - **Duration / Warmup**：仿真窗口与预热秒数。交互调试建议 `18–30s`，高精度压测建议 `60–120s`。

---

### 3. 中央 DAG 拓扑画布（Blueprint Canvas）

- **节点卡片信息**：每个节点显示组件名称、当前资源配额（GPU 型号/数量、CPU 核数、RAM）、以及仿真后的实时健康灯（绿 `< 65%` / 黄 `65%–85%` / 红 `> 85%` 或 OOM）。
- **边（Edges）与并行/串行语义**：
  - 点击画布中任意两个节点句柄可连线，支持 `sequential`（串行）与 `parallel`（扇出并发 + 汇聚等待，例如 `ANN + GR-OneRec` 并行召回，或 `CTR DLRM + CVR DLRM` 并行精排）。
- **单模型异构多卡提示**：当一个逻辑模型配置了 `gpu_mix`（例如 `2× A100 + 2× RTX4090`），节点徽章会直接标出混合卡配比。

---

### 4. 右侧属性检视器（Right Inspector）

选中画布上任意节点后，右侧显示该实例的全部可调参数：

- **通用控制**：启用/停用开关、节点名称、**Pin to Node**（绑定指定物理机）、**Soft Timeout (ms)**（超时降级熔断阈值：若下游超时则返回部分/缓存结果，保护主链路 p99）。
- **异构 GPU 分配（`small_llm_pool` / `dlrm_ranker` / `gr_onerec`）**：
  - **单型号模式（`Primary GPU Type`）**：选择 `V100S-32GB`、`RTX4090-24GB`、`L40S-48GB`、`A100-80GB`。
  - **单模型异构多卡模式（`Multi-GPU Mix` / `gpu_mix`）**：直接为**同一个逻辑模型**指定多种 GPU 型号及各自卡数（例如一个 `Small-LLM` 池由 `2× A100-80GB + 2× RTX4090-24GB` 共同服务）。仿真引擎会为每张卡建模各自独立的 HBM 容量、Prefill/Decode 或 DLRM 算力速度，并用**速度感知的最小排队路由（Speed-Aware Least-Loaded Routing）**分发请求。
- **DLRM 专属参数**：
  - Embedding 表大小（GB）、维度（`emb_dim`）、稀疏特征域数、MLP 尺寸、候选数 `K`、DP 副本数 × MP 分片数。
  - **Placement**：`gpu_hbm` / `host_dram` / `remote_ps`。当表超过单卡/分片 HBM 且处于 `host_dram` 或 `remote_ps` 时，可开启 **Hybrid HBM Hot-Cache**（设置 `HBM Cache GB` 与 `Hit Rate 0%–99%`，按真实 V100S/4090 校准规律，90%–95% 热命中可加速 `10×–14×`）。
- **GR-OneRec (SID) 专属架构参数（v3.3）**：
  - **一键架构预设**：`TIGER-0.5B`（V100S 实测基准 1.00×）、`OneRec-MoE Fast`（Enc-Dec MoE + C++ Trie + B=4）、`HSTU-0.3B Ultra`（高速序列打分）、`OneRec-1.5B Lrg`。
  - **精细模型参数**：`Architecture Family`（TIGER Decoder-Only / OneRec Enc-Dec / HSTU Sequential）、`Model Size (0.1B–3B)`、`SID Depth (2–8)`、`User History Len (64–2048)`、`Trie Constraint (Python / C++ / None)`、`Dynamic GPU Batch Size (B=1..16)`、`Beam Width (4 / 8 / 16 / 32)`。
- **DLRM 专属架构参数（v3.3）**：
  - **一键架构预设**：`DLRM-Base (Dot)`、`DCN-v2 Cross`、`DIN-Seq 256G`、`Wukong / DHEN`。
  - **特征交互结构**：`Feature Interaction Arch`（`dot` / `dcn_v2` / `din_attention` / `wukong`），与 Embedding 大小、放置策略（HBM / Host DRAM + Hybrid HBM Cache）、`MLP Size`、`Max Batch Size` 组合建模。
- **通用 Branch Traffic Routing（全节点分流与互斥切流，v3.3）**：
  - 任何召回/排序节点都可配置 `Parallel Fan-Out`（并行多路广播，各路独立按比例触发，例如 `ANN 100% || Item-CF 100% || GR Recall 10%`）或 `Exclusive Split (%)`（互斥加权分流，同一批并行兄弟节点按归一化权重各走其一，例如 **`10% GR / 40% DLRM-DCNv2 / 50% DLRM-DIN`**，随后全部 100% 汇入下游 `DLRM Fusion` 精排融合节点）。
- **Inline Diagnostics & Quick-Fix**：若某节点触发 OOM、跨机通信、PCIe 争抢或严重排队，检视器顶部会直接给出红/黄卡片和一键修复按钮。

---

### 5. 底部诊断与分析面板（Bottom Diagnostics）

- **KPI 卡片区**：总 Goodput QPS、E2E p50 / p99、TTFT p99、总卡数、物理机数量、每千次请求成本（USD/1k）、推荐质量指标（Hit@10 / NDCG@10）。
- **Latency Breakdown（延迟分解）**：
  - **按阶段（Stage View）**：Prefill、Decode、ANN、Feature Store、Coarse、DLRM、GR-OneRec、Reranker、RPC/网络。
  - **按物理机制（Physics View）**：区分纯算力（Compute）、排队等待（Queueing）、Embedding 访存（EMB）、H2D PCIe 传输、NIC 跨机传输。
- **`Capacity & Bottlenecks` 标签页**：
  - 展示 `Find Max Capacity` 扫出的 **Load–Latency & Goodput 双轴曲线**（含 SLA 红线与最大可持续 QPS 竖线）。
  - 展示 **Saturation Diagnosis（饱和诊断横幅）**：当出现“QPS 走平、延迟暴涨”（特别是加了 GR-OneRec 时），会直接给出算术级原因诊断与 4 条可行修改建议。
  - 展示 **Top-3 瓶颈组件排序**（按排队/耗时贡献）。
- **Physical Nodes 标签页**：逐台物理机展示 4D 资源水位柱状图（GPU、HBM、CPU、Host DRAM）以及驻留在该节点上的所有实例列表。

---

## 三、深度答疑：为什么加入 GR-OneRec 后，Goodput 变成一条直线而延迟一直飙升？

这是真实工业排队论（Open-Loop `M/G/c` 队列）下**完全正确且极其关键的物理现象**，并不是模拟器出 bug：

1. **GR-OneRec 的真实单卡算力天花板极低**：
   - 我们在真实 Tesla V100S 上实测（`data/profiles/tool_gr_onerec_sid.csv`）：自回归生成 Semantic ID 在 `beam=16` 下单次推理耗时 **`163 ms`** → **单卡理论上限仅 `6.12 QPS/GPU`**（`beam=32` 仅 `3.38 QPS/GPU`，`beam=8` 为 `9.88 QPS/GPU`）。
2. **当输入速率 λ > 服务速率 μ 时会发生什么？**
   - 假设你的 0-LLM 推荐链路配了 `2 张 V100S` 给 GR-OneRec（总服务能力 `μ ≈ 12.2 QPS`），但你把负载压到 `50 → 100 → 200 → 400 QPS` 且 `100%` 流量都进 GR：
   - **吞吐上限被死死卡在 `μ ≈ 12.2 QPS`**（若 SLA 设得比 `163ms` 更紧或队列积压超过 SLA，**Goodput 甚至直接平贴在 `0 QPS` 一条直线**）；
   - 同时，开环到达的多余请求在队列里以 `(λ - μ)` 的速率持续堆积，仿真时间 `T` 秒内平均排队延迟近似 `(λ - μ) / (2μ) · T`，因此随着 QPS 升高，**p99 延迟呈现几乎笔直的线性飙升**！
3. **在 Studio 中如何正确使用 / 调优 GR-OneRec？（4 种工程手段）**
   - **手段 1（推荐，纯搜推高 QPS 必用）**：选中 `gr_onerec` 节点，把 **`GR Traffic Fraction`** 从 `100%` 降到 `10%–20%`（仅对高价值/冷启动流量启用生成式召回）。
   - **手段 2（降 Beam 提速）**：将 `beam_width` 从 `16` 调为 `8`（`9.88 QPS/GPU`）或 `4`（`13.5 QPS/GPU`）。
   - **手段 3（换更快 GPU）**：在 `Fleet & Nodes` 中加入 `RTX4090-24GB` 或 `A100-80GB` 节点组，并将 GR 指向更快 GPU。
   - **手段 4（横向扩卡 + 设 Soft Timeout）**：增加 GR 副本卡数，或为 GR 设置 `Soft Timeout = 250 ms` 让超时请求优雅降级到 ANN 结果，保住主链路 p99。

---

## 四、四套实战操作教程（Step-by-Step）

### 教程 1：从小到大体验 5 套精选现实→未来部署模版（4 → 24 卡）
Studio 顶部 Preset 下拉框已按**集群规模从小到大、从当下现实到未来演进**精简为 5 套全部通过物理与 SLA 校验的工业级模版：
1. **`1 · Small (4 GPU · Present)`**：单机 4×V100S 经典 6 阶段 0-LLM 漏斗（`ANN → FeatureStore → Coarse → DLRM-DCNv2 → Rerank → 业务规则`，200 QPS）。
2. **`2 · Medium (12 GPU · Present)`**：主流工业 7 阶段多目标长漏斗（3 路召回 → 特征 → GPU 粗排 → 并行 `CTR || CVR(256G Hybrid HBM Cache)` → `Wukong` 融合 → 重排 → 规则护栏，380 QPS）。
3. **`3 · Large (16 GPU · Next-Gen)`**：生成式工业混排漏斗（多路召回含 10% `OneRec-MoE` → 粗排 → 互斥分流 `[10% GR-HSTU / 40% DCNv2 / 50% DIN]` → `Wukong` 融合 → 重排 → 护栏，200 QPS）。
4. **`4 · XLarge (20 GPU · Hetero)`**：未来异构纯搜推大集群（`4×A100 + 8×4090 + 8×V100S`、`22% OneRec-1.0B` + GPU 粗排 + 单模型跨异构卡 `DCNv2(2×4090+2×V100S)`，280 QPS）。
5. **`5 · Future (24 GPU · Agentic)`**：未来对话 Agent + Feed 双模全栈异构集群（`Small-LLM(4×A100+4×4090, Turn-2 EE)` + `Feed Cache` + `OneRec` + 完整多级工业精排漏斗 + 安全护栏）。

可先从 **`Preset #2`** 点击 **`Run Simulation`** 与 **`Compare (A/B)`** 观察 Hybrid HBM Cache 与 Soft Timeout 的延迟收益，再点击 **`Find Max Capacity`** 查看最大可持续 QPS 与 Top-3 瓶颈。

### 教程 2：高 QPS 场景安全接入 GR-OneRec（破解“QPS 一条直线”）
1. 从 `Preset #4 (0-LLM Pure RecSys)` 出发，在左侧 Component Palette 点击 **`+ Add GR-OneRec`**，把 `ANN` 连线到 `GR-OneRec` 再连到 `DLRM`。
2. 先保持 `GR Traffic Fraction = 100%`、`GPUs = 2`、Feed QPS = `120`，点击 **`Find Max Capacity`**：
   - 你会看到新版的**自适应向下探测**自动一路折半到 `~12 QPS` 以下，并在底部弹出黄色 **`Saturation Diagnosis`** 解释 `6.12 QPS/GPU` 天花板。
3. 选中 `GR-OneRec` 节点，将 **`GR Traffic Fraction`** 调为 **`10%`**，并将 `Beam Width` 调为 **`8`**。
4. 重新点击 **`Find Max Capacity`**，观察最大可持续 QPS 瞬间抬升 **10× 以上**，且队列不再爆炸！

### 教程 3：异构 GPU 集群 & 单模型跨多种 GPU 混合部署
1. 顶部 Preset 选择 **`Preset #4: XLarge (20 GPU · Hetero)`**（纯搜推异构大集群）或 **`Preset #5: Future (24 GPU · Agentic)`**（对话+Feed 异构全栈）。
2. 点开 **`Fleet & Nodes`** 抽屉，查看已配好的 3 个异构 GPU 节点组（A100 / RTX 4090 / V100S），并可自由点击 **`+ Add GPU Group`** 增删节点组。
3. 在画布点击混部节点（Preset #4 的 `DLRM-DCNv2` 或 Preset #5 的 `Small-LLM`），查看右侧 Inspector 中的 **`Multi-GPU Mix (gpu_mix)`**。
4. 点 **`Run Simulation`**，然后点击 **`Compare (A/B)`** 与同等卡数的全同构 V100S 基线对比，查看异构集群对 p99 延迟与 Goodput 的真实提升。

### 教程 4：从容量摸底到一键 Right-Size 扩容/缩容
1. 在 `Fleet & Nodes` 中选 **`Fixed Fleet`**，输入你手头真实拥有的机器数（如 `2 GPU Nodes × 4 GPUs`、`1 CPU Node`）。
2. 在左侧填好业务目标 QPS 与 SLA（例如 Feed `500 QPS`，SLA `p99 <= 120 ms`），先跑一次 **`Find Max Capacity`** 确认现有集群够不够。
3. 如果不够或资源过剩，点击顶部 **`Right-Size`**，等待计算后查看弹窗里的 **BOM Diff**（明确告诉你哪几个组件要加/减几张卡或几核 CPU），点 **`Apply Recommendation`** 一键应用并复测。

### 教程 5（v3.3）：0-LLM 工业级漏斗——多路召回（含 10% GR）+ 10/40/50% 互斥分流汇入融合 DLRM
1. 顶部 Preset 选择 **`Preset #3: Large (16 GPU · Next-Gen) · 生成式混排漏斗：GR召回 + 10/40/50% 切流 → 融合 DLRM`**。
2. 在画布上可以看到完整 6 阶段工业搜推拓扑：
   - **召回层（Parallel Fan-Out）**：`ANN Vector (100%)` || `Item-CF (100%)` || `GR-OneRec Recall (10% · OneRec-MoE, B=4)`；
   - **特征与粗排**：`Feature Store (K=1000)` → `Coarse Funnel (1000→200)`；
   - **中层多路互斥分流（Exclusive Split）**：`GR-HSTU (10%)` / `DLRM-DCNv2 (40%)` / `DLRM-DIN Hybrid 256G (50%)`；
   - **下游融合与重排**：三路共同汇入 `DLRM Final Fusion (Wukong, 100%)` → `2nd-Stage Reranker (Top-50)`。
3. 选中任意并行节点，可在右侧 **`Branch Traffic Routing`** 卡片自由修改 `Split` 百分比（如改为 `20% / 30% / 50%`），或在 `GR / DLRM` 卡片一键切换不同模型架构（`TIGER / OneRec-MoE / HSTU`、`Dot / DCN-v2 / DIN / Wukong`）。
4. 点击 **`Run Simulation`** 与 **`Compare (A/B)`**，对比“OneRec-MoE + HSTU + 10/40/50% 分流”与“传统无 Batch 的 TIGER 30% 流量”在延迟、吞吐和稳定性上的差异。

---

## 五、精度边界与真实集群校验依据（透明声明）

使用本模拟器做决策时，请清楚区分**已实测校准**与**分析先验**两类参数：

| 维度 | 校准来源与实测精度 |
| :--- | :--- |
| **3× V100S 端到端 Agentic + GR 集群** | 基于 Slurm Job `231636` 6 组场景真实 trace 校验：全链路 E2E **p50 平均误差 6.96%、p99 误差 8.40%**，归一化 Wasserstein-1 距离 **7.24%**，同 `req_id` 逐请求相关系数 **`r = 0.9954`**，10s 滑动窗时序 **`r = 0.9984`**，跨场景排序 **Spearman `ρ = 1.0000`**。 |
| **RTX 4090 vs V100S 异构加速比** | 基于 Slurm Job `232016`（RTX 4090）与 `232017`（V100S）实测校准：Qwen2.5-3B Prefill **2.17×**、Decode **2.32×**；216 组 DLRM 跨卡预测中位相对误差 **5.68%**（HBM **4.77%** / Host DRAM **6.48%**，**`ρ = 0.9933, r = 0.9946`**）。 |
| **DLRM Hybrid HBM 热缓存物理方程** | 基于 72 组 V100S + RTX 4090 真实 CUDA 压测校验：48 组中间命中率（50%–95%）中位相对误差 **8.04%（V100S）** 与 **9.00%（RTX 4090）**，**`ρ > 0.993`**。 |
| **L40S-48GB / A100-80GB** | 当前集群未占到空闲 L40S/A100 做直接实测，使用明确标注的架构带宽/算力参考先验（`calibrated=False`）；一旦集群有空卡，只需执行 `sbatch --gres=gpu:a100:1 slurm/08_hetero_gpu_validation.sbatch` 即可自动追加实测校准并热加载，无需改代码。 |
| **GR-OneRec / DLRM 扩展架构倍率（v3.3）** | 默认锚点（GR: `TIGER-0.5B, depth=4, history=256, python_trie, B=1`；DLRM: `Dot`）严格锁定为 `1.00×` V100S 实测基准；其余架构族（`OneRec Enc-Dec / HSTU`、`DCN-v2 / DIN / Wukong`）及参数缩放（`model_params_b`, `sid_depth`, `max_batch_size`）采用基于 Roofline / 算力访存比的解析物理缩放方程，适合横向架构权衡与灵敏度分析。 |
| **极低延迟（< 5 ms）纯 CPU 微服务场景** | 模拟器基于真实 `feature_store_coarse.csv` 与 `ann_sharding_scatter_gather.csv`（32 线程 FAISS）建模，不含特定 Python asyncio / gRPC 进程调度框架的额外几毫秒软件栈开销；对真实部署中 `< 5 ms` 级子阶段，建议以 `Custom Stage` 或 RPC 协议项留出系统余量。 |
