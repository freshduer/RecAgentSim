import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';

export type Lang = 'en' | 'zh';

/** English (source) -> Chinese. Exact-match on trimmed text; unknown strings stay English. */
const ZH: Record<string, string> = {
  'Fleet & Nodes': '集群与节点', 'Right-Size': '规模规划', 'Guide': '指南', 'Preset': '预设',
  'Find Max Capacity': '查找最大容量', 'Find Max Capacity Now': '立即查找最大容量', 'Probing...': '探测中…',
  'Run Simulation': '运行仿真', 'Running...': '运行中…', 'A/B': 'A/B 对比', 'A/B Baseline': 'A/B 基线',
  'Configure Physical GPU/CPU Fleet & inspect Per-Node 4D Packing': '配置物理 GPU/CPU 集群并查看单节点 4D 资源装箱',
  'Right-Size Current DAG for Target QPS or search 4D Grid Auto-Planner': '为目标 QPS 调整当前 DAG 规模，或使用 4D 网格自动规划器',
  'Open Studio UI Guide & Step-by-Step Tutorial': '打开 Studio 指南与分步教程',
  'Export v3.0 topology YAML': '导出 v3.0 拓扑 YAML',
  'Capacity & Bottlenecks': '容量与瓶颈', 'Latency & 4D Diagnostics': '延迟与 4D 诊断',
  'Click to focus': '点击定位', 'Click node for Quick-Fix': '点击节点查看快速修复',
  'Control Plane Gateway': '控制面网关', 'Multi-Instance': '多实例', 'Horizon': '时间跨度', 'ACTIVE': '当前',
  'Topology': '拓扑', 'Stages': '阶段', 'Addable Components': '可添加组件', 'Add GPU Group': '添加 GPU 组',
  'Remove GPU group': '移除 GPU 组', 'Remove node from DAG': '从 DAG 中移除节点', 'Remove Instance from DAG': '从 DAG 中移除实例',
  'Delete Selected Edge': '删除选中的边', 'Drag ports to connect · Click edge to remove': '拖动端口连线 · 点击边可删除',
  'Close': '关闭', 'Dismiss': '忽略', 'Apply': '应用', 'Apply to Canvas': '应用到画布', 'Apply BOM to Canvas': '将 BOM 应用到画布',
  'Apply JSON Profile': '应用 JSON 配置', 'Calculate BOM': '计算 BOM', 'Auto-Provision': '自动配置', 'Clear Mix': '清除混合',
  '1-Click Fix': '一键修复', '1-click Quick-Fix': '一键快速修复', 'Fix:': '修复：', 'Warning:': '警告：', 'Invalid DAG:': '无效 DAG：',
  'Details': '详情', 'Action': '操作', 'Delta': '差值', 'Before → After': '修改前 → 修改后', 'Status': '状态', 'Resource': '资源',
  'None': '无', 'Optional': '可选', 'BEST': '最优', 'ENTRY': '入口',
  'GPU Nodes': 'GPU 节点', 'CPU Nodes': 'CPU 节点', 'Nodes': '节点', 'GPUs': 'GPU 数', 'GPU': 'GPU', 'CPUs': 'CPU 数', 'Host': '主机',
  'Host CPUs': '主机 CPU', 'Host DRAM': '主机内存', 'Host RAM': '主机内存', 'Host DRAM (G)': '主机内存 (G)', 'GPU HBM (GB)': 'GPU 显存 (GB)',
  'CPU Cores': 'CPU 核数', 'Cores / Node': '核数 / 节点', 'GPUs / Node': 'GPU / 节点', 'RAM / Node (G)': '内存 / 节点 (G)', 'NIC (Gbps)': '网卡 (Gbps)',
  'Max GPU Nodes': '最大 GPU 节点数', 'Max CPU Nodes': '最大 CPU 节点数', 'Max GPUs': '最大 GPU 数',
  'Per-Node 4D Watermarks': '单节点 4D 水位', 'Fleet Packing': '集群装箱',
  'Per-Node Physical 4D Resource Packing (GPU / CPU / RAM / NIC)': '单节点物理 4D 资源装箱 (GPU / CPU / 内存 / 网卡)',
  'Physical GPU Nodes (GPU + Host CPU + Host DRAM)': '物理 GPU 节点 (GPU + 主机 CPU + 主机内存)',
  'Heterogeneous GPU Mix': '异构 GPU 混合', 'Hetero GPU': '异构 GPU', 'GPU Model / Heterogeneous Mix': 'GPU 型号 / 异构混合',
  'Physical Host Affinity (Pinning)': '物理主机亲和性 (绑定)', 'Physical Node Fleet Changes (BOM)': '物理节点变更 (BOM)',
  'Resident Services': '驻留服务', 'Interconnect': '互联', 'Objective': '优化目标', 'Budget Cap': '预算上限',
  'Min p99 Latency': '最小 p99 延迟', 'Max Capacity': '最大容量', 'Max Capacity:': '最大容量：',
  'Top-3 Bottlenecks': 'Top-3 瓶颈', 'Physics Root Cause': '物理根因',
  'Run simulation or capacity probe to rank bottlenecks.': '运行仿真或容量探测以对瓶颈排序。',
  'Latency p50': '延迟 p50', 'Latency p99': '延迟 p99', 'E2E p99': '端到端 p99', 'RecSys E2E p50': '推荐系统端到端 p50', 'LC TTFT p99': 'LC TTFT p99',
  'Goodput': '有效吞吐', 'By Stage': '按阶段', 'Compute / Comm / Tail': '计算 / 通信 / 尾部', 'SLA': 'SLA', 'p99 SLA Redline': 'p99 SLA 红线',
  'Target Feed QPS': '目标 Feed QPS', 'Target p99 SLA': '目标 p99 SLA', 'Workload & SLA': '负载与 SLA', 'Real Traffic Trace': '真实流量轨迹',
  'Upload CSV/JSONL': '上传 CSV/JSONL', 'Clear custom trace and return to Poisson arrivals': '清除自定义轨迹，恢复泊松到达',
  'Flash-Sale Burst': '闪购突发', 'Feed Arrival': 'Feed 到达', 'Feed Cache RAM Quota': 'Feed 缓存内存配额', 'Feed Fallback SLA': 'Feed 回退 SLA',
  'Feed p99 / Hit': 'Feed p99 / 命中', 'Initial Warm Cache': '初始预热缓存', 'Cache Entry TTL': '缓存条目 TTL',
  'Soft Timeout': '软超时', 'Soft Timeout Truncation': '软超时截断', 'Budget Timeout': '预算超时', 'On Timeout Action': '超时处理',
  'Hard Fail Branch': '硬失败分支', 'Partial Degrade (Proceed w/ Partial)': '部分降级 (使用部分结果继续)',
  'Branch Traffic Routing': '分支流量路由', 'Cluster Scheduling Mode': '集群调度模式', 'Scheduling Target Pool': '调度目标池',
  'Fixed Fleet (Strict)': '固定集群 (严格)', 'Auto-Provision ': '自动配置 ',
  'Embedding Placement': 'Embedding 放置', 'Embedding Table Size': 'Embedding 表大小', 'Emb Dim': 'Emb 维度', 'Emb Table': 'Emb 表', 'Emb / Shard': 'Emb / 分片',
  'Model Size': '模型大小', 'Small-LLM Model': '小型 LLM 模型', 'Small-LLM Pool': '小型 LLM 池', 'Architecture Family': '架构族',
  'Generative RecSys Architecture': '生成式推荐架构', 'DLRM Architecture Preset': 'DLRM 架构预设', 'Feature Interaction Arch': '特征交互结构',
  'Execution Device': '执行设备', 'Instance Label': '实例标签', 'Instance GPUs (R × S)': '实例 GPU 数 (R × S)', 'Instance CPU Cores': '实例 CPU 核数', 'Instance RAM': '实例内存',
  'Replica Groups (R)': '副本组 (R)', 'Data-Parallel Replicas (R)': '数据并行副本 (R)', 'Model-Parallel Shards (S)': '模型并行分片 (S)', 'Index Shards (S)': '索引分片 (S)',
  'Coarse GPU Replicas': '粗排 GPU 副本', 'LLM GPU Replicas (TP=1)': 'LLM GPU 副本 (TP=1)', 'GR-SID GPU Replicas': 'GR-SID GPU 副本', 'Reranker GPUs': '重排 GPU 数',
  'Candidates K': '候选数 K', 'Input Candidates (K_in)': '输入候选数 (K_in)', 'Output Funnel (K_out)': '输出漏斗 (K_out)', 'Top-K Rerank Count': 'Top-K 重排数量',
  'SID Beam Width': 'SID 束宽', 'SID Depth': 'SID 深度', 'Trie Constraint': 'Trie 约束', 'Trie CPU Workers / Rep': 'Trie CPU 线程 / 副本',
  'Dynamic GPU Batch Size': '动态 GPU 批大小', 'Automatic Prefix Caching (APC)': '自动前缀缓存 (APC)', 'Hybrid HBM Cache': '混合 HBM 缓存',
  'Hybrid HBM Hot-ID Cache (TorchRec)': '混合 HBM 热点 ID 缓存 (TorchRec)', 'Allow Hybrid HBM Cache': '允许混合 HBM 缓存', 'Hot-ID Hit Rate': '热点 ID 命中率', 'HBM Cache / GPU': 'HBM 缓存 / GPU',
  'KV HBM': 'KV 显存', 'KV Offload Pool / Rep': 'KV 卸载池 / 副本', 'Tool-Wait KV Retention Policy': '工具等待 KV 保留策略',
  'Allow Turn-2 EE': '允许第二轮提前退出', 'Explanation-Stripping Early Exit': '剥离解释的提前退出',
  'Staleness-Aware BE Cancellation': '感知陈旧度的 BE 取消',
  'Host CPU Cores / Rep': '主机 CPU 核数 / 副本', 'Host CPU Threads / Rep': '主机 CPU 线程 / 副本', 'Host DRAM / Rep': '主机内存 / 副本', 'Extra Host DRAM / Rep': '额外主机内存 / 副本', 'Base Host DRAM / Rep': '基础主机内存 / 副本',
  'RAM / Replica Group': '内存 / 副本组', 'RAM Quota': '内存配额', 'RAM OOM': '内存 OOM', 'Host RAM Footprint': '主机内存占用', 'Orchestrator CPU Quota': '编排器 CPU 配额',
  'Recall Routing Policy': '召回路由策略', 'Transport Protocol': '传输协议', 'Payload / Item': '载荷 / 条目', 'Catalog Vectors': '商品向量数',
  'History Len': '历史长度', 'Sparse Fields': '稀疏字段', 'MLP Size': 'MLP 大小', 'Drift / Churn': '漂移 / 更新',
  'Quality Profile (Opt.)': '质量配置 (可选)', 'Preferred Single GPU Type': '首选单一 GPU 类型',
  'Pure RecSys (0-LLM)': '纯推荐系统 (无 LLM)', '0-LLM Pure RecSys': '纯推荐系统 (无 LLM)', 'Agentic (LLM + RecSys)': 'Agentic (LLM + 推荐系统)',
  'Small': '小型', 'Medium': '中型', 'Large': '大型', 'Custom Pipeline (Edited DAG)': '自定义流水线 (已编辑 DAG)',
  'Utility GP/$': '效用 GP/$', 'Max GP/$': '最大 GP/$', 'Min $/hr (SLA)': '最小 $/小时 (满足 SLA)', 'TCO': 'TCO', 'TCO ($/hr)': 'TCO ($/小时)', '$/1k Req': '$/千次请求',
  'Left Sidebar': '左侧栏', 'Right Inspector': '右侧检查器', 'Center DAG Canvas': '中央 DAG 画布', 'Bottom Diagnostics & Capacity': '底部诊断与容量',
  'RecAgentSim Studio Quick Guide & Tutorial': 'RecAgentSim Studio 快速指南与教程', '1. Five Workspace Areas': '1. 五个工作区',
  '2. Typical 4-Step Capacity Planning Workflow': '2. 典型的四步容量规划流程', 'Full handbook: docs/STUDIO_GUIDE_AND_TUTORIAL.md': '完整手册：docs/STUDIO_GUIDE_AND_TUTORIAL.md',
  'Language': '语言',
};

Object.assign(ZH, {
  "Allow Hybrid HBM Cache": "允许混合 HBM 缓存",
  "Auto (Fleet Default / Mix Below)": "自动（集群默认 / 使用下方混合）",
  "Auto (Prefer Idle GPU-Node CPU/DRAM)": "自动（优先使用空闲 GPU 节点 CPU/内存）",
  "Auto Bin-Pack (Least Loaded)": "自动装箱（最小负载优先）",
  "Before → After": "修改前 → 修改后",
  "CPU Cores / Shard": "CPU 核数 / 分片",
  "CPU Nodes (Fallback to GPU Nodes if 0 CPU)": "CPU 节点（为 0 时回退到 GPU 节点）",
  "CPU SAT": "CPU 饱和",
  "GPU OVR": "GPU 超配",
  "CPU-Node Pool": "CPU 节点池",
  "Colocate on GPU Nodes (Idle CPU/DRAM)": "混部在 GPU 节点（利用空闲 CPU/内存）",
  "GPU HBM (Fastest, HBM-Bound)": "GPU 显存（最快，受显存限制）",
  "Host DRAM (PCIe H2D + Opt. HBM Cache)": "主机内存（PCIe H2D + 可选 HBM 缓存）",
  "Remote PS (NIC + Opt. HBM Cache)": "远程参数服务器（网卡 + 可选 HBM 缓存）",
  "GPU-Host CPU": "GPU 主机 CPU",
  "Heterogeneous GPU Node Groups (Optional · Mix A100 / L40S / RTX 4090 / V100S)": "异构 GPU 节点组（可选 · 混合 A100 / L40S / RTX 4090 / V100S）",
  "Single-Model Mixed GPUs (replicas per type)": "单模型混合 GPU（按类型设置副本数）",
  "Multi-GPU-Type": "多 GPU 类型",
  "Nodes / Split": "节点 / 分流",
  "Physical Pure-CPU Nodes (0 Allowed → Colocate on GPU Nodes)": "物理纯 CPU 节点（允许为 0 → 混部到 GPU 节点）",
  "Click": "点击",
  "Delete Selected Edge": "删除选中的边",
  "Drag ports to connect · Click edge to remove": "拖动端口连线 · 点击边可删除",
  "Fleet Capacity Mode:": "集群容量模式：",
  "GPUs/n": "GPU/节点",
  "HBM": "显存",
  "Hard Fail Branch": "硬失败分支",
  "Min $/hr (SLA)": "最小 $/小时 (满足 SLA)",
  "Model Size": "模型大小",
  "Instance Label": "实例标签",
  "Python Trie": "Python Trie",
  "C++ Trie": "C++ Trie",
  "Sample Dual": "示例：双模式",
  "Sample RecSys": "示例：推荐系统",
  "Top Toolbar & Fleet Drawer": "顶部工具栏与集群抽屉",
  "Run simulation or capacity probe to rank bottlenecks.": "运行仿真或容量探测以对瓶颈排序。",
  "Run a multi-point capacity probe to map the Load vs. p99 inflection curve & Max Sustainable QPS.": "运行多点容量探测，绘制负载与 p99 的拐点曲线并得到最大可持续 QPS。",
  "Gradually raise the offered QPS on the current topology until p99 latency exceeds the SLA. Reports the highest QPS that still meets the SLA (max sustainable throughput), the load-latency curve, and the top bottlenecks.": "逐步提高当前拓扑的输入 QPS，直到 p99 延迟超过 SLA；报告仍满足 SLA 的最高 QPS（最大可持续吞吐）、负载-延迟曲线以及主要瓶颈。",
  "Architecture Family": "架构族",
  "Quality Profile (Opt.)": "质量配置（可选）",
  "QualityProfile": "质量配置",
  "Auto-Provision": "自动配置",
  "Budget Cap": "预算上限",
  "Candidates K": "候选数 K",
  "Max Capacity Now": "立即查找最大容量",
  "Warning": "警告",
  "Critical": "严重",
  "Info": "提示",
  "Healthy": "正常",
  "OOM": "OOM",
  "Latency": "延迟",
  "Throughput": "吞吐",
  "Utilization": "利用率",
  "Queue": "队列",
  "Total": "总计",
  "Used": "已用",
  "Capacity": "容量",
  "Replicas": "副本数",
  "Shards": "分片数",
  "Cores": "核数",
  "Memory": "内存",
  "Unschedulable": "无法调度",
  "Schedulable": "可调度",
  "Add": "添加",
  "Remove": "移除",
  "Reset": "重置",
  "Cancel": "取消",
  "Save": "保存",
  "Run": "运行",
  "Stop": "停止",
  "Export": "导出",
  "Import": "导入",
  "Search": "搜索",
  "Enable": "启用",
  "Disable": "禁用",
  "Enabled": "已启用",
  "Disabled": "已禁用",
  "Auto": "自动",
  "Manual": "手动",
  "Custom": "自定义",
  "Default": "默认",
  "Advanced": "高级",
  "Basic": "基础",
  "Settings": "设置",
  "Overview": "概览",
  "Summary": "摘要",
  "Results": "结果",
  "Candidates": "候选方案",
  "Hardware": "硬件",
  "Workload": "负载",
  "Resources": "资源",
  "Services": "服务",
  "Nodes ": "节点 ",
  "Edges": "边",
  "Inspector": "检查器",
  "Diagnostics": "诊断",
  "Bottlenecks": "瓶颈",
  "Issues": "问题",
  "Suggestions": "建议",
  "Quick Fix": "快速修复",
  "Quick-Fix": "快速修复",
  "Root Cause": "根因",
  "Recommendation": "建议",
  "Fix": "修复",
  "Apply Fix": "应用修复",
  "Compare": "对比",
  "Baseline": "基线",
  "Current": "当前",
  "Target": "目标",
  "Progress": "进度",
  "ETA": "预计剩余时间",
  "Start": "开始",
  "Generate": "生成",
  "Plan": "规划",
  "Auto-Planner": "自动规划器",
  "Auto Plan": "自动规划",
  "Right-Size Current DAG": "调整当前 DAG 规模",
  "exact current DAG": "当前 DAG 原样",
  "Ready": "就绪",
  "Loading...": "加载中…",
  "Failed": "失败",
  "Success": "成功",
  "Error": "错误",
});

const PATTERNS: [string, string][] = [
  ["GPU Deficit: -{} (Unschedulable)", "GPU 缺口：-{}（无法调度）"],
  ["Fixed fleet is short by {} GPU(s).", "固定集群缺少 {} 块 GPU。"],
  ["Increase GPU Nodes in Fleet & Nodes from {} to {}, or reduce GPU replicas/shards.", "在“Fleet & Nodes”中将 GPU 节点从 {} 增加到 {}，或减少 GPU 副本/分片数。"],
  ["Exceeds gpus_per_node", "超出 gpus_per_node"],
  ["{} single-replica GPU request exceeds gpus_per_node={}.", "{} 的单副本 GPU 需求超过 gpus_per_node={}。"],
  ["Raise gpus_per_node to >= {} or split into cross-node shards.", "将 gpus_per_node 提高到 >= {}，或拆分为跨节点分片。"],
  ["Host GPU Oversub. ({})", "主机 GPU 超配 ({})"],
  ["{} GPU slots oversubscribed.", "{} 的 GPU 槽位超配。"],
  ["Unpin {} back to Auto Bin-Pack, or add +1 GPU Node in Fleet & Nodes.", "将 {} 取消绑定并恢复自动装箱，或在“Fleet & Nodes”中增加 1 个 GPU 节点。"],
  ["Unpin Host (Auto)", "取消主机绑定（自动）"],
  ["Invalid Host Pin ({})", "无效的主机绑定 ({})"],
  ["Component pinned to non-existent host {}.", "组件被绑定到不存在的主机 {}。"],
  ["Add +{} {} Node(s), or reset host affinity to Auto Bin-Pack.", "增加 {} 个 {} 节点，或将主机亲和性重置为自动装箱。"],
  ["Host DRAM OOM ({})", "主机内存 OOM ({})"],
  ["{} Host DRAM demand {} GB > physical cap {} GB (deficit {} GB); colocated: {}.", "{} 主机内存需求 {} GB > 物理上限 {} GB（缺口 {} GB）；同机服务：{}。"],
  ["Raise {}, add nodes, or migrate memory-heavy operators off {}.", "提高 {}、增加节点，或将占内存大的算子迁出 {}。"],
  ["Host CPU Oversub. {}x", "主机 CPU 超配 {}x"],
  ["{} allocated {} cores > {} physical cores (deficit {}c), causing host CPU queueing.", "{} 分配了 {} 核 > {} 物理核（缺口 {}c），导致主机 CPU 排队。"],
  ["PCIe Contention {}x", "PCIe 争用 {}x"],
  ["{} active PCIe GPUs on {} contend for Host DRAM beyond {} GB/s aggregate BW ({}x slowdown).", "{} 上有 {} 块活跃 PCIe GPU 争用主机内存，超过 {} GB/s 聚合带宽（{}x 减速）。"],
  ["HTTP Protocol Cliff", "HTTP 协议性能悬崖"],
  ["Switch to gRPC", "切换到 gRPC"],
  ["NIC Congestion {}%", "网卡拥塞 {}%"],
  ["Upgrade NIC → {}G", "升级网卡 → {}G"],
  ["Upgrade PCIe Gen4", "升级到 PCIe Gen4"],
  ["Enable 16GB HBM Cache", "启用 16GB HBM 缓存"],
  ["GPU HBM Weights OOM", "GPU 显存权重 OOM"],
  ["GPU HBM → 32GB", "GPU 显存 → 32GB"],
  ["Switch Qwen2.5-3B", "切换到 Qwen2.5-3B"],
  ["Switch DRAM-Offload", "切换到 DRAM 卸载"],
  ["Enable Turn-2 Early-Exit", "启用第二轮提前退出"],
  ["KV HBM Cliff ({}%)", "KV 显存悬崖 ({}%)"],
  ["KV Host DRAM Clamped", "KV 主机内存受限"],
  ["GPU Host RAM → {}G", "GPU 主机内存 → {}G"],
  ["GPU Compute Sat. {}%", "GPU 算力饱和 {}%"],
  ["GR Compute/Queue Sat. {}%", "GR 算力/队列饱和 {}%"],
  ["LLM Queue Backlog Q={}", "LLM 队列积压 Q={}"],
  ["GPU HBM OOM ({}G/GPU)", "GPU 显存 OOM ({}G/GPU)"],
  ["Slow DRAM Lookup ({}ms)", "DRAM 查表缓慢 ({}ms)"],
  ["Soft Timeout {}%", "软超时 {}%"],
  ["Relax timeout→{}ms", "放宽超时→{}ms"],
  ["Enable 12ms Soft Timeout", "启用 12ms 软超时"],
  ["CPU Cores Low ({}c/shard)", "CPU 核数不足 ({}c/分片)"],
  ["CPU Cores Low ({}c)", "CPU 核数不足 ({}c)"],
  ["CPU Cores {}→{}c", "CPU 核数 {}→{}c"],
  ["16c Mem-BW Knee ({}%)", "16 核内存带宽拐点 ({}%)"],
  ["Shard Tail +{}ms", "分片尾延迟 +{}ms"],
  ["Reduce Shards S={}→{}", "减少分片 S={}→{}"],
  ["Host RAM Low (Cache Trunc.)", "主机内存不足（缓存被截断）"],
  ["CPU Host RAM → {}G", "CPU 主机内存 → {}G"],
  ["+{} GPU Node ({}→{})", "+{} GPU 节点 ({}→{})"],
  ["+1 GPU Node ({}→{})", "+1 GPU 节点 ({}→{})"],
  ["+1 CPU Node ({}→{})", "+1 CPU 节点 ({}→{})"],
  ["+1 Dedicated CPU Node", "+1 专用 CPU 节点"],
  ["+1 LLM Replica ({}→{})", "+1 LLM 副本 ({}→{})"],
  ["+{} LLM Replicas ({}→{})", "+{} LLM 副本 ({}→{})"],
  ["+1 DLRM Replica (R={}→{})", "+1 DLRM 副本 (R={}→{})"],
  ["+1 DLRM Replica", "+1 DLRM 副本"],
  ["+1 GR Replica ({}→{})", "+1 GR 副本 ({}→{})"],
  ["+1 Index Replica (R={}→{})", "+1 索引副本 (R={}→{})"],
  ["+1 Index Replica", "+1 索引副本"],
  ["+1 GPU Replica ({}→{})", "+1 GPU 副本 ({}→{})"],
  ["Beam {}→{}", "束宽 {}→{}"],
  ["Fleet is short on GPUs", "集群 GPU 不足"],
  ["All 4D Physical Nodes & Performance SLAs Healthy", "所有 4D 物理节点与性能 SLA 均正常"],
  ["HTTP/1.1 + JSON Control-Plane Serialization Inflection", "HTTP/1.1 + JSON 控制面序列化拐点"],
  ["Head-of-Line Blocking in Naive-Colocate", "朴素混部中的队首阻塞"],
  ["Soft Timeout Truncation Active ({} degraded, saved {} ms/req)", "软超时截断已生效（{} 请求降级，每请求节省 {} ms）"],
  ["Inter-Node NIC Congestion ({} util, {} ms/req)", "节点间网卡拥塞（利用率 {}，{} ms/请求）"],
  ["ANN Scatter-Gather Tail-at-Scale (+{} ms tail)", "ANN 分发-汇聚尾延迟放大（+{} ms）"],
  ["{} KV HBM Cliff Triggered ({}/{} GiB)", "{} KV 显存悬崖触发 ({}/{} GiB)"],
  ["Single-Node Data/Rec Pipeline ({} GPU · 0-LLM)", "单节点数据/推荐流水线 ({} GPU · 无 LLM)"],
  ["Pure Data/Rec Pipeline ({} GPU · 0-LLM Multi-Table)", "纯数据/推荐流水线 ({} GPU · 无 LLM 多表)"],
  ["Generative Split-Merge Pipeline ({} GPU · GR + DLRM)", "生成式分流-合并流水线 ({} GPU · GR + DLRM)"],
  ["Heterogeneous Fleet Pipeline ({} GPU · A100 + 4090 + V100S)", "异构集群流水线 ({} GPU · A100 + 4090 + V100S)"],
  ["Agentic Data Pipeline ({} GPU · Dual-Mode)", "Agentic 数据流水线 ({} GPU · 双模式)"],
  ["{} GPU · 0-LLM", "{} GPU · 无 LLM"],
  ["{} GPU · GR Split", "{} GPU · GR 分流"],
  ["{} GPU · Hetero", "{} GPU · 异构"],
  ["{} GPU · Agentic", "{} GPU · Agentic"],
  ["Raise gpu_node_host_dram_gb, add nodes, or migrate memory-heavy operators off {}.", "提高 gpu_node_host_dram_gb、增加节点，或将占内存大的算子迁出 {}。"],
  ["Increase `gpu_replicas` ({} → {}).", "增加 `gpu_replicas` ({} → {})。"],
  ["Increase `cpu_cores` ({} → {}c) or add CPU nodes.", "增加 `cpu_cores` ({} → {}c) 或增加 CPU 节点。"],
  ["Relax `timeout_ms` to {} ms or scale out this stage.", "将 `timeout_ms` 放宽到 {} ms，或扩容该阶段。"],
  ["Add GR replicas or relax `timeout_ms` to {} ms.", "增加 GR 副本，或将 `timeout_ms` 放宽到 {} ms。"],
  ["Add `replica_groups` or relax `timeout_ms` to {} ms.", "增加 `replica_groups`，或将 `timeout_ms` 放宽到 {} ms。"],
  ["Add `dp_replicas` to cut queueing or relax `timeout_ms` to {} ms.", "增加 `dp_replicas` 以减少排队，或将 `timeout_ms` 放宽到 {} ms。"],
  ["Increase `dp_replicas` for throughput scaling, or insert an upstream Coarse Ranker to prune candidates K.", "增加 `dp_replicas` 提升吞吐，或在上游插入粗排以裁剪候选数 K。"],
  ["Increase `num_replicas`, lower `beam_width`, or switch routing to `adaptive` to offload excess load to ANN.", "增加 `num_replicas`、降低 `beam_width`，或将路由切换为 `adaptive`，把多余负载分流到 ANN。"],
  ["Set `hbm_cache_gb=16` and `hbm_cache_hit_rate=0.90` to enable TorchRec-style HBM hot-ID caching.", "设置 `hbm_cache_gb=16` 与 `hbm_cache_hit_rate=0.90`，启用 TorchRec 风格的 HBM 热点 ID 缓存。"],
  ["Increase `cpu_node_ram_gb` or add +1 CPU Node to restore full cache hit rate.", "提高 `cpu_node_ram_gb` 或增加 1 个 CPU 节点，以恢复完整缓存命中率。"],
  ["Switch Control Plane transport `orchestrator_protocol` from `http_json` to `grpc` (binary Protobuf).", "将控制面传输协议 `orchestrator_protocol` 从 `http_json` 切换为 `grpc`（二进制 Protobuf）。"],
  ["Increase `gpu_hbm_gb` in Fleet & Nodes (e.g., 32/80 GB) or switch to `Qwen2.5-3B-Instruct`.", "在“Fleet & Nodes”中提高 `gpu_hbm_gb`（如 32/80 GB），或切换到 `Qwen2.5-3B-Instruct`。"],
  ["Switch `kv_policy` to `dram_offload` (async PCIe offload, zero recompute), or increase `num_replicas` / `gpu_hbm_gb`.", "将 `kv_policy` 切换为 `dram_offload`（异步 PCIe 卸载，无需重算），或增加 `num_replicas` / `gpu_hbm_gb`。"],
  ["Increase `gpu_node_host_dram_gb` or migrate DLRM tables to separate GPU hosts.", "提高 `gpu_node_host_dram_gb`，或将 DLRM 表迁移到独立的 GPU 主机。"],
  ["Scale `num_replicas` (add +1 GPU Node if Fixed Fleet is full) or enable Turn-2 Early-Exit to cut tail generation.", "扩容 `num_replicas`（固定集群已满时增加 1 个 GPU 节点），或启用第二轮提前退出以缩短尾部生成。"],
  ["Enable DLRM Hybrid HBM hot cache to reduce H2D traffic, upgrade to PCIe Gen4/NVLink, or spread BW-heavy GPU stages across hosts.", "启用 DLRM 混合 HBM 热点缓存以减少 H2D 流量，升级到 PCIe Gen4/NVLink，或将带宽密集的 GPU 阶段分散到多台主机。"],
  ["{}% of requests on {} exceeded timeout_ms={}ms.", "{} 上 {}% 的请求超过 timeout_ms={}ms。"],
  ["{}% of requests on {} hit soft timeout ({}ms).", "{} 上 {}% 的请求触发软超时 ({}ms)。"],
  ["{} on {} ({} GPU) reached {}% util, queue Q={}.", "{} 在 {}（{} GPU）上达到 {}% 利用率，队列 Q={}。"],
  ["{} on {} uses {} CPU cores; util={}%, peak queue Q={}.", "{} 在 {} 上使用 {} 个 CPU 核；利用率={}%，峰值队列 Q={}。"],
  ["GR-SID on {} ({} GPU, Beam={}) reached {}% util, peak queue Q={}.", "{} 上的 GR-SID（{} GPU，Beam={}）达到 {}% 利用率，峰值队列 Q={}。"],
  ["DLRM on {} (R={}×S={}) hit {}% util, peak queue Q={}.", "{} 上的 DLRM (R={}×S={}) 达到 {}% 利用率，峰值队列 Q={}。"],
  ["{} GPU(s) on {} hit {}% util, peak LC queue Q={}, LLM queue delay {} ms.", "{} 上的 {} 块 GPU 达到 {}% 利用率，LC 峰值队列 Q={}，LLM 排队延迟 {} ms。"],
];

const escapeRe = (s: string) => s.replace(/[.*+?^$()|[\]\\]/g, '\\$&');
const PATTERN_RULES: [RegExp, string][] = PATTERNS.map(([en, zh]) => {
  const re = new RegExp('^' + escapeRe(en).replace(/\{\}/g, '(.+?)') + '$');
  let i = 0;
  return [re, zh.replace(/\{\}/g, () => '$' + ++i)] as [RegExp, string];
});

const ZH_NORM = new Map<string, string>();
for (const [k, v] of Object.entries(ZH)) ZH_NORM.set(k.replace(/&amp;/g, '&').trim(), v);

function translate(text: string): string | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const num = trimmed.match(/^(\d+ · )(.+)$/);
  if (num) {
    const inner = translate(num[2]);
    if (inner !== null) return text.replace(trimmed, num[1] + inner);
  }
  const hit = ZH_NORM.get(trimmed);
  if (hit) return text.replace(trimmed, hit);
  if (trimmed.endsWith(':') || trimmed.endsWith('：')) {
    const h = ZH_NORM.get(trimmed.slice(0, -1).trim());
    if (h) return text.replace(trimmed, h + '：');
  }
  for (const [re, rep] of PATTERN_RULES) {
    if (re.test(trimmed)) return text.replace(trimmed, trimmed.replace(re, rep));
  }
  return null;
}

const textOrig = new WeakMap<Node, string>();
const attrOrig = new WeakMap<Element, Record<string, string>>();
const ATTRS = ['title', 'placeholder', 'aria-label'];

function applyNode(n: Node, zh: boolean) {
  if (n.nodeType === Node.TEXT_NODE) {
    const cur = n.nodeValue ?? '';
    if (zh) {
      const t = translate(cur);
      if (t !== null && t !== cur) { textOrig.set(n, cur); n.nodeValue = t; }
    } else if (textOrig.has(n)) {
      const o = textOrig.get(n)!;
      if (n.nodeValue !== o) n.nodeValue = o;
      textOrig.delete(n);
    }
  } else if (n.nodeType === Node.ELEMENT_NODE) {
    const el = n as Element;
    if (['SCRIPT', 'STYLE', 'TEXTAREA', 'CODE'].includes(el.tagName)) return;
    for (const a of ATTRS) {
      const v = el.getAttribute(a);
      if (zh) {
        if (v == null) continue;
        const t = translate(v);
        if (t !== null && t !== v) {
          const m = attrOrig.get(el) ?? {};
          m[a] = v; attrOrig.set(el, m);
          el.setAttribute(a, t);
        }
      } else {
        const m = attrOrig.get(el);
        if (m && a in m) { el.setAttribute(a, m[a]); delete m[a]; }
      }
    }
    el.childNodes.forEach((c) => applyNode(c, zh));
  }
}

interface Ctx { lang: Lang; setLang: (l: Lang) => void }
const LangCtx = createContext<Ctx>({ lang: 'en', setLang: () => {} });
export const useLang = () => useContext(LangCtx);

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(() => (localStorage.getItem('studio_lang') === 'zh' ? 'zh' : 'en'));

  useEffect(() => {
    localStorage.setItem('studio_lang', lang);
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    const root = document.getElementById('root');
    if (!root) return;
    const zh = lang === 'zh';
    applyNode(root, zh);
    if (!zh) return;
    // Re-translate whatever React renders afterwards (zh only; English mode is never touched).
    const mo = new MutationObserver((muts) => {
      mo.disconnect();
      for (const m of muts) {
        if (m.type === 'characterData') applyNode(m.target, true);
        else if (m.type === 'attributes') applyNode(m.target, true);
        else m.addedNodes.forEach((n) => applyNode(n, true));
      }
      mo.observe(root, opts);
    });
    const opts: MutationObserverInit = { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRS };
    mo.observe(root, opts);
    return () => { mo.disconnect(); applyNode(root, false); };
  }, [lang]);

  return <LangCtx.Provider value={{ lang, setLang }}>{children}</LangCtx.Provider>;
}

export function LangToggle() {
  const { lang, setLang } = useLang();
  return (
    <div className="flex items-center rounded-md border border-[#E2E6EC] overflow-hidden text-[13px] font-medium shrink-0" data-no-i18n>
      {(['en', 'zh'] as const).map((l) => (
        <button
          key={l}
          type="button"
          onClick={() => setLang(l)}
          className={`px-2 py-1 ${lang === l ? 'bg-[#1D4ED8] text-white' : 'bg-white text-[#334155] hover:bg-[#F7F8FA]'}`}
          title={l === 'en' ? 'English' : '中文'}
        >
          {l === 'en' ? 'EN' : '中'}
        </button>
      ))}
    </div>
  );
}
