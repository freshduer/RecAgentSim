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

const ZH_NORM = new Map<string, string>();
for (const [k, v] of Object.entries(ZH)) ZH_NORM.set(k.replace(/&amp;/g, '&').trim(), v);

function translate(text: string): string | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const hit = ZH_NORM.get(trimmed);
  if (hit) return text.replace(trimmed, hit);
  if (trimmed.endsWith(':') || trimmed.endsWith('：')) {
    const h = ZH_NORM.get(trimmed.slice(0, -1).trim());
    if (h) return text.replace(trimmed, h + '：');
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
