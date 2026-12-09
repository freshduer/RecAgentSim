"""v3.1 Structured Per-Node Root-Cause Diagnostics & Actionable Quick-Fix Engine.

Generates 100% telemetry- and physical-placement-grounded `issues: List[NodeIssue]`
for every node in `node_telemetry[node_id]`, covering all 11 production failure modes:
  - unschedulable, gpu_hbm, gpu_compute, queue_backlog, cpu_cores,
    host_dram, pcie_bw, nic_bw, protocol_cliff, soft_timeout, tail_at_scale.

Each Quick-Fix carries a deterministic patch payload (`scope`: "hardware" | "blueprint" | "node")
so the Studio UI can apply fixes in 1 click and re-run simulation immediately.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


_SEVERITY_ORDER = {"critical": 0, "warning": 1}


def _issue(
    severity: str,
    dimension: str,
    short_tag: str,
    reason: str,
    fix_suggestion: str,
    quick_fixes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "severity": severity,
        "dimension": dimension,
        "short_tag": short_tag,
        "reason": reason,
        "fix_suggestion": fix_suggestion,
        "quick_fixes": quick_fixes or [],
    }


def _qf(label: str, scope: str, fields: Dict[str, Any], node_id: Optional[str] = None, highlight_field: Optional[str] = None) -> Dict[str, Any]:
    patch: Dict[str, Any] = {"scope": scope, "fields": fields}
    if node_id is not None:
        patch["node_id"] = node_id
    if highlight_field is not None:
        patch["highlight_field"] = highlight_field
    return {"label": label, "patch": patch}


def attach_node_issues(
    node_telemetry: Dict[str, Dict[str, Any]],
    v2_ctx: Any,
    bp: Any,
    wl: Any,
    sim_summary: Dict[str, Any],
    breakdown_ms: Dict[str, float],
    total_arrival_qps: float,
    lc_e2e_p99: float,
    feed_e2e_p99: float,
    nic_util: float,
) -> None:
    """Attach sorted `issues: List[NodeIssue]` onto every entry of `node_telemetry` in-place
    and synchronize each node's `status` with its highest-severity issue."""
    rep4d = v2_ctx.report
    hw = v2_ctx.hw
    gpn = max(1, int(hw.gpus_per_node))
    fp = rep4d.cluster_footprint
    pnodes_by_id = {p.node_id: p for p in rep4d.physical_nodes}
    inst_node_map = rep4d.instance_node_map
    usable_dlrm_hbm = max(1.0, float(hw.gpu_hbm_gb) - 2.5)
    t_stats = sim_summary.get("tool_pool_stats") or {}
    llm_stats_map = sim_summary.get("llm_pool_stats", {}) or {}
    is_pure_recsys = bool(v2_ctx.is_pure_recsys)

    issues_by_node: Dict[str, List[Dict[str, Any]]] = {nid: [] for nid in node_telemetry}

    def _add(nid: str, iss: Dict[str, Any]) -> None:
        if nid not in issues_by_node:
            return
        # Deduplicate same (dimension, short_tag) on a node
        for existing in issues_by_node[nid]:
            if existing["dimension"] == iss["dimension"] and existing["short_tag"] == iss["short_tag"]:
                return
        issues_by_node[nid].append(iss)

    def _host_str(nid: str) -> str:
        hosts = inst_node_map.get(nid) or []
        return ", ".join(hosts) if hosts else "unplaced"

    def _host_objs(nid: str) -> List[Any]:
        return [pnodes_by_id[h] for h in (inst_node_map.get(nid) or []) if h in pnodes_by_id]

    cur_gpu_nodes = int(fp["num_gpu_nodes"])
    cur_cpu_nodes = int(fp["num_cpu_nodes"])

    # ── 1. Unschedulable / Fixed Fleet Shortfalls ─────────────────────────────
    for sf in rep4d.resource_shortfalls:
        stype = sf.get("type", "")
        if stype == "gpu_deficit":
            deficit = int(sf.get("deficit", 1))
            extra_n = int(sf.get("extra_gpu_nodes_needed", 1))
            iss = _issue(
                "critical",
                "unschedulable",
                f"GPU 缺 {deficit} 张 (装不下)",
                sf.get("message", f"Fixed fleet GPU 缺 {deficit} 张。"),
                f"在顶部 Fleet & Nodes 中将 GPU Nodes 从 {cur_gpu_nodes} 增配至 {cur_gpu_nodes + extra_n}，或减少 GPU 副本/分片数。",
                [
                    _qf(
                        f"+{extra_n} GPU Node ({cur_gpu_nodes}→{cur_gpu_nodes + extra_n})",
                        "hardware",
                        {"fleet_mode": "fixed_fleet", "num_gpu_nodes": cur_gpu_nodes + extra_n},
                        highlight_field="num_gpu_nodes",
                    ),
                ],
            )
            _add("control_plane", iss)
            # Also tag every GPU-consuming instance so user sees why GPU nodes are red
            for gid, gcnt in rep4d.gpu_allocation.items():
                if gcnt > 0 and gid in node_telemetry:
                    _add(gid, iss)

        elif stype == "single_replica_gpu_limit":
            cid = str(sf.get("component_id", "control_plane"))
            deficit = int(sf.get("deficit", 1))
            _add(
                cid,
                _issue(
                    "critical",
                    "unschedulable",
                    "单副本超 gpus_per_node",
                    sf.get("message", f"{cid} 单副本卡数超过 gpus_per_node={gpn}。"),
                    f"将 gpus_per_node 调大至 >= {gpn + deficit}，或拆分为跨机分片部署。",
                    [
                        _qf(
                            f"gpus_per_node {gpn}→{min(16, gpn + deficit)}",
                            "hardware",
                            {"gpus_per_node": min(16, gpn + deficit)},
                            highlight_field="gpus_per_node",
                        ),
                    ],
                ),
            )

        elif stype == "node_gpu_oversub":
            host_id = str(sf.get("node_id", "gpu_node_0"))
            pn = pnodes_by_id.get(host_id)
            targets = pn.assigned_instances if pn else [str(sf.get("component_id", "control_plane"))]
            for cid in targets:
                if cid in rep4d.gpu_allocation:
                    _add(
                        cid,
                        _issue(
                            "critical",
                            "unschedulable",
                            f"单机 GPU 超配 ({host_id})",
                            sf.get("message", f"{host_id} GPU 槽位超配。"),
                            f"取消 {cid} 的单机亲和性绑定（切回 Auto Bin-Pack），或在 Fleet 中增配 +1 GPU Node。",
                            [
                                _qf("取消单机绑定 (Auto)", "node", {"physical_node_id": None}, node_id=cid, highlight_field="physical_node_id"),
                                _qf(
                                    f"+1 GPU Node ({cur_gpu_nodes}→{cur_gpu_nodes + 1})",
                                    "hardware",
                                    {"fleet_mode": "fixed_fleet", "num_gpu_nodes": cur_gpu_nodes + 1},
                                ),
                            ],
                        ),
                    )

        elif stype == "invalid_node_pin":
            host_id = str(sf.get("node_id", ""))
            is_gpu_pin = host_id.startswith("gpu_node_")
            deficit = int(sf.get("deficit", 1))
            _add(
                "control_plane",
                _issue(
                    "critical",
                    "unschedulable",
                    f"绑定主机越界 ({host_id})",
                    sf.get("message", f"组件绑定到了不存在的主机 {host_id}。"),
                    f"增配 +{deficit} 台 {'GPU' if is_gpu_pin else 'CPU'} Node，或将组件亲和性改回 Auto Bin-Pack。",
                    [
                        _qf(
                            f"+{deficit} {'GPU' if is_gpu_pin else 'CPU'} Node",
                            "hardware",
                            (
                                {"fleet_mode": "fixed_fleet", "num_gpu_nodes": cur_gpu_nodes + deficit}
                                if is_gpu_pin
                                else {"num_cpu_nodes": cur_cpu_nodes + deficit}
                            ),
                        )
                    ],
                ),
            )

    # ── 2. Per-Host Local Physical Issues (Host DRAM OOM, CPU Oversub, PCIe) ──
    for pn in rep4d.physical_nodes:
        nid_host = pn.node_id
        # (a) Local Host DRAM OOM
        if pn.dram_oom:
            deficit_gb = max(1.0, pn.dram_used_gb - pn.dram_capacity_gb)
            next_ram = int(min(4096, max(pn.dram_capacity_gb * 2, math.ceil((pn.dram_used_gb + 64) / 64.0) * 64)))
            for cid in pn.assigned_instances:
                qfs = [
                    _qf(
                        f"{'GPU' if pn.node_type == 'gpu' else 'CPU'} 节点内存 {int(pn.dram_capacity_gb)}→{next_ram}G",
                        "hardware",
                        {"gpu_node_host_dram_gb": next_ram} if pn.node_type == "gpu" else {"cpu_node_ram_gb": next_ram},
                    ),
                    _qf(
                        f"+1 {'GPU' if pn.node_type == 'gpu' else 'CPU'} Node",
                        "hardware",
                        (
                            {"fleet_mode": "fixed_fleet", "num_gpu_nodes": cur_gpu_nodes + 1}
                            if pn.node_type == "gpu"
                            else {"num_cpu_nodes": cur_cpu_nodes + 1}
                        ),
                    ),
                ]
                _add(
                    cid,
                    _issue(
                        "critical",
                        "host_dram",
                        f"Host DRAM 不足 ({nid_host})",
                        f"{nid_host} 宿主机内存需求 {pn.dram_used_gb:.0f} GB > 物理上限 {pn.dram_capacity_gb:.0f} GB（缺口 {deficit_gb:.0f} GB），驻留服务：{', '.join(pn.assigned_instances)}。",
                        f"提高 {'gpu_node_host_dram_gb' if pn.node_type == 'gpu' else 'cpu_node_ram_gb'}、增配节点，或将大内存组件迁出 {nid_host}。",
                        qfs,
                    ),
                )

        # (b) Local Host CPU Oversubscription
        if pn.cpu_oversub_ratio > 1.0:
            sev = "critical" if pn.cpu_oversub_ratio >= 1.3 else "warning"
            deficit_c = max(1, pn.cpu_cores_used - pn.cpu_cores_capacity)
            for cid in pn.assigned_instances:
                qfs = [
                    _qf(
                        f"+1 {'CPU' if pn.node_type == 'cpu' else 'GPU'} Node",
                        "hardware",
                        (
                            {"num_cpu_nodes": cur_cpu_nodes + 1}
                            if pn.node_type == "cpu"
                            else {"fleet_mode": "fixed_fleet", "num_gpu_nodes": cur_gpu_nodes + 1}
                        ),
                    ),
                ]
                if pn.node_type == "gpu" and cur_cpu_nodes == 0:
                    qfs.insert(0, _qf("+1 专用 CPU Node 分流", "hardware", {"num_cpu_nodes": 1}))
                _add(
                    cid,
                    _issue(
                        sev,
                        "cpu_cores",
                        f"宿主机 CPU 超配 {pn.cpu_oversub_ratio:.2f}×",
                        f"{nid_host} 已分配 {pn.cpu_cores_used} 核 > 物理 {pn.cpu_cores_capacity} 核（缺 {deficit_c} 核），同机服务争抢 CPU 引发排队等待。",
                        f"增加 {'cpu_node_cores / CPU Nodes' if pn.node_type == 'cpu' else 'gpu_node_cpu_cores 或迁出混部 CPU 组件'}。",
                        qfs,
                    ),
                )

        # (c) Local PCIe Root-Complex Contention
        if pn.node_type == "gpu" and pn.pcie_contention_factor > 1.25:
            sev = "critical" if pn.pcie_contention_factor >= 1.8 else "warning"
            for cid in pn.assigned_instances:
                if cid in v2_ctx.dlrm_instances or cid in v2_ctx.llm_instances:
                    qfs = []
                    if hw.intra_node_interconnect == "pcie_gen3":
                        qfs.append(_qf("升级 PCIe Gen4", "hardware", {"intra_node_interconnect": "pcie_gen4", "pcie_agg_bw_gbps": max(64.0, hw.pcie_agg_bw_gbps)}))
                    if cid in v2_ctx.dlrm_instances and v2_ctx.dlrm_instances[cid].hbm_cache_gb <= 0:
                        qfs.append(
                            _qf(
                                "开启 16GB HBM 缓存",
                                "node",
                                {"hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90},
                                node_id=cid,
                                highlight_field="hbm_cache_gb",
                            )
                        )
                    _add(
                        cid,
                        _issue(
                            sev,
                            "pcie_bw",
                            f"PCIe 争抢 {pn.pcie_contention_factor:.2f}×",
                            f"{nid_host} 上 {pn.pcie_active_gpus} 张活跃 PCIe GPU 并发访问 Host DRAM，超出单机聚合带宽 {hw.pcie_agg_bw_gbps:.0f} GB/s（延迟放大 {pn.pcie_contention_factor:.2f}×）。",
                            "开启 DLRM Hybrid HBM 热点缓存减少 H2D 流量，升级 PCIe Gen4/NVLink，或将高带宽 GPU 服务分散到不同物理机。",
                            qfs,
                        ),
                    )

    # ── 3. Control Plane: Protocol Cliff & NIC Saturation ─────────────────────
    eff_qps = total_arrival_qps * float(wl.burst_multiplier)
    orch_ms = float(breakdown_ms.get("orchestrator", 0.0))
    if (not is_pure_recsys or eff_qps >= 320.0) and bp.orchestrator_protocol == "http_json" and (eff_qps >= 320.0 or orch_ms >= 5.0):
        sev = "critical" if (eff_qps >= 380.0 or feed_e2e_p99 >= 20.0 or orch_ms >= 10.0) else "warning"
        _add(
            "control_plane",
            _issue(
                sev,
                "protocol_cliff",
                "HTTP 协议拐点",
                f"当前入口流量 {eff_qps:.0f} QPS 已跨越 HTTP/1.1+JSON 324 QPS 序列化拐点（控制面开销 {orch_ms:.1f} ms，Feed p99={feed_e2e_p99:.1f} ms）。",
                "将 Control Plane 传输协议 `orchestrator_protocol` 从 `http_json` 切换为 `grpc`（Protobuf 二进制序列化）。",
                [_qf("一键切换 gRPC", "blueprint", {"orchestrator_protocol": "grpc"}, highlight_field="orchestrator_protocol")],
            ),
        )

    inter_nic_ms = float(breakdown_ms.get("inter_node_nic", 0.0))
    if nic_util >= 0.65 or inter_nic_ms >= 10.0:
        sev = "critical" if (nic_util >= 0.85 or inter_nic_ms >= 20.0) else "warning"
        cur_nic = float(hw.effective_inter_node_nic_gbps())
        next_nic = 100.0 if cur_nic < 100.0 else 200.0
        nic_iss = _issue(
            sev,
            "nic_bw",
            f"NIC 拥塞 {nic_util * 100:.0f}%",
            f"跨物理机网卡利用率达 {nic_util * 100:.1f}%（链路 {cur_nic:.0f} Gbps，单请求跨机通信 {inter_nic_ms:.1f} ms）。",
            f"将集群网卡 `gpu_node_nic_gbps` / `cpu_node_nic_gbps` 升级至 {next_nic:.0f}G，或将上下游组件亲和混部到同一物理机。",
            [_qf(f"升级 NIC → {next_nic:.0f}G", "hardware", {"gpu_node_nic_gbps": next_nic, "cpu_node_nic_gbps": next_nic})],
        )
        _add("control_plane", nic_iss)
        for fid in v2_ctx.fs_instances:
            _add(fid, nic_iss)
        for did in rep4d.cross_node_sharded_instances:
            _add(did, nic_iss)

    # ── 4. Small-LLM Pools: GPU HBM, GPU Compute / Queue, KV Offload Clamped ──
    kv_recomp_ms = float(breakdown_ms.get("kv_recompute", 0.0))
    for lid, lspec in v2_ctx.llm_instances.items():
        if lid not in node_telemetry:
            continue
        tel = node_telemetry[lid]
        lst = llm_stats_map.get(lid, {})
        l_util = float(lst.get("utilization", sim_summary.get("llm_gpu_utilization", 0.0)))
        l_hbm_pct = float(tel.get("hbm_pct", 0.0))
        l_evict = int(lst.get("kv_evictions", sim_summary.get("kv_evictions", 0)))
        l_q = int(tel.get("peak_queue_len", 0))
        hosts = _host_str(lid)

        # (a) Weights HBM OOM
        est_w = 14.24 if "7b" in lspec.model_name.lower() else 5.79
        if float(hw.gpu_hbm_gb) * 0.92 < (est_w + 1.45):
            _add(
                lid,
                _issue(
                    "critical",
                    "gpu_hbm",
                    "GPU HBM 装不下权重",
                    f"{hosts} 上 {lspec.model_name} FP16 权重+激活需 {est_w + 1.45:.1f} GB > 配置显存 {hw.gpu_hbm_gb:.0f} GB。",
                    "在 Fleet & Nodes 中提高 `gpu_hbm_gb`（如 32/80 GB）或切换为 `Qwen2.5-3B-Instruct`。",
                    [
                        _qf("GPU HBM → 32GB", "hardware", {"gpu_hbm_gb": 32.0}),
                        _qf("切换 Qwen2.5-3B", "node", {"llm_model": "Qwen2.5-3B-Instruct"}, node_id=lid, highlight_field="llm_model"),
                    ],
                ),
            )

        # (b) KV HBM Cliff / Eviction
        if (l_hbm_pct >= 88.0 and l_evict > 0) or kv_recomp_ms >= 40.0 or l_hbm_pct >= 92.0:
            sev = "critical" if (l_evict > 0 or kv_recomp_ms >= 80.0) else "warning"
            qfs = []
            if lspec.kv_policy != "dram_offload":
                qfs.append(_qf("切换 DRAM-Offload", "node", {"kv_policy": "dram_offload"}, node_id=lid, highlight_field="kv_policy"))
            qfs.append(_qf(f"+1 LLM 副本 ({lspec.num_replicas}→{lspec.num_replicas + 1})", "node", {"num_replicas": lspec.num_replicas + 1}, node_id=lid, highlight_field="num_replicas"))
            _add(
                lid,
                _issue(
                    sev,
                    "gpu_hbm",
                    f"KV HBM 触顶 ({l_hbm_pct:.0f}%)",
                    f"{hosts} 上 KV Cache 占用 {l_hbm_pct:.1f}%（发生 {l_evict} 次驱逐，KV 重算开销 {kv_recomp_ms:.0f} ms/会话）。",
                    "将 `kv_policy` 切换为 `dram_offload`（异步 PCIe 卸载，消除重算），或增加 `num_replicas` / 提升 `gpu_hbm_gb`。",
                    qfs,
                ),
            )

        # (c) KV DRAM-Offload Clamped by GPU-Node Host DRAM
        eff_kv = rep4d.llm_effective_kv_offload_gb.get(lid, lspec.dram_offload_gb_per_replica)
        if lspec.kv_policy == "dram_offload" and eff_kv < lspec.dram_offload_gb_per_replica * 0.9:
            _add(
                lid,
                _issue(
                    "warning",
                    "host_dram",
                    "KV 宿主机内存受限",
                    f"{hosts} 剩余 Host DRAM 仅可提供 {eff_kv:.0f} GB/卡（目标 {lspec.dram_offload_gb_per_replica:.0f} GB/卡），溢出将退化为 KV 重算。",
                    "提高 `gpu_node_host_dram_gb` 或将 DLRM 迁至其他物理机。",
                    [_qf(f"GPU 节点内存 → {int(hw.gpu_node_host_dram_gb * 2)}G", "hardware", {"gpu_node_host_dram_gb": min(4096.0, hw.gpu_node_host_dram_gb * 2)})],
                ),
            )

        # (d) GPU Compute / Queue Saturation or SLA Miss
        if l_util >= 0.82 or l_q >= 10 or (lc_e2e_p99 > float(wl.sla_lc_e2e_p99_ms) and float(breakdown_ms.get("llm_queue", 0.0)) > 150.0):
            sev = "critical" if (l_util >= 0.92 or lc_e2e_p99 > float(wl.sla_lc_e2e_p99_ms) * 1.15) else "warning"
            inc = 2 if l_util >= 0.92 else 1
            qfs = [
                _qf(f"+{inc} LLM 副本 ({lspec.num_replicas}→{lspec.num_replicas + inc})", "node", {"num_replicas": lspec.num_replicas + inc}, node_id=lid, highlight_field="num_replicas"),
            ]
            if bp.early_exit_turn_cap is None:
                qfs.append(_qf("开启 Turn-2 早退", "blueprint", {"early_exit_turn_cap": 2}, highlight_field="early_exit_turn_cap"))
            _add(
                lid,
                _issue(
                    sev,
                    "gpu_compute" if l_util >= 0.82 else "queue_backlog",
                    f"GPU 算力饱和 {l_util * 100:.0f}%" if l_util >= 0.82 else f"LLM 队列积压 Q={l_q}",
                    f"{hosts} 上 {lspec.num_replicas} 张 GPU 利用率达 {l_util * 100:.1f}%，峰值 LC 排队 Q={l_q}，LLM 排队延迟 {breakdown_ms.get('llm_queue', 0.0):.0f} ms。",
                    "增加 `num_replicas`（若 Fixed Fleet 满载需同步 +1 GPU Node），或开启 Turn-2 Early Exit 削减尾部生成。",
                    qfs,
                ),
            )

    # ── 5. DLRM Ranker Instances: HBM OOM, Host DRAM Lookup, GPU Compute, Timeout ─
    emb_dram_ms = float(breakdown_ms.get("emb_dram_lookup", 0.0))
    for did, dspec in v2_ctx.dlrm_instances.items():
        if did not in node_telemetry:
            continue
        dst = t_stats.get(did, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        d_util = float(dst.get("utilization", 0.0))
        d_q = int(dst.get("peak_queue_len", 0))
        d_to = float(dst.get("timeout_rate", 0.0))
        eff_pl = rep4d.dlrm_effective_placements.get(did, dspec.emb_placement)
        hosts = _host_str(did)

        # (a) GPU HBM OOM -> Spilled to Host DRAM
        if did in rep4d.dlrm_hbm_oom_instances:
            need_s = min(16, max(dspec.mp_shards * 2, math.ceil(dspec.emb_table_gb / usable_dlrm_hbm)))
            _add(
                did,
                _issue(
                    "critical",
                    "gpu_hbm",
                    f"GPU HBM OOM ({dspec.emb_gb_per_shard:.0f}G/卡)",
                    f"{hosts} 上单卡 Emb 需 {dspec.emb_gb_per_shard:.1f} GB > 可用 HBM {usable_dlrm_hbm:.1f} GB，已自动溢出至 Host DRAM（查表延迟放大最高 19.5×）。",
                    f"开启 Hybrid HBM 热点缓存（`emb_placement='host_dram'`, `hbm_cache_gb=16`, `hbm_cache_hit_rate=0.90`），或将 `mp_shards` 提升至 >= {need_s}。",
                    [
                        _qf(
                            "开启 16GB HBM 缓存",
                            "node",
                            {"emb_placement": "host_dram", "hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90},
                            node_id=did,
                            highlight_field="hbm_cache_gb",
                        ),
                        _qf(
                            f"mp_shards {dspec.mp_shards}→{need_s}",
                            "node",
                            {"mp_shards": need_s},
                            node_id=did,
                            highlight_field="mp_shards",
                        ),
                    ],
                ),
            )
        elif eff_pl in ("host_dram", "remote_ps") and dspec.hbm_cache_gb <= 0.0 and emb_dram_ms >= 4.0:
            _add(
                did,
                _issue(
                    "warning",
                    "host_dram",
                    f"DRAM 查表慢 ({emb_dram_ms:.1f}ms)",
                    f"{hosts} 上 {dspec.emb_table_gb:.0f} GB 稀疏表驻留 {eff_pl} 且未开启 HBM 热点缓存，导致查表+H2D 耗时 {emb_dram_ms:.1f} ms。",
                    "配置 `hbm_cache_gb=16`、`hbm_cache_hit_rate=0.90` 启用 TorchRec 风格 HBM 热点缓存。",
                    [
                        _qf(
                            "开启 16GB HBM 缓存",
                            "node",
                            {"hbm_cache_gb": 16.0, "hbm_cache_hit_rate": 0.90},
                            node_id=did,
                            highlight_field="hbm_cache_gb",
                        ),
                    ],
                ),
            )

        # (b) GPU Compute Saturation
        if d_util >= 0.75 or d_q >= 4:
            sev = "critical" if d_util >= 0.90 else "warning"
            _add(
                did,
                _issue(
                    sev,
                    "gpu_compute",
                    f"GPU 算力饱和 {d_util * 100:.0f}%",
                    f"{hosts} 上 DLRM（R={dspec.dp_replicas}×S={dspec.mp_shards}）利用率达 {d_util * 100:.1f}%，峰值排队 Q={d_q}。",
                    "提高 `dp_replicas` 增加吞吐副本，或在上游插入 Coarse Ranker 截断候选数 K。",
                    [
                        _qf(
                            f"+1 DLRM 副本 (R={dspec.dp_replicas}→{dspec.dp_replicas + 1})",
                            "node",
                            {"dp_replicas": dspec.dp_replicas + 1},
                            node_id=did,
                            highlight_field="dp_replicas",
                        ),
                    ],
                ),
            )

        # (c) Soft Timeout
        if d_to >= 0.05 and dspec.timeout_ms:
            next_to = round(dspec.timeout_ms * 1.5, 0)
            _add(
                did,
                _issue(
                    "critical" if d_to >= 0.30 else "warning",
                    "soft_timeout",
                    f"软超时截断 {d_to * 100:.0f}%",
                    f"{did} 有 {d_to * 100:.1f}% 请求超过预算 timeout_ms={dspec.timeout_ms:.0f}ms 触发 {dspec.on_timeout}。",
                    f"增加 `dp_replicas` 降低排队或放宽 `timeout_ms` 至 {next_to:.0f} ms。",
                    [
                        _qf(f"放宽 timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=did, highlight_field="timeout_ms"),
                        _qf("+1 DLRM 副本", "node", {"dp_replicas": dspec.dp_replicas + 1}, node_id=did, highlight_field="dp_replicas"),
                    ],
                ),
            )

    # ── 6. GR-OneRec SID Instances ────────────────────────────────────────────
    for gid, gspec in v2_ctx.gr_instances.items():
        if gid not in node_telemetry or not gspec.enabled:
            continue
        gst = t_stats.get(gid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        g_util = float(gst.get("utilization", 0.0))
        g_q = int(gst.get("peak_queue_len", 0))
        g_to = float(gst.get("timeout_rate", 0.0))
        hosts = _host_str(gid)
        if g_util >= 0.72 or g_q >= 4:
            sev = "critical" if g_util >= 0.90 else "warning"
            qfs = [
                _qf(f"+1 GR 副本 ({gspec.num_replicas}→{gspec.num_replicas + 1})", "node", {"num_replicas": gspec.num_replicas + 1}, node_id=gid, highlight_field="num_replicas"),
            ]
            if gspec.beam_width > 8:
                next_b = 8 if gspec.beam_width == 16 else 16
                qfs.append(_qf(f"Beam {gspec.beam_width}→{next_b}", "node", {"beam_width": next_b}, node_id=gid, highlight_field="beam_width"))
            _add(
                gid,
                _issue(
                    sev,
                    "queue_backlog" if g_q >= 4 else "gpu_compute",
                    f"GR 队列/算力饱和 {g_util * 100:.0f}%",
                    f"{hosts} 上 GR-SID（{gspec.num_replicas} GPU, Beam={gspec.beam_width}）利用率 {g_util * 100:.1f}%，峰值排队 Q={g_q}。",
                    "增加 `num_replicas`、降低 `beam_width` 或将路由策略切为 `adaptive` 分流至 ANN。",
                    qfs,
                ),
            )
        if g_to >= 0.05 and gspec.timeout_ms:
            next_to = round(gspec.timeout_ms * 1.5, 0)
            _add(
                gid,
                _issue(
                    "critical" if g_to >= 0.30 else "warning",
                    "soft_timeout",
                    f"软超时截断 {g_to * 100:.0f}%",
                    f"{gid} 有 {g_to * 100:.1f}% 请求触发软超时（{gspec.timeout_ms:.0f}ms）。",
                    f"增加 GR 副本或放宽 `timeout_ms` 至 {next_to:.0f}ms。",
                    [_qf(f"放宽 timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=gid, highlight_field="timeout_ms")],
                ),
            )

    # ── 7. ANN Search Instances: CPU Cores (vs 16c Knee), Tail-at-Scale, Timeout ─
    sg_tail_ms = float(breakdown_ms.get("scatter_gather_tail", 0.0))
    for aid, aspec in v2_ctx.ann_instances.items():
        if aid not in node_telemetry:
            continue
        ast = t_stats.get(aid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        a_util = float(ast.get("utilization", 0.0))
        a_q = int(ast.get("peak_queue_len", 0))
        a_to = float(ast.get("timeout_rate", 0.0))
        hosts = _host_str(aid)
        c_shard = int(aspec.cpu_cores_per_shard)

        # (a) CPU cores too small (< 16c) vs 16-core memory-BW knee (>= 16c)
        if c_shard < 16 and (a_util >= 0.65 or (c_shard <= 4 and (a_util >= 0.25 or a_q >= 2))):
            sev = "critical" if (a_util >= 0.85 or a_q >= 5) else "warning"
            next_c = min(16, max(c_shard * 2, c_shard + 4))
            _add(
                aid,
                _issue(
                    sev,
                    "cpu_cores",
                    f"CPU 核不足 ({c_shard}c/分片)",
                    f"{hosts} 上 ANN 每分片仅分配 {c_shard} 核 CPU（实测 16 核前呈线性加速），当前利用率 {a_util * 100:.1f}%、排队 Q={a_q}。",
                    f"调高 `cpu_cores_per_shard`（{c_shard} → {next_c} 核，直至 16 核内存带宽拐点），或增加 `replica_groups`。",
                    [
                        _qf(f"CPU 核 {c_shard}→{next_c}c", "node", {"cpu_cores_per_shard": next_c}, node_id=aid, highlight_field="cpu_cores_per_shard"),
                        _qf(f"+1 ANN 副本组 (R={aspec.replica_groups}→{aspec.replica_groups + 1})", "node", {"replica_groups": aspec.replica_groups + 1}, node_id=aid, highlight_field="replica_groups"),
                    ],
                ),
            )
        elif c_shard >= 16 and (a_util >= 0.70 or a_q >= 4):
            sev = "critical" if a_util >= 0.90 else "warning"
            _add(
                aid,
                _issue(
                    sev,
                    "cpu_cores",
                    f"16c 带宽拐点 ({a_util * 100:.0f}%)",
                    f"{hosts} 上 ANN 单分片已达 {c_shard} 核（超过实测 16 核内存带宽拐点），继续堆核无收益，当前利用率 {a_util * 100:.1f}%。",
                    f"不要再加单分片核数，请改为增加 `replica_groups (R)` 水平扩展吞吐（{aspec.replica_groups} → {aspec.replica_groups + 1}）。",
                    [
                        _qf(f"+1 ANN 副本组 (R={aspec.replica_groups}→{aspec.replica_groups + 1})", "node", {"replica_groups": aspec.replica_groups + 1}, node_id=aid, highlight_field="replica_groups"),
                    ],
                ),
            )

        # (b) Scatter-Gather Tail-at-Scale (S >= 4)
        if aspec.index_shards >= 4 and sg_tail_ms >= 5.0:
            sev = "critical" if sg_tail_ms >= 15.0 else "warning"
            next_s = max(1, aspec.index_shards // 2)
            qfs = [_qf(f"减少分片 S={aspec.index_shards}→{next_s}", "node", {"index_shards": next_s}, node_id=aid, highlight_field="index_shards")]
            if not aspec.timeout_ms:
                qfs.append(_qf("开启 12ms 软超时", "node", {"timeout_ms": 12.0, "on_timeout": "partial_degrade"}, node_id=aid, highlight_field="timeout_ms"))
            _add(
                aid,
                _issue(
                    sev,
                    "tail_at_scale",
                    f"分片尾延迟 +{sg_tail_ms:.1f}ms",
                    f"{aid} 扇出 S={aspec.index_shards} 分片触发 Tail-at-Scale 长尾放大（+{sg_tail_ms:.1f} ms）。",
                    f"降低 `index_shards`（{aspec.index_shards} → {next_s}）并将资源转为 `replica_groups`，或开启 `timeout_ms` 分片软超时截断。",
                    qfs,
                ),
            )

        # (c) Soft Timeout
        if a_to >= 0.05 and aspec.timeout_ms:
            next_to = round(aspec.timeout_ms * 1.5, 0)
            _add(
                aid,
                _issue(
                    "critical" if a_to >= 0.30 else "warning",
                    "soft_timeout",
                    f"软超时截断 {a_to * 100:.0f}%",
                    f"{aid} 有 {a_to * 100:.1f}% 查询超过 timeout_ms={aspec.timeout_ms:.0f}ms 触发部分结果降级。",
                    f"增加 `replica_groups` 或放宽 `timeout_ms` 至 {next_to:.0f}ms。",
                    [
                        _qf(f"放宽 timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=aid, highlight_field="timeout_ms"),
                        _qf("+1 ANN 副本组", "node", {"replica_groups": aspec.replica_groups + 1}, node_id=aid, highlight_field="replica_groups"),
                    ],
                ),
            )

    # ── 8. Feed Cache: Host DRAM Truncation / Low Hit Rate ────────────────────
    if "feed_cache" in node_telemetry:
        fc_hosts = _host_str("feed_cache")
        if rep4d.feed_cache_ram_truncated:
            next_ram = int(min(4096, max(hw.cpu_node_ram_gb * 2, 128)))
            _add(
                "feed_cache",
                _issue(
                    "critical" if rep4d.cpu_host_dram_oom else "warning",
                    "host_dram",
                    "Host RAM 不足 (缓存截断)",
                    f"{fc_hosts} 可用内存不足，Feed Cache 容量被截断至 {rep4d.effective_feed_cache_users:,} 用户（目标配额 {bp.feed_cache_ram_gb:.0f} GB）。",
                    "提高 `cpu_node_ram_gb` 或增配 +1 CPU Node 以恢复完整候选缓存命中率。",
                    [
                        _qf(f"CPU 节点内存 → {next_ram}G", "hardware", {"cpu_node_ram_gb": next_ram}),
                        _qf(f"+1 CPU Node ({cur_cpu_nodes}→{cur_cpu_nodes + 1})", "hardware", {"num_cpu_nodes": cur_cpu_nodes + 1}),
                    ],
                ),
            )

    # ── 9. Feature Store, Coarse Ranker, Reranker, Custom Stages ──────────────
    generic_specs: List[tuple] = []
    for fid, fspec in v2_ctx.fs_instances.items():
        generic_specs.append((fid, "feature_store", False, fspec.cpu_cores, 0, fspec.timeout_ms))
    for cid, cspec in v2_ctx.coarse_instances.items():
        generic_specs.append((cid, "coarse_ranker", cspec.device == "gpu", cspec.cpu_cores, cspec.gpu_replicas, cspec.timeout_ms))
    for rid, rspec in v2_ctx.reranker_instances.items():
        generic_specs.append((rid, "second_stage_reranker", rspec.device == "gpu", rspec.cpu_cores, rspec.gpu_replicas, rspec.timeout_ms))
    for cuid, cuspec in v2_ctx.custom_stages.items():
        generic_specs.append((cuid, "custom_stage", False, cuspec.cpu_cores, 0, cuspec.timeout_ms))

    for sid, skind, is_gpu, cores, g_reps, to_ms in generic_specs:
        if sid not in node_telemetry:
            continue
        sst = t_stats.get(sid, {"utilization": 0.0, "peak_queue_len": 0, "timeout_rate": 0.0})
        s_util = float(sst.get("utilization", 0.0))
        s_q = int(sst.get("peak_queue_len", 0))
        s_to = float(sst.get("timeout_rate", 0.0))
        hosts = _host_str(sid)

        if s_util >= 0.72 or s_q >= 4:
            sev = "critical" if s_util >= 0.90 else "warning"
            if is_gpu:
                _add(
                    sid,
                    _issue(
                        sev,
                        "gpu_compute",
                        f"GPU 算力饱和 {s_util * 100:.0f}%",
                        f"{hosts} 上 {sid}（{g_reps} GPU）利用率 {s_util * 100:.1f}%，排队 Q={s_q}。",
                        f"增加 `gpu_replicas`（{g_reps} → {g_reps + 1}）。",
                        [_qf(f"+1 GPU 副本 ({g_reps}→{g_reps + 1})", "node", {"gpu_replicas": g_reps + 1}, node_id=sid, highlight_field="gpu_replicas")],
                    ),
                )
            else:
                next_c = min(64, max(cores * 2, cores + 4))
                _add(
                    sid,
                    _issue(
                        sev,
                        "cpu_cores",
                        f"CPU 核不足 ({cores}c)",
                        f"{hosts} 上 {sid} 分配 {cores} 核 CPU，利用率达 {s_util * 100:.1f}%、峰值排队 Q={s_q}。",
                        f"调高 `cpu_cores`（{cores} → {next_c} 核）或增配 CPU 节点。",
                        [_qf(f"CPU 核 {cores}→{next_c}c", "node", {"cpu_cores": next_c}, node_id=sid, highlight_field="cpu_cores")],
                    ),
                )
        if s_to >= 0.05 and to_ms:
            next_to = round(float(to_ms) * 1.5, 0)
            _add(
                sid,
                _issue(
                    "critical" if s_to >= 0.30 else "warning",
                    "soft_timeout",
                    f"软超时截断 {s_to * 100:.0f}%",
                    f"{sid} 有 {s_to * 100:.1f}% 请求超过 timeout_ms={to_ms:.0f}ms 触发截断。",
                    f"放宽 `timeout_ms` 至 {next_to:.0f}ms 或扩容该阶段算力。",
                    [_qf(f"放宽 timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=sid, highlight_field="timeout_ms")],
                ),
            )

    # ── 10. Sort issues by severity & synchronize node status ─────────────────
    for nid, tel in node_telemetry.items():
        iss_list = issues_by_node.get(nid, [])
        iss_list.sort(key=lambda x: _SEVERITY_ORDER.get(x["severity"], 2))
        tel["issues"] = iss_list
        if any(i["severity"] == "critical" for i in iss_list):
            tel["status"] = "critical"
        elif any(i["severity"] == "warning" for i in iss_list) and tel.get("status") == "healthy":
            tel["status"] = "warning"
