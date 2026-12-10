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
                f"GPU Deficit: -{deficit} (Unschedulable)",
                sf.get("message", f"Fixed fleet is short by {deficit} GPU(s)."),
                f"Increase GPU Nodes in Fleet & Nodes from {cur_gpu_nodes} to {cur_gpu_nodes + extra_n}, or reduce GPU replicas/shards.",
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
                    "Exceeds gpus_per_node",
                    sf.get("message", f"{cid} single-replica GPU request exceeds gpus_per_node={gpn}."),
                    f"Raise gpus_per_node to >= {gpn + deficit} or split into cross-node shards.",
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
                            f"Host GPU Oversub. ({host_id})",
                            sf.get("message", f"{host_id} GPU slots oversubscribed."),
                            f"Unpin {cid} back to Auto Bin-Pack, or add +1 GPU Node in Fleet & Nodes.",
                            [
                                _qf("Unpin Host (Auto)", "node", {"physical_node_id": None}, node_id=cid, highlight_field="physical_node_id"),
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
                    f"Invalid Host Pin ({host_id})",
                    sf.get("message", f"Component pinned to non-existent host {host_id}."),
                    f"Add +{deficit} {'GPU' if is_gpu_pin else 'CPU'} Node(s), or reset host affinity to Auto Bin-Pack.",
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
                        f"{'GPU' if pn.node_type == 'gpu' else 'CPU'} Host RAM {int(pn.dram_capacity_gb)}→{next_ram}G",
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
                        f"Host DRAM OOM ({nid_host})",
                        f"{nid_host} Host DRAM demand {pn.dram_used_gb:.0f} GB > physical cap {pn.dram_capacity_gb:.0f} GB (deficit {deficit_gb:.0f} GB); colocated: {', '.join(pn.assigned_instances)}.",
                        f"Raise {'gpu_node_host_dram_gb' if pn.node_type == 'gpu' else 'cpu_node_ram_gb'}, add nodes, or migrate memory-heavy operators off {nid_host}.",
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
                    qfs.insert(0, _qf("+1 Dedicated CPU Node", "hardware", {"num_cpu_nodes": 1}))
                _add(
                    cid,
                    _issue(
                        sev,
                        "cpu_cores",
                        f"Host CPU Oversub. {pn.cpu_oversub_ratio:.2f}x",
                        f"{nid_host} allocated {pn.cpu_cores_used} cores > {pn.cpu_cores_capacity} physical cores (deficit {deficit_c}c), causing host CPU queueing.",
                        f"Increase {'cpu_node_cores / CPU Nodes' if pn.node_type == 'cpu' else 'gpu_node_cpu_cores or offload colocated CPU operators'}.",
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
                        qfs.append(_qf("Upgrade PCIe Gen4", "hardware", {"intra_node_interconnect": "pcie_gen4", "pcie_agg_bw_gbps": max(64.0, hw.pcie_agg_bw_gbps)}))
                    if cid in v2_ctx.dlrm_instances and v2_ctx.dlrm_instances[cid].hbm_cache_gb <= 0:
                        qfs.append(
                            _qf(
                                "Enable 16GB HBM Cache",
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
                            f"PCIe Contention {pn.pcie_contention_factor:.2f}x",
                            f"{pn.pcie_active_gpus} active PCIe GPUs on {nid_host} contend for Host DRAM beyond {hw.pcie_agg_bw_gbps:.0f} GB/s aggregate BW ({pn.pcie_contention_factor:.2f}x slowdown).",
                            "Enable DLRM Hybrid HBM hot cache to reduce H2D traffic, upgrade to PCIe Gen4/NVLink, or spread BW-heavy GPU stages across hosts.",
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
                "HTTP Protocol Cliff",
                f"Ingress load {eff_qps:.0f} QPS exceeds HTTP/1.1+JSON 324 QPS serialization knee (control overhead {orch_ms:.1f} ms, Feed p99={feed_e2e_p99:.1f} ms).",
                "Switch Control Plane transport `orchestrator_protocol` from `http_json` to `grpc` (binary Protobuf).",
                [_qf("Switch to gRPC", "blueprint", {"orchestrator_protocol": "grpc"}, highlight_field="orchestrator_protocol")],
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
            f"NIC Congestion {nic_util * 100:.0f}%",
            f"Inter-node NIC utilization reached {nic_util * 100:.1f}% ({cur_nic:.0f} Gbps link, {inter_nic_ms:.1f} ms/req cross-node transfer).",
            f"Upgrade cluster NIC (`gpu_node_nic_gbps` / `cpu_node_nic_gbps`) to {next_nic:.0f}G, or colocate adjacent stages on the same host.",
            [_qf(f"Upgrade NIC → {next_nic:.0f}G", "hardware", {"gpu_node_nic_gbps": next_nic, "cpu_node_nic_gbps": next_nic})],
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
                    "GPU HBM Weights OOM",
                    f"{lspec.model_name} FP16 weights+activations on {hosts} require {est_w + 1.45:.1f} GB > {hw.gpu_hbm_gb:.0f} GB GPU HBM.",
                    "Increase `gpu_hbm_gb` in Fleet & Nodes (e.g., 32/80 GB) or switch to `Qwen2.5-3B-Instruct`.",
                    [
                        _qf("GPU HBM → 32GB", "hardware", {"gpu_hbm_gb": 32.0}),
                        _qf("Switch Qwen2.5-3B", "node", {"llm_model": "Qwen2.5-3B-Instruct"}, node_id=lid, highlight_field="llm_model"),
                    ],
                ),
            )

        # (b) KV HBM Cliff / Eviction
        if (l_hbm_pct >= 88.0 and l_evict > 0) or kv_recomp_ms >= 40.0 or l_hbm_pct >= 92.0:
            sev = "critical" if (l_evict > 0 or kv_recomp_ms >= 80.0) else "warning"
            qfs = []
            if lspec.kv_policy != "dram_offload":
                qfs.append(_qf("Switch DRAM-Offload", "node", {"kv_policy": "dram_offload"}, node_id=lid, highlight_field="kv_policy"))
            qfs.append(_qf(f"+1 LLM Replica ({lspec.num_replicas}→{lspec.num_replicas + 1})", "node", {"num_replicas": lspec.num_replicas + 1}, node_id=lid, highlight_field="num_replicas"))
            _add(
                lid,
                _issue(
                    sev,
                    "gpu_hbm",
                    f"KV HBM Cliff ({l_hbm_pct:.0f}%)",
                    f"KV Cache on {hosts} reached {l_hbm_pct:.1f}% HBM ({l_evict} evictions, {kv_recomp_ms:.0f} ms/session recompute overhead).",
                    "Switch `kv_policy` to `dram_offload` (async PCIe offload, zero recompute), or increase `num_replicas` / `gpu_hbm_gb`.",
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
                    "KV Host DRAM Clamped",
                    f"Available Host DRAM on {hosts} provides only {eff_kv:.0f} GB/GPU (target {lspec.dram_offload_gb_per_replica:.0f} GB/GPU); overflow falls back to KV recompute.",
                    "Increase `gpu_node_host_dram_gb` or migrate DLRM tables to separate GPU hosts.",
                    [_qf(f"GPU Host RAM → {int(hw.gpu_node_host_dram_gb * 2)}G", "hardware", {"gpu_node_host_dram_gb": min(4096.0, hw.gpu_node_host_dram_gb * 2)})],
                ),
            )

        # (d) GPU Compute / Queue Saturation or SLA Miss
        if l_util >= 0.82 or l_q >= 10 or (lc_e2e_p99 > float(wl.sla_lc_e2e_p99_ms) and float(breakdown_ms.get("llm_queue", 0.0)) > 150.0):
            sev = "critical" if (l_util >= 0.92 or lc_e2e_p99 > float(wl.sla_lc_e2e_p99_ms) * 1.15) else "warning"
            inc = 2 if l_util >= 0.92 else 1
            qfs = [
                _qf(f"+{inc} LLM Replicas ({lspec.num_replicas}→{lspec.num_replicas + inc})", "node", {"num_replicas": lspec.num_replicas + inc}, node_id=lid, highlight_field="num_replicas"),
            ]
            if bp.early_exit_turn_cap is None:
                qfs.append(_qf("Enable Turn-2 Early-Exit", "blueprint", {"early_exit_turn_cap": 2}, highlight_field="early_exit_turn_cap"))
            _add(
                lid,
                _issue(
                    sev,
                    "gpu_compute" if l_util >= 0.82 else "queue_backlog",
                    f"GPU Compute Sat. {l_util * 100:.0f}%" if l_util >= 0.82 else f"LLM Queue Backlog Q={l_q}",
                    f"{lspec.num_replicas} GPU(s) on {hosts} hit {l_util * 100:.1f}% util, peak LC queue Q={l_q}, LLM queue delay {breakdown_ms.get('llm_queue', 0.0):.0f} ms.",
                    "Scale `num_replicas` (add +1 GPU Node if Fixed Fleet is full) or enable Turn-2 Early-Exit to cut tail generation.",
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
                    f"GPU HBM OOM ({dspec.emb_gb_per_shard:.0f}G/GPU)",
                    f"Per-shard embedding on {hosts} requires {dspec.emb_gb_per_shard:.1f} GB > {usable_dlrm_hbm:.1f} GB usable HBM; spilled to Host DRAM (up to 19.5x lookup penalty).",
                    f"Enable Hybrid HBM hot cache (`emb_placement='host_dram'`, `hbm_cache_gb=16`, `hbm_cache_hit_rate=0.90`), or raise `mp_shards` >= {need_s}.",
                    [
                        _qf(
                            "Enable 16GB HBM Cache",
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
                    f"Slow DRAM Lookup ({emb_dram_ms:.1f}ms)",
                    f"{dspec.emb_table_gb:.0f} GB sparse table on {hosts} resides in {eff_pl} without HBM hot cache, incurring {emb_dram_ms:.1f} ms lookup+H2D overhead.",
                    "Set `hbm_cache_gb=16` and `hbm_cache_hit_rate=0.90` to enable TorchRec-style HBM hot-ID caching.",
                    [
                        _qf(
                            "Enable 16GB HBM Cache",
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
                    f"GPU Compute Sat. {d_util * 100:.0f}%",
                    f"DLRM on {hosts} (R={dspec.dp_replicas}×S={dspec.mp_shards}) hit {d_util * 100:.1f}% util, peak queue Q={d_q}.",
                    "Increase `dp_replicas` for throughput scaling, or insert an upstream Coarse Ranker to prune candidates K.",
                    [
                        _qf(
                            f"+1 DLRM Replica (R={dspec.dp_replicas}→{dspec.dp_replicas + 1})",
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
                    f"Soft Timeout {d_to * 100:.0f}%",
                    f"{d_to * 100:.1f}% of requests on {did} exceeded timeout_ms={dspec.timeout_ms:.0f}ms ({dspec.on_timeout}).",
                    f"Add `dp_replicas` to cut queueing or relax `timeout_ms` to {next_to:.0f} ms.",
                    [
                        _qf(f"Relax timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=did, highlight_field="timeout_ms"),
                        _qf("+1 DLRM Replica", "node", {"dp_replicas": dspec.dp_replicas + 1}, node_id=did, highlight_field="dp_replicas"),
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
                _qf(f"+1 GR Replica ({gspec.num_replicas}→{gspec.num_replicas + 1})", "node", {"num_replicas": gspec.num_replicas + 1}, node_id=gid, highlight_field="num_replicas"),
            ]
            if gspec.beam_width > 8:
                next_b = 8 if gspec.beam_width == 16 else 16
                qfs.append(_qf(f"Beam {gspec.beam_width}→{next_b}", "node", {"beam_width": next_b}, node_id=gid, highlight_field="beam_width"))
            _add(
                gid,
                _issue(
                    sev,
                    "queue_backlog" if g_q >= 4 else "gpu_compute",
                    f"GR Compute/Queue Sat. {g_util * 100:.0f}%",
                    f"GR-SID on {hosts} ({gspec.num_replicas} GPU, Beam={gspec.beam_width}) reached {g_util * 100:.1f}% util, peak queue Q={g_q}.",
                    "Increase `num_replicas`, lower `beam_width`, or switch routing to `adaptive` to offload excess load to ANN.",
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
                    f"Soft Timeout {g_to * 100:.0f}%",
                    f"{g_to * 100:.1f}% of requests on {gid} hit soft timeout ({gspec.timeout_ms:.0f}ms).",
                    f"Add GR replicas or relax `timeout_ms` to {next_to:.0f} ms.",
                    [_qf(f"Relax timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=gid, highlight_field="timeout_ms")],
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
                    f"CPU Cores Low ({c_shard}c/shard)",
                    f"Vector Index on {hosts} uses {c_shard} CPU cores/shard (scales linearly up to 16c); util={a_util * 100:.1f}%, queue Q={a_q}.",
                    f"Increase `cpu_cores_per_shard` ({c_shard} → {next_c}c up to the 16-core memory-BW knee) or add `replica_groups`.",
                    [
                        _qf(f"CPU Cores {c_shard}→{next_c}c", "node", {"cpu_cores_per_shard": next_c}, node_id=aid, highlight_field="cpu_cores_per_shard"),
                        _qf(f"+1 Index Replica (R={aspec.replica_groups}→{aspec.replica_groups + 1})", "node", {"replica_groups": aspec.replica_groups + 1}, node_id=aid, highlight_field="replica_groups"),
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
                    f"16c Mem-BW Knee ({a_util * 100:.0f}%)",
                    f"Vector Index shard on {hosts} already has {c_shard}c (past measured 16c memory-BW knee); util={a_util * 100:.1f}%.",
                    f"Scale out horizontally by adding `replica_groups (R)` ({aspec.replica_groups} → {aspec.replica_groups + 1}) instead of adding cores/shard.",
                    [
                        _qf(f"+1 Index Replica (R={aspec.replica_groups}→{aspec.replica_groups + 1})", "node", {"replica_groups": aspec.replica_groups + 1}, node_id=aid, highlight_field="replica_groups"),
                    ],
                ),
            )

        # (b) Scatter-Gather Tail-at-Scale (S >= 4)
        if aspec.index_shards >= 4 and sg_tail_ms >= 5.0:
            sev = "critical" if sg_tail_ms >= 15.0 else "warning"
            next_s = max(1, aspec.index_shards // 2)
            qfs = [_qf(f"Reduce Shards S={aspec.index_shards}→{next_s}", "node", {"index_shards": next_s}, node_id=aid, highlight_field="index_shards")]
            if not aspec.timeout_ms:
                qfs.append(_qf("Enable 12ms Soft Timeout", "node", {"timeout_ms": 12.0, "on_timeout": "partial_degrade"}, node_id=aid, highlight_field="timeout_ms"))
            _add(
                aid,
                _issue(
                    sev,
                    "tail_at_scale",
                    f"Shard Tail +{sg_tail_ms:.1f}ms",
                    f"Fan-out across S={aspec.index_shards} shards on {aid} triggers scatter-gather tail amplification (+{sg_tail_ms:.1f} ms).",
                    f"Reduce `index_shards` ({aspec.index_shards} → {next_s}) in favor of `replica_groups`, or enable shard-level `timeout_ms` truncation.",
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
                    f"Soft Timeout {a_to * 100:.0f}%",
                    f"{a_to * 100:.1f}% of queries on {aid} exceeded timeout_ms={aspec.timeout_ms:.0f}ms (partial result degradation).",
                    f"Add `replica_groups` or relax `timeout_ms` to {next_to:.0f} ms.",
                    [
                        _qf(f"Relax timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=aid, highlight_field="timeout_ms"),
                        _qf("+1 Index Replica", "node", {"replica_groups": aspec.replica_groups + 1}, node_id=aid, highlight_field="replica_groups"),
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
                    "Host RAM Low (Cache Trunc.)",
                    f"Insufficient RAM on {fc_hosts}; Materialized Feed Cache truncated to {rep4d.effective_feed_cache_users:,} users (quota {bp.feed_cache_ram_gb:.0f} GB).",
                    "Increase `cpu_node_ram_gb` or add +1 CPU Node to restore full cache hit rate.",
                    [
                        _qf(f"CPU Host RAM → {next_ram}G", "hardware", {"cpu_node_ram_gb": next_ram}),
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
                        f"GPU Compute Sat. {s_util * 100:.0f}%",
                        f"{sid} on {hosts} ({g_reps} GPU) reached {s_util * 100:.1f}% util, queue Q={s_q}.",
                        f"Increase `gpu_replicas` ({g_reps} → {g_reps + 1}).",
                        [_qf(f"+1 GPU Replica ({g_reps}→{g_reps + 1})", "node", {"gpu_replicas": g_reps + 1}, node_id=sid, highlight_field="gpu_replicas")],
                    ),
                )
            else:
                next_c = min(64, max(cores * 2, cores + 4))
                _add(
                    sid,
                    _issue(
                        sev,
                        "cpu_cores",
                        f"CPU Cores Low ({cores}c)",
                        f"{sid} on {hosts} uses {cores} CPU cores; util={s_util * 100:.1f}%, peak queue Q={s_q}.",
                        f"Increase `cpu_cores` ({cores} → {next_c}c) or add CPU nodes.",
                        [_qf(f"CPU Cores {cores}→{next_c}c", "node", {"cpu_cores": next_c}, node_id=sid, highlight_field="cpu_cores")],
                    ),
                )
        if s_to >= 0.05 and to_ms:
            next_to = round(float(to_ms) * 1.5, 0)
            _add(
                sid,
                _issue(
                    "critical" if s_to >= 0.30 else "warning",
                    "soft_timeout",
                    f"Soft Timeout {s_to * 100:.0f}%",
                    f"{s_to * 100:.1f}% of requests on {sid} exceeded timeout_ms={to_ms:.0f}ms.",
                    f"Relax `timeout_ms` to {next_to:.0f} ms or scale out this stage.",
                    [_qf(f"Relax timeout→{next_to:.0f}ms", "node", {"timeout_ms": next_to}, node_id=sid, highlight_field="timeout_ms")],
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
