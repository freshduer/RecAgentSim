"""v3.1 First-Class Capacity Probing & Bottleneck-Driven Right-Sizing Engine.

Provides two core production capacity-planning workflows that operate on ANY
user-authored DAG (0-LLM Pure RecSys or Dual-Mode Agentic RecSys) and explicit
physical node fleet:

1. `run_capacity_probe` (`POST /api/capacity_probe`):
   - Fast exponential bracketing + binary refinement (~3-7s wall time)
   - Scales offered load proportionally along current LC/Feed traffic ratio
   - Returns `max_sustainable_qps`, `load_curve` (6-8 points), and Top-3
     `bottleneck_ranking` with exact component, physical host, dimension,
     utilization%, and latency contribution%.

2. `run_right_size` (`POST /api/right_size`):
   - Bottleneck-driven iterative sizing directly on the user's current DAG
   - Enforces `fixed_fleet` physical node constraints (adding whole GPU/CPU nodes
     per `gpus_per_node` when existing hosts saturate)
   - Outputs structured Resource BOM Diff (`node_diffs`, `component_diffs`,
     `before_metrics`, `after_metrics`, `step_log`, `recommended_blueprint`).
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


_PROBE_POOL: Optional[ProcessPoolExecutor] = None
_PROBE_POOL_WORKERS: int = 0


def _init_probe_worker() -> None:
    """Pre-warm process-local calibration tables once when a worker boots."""
    try:
        from rec_sim.api.server import REGISTRY
        REGISTRY.get_v2_models()
    except Exception:
        pass


def _probe_worker(task: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    """Top-level picklable worker for parallel multi-core capacity sweeps."""
    bp_dict, wl_dict = task
    from rec_sim.api.server import _run_sim_from_dicts
    return _run_sim_from_dicts(bp_dict, wl_dict)


def _get_probe_pool(max_workers: int) -> Optional[ProcessPoolExecutor]:
    global _PROBE_POOL, _PROBE_POOL_WORKERS
    if max_workers <= 1:
        return None
    if _PROBE_POOL is None:
        try:
            # Always initialize the shared pool with enough workers for parallel waves
            # (so a small 2-point batch never locks the global pool to 2 workers).
            pool_size = max(max_workers, min(8, max(2, os.cpu_count() or 4)))
            ctx = mp.get_context("spawn")
            _PROBE_POOL = ProcessPoolExecutor(
                max_workers=pool_size,
                mp_context=ctx,
                initializer=_init_probe_worker,
            )
            _PROBE_POOL_WORKERS = pool_size
        except Exception:
            return None
    return _PROBE_POOL


def _estimate_capacity_hint_qps(v2_chk: Any, has_llm: bool) -> Optional[float]:
    """Instant O(1) physical service-rate upper-bound hint (for Round-1 bracketing ONLY;
    never replaces DES — every reported curve point & max QPS is strictly DES-simulated)."""
    caps: List[float] = []
    models = v2_chk.models
    rep = v2_chk.report
    gr_beam_ms = {4: 74.0, 8: 101.0, 16: 163.0, 32: 295.0}

    # 1. GR-OneRec physical ceiling (exact V100S beam ms scaled by GPU speed & traffic_fraction)
    for gid, gspec in v2_chk.gr_instances.items():
        if not gspec.enabled:
            continue
        gts = list(rep.instance_gpu_types.get(gid) or [])
        n_rep = max(1, len(gts) or int(gspec.num_replicas))
        avg_sp = (
            sum(models.gpu_speed_factor(gt, "gr_sid") for gt in gts) / len(gts)
            if gts
            else models.gpu_speed_factor(getattr(gspec, "gpu_type", None), "gr_sid")
        )
        bs_max = max(1, int(getattr(gspec, "max_batch_size", 1)))
        arch_m = models.predict_gr_arch_multiplier(gspec, batch_requests=bs_max)
        bw_ms = (gr_beam_ms.get(int(gspec.beam_width), 163.0) * arch_m) / max(avg_sp, 0.25)
        tf = max(0.05, min(1.0, float(getattr(gspec, "traffic_fraction", 1.0))))
        caps.append((n_rep * bs_max * 1000.0 / max(bw_ms, 1.0)) / tf)

    # 2. Small-LLM aggregate ceiling when present (roughly 1.5-4.5 LC QPS per GPU scaled by decode speed)
    if has_llm and v2_chk.llm_instances:
        tot_llm_qps = 0.0
        for lid, lspec in v2_chk.llm_instances.items():
            gts = list(rep.instance_gpu_types.get(lid) or [])
            n_rep = max(1, len(gts) or int(lspec.num_replicas))
            avg_sp = (
                sum(models.gpu_speed_factor(gt, "llm_decode") for gt in gts) / len(gts)
                if gts
                else models.gpu_speed_factor(getattr(lspec, "gpu_type", None), "llm_decode")
            )
            tot_llm_qps += n_rep * 2.5 * avg_sp
        if tot_llm_qps > 0.0:
            caps.append(tot_llm_qps)

    # 3. 0-LLM Pure RecSys bottleneck caps (DLRM + ANN + Feature Store + Coarse)
    if not has_llm:
        if v2_chk.dlrm_instances:
            nic_gbps = float(v2_chk.hw.effective_inter_node_nic_gbps())
            for did, dspec in v2_chk.dlrm_instances.items():
                eff_pl = rep.dlrm_effective_placements.get(did, rep.dlrm_effective_placement)
                gts = list(rep.instance_gpu_types.get(did) or [])
                sp_key = "dlrm_hbm" if eff_pl == "gpu_hbm" else "dlrm_dram"
                avg_sp = (
                    sum(models.gpu_speed_factor(gt, sp_key) for gt in gts) / len(gts)
                    if gts
                    else models.gpu_speed_factor(getattr(dspec, "gpu_type", None), sp_key)
                )
                bs_probe = max(1, min(16, int(dspec.max_batch_size)))
                parts = models.predict_dlrm_v2_components_ms(
                    spec=dspec,
                    batch_requests=bs_probe,
                    effective_placement=eff_pl,
                    nic_gbps=nic_gbps,
                    pcie_contention_factor=rep.instance_pcie_factor.get(did, rep.pcie_contention_factor),
                )
                svc_ms = (parts["emb_lookup_ms"] + parts["h2d_transfer_ms"] + parts["mlp_compute_ms"]) / max(avg_sp, 0.25) + parts["nic_transfer_ms"]
                dp = max(1, int(dspec.dp_replicas))
                caps.append(dp * bs_probe * 1000.0 / max(svc_ms, 0.2))
        for aid, aspec in v2_chk.ann_instances.items():
            # Conservative CPU ANN throughput hint per replica group (~1800 QPS / group for 1M catalog)
            cat_div = max(0.3, float(aspec.catalog_million))
            caps.append(max(1, int(aspec.replica_groups)) * (1800.0 / cat_div))
        for cid, cspec in v2_chk.coarse_instances.items():
            if cspec.enabled and cspec.device == "cpu":
                caps.append(max(1, int(cspec.cpu_cores)) * 180.0)

    return min(caps) if caps else None


# ── Unified Bottleneck Ranking Engine ─────────────────────────────────────────

def _component_latency_share_pct(comp_id: str, kind: str, breakdown_ms: Dict[str, float]) -> float:
    stage_keys = [
        "orchestrator",
        "llm_queue",
        "llm_prefill",
        "llm_decode",
        "kv_recompute",
        "kv_offload_reload",
        "tool_ann",
        "tool_gr",
        "tool_dlrm",
        "tool_feature_store",
        "tool_coarse_ranker",
        "tool_reranker",
        "tool_custom",
    ]
    total_ms = sum(max(0.0, float(breakdown_ms.get(k, 0.0))) for k in stage_keys)
    if total_ms <= 1e-6:
        return 0.0

    if kind == "small_llm_pool":
        part = (
            float(breakdown_ms.get("llm_queue", 0.0))
            + float(breakdown_ms.get("llm_prefill", 0.0))
            + float(breakdown_ms.get("llm_decode", 0.0))
            + float(breakdown_ms.get("kv_recompute", 0.0))
            + float(breakdown_ms.get("kv_offload_reload", 0.0))
        )
    elif kind == "dlrm_ranker":
        part = float(breakdown_ms.get("tool_dlrm", 0.0))
    elif kind == "ann_search":
        part = float(breakdown_ms.get("tool_ann", 0.0))
    elif kind == "gr_onerec":
        part = float(breakdown_ms.get("tool_gr", 0.0))
    elif kind == "feature_store":
        part = float(breakdown_ms.get("tool_feature_store", 0.0))
    elif kind == "coarse_ranker":
        part = float(breakdown_ms.get("tool_coarse_ranker", 0.0))
    elif kind == "second_stage_reranker":
        part = float(breakdown_ms.get("tool_reranker", 0.0))
    elif kind == "custom_stage":
        part = float(breakdown_ms.get("tool_custom", 0.0))
    elif kind == "control_plane":
        part = float(breakdown_ms.get("orchestrator", 0.0))
    else:
        part = 0.0

    return round(min(100.0, (part / total_ms) * 100.0), 1)


def analyze_bottlenecks(sim_resp: Dict[str, Any], top_k: int = 3) -> List[Dict[str, Any]]:
    """Rank the Top-K physical & component bottlenecks from a simulation response."""
    bp = sim_resp.get("blueprint", {})
    kpis = sim_resp.get("kpis", {})
    r4 = sim_resp.get("resources_4d", {})
    bd = sim_resp.get("breakdown_ms", {})
    tel = sim_resp.get("node_telemetry", {})
    dag_nodes = bp.get("dag_nodes") or []
    node_meta: Dict[str, Dict[str, Any]] = {n["id"]: n for n in dag_nodes}
    inst_node_map: Dict[str, List[str]] = r4.get("instance_node_map") or {}

    candidates: List[Dict[str, Any]] = []

    def _add(
        score: float,
        component_id: str,
        component_label: str,
        component_kind: str,
        physical_node_id: str,
        dimension: str,
        utilization_pct: float,
        latency_share_pct: float,
        detail: str,
        recommendation: str,
    ) -> None:
        candidates.append(
            {
                "_score": float(score),
                "component_id": component_id,
                "component_label": component_label,
                "component_kind": component_kind,
                "physical_node_id": physical_node_id,
                "dimension": dimension,
                "utilization_pct": round(float(utilization_pct), 1),
                "latency_share_pct": round(float(latency_share_pct), 1),
                "detail": detail,
                "recommendation": recommendation,
            }
        )

    # 1. Hard physical shortfalls (Fixed Fleet GPU deficit, single-replica GPU limit, local DRAM OOM, HBM OOM)
    for sf in r4.get("resource_shortfalls") or []:
        stype = sf.get("type", "")
        cid = str(sf.get("component_id") or "control_plane")
        meta = node_meta.get(cid, {})
        kind = str(meta.get("kind", "control_plane"))
        label = str(meta.get("label", cid))
        nid = str(sf.get("node_id") or (inst_node_map.get(cid) or ["cluster"])[0])
        if stype == "gpu_deficit":
            _add(
                220.0,
                "control_plane",
                "Physical GPU Fleet",
                "control_plane",
                "gpu_fleet",
                "Fleet GPU Capacity",
                120.0,
                0.0,
                sf.get("message", "Fixed fleet GPUs insufficient for requested services."),
                f"Add +{sf.get('extra_gpu_nodes_needed', 1)} GPU Node(s) or reduce GPU replicas.",
            )
        elif stype == "gpu_hbm_oom":
            _add(
                210.0,
                cid,
                label,
                kind,
                nid,
                "GPU HBM",
                115.0,
                _component_latency_share_pct(cid, kind, bd),
                sf.get("message", f"GPU HBM OOM on {cid}."),
                f"Increase {cid} mp_shards or switch to host_dram + Hybrid HBM Cache.",
            )
        elif stype == "node_dram_oom":
            _add(
                205.0,
                cid,
                label,
                kind,
                nid,
                "Host DRAM",
                115.0,
                _component_latency_share_pct(cid, kind, bd),
                sf.get("message", f"Host DRAM OOM on {nid}."),
                f"Add +1 physical node or move memory-heavy instances off {nid}.",
            )
        elif stype in ("node_gpu_oversub", "single_replica_gpu_limit"):
            _add(
                215.0,
                cid,
                label,
                kind,
                nid,
                "Fleet GPU Capacity",
                120.0,
                0.0,
                sf.get("message", f"GPU slot limit exceeded on {nid}."),
                "Add GPU nodes, increase gpus_per_node, or unpin component.",
            )
        elif stype == "node_cpu_oversub":
            _add(
                145.0,
                cid,
                label,
                kind,
                nid,
                "CPU Cores",
                105.0,
                _component_latency_share_pct(cid, kind, bd),
                sf.get("message", f"CPU core oversubscription on {nid}."),
                f"Add CPU/GPU node or rebalance CPU workloads off {nid}.",
            )

    # 2. Per-instance runtime saturation & latency contribution
    for cid, tinfo in tel.items():
        if not tinfo.get("enabled", True):
            continue
        meta = node_meta.get(cid, {})
        kind = str(meta.get("kind", cid))
        label = str(meta.get("label", cid))
        pnodes = tinfo.get("physical_nodes") or inst_node_map.get(cid) or ["cluster"]
        pnode_str = pnodes[0] if len(pnodes) == 1 else f"{pnodes[0]}(+{len(pnodes)-1})"
        util = float(tinfo.get("utilization_pct", 0.0))
        qlen = int(tinfo.get("peak_queue_len", 0))
        lat_share = _component_latency_share_pct(cid, kind, bd)

        if kind == "small_llm_pool":
            hbm_pct = float(tinfo.get("hbm_pct", 0.0))
            kv_recomp = float(bd.get("kv_recompute", 0.0))
            if hbm_pct >= 80.0 or kv_recomp > 50.0:
                _add(
                    hbm_pct + min(40.0, kv_recomp / 15.0) + lat_share * 0.4,
                    cid,
                    label,
                    kind,
                    pnode_str,
                    "GPU HBM",
                    hbm_pct,
                    lat_share,
                    f"KV HBM {hbm_pct:.1f}% full (evictions={kpis.get('kv_evictions', 0)}, recompute={kv_recomp:.0f}ms).",
                    "Enable DRAM-Offload KV policy, add LLM replicas, or upgrade GPU HBM.",
                )
            _add(
                util + min(30.0, qlen * 1.5) + lat_share * 0.55,
                cid,
                label,
                kind,
                pnode_str,
                "GPU Compute",
                util,
                lat_share,
                f"LLM GPU util {util:.1f}%, peak LC queue={qlen}, latency share {lat_share:.1f}%.",
                "Add Small-LLM replicas or enable Turn-2 Early Exit.",
            )
        elif kind == "dlrm_ranker":
            emb_dram_ms = float(bd.get("emb_dram_lookup", 0.0))
            if emb_dram_ms > 4.0:
                _add(
                    max(util, 65.0) + min(45.0, emb_dram_ms * 2.5) + lat_share * 0.6,
                    cid,
                    label,
                    kind,
                    pnode_str,
                    "Host DRAM / PCIe",
                    max(util, min(100.0, 50.0 + emb_dram_ms * 3.0)),
                    lat_share,
                    f"DLRM Host-DRAM/PCIe lookup adds {emb_dram_ms:.1f}ms mean ({tinfo.get('metric_primary', '')}).",
                    "Enable Hybrid HBM Hot Cache (e.g. 16GB @ 90% hit) or shard across more GPUs.",
                )
            _add(
                util + min(30.0, qlen * 2.0) + lat_share * 0.6,
                cid,
                label,
                kind,
                pnode_str,
                "GPU Compute",
                util,
                lat_share,
                f"DLRM util {util:.1f}%, peak queue={qlen}, latency share {lat_share:.1f}% ({tinfo.get('metric_primary', '')}).",
                "Increase DLRM data-parallel replicas (R) or enable dynamic batching.",
            )
        elif kind == "gr_onerec":
            _add(
                util + min(35.0, qlen * 2.5) + lat_share * 0.55,
                cid,
                label,
                kind,
                pnode_str,
                "GR Queue",
                util,
                lat_share,
                f"GR-OneRec GPU util {util:.1f}%, peak queue={qlen}, latency share {lat_share:.1f}%.",
                "Add GR-OneRec GPU replicas or reduce SID beam width (16 -> 8).",
            )
        elif kind == "ann_search":
            sg_tail = float(bd.get("scatter_gather_tail", 0.0))
            dim = "ANN Shard Tail" if sg_tail > 2.5 and sg_tail > util * 0.05 else "CPU Cores"
            _add(
                util + min(25.0, qlen * 2.0) + min(25.0, sg_tail * 4.0) + lat_share * 0.55,
                cid,
                label,
                kind,
                pnode_str,
                dim,
                util,
                lat_share,
                f"ANN util {util:.1f}%, peak queue={qlen}, scatter-gather tail={sg_tail:.1f}ms, latency share {lat_share:.1f}%.",
                "Add ANN replica groups (R), enable Soft Timeout, or reduce shard fanout (S).",
            )
        elif kind in ("feature_store", "coarse_ranker", "second_stage_reranker", "custom_stage"):
            is_gpu = int(tinfo.get("gpus", 0)) > 0
            dim = "GPU Compute" if is_gpu else "CPU Cores"
            _add(
                util + min(25.0, qlen * 2.0) + lat_share * 0.55,
                cid,
                label,
                kind,
                pnode_str,
                dim,
                util,
                lat_share,
                f"{label} util {util:.1f}%, peak queue={qlen}, latency share {lat_share:.1f}%.",
                f"Scale {label} {'GPU replicas' if is_gpu else 'CPU cores'} or add Soft Timeout.",
            )
        elif kind == "control_plane":
            orch_ms = float(bd.get("orchestrator", 0.0))
            if bp.get("orchestrator_protocol") == "http_json" and orch_ms > 5.0:
                _add(
                    80.0 + min(40.0, orch_ms * 2.0),
                    cid,
                    label,
                    kind,
                    pnode_str,
                    "Control-Plane Protocol",
                    min(100.0, 50.0 + orch_ms * 2.5),
                    lat_share,
                    f"HTTP/1.1+JSON orchestrator adds {orch_ms:.1f}ms overhead.",
                    "Switch Control Plane transport from HTTP+JSON to gRPC+Protobuf.",
                )

    # 3. Physical host 4D pressure (NIC, PCIe, per-host CPU/DRAM)
    nic_pct = float(r4.get("nic_utilization_pct", 0.0))
    nic_ms = float(bd.get("inter_node_nic", 0.0))
    if nic_pct >= 30.0 or nic_ms >= 2.0:
        _add(
            nic_pct + min(30.0, nic_ms * 4.0),
            "control_plane",
            "Cluster Inter-Node NIC",
            "control_plane",
            "cluster_nic",
            "Inter-Node NIC",
            nic_pct,
            round(min(100.0, nic_ms / max(1.0, float(kpis.get("lc_e2e_p50_ms", 10.0))) * 100.0), 1),
            f"Inter-node NIC at {nic_pct:.1f}% ({r4.get('nic_gbps', 20)}G), mean hop={nic_ms:.2f}ms.",
            "Upgrade NIC (20G -> 100G) or colocate CPU recall/FS stages onto GPU nodes.",
        )

    for pn in r4.get("physical_nodes") or []:
        nid = pn["node_id"]
        dram_pct = (pn["dram_used_gb"] / max(1.0, pn["dram_capacity_gb"])) * 100.0
        cpu_pct = float(pn["cpu_oversub_ratio"]) * 100.0
        pcie_f = float(pn["pcie_contention_factor"])
        first_inst = (pn.get("assigned_instances") or ["control_plane"])[0]
        first_meta = node_meta.get(first_inst, {})
        if dram_pct >= 80.0 and not pn.get("dram_oom", False):
            _add(
                dram_pct,
                first_inst,
                str(first_meta.get("label", first_inst)),
                str(first_meta.get("kind", "control_plane")),
                nid,
                "Host DRAM",
                dram_pct,
                0.0,
                f"{nid} Host DRAM at {dram_pct:.1f}% ({pn['dram_used_gb']:.0f}/{pn['dram_capacity_gb']:.0f} GB).",
                f"Increase host DRAM on {nid} or offload services to another host.",
            )
        if pcie_f >= 1.25:
            _add(
                60.0 + (pcie_f - 1.0) * 60.0,
                first_inst,
                str(first_meta.get("label", first_inst)),
                str(first_meta.get("kind", "dlrm_ranker")),
                nid,
                "PCIe BW",
                min(100.0, pcie_f * 50.0),
                0.0,
                f"{nid} PCIe root-complex contention {pcie_f:.2f}x ({pn['pcie_active_gpus']} active GPUs).",
                "Upgrade interconnect (PCIe Gen4/NVLink) or spread active PCIe GPUs across nodes.",
            )
        if cpu_pct >= 85.0 and cpu_pct <= 100.0:
            _add(
                cpu_pct,
                first_inst,
                str(first_meta.get("label", first_inst)),
                str(first_meta.get("kind", "ann_search")),
                nid,
                "CPU Cores",
                cpu_pct,
                0.0,
                f"{nid} CPU cores at {cpu_pct:.1f}% ({pn['cpu_cores_used']}/{pn['cpu_cores_capacity']}c).",
                f"Add CPU/GPU host or reduce CPU allocation on {nid}.",
            )

    # Deduplicate by (component_id, dimension) keeping highest score
    best_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for c in candidates:
        key = (c["component_id"], c["dimension"])
        if key not in best_by_key or c["_score"] > best_by_key[key]["_score"]:
            best_by_key[key] = c

    ranked = sorted(best_by_key.values(), key=lambda x: x["_score"], reverse=True)[:top_k]
    result: List[Dict[str, Any]] = []
    for idx, item in enumerate(ranked, start=1):
        clean = {k: v for k, v in item.items() if k != "_score"}
        clean["rank"] = idx
        result.append(clean)
    return result


# ── 1. Find Max Capacity (`POST /api/capacity_probe`) ─────────────────────────

def _extract_curve_point(offered_lc: float, offered_feed: float, sim: Dict[str, Any]) -> Dict[str, Any]:
    k = sim["kpis"]
    r4 = sim["resources_4d"]
    tel = sim["node_telemetry"]
    pnodes = r4.get("physical_nodes") or []
    is_pure = bool(k.get("is_pure_recsys", False))
    offered_total = offered_lc + offered_feed
    max_gpu_util = max(
        (float(v.get("utilization_pct", 0.0)) for v in tel.values() if int(v.get("gpus", 0)) > 0 and v.get("enabled", True)),
        default=0.0,
    )
    max_cpu_util = max((float(pn["cpu_oversub_ratio"]) * 100.0 for pn in pnodes), default=0.0)
    max_dram_util = max(
        ((float(pn["dram_used_gb"]) / max(1.0, float(pn["dram_capacity_gb"]))) * 100.0 for pn in pnodes),
        default=0.0,
    )
    max_nic_util = float(r4.get("nic_utilization_pct", 0.0))
    eff_goodput = float(k["lc_goodput_qps"]) if is_pure else float(k["lc_goodput_qps"]) + (
        float(k.get("feed_completed", 0)) / max(1.0, float(sim["workload"]["duration_seconds"]) - float(sim["workload"]["warmup_seconds"]))
    )
    return {
        "offered_qps": round(offered_total, 2),
        "offered_lc_qps": round(offered_lc, 2),
        "offered_feed_qps": round(offered_feed, 2),
        "goodput_qps": round(float(k["lc_goodput_qps"]), 2),
        "total_goodput_qps": round(eff_goodput, 2),
        "p50_ms": round(float(k["lc_e2e_p50_ms"]), 2),
        "p90_ms": round(float(k.get("lc_e2e_p90_ms", k["lc_e2e_p50_ms"])), 2),
        "p99_ms": round(float(k["lc_e2e_p99_ms"]), 2),
        "ttft_p99_ms": round(float(k["lc_ttft_p99_ms"]), 2),
        "feed_p99_ms": round(float(k["feed_e2e_p99_ms"]), 2),
        "timeout_degrade_rate": round(float(k.get("timeout_degrade_rate", 0.0)), 4),
        "max_gpu_util": round(min(100.0, max_gpu_util), 1),
        "max_cpu_util": round(min(200.0, max_cpu_util), 1),
        "max_dram_util": round(min(200.0, max_dram_util), 1),
        "max_nic_util": round(min(100.0, max_nic_util), 1),
        "meets_sla": bool(k["meets_all_sla"] and r4.get("schedulable", True) and r4.get("is_physically_feasible", True)),
        "schedulable": bool(r4.get("schedulable", True)),
    }


def _detect_curve_events(curve: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mark where discrete behaviours begin on the load curve (explains visible steps)."""
    events: List[Dict[str, Any]] = []
    pts = sorted(curve, key=lambda p: p["offered_qps"])

    def _first(pred: Callable[[Dict[str, Any]], bool]) -> Optional[Dict[str, Any]]:
        return next((p for p in pts if pred(p)), None)

    p = _first(lambda x: x.get("timeout_degrade_rate", 0.0) >= 0.05)
    if p:
        events.append({"kind": "timeout_onset", "qps": p["offered_qps"],
                       "label": f"Soft timeout starts firing ({p['timeout_degrade_rate'] * 100:.0f}% degraded)"})
    for key, thr, kind, name in (
        ("max_nic_util", 90.0, "nic_saturation", "NIC saturated"),
        ("max_gpu_util", 90.0, "gpu_saturation", "GPU saturated"),
        ("max_cpu_util", 100.0, "cpu_saturation", "CPU oversubscribed"),
    ):
        p = _first(lambda x, k=key, t=thr: x.get(k, 0.0) >= t)
        if p:
            events.append({"kind": kind, "qps": p["offered_qps"], "label": f"{name} (>={thr:.0f}%)"})
    return events


def run_capacity_probe(
    blueprint_dict: Dict[str, Any],
    workload_dict: Dict[str, Any],
    run_sim_fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
    probe_duration_s: float = 6.5,
    max_scale_multiplier: float = 64.0,
    use_parallel: bool = True,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Find maximum sustainable QPS & Top-3 bottlenecks for ANY user DAG & physical fleet.

    Uses adaptive multi-round parallel load bracketing:
      1) Initial 6-point geometric ladder
      2) Adaptive upward expansion (up to 4 rounds, up to `max_scale_multiplier` / 20k QPS)
         whenever SLA has not yet broken — never stops prematurely while cluster still has headroom!
      3) Adaptive downward contraction (up to 4 rounds, down to 0.5 QPS) whenever all initial points
         violate SLA (e.g., low-QPS GR-OneRec bottleneck under high initial offered QPS)
      4) Parallel bisection/trisection refinement around `[low_pass, high_fail]` knee
    Emits live progress & ETA updates via `progress_cb` as each probe point completes.
    """
    t0 = time.perf_counter()
    wl_base = copy.deepcopy(workload_dict)
    wl_base["custom_trace_content"] = None
    wl_base["custom_trace_name"] = None
    wl_base["duration_seconds"] = max(5.0, min(10.0, float(probe_duration_s)))
    wl_base["warmup_seconds"] = max(1.0, round(wl_base["duration_seconds"] * 0.2, 1))

    base_lc = float(wl_base.get("lc_qps", 0.0))
    base_feed = float(wl_base.get("feed_qps", 0.0))
    dag_nodes = blueprint_dict.get("dag_nodes") or []
    has_llm = any(n.get("kind") == "small_llm_pool" and n.get("enabled", True) for n in dag_nodes)
    if base_lc <= 0.0 and base_feed <= 0.0:
        if has_llm:
            base_lc, base_feed = 10.0, 60.0
        else:
            base_lc, base_feed = 100.0, 0.0
    elif not has_llm and base_lc <= 0.0 and base_feed > 0.0:
        base_lc, base_feed = base_feed, 0.0

    sla_target_ms = float(
        wl_base["sla_feed_e2e_p99_ms"] if (not has_llm and wl_base["sla_lc_e2e_p99_ms"] > 1000.0) else wl_base["sla_lc_e2e_p99_ms"]
    )
    if not has_llm:
        wl_base["sla_feed_e2e_p99_ms"] = sla_target_ms
        wl_base["sla_lc_e2e_p99_ms"] = sla_target_ms

    max_qps_cap = 20000.0 if not has_llm else 8000.0

    def _make_wl(mult: float) -> Dict[str, Any]:
        wl = copy.deepcopy(wl_base)
        wl["lc_qps"] = round(min(max_qps_cap, base_lc * mult), 2)
        wl["feed_qps"] = round(min(max_qps_cap, base_feed * mult), 2)
        if wl["lc_qps"] <= 0.0 and wl["feed_qps"] <= 0.0:
            wl["lc_qps"] = 0.5
        # For very high-QPS 0-LLM probe points (>750 QPS), 4500 requests (with >=5.0s schema min)
        # already yields >3600 post-warmup samples (>35 samples in top 1% tail -> <0.3% p99 SE),
        # avoiding unnecessary 15,000+ request runs during capacity bracketing!
        tot_q = wl["lc_qps"] + wl["feed_qps"]
        if (not has_llm) and tot_q * float(wl["duration_seconds"]) > 4500.0:
            eff_dur = max(5.0, min(float(wl["duration_seconds"]), 4500.0 / max(tot_q, 1.0)))
            wl["duration_seconds"] = round(eff_dur, 2)
            wl["warmup_seconds"] = round(min(float(wl["warmup_seconds"]), eff_dur * 0.2), 2)
        return wl

    evaluated: Dict[float, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    est_total_points = 8
    completed_points = 0

    def _emit_progress(phase: str, latest_pt: Optional[Dict[str, Any]] = None) -> None:
        if progress_cb is None:
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rem = max(0, est_total_points - completed_points)
        if completed_points > 0:
            avg_per_pt = elapsed_ms / completed_points
            eta_ms = rem * avg_per_pt
        else:
            eta_ms = est_total_points * 650.0
        progress_cb(
            {
                "phase": phase,
                "completed_steps": completed_points,
                "total_steps": max(est_total_points, completed_points),
                "remaining_steps": rem,
                "progress_pct": round(min(98.0, (completed_points / max(est_total_points, 1)) * 100.0), 1),
                "elapsed_ms": round(elapsed_ms, 0),
                "eta_ms": round(eta_ms, 0),
                "latest_qps": latest_pt["offered_qps"] if latest_pt else None,
                "latest_p99_ms": latest_pt["p99_ms"] if latest_pt else None,
                "latest_meets_sla": latest_pt["meets_sla"] if latest_pt else None,
            }
        )

    def _eval_batch(mults: List[float], phase: str) -> None:
        nonlocal completed_points, est_total_points
        todo: List[Tuple[float, Dict[str, Any]]] = []
        for mult in mults:
            m = round(max(0.002, float(mult)), 4)
            if m not in evaluated and not any(x[0] == m for x in todo):
                todo.append((m, _make_wl(m)))
        if not todo:
            return
        if completed_points + len(todo) > est_total_points:
            est_total_points = completed_points + len(todo)
        _emit_progress(phase)

        n_workers = min(len(todo), 8, max(1, os.cpu_count() or 2)) if use_parallel else 1
        pool = _get_probe_pool(n_workers) if n_workers > 1 else None
        if pool is not None:
            from concurrent.futures import as_completed

            fut_map = {pool.submit(_probe_worker, (blueprint_dict, wl)): (m, wl) for m, wl in todo}
            for fut in as_completed(fut_map):
                m, wl = fut_map[fut]
                sim = fut.result()
                pt = _extract_curve_point(wl["lc_qps"], wl["feed_qps"], sim)
                evaluated[m] = (pt, sim)
                completed_points += 1
                _emit_progress(phase, pt)
        else:
            for m, wl in todo:
                sim = run_sim_fn(blueprint_dict, wl)
                pt = _extract_curve_point(wl["lc_qps"], wl["feed_qps"], sim)
                evaluated[m] = (pt, sim)
                completed_points += 1
                _emit_progress(phase, pt)

    cap_mult = float(max_scale_multiplier)
    if base_lc > 0:
        cap_mult = min(cap_mult, (max_qps_cap * 0.95) / base_lc)
    if base_feed > 0:
        cap_mult = min(cap_mult, (max_qps_cap * 0.95) / base_feed)
    cap_mult = max(1.0, cap_mult)
    min_mult = max(0.002, 0.5 / max(base_lc + base_feed, 1.0))

    _emit_progress("Checking physical fleet schedulability")
    from rec_sim.api.server import BlueprintConfig, _build_v2_context
    bp_obj_chk = BlueprintConfig.model_validate(blueprint_dict)
    v2_chk, _ = _build_v2_context(bp_obj_chk)
    if not v2_chk.report.schedulable or not v2_chk.report.is_physically_feasible:
        est_total_points = 1
        _eval_batch([1.0], "Auditing unschedulable fleet")
        pt_1, sim_1 = evaluated[1.0]
        r4_1 = sim_1["resources_4d"]
        return {
            "is_pure_recsys": bool(sim_1["kpis"].get("is_pure_recsys", False)),
            "schedulable": bool(r4_1.get("schedulable", False)),
            "is_physically_feasible": bool(r4_1.get("is_physically_feasible", False)),
            "sla_target_ms": sla_target_ms,
            "max_sustainable_qps": 0.0,
            "max_lc_qps": 0.0,
            "max_feed_qps": 0.0,
            "current_offered_qps": pt_1["offered_qps"],
            "meets_sla_at_current": False,
            "hourly_cost_usd": float(sim_1["kpis"]["hourly_cost_usd"]),
            "cost_per_1k_at_max_usd": 0.0,
            "load_curve": [pt_1],
            "bottleneck_ranking": analyze_bottlenecks(sim_1, top_k=3),
            "node_telemetry": sim_1.get("node_telemetry", {}),
            "physical_nodes": r4_1.get("physical_nodes", []),
            "resource_shortfalls": r4_1.get("resource_shortfalls", []),
            "probe_ceiling_reached": False,
            "saturation_diagnosis": "Fleet is physically unschedulable or has local OOM; resolve shortfalls first.",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _bracket() -> Tuple[Optional[float], Optional[float]]:
        ordered_now = sorted(evaluated.items(), key=lambda kv: kv[0])
        p_list = [m for m, (pt, _) in ordered_now if pt["meets_sla"]]
        f_list = [m for m, (pt, _) in ordered_now if not pt["meets_sla"]]
        lp = max(p_list) if p_list else None
        hf = min((m for m in f_list if (lp is None or m > lp)), default=(min(f_list) if f_list else None))
        return lp, hf

    # Round 1: Smart 6-point geometric ladder guided by O(1) physical service-rate hint.
    # Avoids wasting time simulating 20x-oversaturated queues (e.g. GR-OneRec) AND jumps straight
    # toward high-QPS knees in 1 parallel wave when current QPS is far below true capacity!
    base_total_qps = max(base_lc + base_feed, 0.5)
    hint_qps = _estimate_capacity_hint_qps(v2_chk, has_llm=has_llm)
    if hint_qps is not None and hint_qps > 0.0:
        hint_mult = max(min_mult, min(cap_mult, hint_qps / base_total_qps))
        if hint_mult < 0.35:
            # Current load is ALREADY far above a hard physical bottleneck (e.g., GR-OneRec @ 100% traffic):
            # bracket right around the true bottleneck instead of exploding queues at 4x..7.5x!
            raw_ladder = [
                max(min_mult, hint_mult * 0.35),
                max(min_mult, hint_mult * 0.65),
                max(min_mult, hint_mult * 0.95),
                max(min_mult, hint_mult * 1.40),
                min(1.0, max(min_mult, hint_mult * 2.50)),
                1.0,
            ]
        elif hint_mult > 6.5 and not has_llm:
            # Current load is below 0-LLM capacity: stretch Round 1 safely up to min(cap_mult, 14x)
            # (never launching an extreme 64x queue explosion in Round 1; Round 2a still expands further if needed!)
            hi = min(cap_mult, min(14.0, max(7.5, hint_mult * 1.15)))
            raw_ladder = [
                0.5,
                1.0,
                min(cap_mult, max(2.0, hi ** 0.35)),
                min(cap_mult, max(4.0, hi ** 0.62)),
                min(cap_mult, max(6.5, hi ** 0.84)),
                hi,
            ]
        else:
            raw_ladder = [0.35, 0.70, 1.0, 1.8, 3.2, 5.5] if has_llm else [0.35, 0.75, 1.0, 2.0, 4.0, 7.5]
    else:
        raw_ladder = [0.35, 0.70, 1.0, 1.8, 3.2, 5.5] if has_llm else [0.35, 0.75, 1.0, 2.0, 4.0, 7.5]
    ladder = sorted(set(round(max(min_mult, min(cap_mult, m)), 4) for m in raw_ladder))
    est_total_points = len(ladder) + 2
    _eval_batch(ladder, f"Initial load sweep ({len(ladder)} QPS points)")

    low_pass, high_fail = _bracket()

    # Round 2a: Adaptive UPWARD exponential expansion until SLA breaks or cap_mult reached!
    expand_round = 0
    while high_fail is None and low_pass is not None and low_pass < cap_mult * 0.98 and expand_round < 4:
        expand_round += 1
        m_a = min(cap_mult, round(low_pass * 2.0, 3))
        m_b = min(cap_mult, round(low_pass * 4.0, 3))
        batch = sorted(set([m_a, m_b]))
        est_total_points = completed_points + len(batch) + 2
        _eval_batch(batch, f"Expanding upward (round {expand_round}: up to {round((base_lc+base_feed)*m_b,0):.0f} QPS)")
        low_pass, high_fail = _bracket()

    # Round 2b: Adaptive DOWNWARD halving until passing knee found (crucial for GR-OneRec low-QPS ceiling!)
    contract_round = 0
    while low_pass is None and high_fail is not None and high_fail > min_mult * 1.25 and contract_round < 4:
        contract_round += 1
        m_a = max(min_mult, round(high_fail * 0.45, 4))
        m_b = max(min_mult, round(high_fail * 0.18, 4))
        batch = sorted(set([m_b, m_a]))
        est_total_points = completed_points + len(batch) + 2
        _eval_batch(batch, f"Probing lower QPS for SLA knee (round {contract_round})")
        low_pass, high_fail = _bracket()

    # Round 3: Parallel trisection refinement around [low_pass, high_fail]
    for ref_round in range(2):
        if low_pass is not None and high_fail is not None and (high_fail - low_pass) / max(low_pass, 1e-6) > 0.10:
            m1 = round(low_pass + (high_fail - low_pass) / 3.0, 4)
            m2 = round(low_pass + 2.0 * (high_fail - low_pass) / 3.0, 4)
            est_total_points = completed_points + 2
            _eval_batch([m1, m2], f"Refining SLA knee (pass {ref_round + 1})")
            low_pass, high_fail = _bracket()
        else:
            break

    # Round 4: densify the largest visible discontinuity (p99 jump >1.8x or goodput drop) so the
    # plotted curve shows the transition instead of one huge step between two distant probe points.
    for _ in range(1):
        ord_now = sorted(evaluated.items(), key=lambda kv: kv[0])
        worst: Optional[Tuple[float, float, float]] = None
        for (m_a, (p_a, _)), (m_b, (p_b, _)) in zip(ord_now[:-1], ord_now[1:]):
            if m_b <= m_a * 1.04 or not p_a["meets_sla"]:
                continue  # skip deep-overload gaps: expensive and uninformative
            jump = max(p_b["p99_ms"] / max(p_a["p99_ms"], 1e-3), 1.0)
            if p_b["goodput_qps"] < 0.9 * p_a["goodput_qps"]:
                jump = max(jump, 2.5)
            if jump > 1.8 and (worst is None or jump > worst[0]):
                worst = (jump, m_a, m_b)
        if worst is None:
            break
        _, m_a, m_b = worst
        est_total_points = completed_points + 2
        _eval_batch(
            [round(m_a + (m_b - m_a) / 3.0, 4), round(m_a + 2.0 * (m_b - m_a) / 3.0, 4)],
            "Densifying curve around sharp transition",
        )

    ordered = sorted(evaluated.items(), key=lambda kv: kv[1][0]["offered_qps"])
    load_curve = [pt for _, (pt, _) in ordered]
    low_pass, high_fail = _bracket()
    curve_events = _detect_curve_events(load_curve)

    pt_1, sim_1 = evaluated.get(1.0, ordered[0][1])
    is_pure = bool(sim_1["kpis"].get("is_pure_recsys", False))
    hourly_cost = float(sim_1["kpis"]["hourly_cost_usd"])

    if high_fail is not None and high_fail in evaluated:
        knee_sim = evaluated[high_fail][1]
    elif low_pass is not None and low_pass in evaluated:
        knee_sim = evaluated[low_pass][1]
    else:
        knee_sim = ordered[-1][1][1]

    if low_pass is not None and low_pass in evaluated:
        best_pt = evaluated[low_pass][0]
        max_qps = best_pt["offered_qps"]
        max_lc = best_pt["offered_lc_qps"]
        max_feed = best_pt["offered_feed_qps"]
        cost_1k = (hourly_cost / 3600.0) / max(max_qps, 1e-4) * 1000.0
    else:
        max_qps = 0.0
        max_lc = 0.0
        max_feed = 0.0
        cost_1k = 0.0

    bns = analyze_bottlenecks(knee_sim, top_k=3)
    probe_ceiling_reached = high_fail is None and low_pass is not None and low_pass >= cap_mult * 0.95

    # Build human-readable saturation explanation (especially helpful when GR-OneRec flattens Goodput!)
    sat_diag: Optional[str] = None
    if probe_ceiling_reached:
        sat_diag = (
            f"All probed loads up to {max_qps:.0f} QPS still met SLA ({sla_target_ms:.0f} ms). "
            f"True cluster capacity exceeds probe ceiling ({cap_mult:.0f}x)."
        )
    elif bns and bns[0].get("component_kind") == "gr_onerec":
        gr_nodes = [n for n in dag_nodes if n.get("kind") == "gr_onerec" and n.get("enabled", True)]
        gr_reps = sum(int((n.get("params") or {}).get("num_replicas", blueprint_dict.get("num_gr_replicas", 1))) for n in gr_nodes)
        gr_bw = int(((gr_nodes[0].get("params") or {}).get("beam_width", blueprint_dict.get("gr_beam_width", 16)))) if gr_nodes else 16
        sat_diag = (
            f"GR-OneRec ({gr_reps} GPU, beam={gr_bw}) caps throughput (~{max(max_qps, 6.0 * max(gr_reps, 1)):.1f} QPS ceiling): "
            f"above this ceiling, completed Goodput plateaus/drops while queue latency rises linearly. "
            f"Fix: add GR replicas, lower beam width (8/4), set GR traffic_fraction < 100%, add Soft Timeout, or place GR on faster GPUs (RTX 4090 / A100)."
        )
    elif max_qps <= 0.0:
        sat_diag = (
            f"Even minimum probed load ({ordered[0][1][0]['offered_qps']:.1f} QPS, p99={ordered[0][1][0]['p99_ms']:.1f} ms) "
            f"exceeded SLA ({sla_target_ms:.0f} ms) — single-request compute latency already exceeds SLA target."
        )

    return {
        "is_pure_recsys": is_pure,
        "schedulable": True,
        "is_physically_feasible": True,
        "sla_target_ms": sla_target_ms,
        "max_sustainable_qps": round(max_qps, 2),
        "max_lc_qps": round(max_lc, 2),
        "max_feed_qps": round(max_feed, 2),
        "current_offered_qps": pt_1["offered_qps"],
        "meets_sla_at_current": bool(pt_1["meets_sla"]),
        "hourly_cost_usd": round(hourly_cost, 2),
        "cost_per_1k_at_max_usd": round(cost_1k, 4),
        "load_curve": load_curve,
        "curve_events": curve_events,
        "bottleneck_ranking": bns,
        "node_telemetry": knee_sim.get("node_telemetry", {}),
        "physical_nodes": knee_sim["resources_4d"].get("physical_nodes", []),
        "resource_shortfalls": knee_sim["resources_4d"].get("resource_shortfalls", []),
        "probe_ceiling_reached": probe_ceiling_reached,
        "saturation_diagnosis": sat_diag,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# ── 2. Bottleneck-Driven Custom-DAG Right-Sizing (`POST /api/right_size`) ─────

def _sync_bp_and_node_param(bp: Dict[str, Any], node_id: str, key: str, value: Any) -> None:
    """Update a parameter on a specific DAG node and keep legacy top-level blueprint fields synced."""
    nodes = bp.get("dag_nodes") or []
    target_node = next((n for n in nodes if n["id"] == node_id), None)
    if target_node is not None:
        params = dict(target_node.get("params") or {})
        params[key] = value
        target_node["params"] = params

    # Keep canonical legacy fields synced when modifying canonical IDs
    if node_id == "small_llm_pool":
        if key == "num_replicas":
            bp["num_llm_replicas"] = int(value)
        elif key == "kv_policy":
            bp["kv_policy"] = str(value)
    elif node_id == "dlrm_ranker":
        if key == "dp_replicas":
            bp["num_dlrm_replicas"] = int(value)
            bp["dlrm_v2"]["dp_replicas"] = int(value)
        elif key in bp.get("dlrm_v2", {}):
            bp["dlrm_v2"][key] = value
    elif node_id == "ann_search":
        if key == "replica_groups":
            bp["num_ann_replicas"] = int(value)
            bp["ann_v2"]["replica_groups"] = int(value)
        elif key in bp.get("ann_v2", {}):
            bp["ann_v2"][key] = value
    elif node_id == "gr_onerec":
        if key == "num_replicas":
            bp["num_gr_replicas"] = int(value)
            bp["gr_enabled"] = int(value) > 0
        elif key == "beam_width":
            bp["gr_beam_width"] = int(value)
    elif node_id == "feature_store" and key in bp.get("feature_store", {}):
        bp["feature_store"][key] = value
    elif node_id == "coarse_ranker" and key in bp.get("coarse_ranker", {}):
        bp["coarse_ranker"][key] = value
    elif node_id == "second_stage_reranker" and key in bp.get("second_stage_reranker", {}):
        bp["second_stage_reranker"][key] = value
    elif target_node is not None and target_node.get("kind") == "custom_stage":
        for cs in bp.get("custom_stages") or []:
            if cs.get("stage_id") == node_id and key in cs:
                cs[key] = value


def _get_node_param(bp: Dict[str, Any], node_id: str, key: str, default: Any) -> Any:
    nodes = bp.get("dag_nodes") or []
    target_node = next((n for n in nodes if n["id"] == node_id), None)
    if target_node is not None:
        params = target_node.get("params") or {}
        if key in params and params[key] is not None:
            return params[key]
    if node_id == "small_llm_pool" and key == "num_replicas":
        return bp.get("num_llm_replicas", default)
    if node_id == "dlrm_ranker":
        if key == "dp_replicas":
            return bp.get("dlrm_v2", {}).get("dp_replicas") or bp.get("num_dlrm_replicas", default)
        return bp.get("dlrm_v2", {}).get(key, default)
    if node_id == "ann_search":
        if key == "replica_groups":
            return bp.get("ann_v2", {}).get("replica_groups") or bp.get("num_ann_replicas", default)
        return bp.get("ann_v2", {}).get(key, default)
    if node_id == "gr_onerec":
        if key == "num_replicas":
            return bp.get("num_gr_replicas", default)
        if key == "beam_width":
            return bp.get("gr_beam_width", default)
    return default


def _ensure_fixed_fleet_fits(
    bp: Dict[str, Any],
    sim: Dict[str, Any],
    max_gpu_nodes: int,
    max_cpu_nodes: int,
) -> Optional[str]:
    """If fixed_fleet has GPU deficit or Host DRAM/CPU OOM, increment physical nodes within caps."""
    r4 = sim["resources_4d"]
    hw = bp["hardware"]
    gpn = max(1, int(hw.get("gpus_per_node", 4)))
    cur_gpu_nodes = int(r4["cluster_footprint"]["num_gpu_nodes"])
    cur_cpu_nodes = int(r4["cluster_footprint"]["num_cpu_nodes"])

    # Ensure explicit fixed_fleet fields exist
    hw["fleet_mode"] = "fixed_fleet"
    if hw.get("num_gpu_nodes") is None:
        hw["num_gpu_nodes"] = cur_gpu_nodes

    req_gpus = int(r4["cluster_footprint"]["total_gpus"])
    needed_gpu_nodes = math.ceil(req_gpus / gpn) if req_gpus > 0 else 0
    if needed_gpu_nodes > int(hw["num_gpu_nodes"]):
        new_gn = min(max_gpu_nodes, needed_gpu_nodes)
        if new_gn > int(hw["num_gpu_nodes"]):
            delta = new_gn - int(hw["num_gpu_nodes"])
            hw["num_gpu_nodes"] = new_gn
            return f"Provisioned +{delta} GPU Node(s) ({cur_gpu_nodes} -> {new_gn}) to fit {req_gpus} GPUs ({gpn}/node)"

    if r4.get("gpu_host_dram_oom", False) and int(hw["num_gpu_nodes"]) < max_gpu_nodes:
        hw["num_gpu_nodes"] = int(hw["num_gpu_nodes"]) + 1
        return f"Provisioned +1 GPU Node ({cur_gpu_nodes} -> {hw['num_gpu_nodes']}) to resolve GPU-Node Host DRAM OOM"

    if (r4.get("cpu_host_dram_oom", False) or float(r4.get("cpu_node_cpu_oversub_ratio", 0.0)) > 1.0) and cur_cpu_nodes < max_cpu_nodes:
        hw["num_cpu_nodes"] = cur_cpu_nodes + 1
        bp["cpu_nodes"] = hw["num_cpu_nodes"]
        return f"Provisioned +1 CPU Node ({cur_cpu_nodes} -> {hw['num_cpu_nodes']}) to relieve CPU-Node RAM/Core pressure"

    if float(r4.get("gpu_node_cpu_oversub_ratio", 0.0)) > 1.0:
        if cur_cpu_nodes < max_cpu_nodes:
            hw["num_cpu_nodes"] = cur_cpu_nodes + 1
            bp["cpu_nodes"] = hw["num_cpu_nodes"]
            return f"Provisioned +1 CPU Node ({cur_cpu_nodes} -> {hw['num_cpu_nodes']}) to offload GPU-node CPU contention"
        if int(hw["num_gpu_nodes"]) < max_gpu_nodes:
            hw["num_gpu_nodes"] = int(hw["num_gpu_nodes"]) + 1
            return f"Provisioned +1 GPU Node ({cur_gpu_nodes} -> {hw['num_gpu_nodes']}) for host CPU headroom"

    return None


def _build_bom_diff(before_bp: Dict[str, Any], after_bp: Dict[str, Any], before_sim: Dict[str, Any], after_sim: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    bfp = before_sim["resources_4d"]["cluster_footprint"]
    afp = after_sim["resources_4d"]["cluster_footprint"]
    gpn = int(after_bp["hardware"].get("gpus_per_node", 4))
    gpu_type = after_bp.get("gpu_type", "V100S-32GB")
    node_diffs = [
        {
            "resource": f"GPU Nodes ({gpn}× {gpu_type})",
            "before": int(bfp["num_gpu_nodes"]),
            "after": int(afp["num_gpu_nodes"]),
            "delta": int(afp["num_gpu_nodes"]) - int(bfp["num_gpu_nodes"]),
            "note": f"{afp['total_gpus']} used / {afp.get('provisioned_gpus', afp['num_gpu_nodes']*gpn)} provisioned GPUs",
        },
        {
            "resource": f"CPU Nodes ({after_bp['hardware'].get('cpu_node_cores', 64)}c / {int(after_bp['hardware'].get('cpu_node_ram_gb', 256))}G)",
            "before": int(bfp["num_cpu_nodes"]),
            "after": int(afp["num_cpu_nodes"]),
            "delta": int(afp["num_cpu_nodes"]) - int(bfp["num_cpu_nodes"]),
            "note": "Colocated on GPU nodes" if int(afp["num_cpu_nodes"]) == 0 else f"Total CPU Pool: {afp['cpu_node_total_cpus']}c / {afp['cpu_node_total_dram_gb']:.0f}G",
        },
    ]

    if float(after_bp["hardware"].get("gpu_node_nic_gbps", 20.0)) != float(before_bp["hardware"].get("gpu_node_nic_gbps", 20.0)):
        node_diffs.append(
            {
                "resource": "Cluster NIC Speed (Gbps)",
                "before": float(before_bp["hardware"].get("gpu_node_nic_gbps", 20.0)),
                "after": float(after_bp["hardware"].get("gpu_node_nic_gbps", 20.0)),
                "delta": float(after_bp["hardware"].get("gpu_node_nic_gbps", 20.0)) - float(before_bp["hardware"].get("gpu_node_nic_gbps", 20.0)),
                "note": "Upgraded inter-node NIC bandwidth",
            }
        )

    b_tel = before_sim["node_telemetry"]
    a_tel = after_sim["node_telemetry"]
    b_nodes = {n["id"]: n for n in (before_bp.get("dag_nodes") or [])}
    a_nodes = {n["id"]: n for n in (after_bp.get("dag_nodes") or [])}

    component_diffs: List[Dict[str, Any]] = []
    for cid, an in a_nodes.items():
        if not an.get("enabled", True):
            continue
        bn = b_nodes.get(cid, {})
        bp_p = bn.get("params") or {}
        ap_p = an.get("params") or {}
        changes: List[str] = []

        if cid == "control_plane" and before_bp.get("orchestrator_protocol") != after_bp.get("orchestrator_protocol"):
            changes.append(f"protocol: {before_bp.get('orchestrator_protocol')} → {after_bp.get('orchestrator_protocol')}")
        if cid == "small_llm_pool" and before_bp.get("early_exit_turn_cap") != after_bp.get("early_exit_turn_cap"):
            changes.append(f"early_exit: {before_bp.get('early_exit_turn_cap')} → {after_bp.get('early_exit_turn_cap')}")

        keys_to_check = [
            "num_replicas", "dp_replicas", "mp_shards", "emb_placement",
            "hbm_cache_gb", "hbm_cache_hit_rate", "replica_groups", "index_shards",
            "cpu_cores_per_shard", "cpu_cores", "gpu_replicas", "beam_width", "kv_policy",
        ]
        for k in keys_to_check:
            bv = _get_node_param(before_bp, cid, k, bp_p.get(k))
            av = _get_node_param(after_bp, cid, k, ap_p.get(k))
            if bv != av and av is not None:
                changes.append(f"{k}: {bv} → {av}")

        bt = b_tel.get(cid, {})
        at = a_tel.get(cid, {})
        g_delta = int(at.get("gpus", 0)) - int(bt.get("gpus", 0))
        c_delta = int(at.get("cpu_cores", 0)) - int(bt.get("cpu_cores", 0))
        r_delta = round(float(at.get("dram_gb", 0.0)) - float(bt.get("dram_gb", 0.0)), 1)

        if changes or g_delta != 0 or c_delta != 0 or abs(r_delta) >= 0.5:
            pnodes = at.get("physical_nodes") or []
            component_diffs.append(
                {
                    "component_id": cid,
                    "label": an.get("label", cid),
                    "kind": an.get("kind", cid),
                    "changes": changes or ["re-balanced placement"],
                    "gpu_delta": g_delta,
                    "cpu_delta": c_delta,
                    "ram_gb_delta": r_delta,
                    "placed_on": pnodes,
                }
            )

    return node_diffs, component_diffs


def run_right_size(
    blueprint_dict: Dict[str, Any],
    workload_dict: Dict[str, Any],
    run_sim_fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
    target_lc_qps: float,
    target_feed_qps: float,
    sla_lc_e2e_p99_ms: float,
    sla_lc_ttft_p99_ms: float = 500.0,
    sla_feed_e2e_p99_ms: float = 100.0,
    max_gpu_nodes: int = 16,
    max_cpu_nodes: int = 16,
    max_hourly_usd: Optional[float] = None,
    max_steps: int = 8,
) -> Dict[str, Any]:
    """Bottleneck-driven iterative right-sizing for ANY custom DAG."""
    t0 = time.perf_counter()
    before_bp = copy.deepcopy(blueprint_dict)
    cur_bp = copy.deepcopy(blueprint_dict)

    # Lock to fixed_fleet so node counts are explicitly tracked and reported in BOM!
    cur_hw = cur_bp["hardware"]
    cur_hw["fleet_mode"] = "fixed_fleet"
    if cur_hw.get("num_gpu_nodes") is None:
        # Infer starting GPU nodes from current DAG
        init_sim_tmp = run_sim_fn(before_bp, {**workload_dict, "duration_seconds": 6.0, "warmup_seconds": 1.0, "custom_trace_content": None})
        cur_hw["num_gpu_nodes"] = int(init_sim_tmp["resources_4d"]["cluster_footprint"]["num_gpu_nodes"])
        before_bp["hardware"]["fleet_mode"] = "fixed_fleet"
        before_bp["hardware"]["num_gpu_nodes"] = cur_hw["num_gpu_nodes"]

    dag_nodes = cur_bp.get("dag_nodes") or []
    has_llm = any(n.get("kind") == "small_llm_pool" and n.get("enabled", True) for n in dag_nodes)

    wl_target = copy.deepcopy(workload_dict)
    wl_target["custom_trace_content"] = None
    wl_target["custom_trace_name"] = None
    wl_target["lc_qps"] = float(target_lc_qps)
    wl_target["feed_qps"] = float(target_feed_qps) if has_llm else 0.0
    wl_target["sla_lc_e2e_p99_ms"] = float(sla_lc_e2e_p99_ms)
    wl_target["sla_lc_ttft_p99_ms"] = float(sla_lc_ttft_p99_ms)
    wl_target["sla_feed_e2e_p99_ms"] = float(sla_lc_e2e_p99_ms if not has_llm else sla_feed_e2e_p99_ms)
    wl_target["duration_seconds"] = 10.0
    wl_target["warmup_seconds"] = 2.0

    before_sim = run_sim_fn(before_bp, wl_target)
    cur_sim = before_sim
    step_log: List[Dict[str, Any]] = []

    def _is_converged(sim: Dict[str, Any]) -> bool:
        k = sim["kpis"]
        r4 = sim["resources_4d"]
        return bool(
            k["meets_all_sla"]
            and r4.get("schedulable", True)
            and r4.get("is_physically_feasible", True)
        )

    for step in range(1, max_steps + 1):
        if _is_converged(cur_sim):
            break

        if max_hourly_usd is not None and float(cur_sim["kpis"]["hourly_cost_usd"]) >= float(max_hourly_usd):
            step_log.append({"step": step, "bottleneck": "Budget Cap", "action": f"Reached max_hourly_usd (${max_hourly_usd:.2f}/hr). Stopped."})
            break

        # 1) Resolve physical unschedulability first
        fleet_msg = _ensure_fixed_fleet_fits(cur_bp, cur_sim, max_gpu_nodes=max_gpu_nodes, max_cpu_nodes=max_cpu_nodes)
        if fleet_msg is not None:
            step_log.append({"step": step, "bottleneck": "Physical Fleet Capacity", "action": fleet_msg})
            cur_sim = run_sim_fn(cur_bp, wl_target)
            continue

        # 2) Identify #1 runtime / resource bottleneck and apply minimal surgical fix
        bns = analyze_bottlenecks(cur_sim, top_k=3)
        if not bns:
            break
        top_bn = bns[0]
        cid = top_bn["component_id"]
        kind = top_bn["component_kind"]
        dim = top_bn["dimension"]
        action_taken: Optional[str] = None

        if dim == "Control-Plane Protocol":
            cur_bp["orchestrator_protocol"] = "grpc"
            action_taken = "Switched control_plane protocol HTTP+JSON → gRPC+Protobuf"
        elif dim == "Inter-Node NIC":
            cur_nic = float(cur_bp["hardware"].get("gpu_node_nic_gbps", 20.0))
            next_nic = 100.0 if cur_nic < 100.0 else 200.0
            if next_nic > cur_nic:
                cur_bp["hardware"]["gpu_node_nic_gbps"] = next_nic
                cur_bp["hardware"]["cpu_node_nic_gbps"] = next_nic
                action_taken = f"Upgraded Cluster NIC {cur_nic:.0f}G → {next_nic:.0f}G"
        elif kind == "small_llm_pool":
            if dim == "GPU HBM" and _get_node_param(cur_bp, cid, "kv_policy", cur_bp.get("kv_policy")) != "dram_offload":
                _sync_bp_and_node_param(cur_bp, cid, "kv_policy", "dram_offload")
                action_taken = f"{cid}: switched KV policy → dram_offload to eliminate HBM evictions"
            else:
                cur_r = int(_get_node_param(cur_bp, cid, "num_replicas", cur_bp.get("num_llm_replicas", 2)))
                gpn = int(cur_bp["hardware"].get("gpus_per_node", 4))
                # Step by +2 if far below SLA, else +1
                deficit_ratio = float(cur_sim["kpis"]["lc_e2e_p99_ms"]) / max(1.0, sla_lc_e2e_p99_ms)
                inc = 2 if deficit_ratio > 1.8 else 1
                new_r = min(max_gpu_nodes * gpn, cur_r + inc)
                if new_r > cur_r:
                    _sync_bp_and_node_param(cur_bp, cid, "num_replicas", new_r)
                    action_taken = f"{cid}: scaled LLM GPU replicas {cur_r} → {new_r} (+{new_r - cur_r} GPUs)"
        elif kind == "dlrm_ranker":
            emb_gb = float(_get_node_param(cur_bp, cid, "emb_table_gb", 32.0))
            cur_pl = str(_get_node_param(cur_bp, cid, "emb_placement", "gpu_hbm"))
            cur_cache = float(_get_node_param(cur_bp, cid, "hbm_cache_gb", 0.0))
            cur_s = int(_get_node_param(cur_bp, cid, "mp_shards", 1))
            cur_r = int(_get_node_param(cur_bp, cid, "dp_replicas", 2))
            if dim in ("GPU HBM", "Host DRAM / PCIe") and cur_cache <= 0.0 and (cur_pl != "gpu_hbm" or emb_gb > float(cur_bp["hardware"].get("gpu_hbm_gb", 32.0)) * 2.0):
                _sync_bp_and_node_param(cur_bp, cid, "emb_placement", "host_dram")
                _sync_bp_and_node_param(cur_bp, cid, "hbm_cache_gb", 16.0)
                _sync_bp_and_node_param(cur_bp, cid, "hbm_cache_hit_rate", 0.90)
                action_taken = f"{cid}: enabled Hybrid HBM Hot Cache (16GB @ 90% hit) to cut Host-DRAM/PCIe latency"
            elif dim == "GPU HBM":
                usable = max(1.0, float(cur_bp["hardware"].get("gpu_hbm_gb", 32.0)) - 2.5)
                need_s = max(cur_s * 2, math.ceil(emb_gb / usable))
                _sync_bp_and_node_param(cur_bp, cid, "mp_shards", min(16, need_s))
                action_taken = f"{cid}: increased mp_shards {cur_s} → {min(16, need_s)} to fit {emb_gb:.0f}G table in HBM"
            else:
                new_r = min(16, cur_r + 1)
                _sync_bp_and_node_param(cur_bp, cid, "dp_replicas", new_r)
                action_taken = f"{cid}: scaled dp_replicas {cur_r} → {new_r} (+{cur_s} GPUs)"
        elif kind == "gr_onerec":
            cur_r = int(_get_node_param(cur_bp, cid, "num_replicas", 2))
            _sync_bp_and_node_param(cur_bp, cid, "num_replicas", min(24, cur_r + 1))
            action_taken = f"{cid}: scaled GR-OneRec GPU replicas {cur_r} → {min(24, cur_r + 1)}"
        elif kind == "ann_search":
            cur_r = int(_get_node_param(cur_bp, cid, "replica_groups", 2))
            cur_s = int(_get_node_param(cur_bp, cid, "index_shards", 1))
            cur_c = int(_get_node_param(cur_bp, cid, "cpu_cores_per_shard", 8))
            if dim == "ANN Shard Tail" and cur_s > 2:
                new_s = max(2, cur_s // 2)
                _sync_bp_and_node_param(cur_bp, cid, "index_shards", new_s)
                action_taken = f"{cid}: reduced index_shards {cur_s} → {new_s} to suppress Scatter-Gather tail"
            elif cur_c < 16:
                new_c = min(16, cur_c + 4)
                _sync_bp_and_node_param(cur_bp, cid, "cpu_cores_per_shard", new_c)
                action_taken = f"{cid}: increased cpu_cores_per_shard {cur_c} → {new_c}"
            else:
                new_r = min(16, cur_r + 1)
                _sync_bp_and_node_param(cur_bp, cid, "replica_groups", new_r)
                action_taken = f"{cid}: scaled ANN replica_groups {cur_r} → {new_r}"
        elif kind in ("feature_store", "coarse_ranker", "second_stage_reranker", "custom_stage"):
            dev = str(_get_node_param(cur_bp, cid, "device", "gpu" if kind == "second_stage_reranker" else "cpu"))
            if kind in ("coarse_ranker", "second_stage_reranker") and dev == "gpu":
                cur_g = int(_get_node_param(cur_bp, cid, "gpu_replicas", 1))
                _sync_bp_and_node_param(cur_bp, cid, "gpu_replicas", min(8, cur_g + 1))
                action_taken = f"{cid}: scaled GPU replicas {cur_g} → {min(8, cur_g + 1)}"
            else:
                cur_c = int(_get_node_param(cur_bp, cid, "cpu_cores", 8))
                new_c = min(64, cur_c + 8)
                _sync_bp_and_node_param(cur_bp, cid, "cpu_cores", new_c)
                action_taken = f"{cid}: scaled CPU cores {cur_c} → {new_c}"
        elif dim == "Host DRAM" and int(cur_bp["hardware"]["num_gpu_nodes"]) < max_gpu_nodes:
            cur_bp["hardware"]["num_gpu_nodes"] = int(cur_bp["hardware"]["num_gpu_nodes"]) + 1
            action_taken = f"Added +1 GPU Node for Host DRAM headroom"

        if not action_taken:
            # Fallback: scale primary compute pool
            if has_llm:
                llm_n = next(n for n in dag_nodes if n.get("kind") == "small_llm_pool" and n.get("enabled", True))
                cur_r = int(_get_node_param(cur_bp, llm_n["id"], "num_replicas", cur_bp.get("num_llm_replicas", 2)))
                _sync_bp_and_node_param(cur_bp, llm_n["id"], "num_replicas", cur_r + 1)
                action_taken = f"{llm_n['id']}: scaled LLM replicas {cur_r} → {cur_r + 1}"
            else:
                dlrm_n = next((n for n in dag_nodes if n.get("kind") == "dlrm_ranker" and n.get("enabled", True)), None)
                if dlrm_n:
                    cur_r = int(_get_node_param(cur_bp, dlrm_n["id"], "dp_replicas", 2))
                    _sync_bp_and_node_param(cur_bp, dlrm_n["id"], "dp_replicas", cur_r + 1)
                    action_taken = f"{dlrm_n['id']}: scaled DLRM dp_replicas {cur_r} → {cur_r + 1}"
                else:
                    break

        # Auto-expand fixed fleet GPU/CPU nodes immediately if component scaling exceeded current fleet!
        cur_sim = run_sim_fn(cur_bp, wl_target)
        fleet_followup = _ensure_fixed_fleet_fits(cur_bp, cur_sim, max_gpu_nodes=max_gpu_nodes, max_cpu_nodes=max_cpu_nodes)
        if fleet_followup:
            action_taken = f"{action_taken}; {fleet_followup}"
            cur_sim = run_sim_fn(cur_bp, wl_target)

        step_log.append(
            {
                "step": step,
                "bottleneck": f"{top_bn['component_label']} ({top_bn['dimension']} @ {top_bn['utilization_pct']:.0f}%)",
                "action": action_taken,
                "resulting_p99_ms": round(float(cur_sim["kpis"]["lc_e2e_p99_ms"]), 1),
                "resulting_hourly_usd": round(float(cur_sim["kpis"]["hourly_cost_usd"]), 2),
                "meets_sla": _is_converged(cur_sim),
            }
        )

    node_diffs, component_diffs = _build_bom_diff(before_bp, cur_bp, before_sim, cur_sim)
    bk, ak = before_sim["kpis"], cur_sim["kpis"]

    return {
        "converged": _is_converged(cur_sim),
        "is_pure_recsys": not has_llm,
        "target_lc_qps": float(target_lc_qps),
        "target_feed_qps": float(target_feed_qps) if has_llm else 0.0,
        "sla_target_ms": float(sla_lc_e2e_p99_ms),
        "node_diffs": node_diffs,
        "component_diffs": component_diffs,
        "before_metrics": {
            "goodput_qps": round(float(bk["lc_goodput_qps"]), 2),
            "p99_ms": round(float(bk["lc_e2e_p99_ms"]), 2),
            "hourly_cost_usd": round(float(bk["hourly_cost_usd"]), 2),
            "cost_per_1k_usd": round(float(bk["cost_per_1k_lc_usd"]), 4),
            "meets_sla": _is_converged(before_sim),
            "schedulable": bool(before_sim["resources_4d"].get("schedulable", True)),
        },
        "after_metrics": {
            "goodput_qps": round(float(ak["lc_goodput_qps"]), 2),
            "p99_ms": round(float(ak["lc_e2e_p99_ms"]), 2),
            "hourly_cost_usd": round(float(ak["hourly_cost_usd"]), 2),
            "cost_per_1k_usd": round(float(ak["cost_per_1k_lc_usd"]), 4),
            "meets_sla": _is_converged(cur_sim),
            "schedulable": bool(cur_sim["resources_4d"].get("schedulable", True)),
        },
        "step_log": step_log,
        "remaining_bottlenecks": analyze_bottlenecks(cur_sim, top_k=3),
        "physical_nodes": cur_sim["resources_4d"].get("physical_nodes", []),
        "recommended_blueprint": cur_bp,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
