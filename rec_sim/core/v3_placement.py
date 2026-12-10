"""v3.1 Physical-Node-First 4D Bin-Packing, Fixed Fleet & Colocation Engine.

Explicitly maps every typed service instance (`small_llm_pool`, `dlrm_ranker`,
`gr_onerec`, `ann_search`, `feature_store`, `coarse_ranker`, `second_stage_reranker`,
`custom_stage`, `control_plane`, `feed_cache`) onto physical hosts
(`gpu_node_0..N-1`, `cpu_node_0..M-1`).

Supports:
  - `fleet_mode == "fixed_fleet"` (strict capacity enforcement — never silently adds nodes;
    returns `schedulable=False` + structured `resource_shortfalls` when components exceed fleet)
  - `fleet_mode == "auto_provision"` (legacy/auto-scaling mode for backward compatibility)
  - `num_gpu_nodes >= 0` (0 = pure CPU cluster) and `num_cpu_nodes >= 0` (0 = colocate CPU
    services directly onto GPU nodes' idle CPU cores & Host DRAM!)
  - Strict `gpus_per_node` single-replica constraint & cross-node sharding (`mp_shards > gpus_per_node`)
  - Explicit 4D resource quotas (`gpus`, `cpu_cores_per_replica`, `host_dram_gb_per_replica`)
    on ALL GPU and CPU components
  - Pure-CPU scheduling target: `auto` (prefers idle GPU-node CPU/DRAM), `gpu_pool`/`gpu_nodes`,
    `cpu_pool`/`cpu_nodes`, or explicit host pin `gpu_node_k` / `cpu_node_k`
  - Single-node local HBM OOM, local Host DRAM OOM, local CPU oversubscription, and local PCIe contention
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from rec_sim.core.v2_resources import (
    INTERCONNECT_BW_GBPS,
    ANNV2Spec,
    ClusterHardwareConfig,
    CoarseRankerSpec,
    CustomStageSpec,
    DLRMV2Spec,
    FeatureStoreSpec,
    GRInstanceSpec,
    PhysicalNodeReport,
    ResourceAccountingReport,
    SecondStageRerankerSpec,
    SmallLLMInstanceSpec,
)


def _parse_node_index(node_id: Optional[str], prefix: str) -> Optional[int]:
    if not node_id or not isinstance(node_id, str):
        return None
    if node_id.startswith(prefix):
        tail = node_id[len(prefix) :]
        if tail.isdigit():
            return int(tail)
    return None


def _normalize_target_pool(node_group: Optional[str]) -> str:
    ng = str(node_group or "cpu_pool").strip().lower()
    if ng in ("gpu_pool", "gpu_nodes", "gpu"):
        return "gpu_nodes"
    if ng in ("cpu_pool", "cpu_nodes", "cpu"):
        return "cpu_nodes"
    if ng == "auto":
        return "auto"
    return "cpu_nodes"


def audit_4d_resources_v3(
    hw: ClusterHardwareConfig,
    llm_instances: Dict[str, SmallLLMInstanceSpec],
    gr_instances: Dict[str, GRInstanceSpec],
    dlrm_instances: Dict[str, DLRMV2Spec],
    ann_instances: Dict[str, ANNV2Spec],
    fs_instances: Dict[str, FeatureStoreSpec],
    coarse_instances: Dict[str, CoarseRankerSpec],
    reranker_instances: Dict[str, SecondStageRerankerSpec],
    custom_stages: Dict[str, CustomStageSpec],
    orch_cpu_cores: int = 8,
    orch_physical_node_id: Optional[str] = None,
    orch_node_group: str = "cpu_pool",
    feed_cache_enabled: bool = True,
    feed_cache_requested_users: int = 100_000,
    feed_cache_ram_gb: float = 16.0,
    feed_cache_physical_node_id: Optional[str] = None,
    feed_cache_node_group: str = "cpu_pool",
) -> ResourceAccountingReport:
    """Enforce per-physical-node GPU, HBM, Host DRAM, CPU core, and PCIe aggregate BW constraints."""
    alerts: List[Dict[str, str]] = []
    shortfalls: List[Dict[str, Any]] = []
    cross_node_sharded: List[str] = []
    usable_dlrm_hbm_gb = max(1.0, float(hw.gpu_hbm_gb) - 2.5)
    gpn = max(1, int(hw.gpus_per_node))
    is_fixed = hw.fleet_mode == "fixed_fleet" and hw.num_gpu_nodes is not None

    # 1. Per-instance GPU allocation, single-replica gpus_per_node check, and DLRM HBM OOM audit
    gpu_alloc: Dict[str, int] = {}
    dlrm_eff_placements: Dict[str, str] = {}
    dlrm_oom_ids: List[str] = []
    single_replica_gpu_violation = False

    for lid, lspec in llm_instances.items():
        if lspec.num_replicas > 0:
            gpr = max(1, int(getattr(lspec, "gpus_per_replica", 1)))
            if gpr > gpn:
                single_replica_gpu_violation = True
                shortfalls.append(
                    {
                        "type": "single_replica_gpu_limit",
                        "node_id": lid,
                        "component_id": lid,
                        "deficit": gpr - gpn,
                        "message": f"{lid} requests {gpr} GPUs/replica > gpus_per_node ({gpn}).",
                    }
                )
                alerts.append(
                    {
                        "severity": "critical",
                        "node": lid,
                        "title": f"Single-Replica GPU Limit Exceeded on {lid} ({gpr} > {gpn} GPUs/node)",
                        "detail": f"Unsharded single LLM replica requires {gpr} GPUs, exceeding physical gpus_per_node={gpn}.",
                        "action": f"Increase gpus_per_node >= {gpr} or reduce gpus_per_replica.",
                    }
                )
            mix = getattr(lspec, "gpu_mix", None) or {}
            eff_reps = sum(int(v) for v in mix.values() if int(v) > 0) or int(lspec.num_replicas)
            gpu_alloc[lid] = eff_reps * gpr
            est_w = 14.24 if "7b" in lspec.model_name.lower() else 5.79
            if float(hw.gpu_hbm_gb) * 0.92 < (est_w + 1.45):
                shortfalls.append(
                    {
                        "type": "gpu_hbm_oom",
                        "node_id": lid,
                        "component_id": lid,
                        "deficit_gb": round((est_w + 1.45) - float(hw.gpu_hbm_gb) * 0.92, 1),
                        "message": f"{lid} ({lspec.model_name}) needs {est_w + 1.45:.1f} GB HBM > {hw.gpu_hbm_gb:.0f} GB.",
                    }
                )
                alerts.append(
                    {
                        "severity": "critical",
                        "node": lid,
                        "title": f"LLM GPU HBM OOM on {lid} ({est_w + 1.45:.1f} GB needed > {hw.gpu_hbm_gb:.0f} GB)",
                        "detail": f"{lspec.model_name} FP16 weights + activations exceed configured GPU HBM ({hw.gpu_hbm_gb:.0f} GB).",
                        "action": "Increase GPU HBM in Cluster HW settings or switch to Qwen2.5-3B.",
                    }
                )

    for gid, gspec in gr_instances.items():
        if gspec.enabled and gspec.num_replicas > 0:
            gpr = max(1, int(getattr(gspec, "gpus_per_replica", 1)))
            if gpr > gpn:
                single_replica_gpu_violation = True
                shortfalls.append(
                    {
                        "type": "single_replica_gpu_limit",
                        "node_id": gid,
                        "component_id": gid,
                        "deficit": gpr - gpn,
                        "message": f"{gid} requests {gpr} GPUs/replica > gpus_per_node ({gpn}).",
                    }
                )
            mix = getattr(gspec, "gpu_mix", None) or {}
            eff_reps = sum(int(v) for v in mix.values() if int(v) > 0) or int(gspec.num_replicas)
            gpu_alloc[gid] = eff_reps * gpr

    for did, dspec in dlrm_instances.items():
        gpu_alloc[did] = dspec.total_gpus
        if int(dspec.mp_shards) > gpn:
            cross_node_sharded.append(did)
            alerts.append(
                {
                    "severity": "info",
                    "node": did,
                    "title": f"Cross-Node Sharded DLRM on {did} (S={dspec.mp_shards} > {gpn} GPUs/node)",
                    "detail": (
                        f"Sharding degree S={dspec.mp_shards} spans {math.ceil(dspec.mp_shards / gpn)} physical GPU nodes; "
                        f"embedding All-to-All executes over inter-node {hw.gpu_node_nic_gbps:.0f} Gbps NIC."
                    ),
                    "action": "Use high-speed NIC (>=100G) or increase gpus_per_node to keep All-to-All intra-node.",
                }
            )
        eff_pl = dspec.emb_placement
        if dspec.emb_placement == "gpu_hbm" and dspec.emb_gb_per_shard > usable_dlrm_hbm_gb:
            dlrm_oom_ids.append(did)
            eff_pl = "host_dram"
            shortfalls.append(
                {
                    "type": "gpu_hbm_oom",
                    "node_id": did,
                    "component_id": did,
                    "deficit_gb": round(dspec.emb_gb_per_shard - usable_dlrm_hbm_gb, 1),
                    "message": (
                        f"{did} emb/shard={dspec.emb_gb_per_shard:.1f} GB > usable HBM {usable_dlrm_hbm_gb:.1f} GB "
                        f"(need mp_shards >= {math.ceil(dspec.emb_table_gb / usable_dlrm_hbm_gb)} or host_dram + HBM cache)."
                    ),
                }
            )
            alerts.append(
                {
                    "severity": "critical",
                    "node": did,
                    "title": f"DLRM GPU HBM OOM on {did} ({dspec.emb_gb_per_shard:.1f} GB/shard > {usable_dlrm_hbm_gb:.1f} GB usable HBM)",
                    "detail": (
                        f"{dspec.emb_table_gb:.0f} GB Embedding table sharded across S={dspec.mp_shards} GPUs exceeds "
                        f"{hw.gpu_hbm_gb:.0f} GB HBM; spilled automatically to Host DRAM (up to 19.5x lookup penalty)."
                    ),
                    "action": f"Increase {did} mp_shards to >= {math.ceil(dspec.emb_table_gb / usable_dlrm_hbm_gb)}, enable Hybrid HBM Cache, or use remote_ps.",
                }
            )
        elif eff_pl in ("host_dram", "remote_ps") and dspec.hbm_cache_gb > usable_dlrm_hbm_gb:
            alerts.append(
                {
                    "severity": "warning",
                    "node": did,
                    "title": f"DLRM HBM Cache Clamped on {did} ({dspec.hbm_cache_gb:.1f}G > {usable_dlrm_hbm_gb:.1f}G usable)",
                    "detail": f"Requested HBM hot-embedding cache exceeds usable HBM on {hw.gpu_hbm_gb:.0f}GB GPU.",
                    "action": f"Keep hbm_cache_gb <= {usable_dlrm_hbm_gb:.1f} GB or increase GPU HBM.",
                }
            )
        dlrm_eff_placements[did] = eff_pl

    for cid, cspec in coarse_instances.items():
        if cspec.enabled and cspec.device == "gpu":
            gpu_alloc[cid] = max(1, int(cspec.gpu_replicas))
    for rid, rspec in reranker_instances.items():
        if rspec.enabled and rspec.device == "gpu":
            gpu_alloc[rid] = max(1, int(rspec.gpu_replicas))

    total_gpus = sum(gpu_alloc.values())

    # 2. Determine physical node counts (STRICT in fixed_fleet; auto-sized in auto_provision)
    max_gpu_pin = -1
    max_cpu_pin = -1
    all_pinned_ids = (
        [s.physical_node_id for s in llm_instances.values()]
        + [s.physical_node_id for s in gr_instances.values()]
        + [s.physical_node_id for s in dlrm_instances.values()]
        + [s.physical_node_id for s in ann_instances.values()]
        + [s.physical_node_id for s in fs_instances.values()]
        + [s.physical_node_id for s in coarse_instances.values()]
        + [s.physical_node_id for s in reranker_instances.values()]
        + [s.physical_node_id for s in custom_stages.values()]
        + [orch_physical_node_id, feed_cache_physical_node_id]
    )
    for pin in all_pinned_ids:
        gi = _parse_node_index(pin, "gpu_node_")
        if gi is not None:
            max_gpu_pin = max(max_gpu_pin, gi)
        ci = _parse_node_index(pin, "cpu_node_")
        if ci is not None:
            max_cpu_pin = max(max_cpu_pin, ci)

    pin_out_of_bounds = False
    if is_fixed:
        fp = hw.compute_cluster_footprint(total_gpus, min_gpu_nodes=0)
        n_gpu_nodes = int(fp["num_gpu_nodes"])
        n_cpu_nodes = int(fp["num_cpu_nodes"])
        if max_gpu_pin >= n_gpu_nodes:
            pin_out_of_bounds = True
            shortfalls.append(
                {
                    "type": "invalid_node_pin",
                    "node_id": f"gpu_node_{max_gpu_pin}",
                    "deficit": max_gpu_pin + 1 - n_gpu_nodes,
                    "message": f"Pinned to gpu_node_{max_gpu_pin}, but fixed fleet only has {n_gpu_nodes} GPU node(s).",
                }
            )
            alerts.append(
                {
                    "severity": "critical",
                    "node": "control_plane",
                    "title": f"Invalid Pin to gpu_node_{max_gpu_pin} (Fleet has {n_gpu_nodes} GPU Nodes)",
                    "detail": f"Fixed fleet mode prohibits auto-provisioning extra hosts.",
                    "action": f"Add +{max_gpu_pin + 1 - n_gpu_nodes} GPU node(s) or re-pin component to existing hosts.",
                }
            )
        if max_cpu_pin >= n_cpu_nodes:
            pin_out_of_bounds = True
            shortfalls.append(
                {
                    "type": "invalid_node_pin",
                    "node_id": f"cpu_node_{max_cpu_pin}",
                    "deficit": max_cpu_pin + 1 - n_cpu_nodes,
                    "message": f"Pinned to cpu_node_{max_cpu_pin}, but fixed fleet only has {n_cpu_nodes} CPU node(s).",
                }
            )
            alerts.append(
                {
                    "severity": "critical",
                    "node": "control_plane",
                    "title": f"Invalid Pin to cpu_node_{max_cpu_pin} (Fleet has {n_cpu_nodes} CPU Nodes)",
                    "detail": f"Fixed fleet mode prohibits auto-provisioning extra CPU hosts.",
                    "action": f"Add +{max_cpu_pin + 1 - n_cpu_nodes} CPU node(s) or colocate onto GPU nodes.",
                }
            )
    else:
        min_gpu_nodes = max_gpu_pin + 1 if max_gpu_pin >= 0 else 0
        fp = hw.compute_cluster_footprint(total_gpus, min_gpu_nodes=min_gpu_nodes)
        n_gpu_nodes = int(fp["num_gpu_nodes"])
        n_cpu_nodes = max(int(fp["num_cpu_nodes"]), max_cpu_pin + 1)
        if n_cpu_nodes > int(fp["num_cpu_nodes"]):
            hw_adj = ClusterHardwareConfig(
                fleet_mode=hw.fleet_mode,
                num_gpu_nodes=hw.num_gpu_nodes,
                gpu_type=hw.gpu_type,
                gpus_per_node=hw.gpus_per_node,
                gpu_hbm_gb=hw.gpu_hbm_gb,
                gpu_node_cpu_cores=hw.gpu_node_cpu_cores,
                gpu_node_host_dram_gb=hw.gpu_node_host_dram_gb,
                pcie_agg_bw_gbps=hw.pcie_agg_bw_gbps,
                intra_node_interconnect=hw.intra_node_interconnect,
                gpu_node_nic_gbps=hw.gpu_node_nic_gbps,
                num_cpu_nodes=n_cpu_nodes,
                cpu_node_cores=hw.cpu_node_cores,
                cpu_node_ram_gb=hw.cpu_node_ram_gb,
                cpu_node_nic_gbps=hw.cpu_node_nic_gbps,
            )
            fp = hw_adj.compute_cluster_footprint(total_gpus, min_gpu_nodes=min_gpu_nodes)
            n_gpu_nodes = int(fp["num_gpu_nodes"])

    # Check fleet-level GPU deficit in fixed_fleet mode (supports heterogeneous GPU node groups!)
    eff_gpu_groups = hw.effective_gpu_groups(total_gpus=total_gpus, min_gpu_nodes=(max_gpu_pin + 1 if not is_fixed and max_gpu_pin >= 0 else 0))
    # In auto_provision mode with no explicit gpu_node_groups, auto-provision nodes matching component-requested GPU types!
    if (not is_fixed) and (not hw.gpu_node_groups) and total_gpus > 0:
        from rec_sim.core.v2_resources import GPU_DEFAULT_HBM_GB, GPU_DEFAULT_INTERCONNECT, GPUNodeGroupSpec

        req_by_gt: Dict[str, int] = {}
        default_gt = str(hw.gpu_type or "V100S-32GB")
        for lid, lspec in llm_instances.items():
            if lspec.gpu_mix:
                for gt, cnt in lspec.gpu_mix.items():
                    if int(cnt) > 0:
                        req_by_gt[str(gt)] = req_by_gt.get(str(gt), 0) + int(cnt) * max(1, int(lspec.gpus_per_replica))
            else:
                gt = str(lspec.gpu_type or default_gt)
                req_by_gt[gt] = req_by_gt.get(gt, 0) + int(lspec.num_replicas) * max(1, int(lspec.gpus_per_replica))
        for gid, gspec in gr_instances.items():
            if not gspec.enabled:
                continue
            if gspec.gpu_mix:
                for gt, cnt in gspec.gpu_mix.items():
                    if int(cnt) > 0:
                        req_by_gt[str(gt)] = req_by_gt.get(str(gt), 0) + int(cnt) * max(1, int(gspec.gpus_per_replica))
            else:
                gt = str(gspec.gpu_type or default_gt)
                req_by_gt[gt] = req_by_gt.get(gt, 0) + int(gspec.num_replicas) * max(1, int(gspec.gpus_per_replica))
        for did, dspec in dlrm_instances.items():
            if dspec.gpu_mix:
                for gt, cnt in dspec.gpu_mix.items():
                    if int(cnt) > 0:
                        req_by_gt[str(gt)] = req_by_gt.get(str(gt), 0) + int(cnt) * max(1, int(dspec.mp_shards))
            else:
                gt = str(dspec.gpu_type or default_gt)
                req_by_gt[gt] = req_by_gt.get(gt, 0) + int(dspec.total_gpus)
        for cid, cspec in coarse_instances.items():
            if cspec.enabled and cspec.device == "gpu":
                req_by_gt[default_gt] = req_by_gt.get(default_gt, 0) + max(1, int(cspec.gpu_replicas))
        for rid, rspec in reranker_instances.items():
            if rspec.enabled and rspec.device == "gpu":
                req_by_gt[default_gt] = req_by_gt.get(default_gt, 0) + max(1, int(rspec.gpu_replicas))

        if req_by_gt and (len(req_by_gt) > 1 or default_gt not in req_by_gt):
            auto_groups: List[GPUNodeGroupSpec] = []
            for gt, g_need in req_by_gt.items():
                n_nd = max(1, math.ceil(g_need / max(1, gpn)))
                auto_groups.append(
                    GPUNodeGroupSpec(
                        group_id=f"auto_{gt.lower().replace('-', '_')}",
                        gpu_type=gt,
                        num_nodes=n_nd,
                        gpus_per_node=gpn,
                        gpu_hbm_gb=float(hw.gpu_hbm_gb if gt == default_gt else GPU_DEFAULT_HBM_GB.get(gt, 32.0)),
                        cpu_cores_per_node=int(hw.gpu_node_cpu_cores),
                        host_dram_gb_per_node=float(hw.gpu_node_host_dram_gb),
                        pcie_agg_bw_gbps=float(hw.pcie_agg_bw_gbps),
                        intra_node_interconnect=str(hw.intra_node_interconnect if gt == default_gt else GPU_DEFAULT_INTERCONNECT.get(gt, "pcie_gen4")),
                        nic_gbps=float(hw.gpu_node_nic_gbps),
                    )
                )
            eff_gpu_groups = auto_groups

    provisioned_gpus = sum(int(g.num_nodes) * int(g.gpus_per_node) for g in eff_gpu_groups)
    n_gpu_nodes = sum(int(g.num_nodes) for g in eff_gpu_groups)
    is_hetero_gpu = len({g.gpu_type for g in eff_gpu_groups}) > 1 or bool(hw.gpu_node_groups)
    fleet_gpu_deficit = max(0, total_gpus - provisioned_gpus) if (is_fixed or bool(hw.gpu_node_groups)) else 0
    if fleet_gpu_deficit > 0:
        extra_gpu_nodes = math.ceil(fleet_gpu_deficit / max(1, gpn))
        shortfalls.append(
            {
                "type": "gpu_deficit",
                "deficit": fleet_gpu_deficit,
                "extra_gpu_nodes_needed": extra_gpu_nodes,
                "message": (
                    f"GPU deficit of {fleet_gpu_deficit} (need {total_gpus} > {provisioned_gpus} provisioned); "
                    f"add at least +{extra_gpu_nodes} GPU Node(s)."
                ),
            }
        )
        alerts.append(
            {
                "severity": "critical",
                "node": "control_plane",
                "title": f"Fixed Fleet GPU Shortfall: Need {total_gpus} GPUs, Have {provisioned_gpus} (Deficit {fleet_gpu_deficit})",
                "detail": (
                    f"Current fixed fleet ({n_gpu_nodes} GPU nodes = {provisioned_gpus} GPUs) "
                    f"cannot fit {total_gpus} requested GPUs."
                ),
                "action": f"Add +{extra_gpu_nodes} GPU Node(s) in Cluster HW, reduce replicas/shards, or switch to Auto-Provision.",
            }
        )

    # 3. Initialize explicit physical host states (homogeneous OR heterogeneous GPU node groups!)
    gpu_nodes: List[Dict[str, Any]] = []
    g_global_idx = 0
    for grp in eff_gpu_groups:
        for _ in range(int(grp.num_nodes)):
            gpu_nodes.append(
                {
                    "node_id": f"gpu_node_{g_global_idx}",
                    "node_type": "gpu",
                    "gpu_type": str(grp.gpu_type),
                    "gpu_hbm_gb": float(grp.gpu_hbm_gb),
                    "group_id": str(grp.group_id),
                    "interconnect": str(grp.intra_node_interconnect),
                    "pcie_agg_bw_gbps": float(grp.pcie_agg_bw_gbps),
                    "gpus_used": 0,
                    "gpus_cap": int(grp.gpus_per_node),
                    "cpu_used": 0,
                    "cpu_cap": int(grp.cpu_cores_per_node),
                    "dram_cap": float(grp.host_dram_gb_per_node),
                    "os_dram": 16.0,
                    "mandatory_dram": 16.0,
                    "kv_req_dram": 0.0,
                    "kv_req_by_llm": {},
                    "pcie_active_gpus": 0,
                    "instances": [],
                    "dram_breakdown": {
                        "os_reserve": 16.0,
                        "dlrm_host_emb": 0.0,
                        "gpu_proc_dram": 0.0,
                        "kv_offload_pool": 0.0,
                        "ann_index": 0.0,
                        "feature_store": 0.0,
                        "remote_ps": 0.0,
                        "coarse_and_rerank": 0.0,
                        "custom_stages": 0.0,
                        "feed_cache": 0.0,
                    },
                }
            )
            g_global_idx += 1
    cpu_nodes: List[Dict[str, Any]] = [
        {
            "node_id": f"cpu_node_{i}",
            "node_type": "cpu",
            "gpus_used": 0,
            "gpus_cap": 0,
            "cpu_used": 0,
            "cpu_cap": int(hw.cpu_node_cores),
            "dram_cap": float(hw.cpu_node_ram_gb),
            "os_dram": 8.0,
            "mandatory_dram": 8.0,
            "kv_req_dram": 0.0,
            "kv_req_by_llm": {},
            "pcie_active_gpus": 0,
            "instances": [],
            "dram_breakdown": {
                "os_reserve": 8.0,
                "ann_index": 0.0,
                "feature_store": 0.0,
                "remote_ps": 0.0,
                "coarse_and_rerank": 0.0,
                "custom_stages": 0.0,
                "feed_cache": 0.0,
            },
        }
        for i in range(n_cpu_nodes)
    ]

    all_hosts: List[Dict[str, Any]] = gpu_nodes + cpu_nodes
    instance_node_map: Dict[str, List[str]] = {}
    instance_gpu_types: Dict[str, List[str]] = {}
    unplaced_instances: List[str] = []

    def _add_dram_bucket(nd: Dict[str, Any], bucket: str, gb: float) -> None:
        if gb <= 0.0:
            return
        nd["dram_breakdown"][bucket] = nd["dram_breakdown"].get(bucket, 0.0) + gb

    def _place_gpu_workload(
        inst_id: str,
        gpus_needed: int,
        cpu_needed: int,
        host_dram_gb: float,
        dram_bucket: str,
        pcie_active: bool,
        pinned_node_id: Optional[str],
        kv_llm_req: Optional[Tuple[int, float]] = None,
        extra_proc_dram_gb: float = 0.0,
        preferred_gpu_type: Optional[str] = None,
        gpu_mix: Optional[Dict[str, int]] = None,
        gpus_per_replica: int = 1,
    ) -> List[str]:
        if gpus_needed <= 0:
            return []
        if n_gpu_nodes == 0:
            unplaced_instances.append(inst_id)
            return []
        assigned: List[str] = []
        rep_gpu_types: List[str] = []
        pin_idx = _parse_node_index(pinned_node_id, "gpu_node_")
        if pin_idx is not None and 0 <= pin_idx < n_gpu_nodes and not gpu_mix:
            nd = gpu_nodes[pin_idx]
            nd["gpus_used"] += gpus_needed
            nd["cpu_used"] += cpu_needed
            nd["mandatory_dram"] += host_dram_gb + extra_proc_dram_gb
            _add_dram_bucket(nd, dram_bucket, host_dram_gb)
            _add_dram_bucket(nd, "gpu_proc_dram", extra_proc_dram_gb)
            if pcie_active:
                nd["pcie_active_gpus"] += gpus_needed
            if kv_llm_req is not None:
                nd["kv_req_dram"] += kv_llm_req[1]
                nd["kv_req_by_llm"][inst_id] = kv_llm_req
            if inst_id not in nd["instances"]:
                nd["instances"].append(inst_id)
            assigned.append(nd["node_id"])
            rep_gpu_types.extend([nd["gpu_type"]] * max(1, gpus_needed // max(1, gpus_per_replica)))
            instance_node_map[inst_id] = assigned
            instance_gpu_types[inst_id] = rep_gpu_types
            return assigned

        # Build list of (target_gpu_type_or_None, gpus_for_slice)
        slices: List[Tuple[Optional[str], int]] = []
        if gpu_mix:
            clean_mix = {str(k): int(v) for k, v in gpu_mix.items() if int(v) > 0}
            if clean_mix:
                for gt, n_rep in clean_mix.items():
                    slices.append((gt, n_rep * max(1, gpus_per_replica)))
        if not slices:
            slices.append((preferred_gpu_type if preferred_gpu_type else None, gpus_needed))

        total_slice_gpus = max(1, sum(g for _, g in slices))
        alloc_per_node: List[Tuple[int, int]] = []

        for req_gt, slice_gpus in slices:
            if req_gt:
                cand_indices = [i for i in range(n_gpu_nodes) if gpu_nodes[i]["gpu_type"] == req_gt]
                if not cand_indices:
                    shortfalls.append(
                        {
                            "type": "gpu_type_missing",
                            "node_id": inst_id,
                            "component_id": inst_id,
                            "deficit": slice_gpus,
                            "message": f"{inst_id} requires {slice_gpus}x {req_gt}, but no {req_gt} nodes exist in the fleet.",
                        }
                    )
                    alerts.append(
                        {
                            "severity": "critical",
                            "node": inst_id,
                            "title": f"Missing GPU Type {req_gt} for {inst_id}",
                            "detail": f"{inst_id} requested {slice_gpus}× {req_gt}, but no {req_gt} node group exists in Fleet & Nodes.",
                            "action": f"Add a {req_gt} GPU Node Group in Fleet & Nodes or change {inst_id} GPU assignment.",
                        }
                    )
                    cand_indices = list(range(n_gpu_nodes))
            else:
                cand_indices = list(range(n_gpu_nodes))

            rem_gpus = slice_gpus
            while rem_gpus > 0:
                best_idx = min(
                    cand_indices,
                    key=lambda i: (
                        0 if gpu_nodes[i]["gpus_used"] < gpu_nodes[i]["gpus_cap"] else 1,
                        gpu_nodes[i]["gpus_used"] / max(1, gpu_nodes[i]["gpus_cap"]),
                        gpu_nodes[i]["mandatory_dram"] / max(1.0, gpu_nodes[i]["dram_cap"]),
                        i,
                    ),
                )
                free_slots = max(1, gpu_nodes[best_idx]["gpus_cap"] - gpu_nodes[best_idx]["gpus_used"])
                take = min(rem_gpus, free_slots) if gpu_nodes[best_idx]["gpus_used"] < gpu_nodes[best_idx]["gpus_cap"] else rem_gpus
                gpu_nodes[best_idx]["gpus_used"] += take
                alloc_per_node.append((best_idx, take))
                rem_gpus -= take

        for idx, g_take in alloc_per_node:
            frac = g_take / float(total_slice_gpus)
            nd = gpu_nodes[idx]
            nd["cpu_used"] += max(1, int(round(cpu_needed * frac))) if cpu_needed > 0 else 0
            dram_part = host_dram_gb * frac
            proc_part = extra_proc_dram_gb * frac
            nd["mandatory_dram"] += dram_part + proc_part
            _add_dram_bucket(nd, dram_bucket, dram_part)
            _add_dram_bucket(nd, "gpu_proc_dram", proc_part)
            if pcie_active:
                nd["pcie_active_gpus"] += g_take
            if kv_llm_req is not None:
                kv_part = kv_llm_req[1] * frac
                nd["kv_req_dram"] += kv_part
                prev = nd["kv_req_by_llm"].get(inst_id, (0, 0.0))
                nd["kv_req_by_llm"][inst_id] = (prev[0] + g_take, prev[1] + kv_part)
            if inst_id not in nd["instances"]:
                nd["instances"].append(inst_id)
            if nd["node_id"] not in assigned:
                assigned.append(nd["node_id"])
            n_reps_here = max(1, g_take // max(1, gpus_per_replica))
            rep_gpu_types.extend([nd["gpu_type"]] * n_reps_here)
        instance_node_map[inst_id] = assigned
        instance_gpu_types[inst_id] = rep_gpu_types
        return assigned

    def _place_cpu_workload(
        inst_id: str,
        cpu_needed: int,
        ram_gb: float,
        ram_bucket: str,
        pinned_node_id: Optional[str],
        target_pool: str = "cpu_nodes",
        spread_across_nodes: bool = False,
    ) -> List[str]:
        """Place a CPU/RAM service onto cpu_nodes, gpu_nodes (colocation!), or auto across both."""
        assigned: List[str] = []
        if not all_hosts:
            unplaced_instances.append(inst_id)
            return []

        # 1) Explicit physical host pin (supports BOTH gpu_node_k and cpu_node_k!)
        g_pin = _parse_node_index(pinned_node_id, "gpu_node_")
        if g_pin is not None and 0 <= g_pin < n_gpu_nodes:
            nd = gpu_nodes[g_pin]
            nd["cpu_used"] += cpu_needed
            nd["mandatory_dram"] += ram_gb
            _add_dram_bucket(nd, ram_bucket, ram_gb)
            if inst_id not in nd["instances"]:
                nd["instances"].append(inst_id)
            assigned.append(nd["node_id"])
            instance_node_map[inst_id] = assigned
            return assigned

        c_pin = _parse_node_index(pinned_node_id, "cpu_node_")
        if c_pin is not None and 0 <= c_pin < n_cpu_nodes:
            nd = cpu_nodes[c_pin]
            nd["cpu_used"] += cpu_needed
            nd["mandatory_dram"] += ram_gb
            _add_dram_bucket(nd, ram_bucket, ram_gb)
            if inst_id not in nd["instances"]:
                nd["instances"].append(inst_id)
            assigned.append(nd["node_id"])
            instance_node_map[inst_id] = assigned
            return assigned

        # 2) Candidate host pool selection
        pool_mode = _normalize_target_pool(target_pool)
        if pool_mode == "gpu_nodes":
            candidates = gpu_nodes if gpu_nodes else cpu_nodes
            if not gpu_nodes and is_fixed:
                unplaced_instances.append(inst_id)
                shortfalls.append(
                    {
                        "type": "missing_target_pool",
                        "component_id": inst_id,
                        "message": f"{inst_id} targets gpu_nodes, but num_gpu_nodes=0.",
                    }
                )
                return []
        elif pool_mode == "cpu_nodes":
            # Key v3.1 feature: when num_cpu_nodes == 0, transparently colocate onto GPU nodes' idle CPU/DRAM!
            candidates = cpu_nodes if cpu_nodes else gpu_nodes
        else:
            # "auto": prefer GPU nodes with comfortable idle CPU & DRAM first (saving CPU nodes / avoiding cross-node hops!),
            # otherwise consider the full unified host pool.
            fit_gpu = [
                nd
                for nd in gpu_nodes
                if (nd["cpu_used"] + cpu_needed) <= nd["cpu_cap"]
                and (nd["mandatory_dram"] + nd["kv_req_dram"] + ram_gb) <= nd["dram_cap"]
            ]
            candidates = fit_gpu if fit_gpu else all_hosts

        if not candidates:
            unplaced_instances.append(inst_id)
            return []

        # 3) Spread large multi-shard / multi-replica CPU workloads across candidate hosts if needed
        if spread_across_nodes and len(candidates) > 1:
            max_single_cpu = max(nd["cpu_cap"] for nd in candidates)
            max_single_ram = max(nd["dram_cap"] for nd in candidates)
            if cpu_needed > max_single_cpu * 0.85 or ram_gb > max_single_ram * 0.65:
                k_spread = min(
                    len(candidates),
                    max(
                        math.ceil(cpu_needed / max(1, max_single_cpu)),
                        math.ceil(ram_gb / max(1.0, max_single_ram * 0.75)),
                        2,
                    ),
                )
                order = sorted(
                    candidates,
                    key=lambda nd: (
                        (nd["mandatory_dram"] + nd["kv_req_dram"]) / max(1.0, nd["dram_cap"]),
                        nd["cpu_used"] / max(1, nd["cpu_cap"]),
                        nd["node_id"],
                    ),
                )[:k_spread]
                for nd in order:
                    nd["cpu_used"] += int(round(cpu_needed / k_spread))
                    nd["mandatory_dram"] += ram_gb / k_spread
                    _add_dram_bucket(nd, ram_bucket, ram_gb / k_spread)
                    if inst_id not in nd["instances"]:
                        nd["instances"].append(inst_id)
                    assigned.append(nd["node_id"])
                instance_node_map[inst_id] = assigned
                return assigned

        # 4) Least-loaded single-host placement
        best_nd = min(
            candidates,
            key=lambda nd: (
                0 if (nd["mandatory_dram"] + ram_gb) <= nd["dram_cap"] and (nd["cpu_used"] + cpu_needed) <= nd["cpu_cap"] else 1,
                (nd["mandatory_dram"] + nd["kv_req_dram"] + ram_gb) / max(1.0, nd["dram_cap"]),
                (nd["cpu_used"] + cpu_needed) / max(1, nd["cpu_cap"]),
                nd["node_id"],
            ),
        )
        best_nd["cpu_used"] += cpu_needed
        best_nd["mandatory_dram"] += ram_gb
        _add_dram_bucket(best_nd, ram_bucket, ram_gb)
        if inst_id not in best_nd["instances"]:
            best_nd["instances"].append(inst_id)
        assigned.append(best_nd["node_id"])
        instance_node_map[inst_id] = assigned
        return assigned

    # 4. Place GPU Workloads FIRST (so GPU nodes record GPU/CPU/DRAM baseline before CPU colocation!)
    gpu_tasks: List[Tuple[int, str, str, Any]] = []
    for did, dspec in dlrm_instances.items():
        gpu_tasks.append((0 if dspec.physical_node_id else 1, "dlrm", did, dspec))
    for lid, lspec in llm_instances.items():
        if lspec.num_replicas > 0:
            gpu_tasks.append((0 if lspec.physical_node_id else 1, "llm", lid, lspec))
    for gid, gspec in gr_instances.items():
        if gspec.enabled and gspec.num_replicas > 0:
            gpu_tasks.append((0 if gspec.physical_node_id else 1, "gr", gid, gspec))
    for cid, cspec in coarse_instances.items():
        if cspec.enabled and cspec.device == "gpu":
            gpu_tasks.append((0 if cspec.physical_node_id else 1, "coarse", cid, cspec))
    for rid, rspec in reranker_instances.items():
        if rspec.enabled and rspec.device == "gpu":
            gpu_tasks.append((0 if rspec.physical_node_id else 1, "rerank", rid, rspec))

    gpu_tasks.sort(key=lambda t: (t[0], -gpu_alloc.get(t[2], 0), t[2]))
    for _, kind, inst_id, spec in gpu_tasks:
        if kind == "dlrm":
            eff_pl = dlrm_eff_placements[inst_id]
            host_emb_gb = float(spec.emb_table_gb) * float(spec.dp_replicas) if eff_pl == "host_dram" else 0.0
            extra_proc = float(getattr(spec, "host_dram_gb_per_replica", 0.0)) * float(spec.dp_replicas)
            _place_gpu_workload(
                inst_id=inst_id,
                gpus_needed=spec.total_gpus,
                cpu_needed=int(spec.dp_replicas) * max(1, int(spec.cpu_cores_per_replica)),
                host_dram_gb=host_emb_gb,
                dram_bucket="dlrm_host_emb",
                pcie_active=(eff_pl == "host_dram"),
                pinned_node_id=spec.physical_node_id,
                extra_proc_dram_gb=extra_proc,
                preferred_gpu_type=getattr(spec, "gpu_type", None),
                gpu_mix=getattr(spec, "gpu_mix", None),
                gpus_per_replica=max(1, int(spec.mp_shards)),
            )
            if eff_pl == "remote_ps":
                _place_cpu_workload(
                    inst_id=f"{inst_id}_ps",
                    cpu_needed=max(2, int(spec.dp_replicas) * 2),
                    ram_gb=float(spec.emb_table_gb),
                    ram_bucket="remote_ps",
                    pinned_node_id=None,
                    target_pool="cpu_nodes",
                    spread_across_nodes=True,
                )
        elif kind == "llm":
            gpr = max(1, int(getattr(spec, "gpus_per_replica", 1)))
            req_kv = float(spec.num_replicas) * float(spec.dram_offload_gb_per_replica) if spec.kv_policy == "dram_offload" else 0.0
            cpu_per_rep = max(1, int(getattr(spec, "cpu_cores_per_replica", 2)))
            extra_proc = float(getattr(spec, "host_dram_gb_per_replica", 0.0)) * float(spec.num_replicas)
            _place_gpu_workload(
                inst_id=inst_id,
                gpus_needed=int(spec.num_replicas) * gpr,
                cpu_needed=int(spec.num_replicas) * cpu_per_rep,
                host_dram_gb=0.0,
                dram_bucket="kv_offload_pool",
                pcie_active=(spec.kv_policy == "dram_offload"),
                pinned_node_id=spec.physical_node_id,
                kv_llm_req=(int(spec.num_replicas), req_kv) if req_kv > 0 else None,
                extra_proc_dram_gb=extra_proc,
                preferred_gpu_type=getattr(spec, "gpu_type", None),
                gpu_mix=getattr(spec, "gpu_mix", None),
                gpus_per_replica=gpr,
            )
        elif kind == "gr":
            gpr = max(1, int(getattr(spec, "gpus_per_replica", 1)))
            cpu_per_rep = max(1, int(getattr(spec, "cpu_cores_per_replica", 4)))
            extra_proc = float(getattr(spec, "host_dram_gb_per_replica", 0.0)) * float(spec.num_replicas)
            _place_gpu_workload(
                inst_id=inst_id,
                gpus_needed=int(spec.num_replicas) * gpr,
                cpu_needed=int(spec.num_replicas) * cpu_per_rep,
                host_dram_gb=0.0,
                dram_bucket="os_reserve",
                pcie_active=False,
                pinned_node_id=spec.physical_node_id,
                extra_proc_dram_gb=extra_proc,
                preferred_gpu_type=getattr(spec, "gpu_type", None),
                gpu_mix=getattr(spec, "gpu_mix", None),
                gpus_per_replica=gpr,
            )
        elif kind == "coarse":
            _place_gpu_workload(
                inst_id=inst_id,
                gpus_needed=max(1, int(spec.gpu_replicas)),
                cpu_needed=max(1, int(spec.cpu_cores)) if spec.cpu_cores > 0 else 2,
                host_dram_gb=0.0,
                dram_bucket="os_reserve",
                pcie_active=False,
                pinned_node_id=spec.physical_node_id,
                extra_proc_dram_gb=0.0,
            )
        elif kind == "rerank":
            _place_gpu_workload(
                inst_id=inst_id,
                gpus_needed=max(1, int(spec.gpu_replicas)),
                cpu_needed=max(1, int(spec.cpu_cores)) if spec.cpu_cores > 0 else 2,
                host_dram_gb=0.0,
                dram_bucket="os_reserve",
                pcie_active=False,
                pinned_node_id=spec.physical_node_id,
                extra_proc_dram_gb=0.0,
            )

    # 5. Place Control Plane & All Pure-CPU Workloads (supports gpu_nodes colocation & auto!)
    _place_cpu_workload(
        "control_plane",
        int(orch_cpu_cores),
        0.0,
        "os_reserve",
        orch_physical_node_id,
        target_pool=orch_node_group,
    )

    cpu_tasks: List[Tuple[int, str, str, Any]] = []
    for aid, aspec in ann_instances.items():
        cpu_tasks.append((0 if aspec.physical_node_id else 1, "ann", aid, aspec))
    for fid, fspec in fs_instances.items():
        if fspec.enabled:
            cpu_tasks.append((0 if fspec.physical_node_id else 1, "fs", fid, fspec))
    for cid, cspec in coarse_instances.items():
        if cspec.enabled and cspec.device == "cpu":
            cpu_tasks.append((0 if cspec.physical_node_id else 1, "coarse", cid, cspec))
    for rid, rspec in reranker_instances.items():
        if rspec.enabled and rspec.device == "cpu":
            cpu_tasks.append((0 if rspec.physical_node_id else 1, "rerank", rid, rspec))
    for cuid, cuspec in custom_stages.items():
        cpu_tasks.append((0 if cuspec.physical_node_id else 1, "custom", cuid, cuspec))

    cpu_tasks.sort(key=lambda t: (t[0], t[2]))
    for _, kind, inst_id, spec in cpu_tasks:
        tpool = getattr(spec, "node_group", "cpu_pool")
        if kind == "ann":
            _place_cpu_workload(
                inst_id=inst_id,
                cpu_needed=spec.total_cpu_cores,
                ram_gb=spec.total_ram_gb,
                ram_bucket="ann_index",
                pinned_node_id=spec.physical_node_id,
                target_pool=tpool,
                spread_across_nodes=(spec.replica_groups > 1 or spec.index_shards > 1),
            )
        elif kind == "fs":
            _place_cpu_workload(
                inst_id=inst_id,
                cpu_needed=int(spec.cpu_cores),
                ram_gb=float(spec.ram_gb),
                ram_bucket="feature_store",
                pinned_node_id=spec.physical_node_id,
                target_pool=tpool,
                spread_across_nodes=True,
            )
        elif kind == "coarse":
            _place_cpu_workload(
                inst_id=inst_id,
                cpu_needed=int(spec.cpu_cores),
                ram_gb=float(spec.ram_gb),
                ram_bucket="coarse_and_rerank",
                pinned_node_id=spec.physical_node_id,
                target_pool=tpool,
            )
        elif kind == "rerank":
            _place_cpu_workload(
                inst_id=inst_id,
                cpu_needed=int(spec.cpu_cores),
                ram_gb=float(spec.ram_gb),
                ram_bucket="coarse_and_rerank",
                pinned_node_id=spec.physical_node_id,
                target_pool=tpool,
            )
        elif kind == "custom":
            _place_cpu_workload(
                inst_id=inst_id,
                cpu_needed=int(spec.cpu_cores),
                ram_gb=float(spec.ram_gb),
                ram_bucket="custom_stages",
                pinned_node_id=spec.physical_node_id,
                target_pool=tpool,
            )

    # 6. Place Feed Cache RAM (onto CPU node OR GPU node when num_cpu_nodes == 0 or gpu_pool!)
    feed_cache_ram_truncated = False
    eff_feed_users = feed_cache_requested_users if feed_cache_enabled else 0
    if feed_cache_enabled and all_hosts:
        fc_nd: Optional[Dict[str, Any]] = None
        g_pin = _parse_node_index(feed_cache_physical_node_id, "gpu_node_")
        c_pin = _parse_node_index(feed_cache_physical_node_id, "cpu_node_")
        if g_pin is not None and 0 <= g_pin < n_gpu_nodes:
            fc_nd = gpu_nodes[g_pin]
        elif c_pin is not None and 0 <= c_pin < n_cpu_nodes:
            fc_nd = cpu_nodes[c_pin]
        else:
            fc_pool_mode = _normalize_target_pool(feed_cache_node_group)
            if fc_pool_mode == "gpu_nodes" and gpu_nodes:
                fc_cands = gpu_nodes
            elif fc_pool_mode == "cpu_nodes" and cpu_nodes:
                fc_cands = cpu_nodes
            else:
                fc_cands = all_hosts
            fc_nd = max(fc_cands, key=lambda nd: nd["dram_cap"] - nd["mandatory_dram"] - nd["kv_req_dram"])

        if fc_nd is not None:
            if "feed_cache" not in fc_nd["instances"]:
                fc_nd["instances"].append("feed_cache")
            instance_node_map["feed_cache"] = [fc_nd["node_id"]]
            avail_fc = max(0.0, fc_nd["dram_cap"] - fc_nd["mandatory_dram"] - fc_nd["kv_req_dram"])
            if fc_nd["mandatory_dram"] > fc_nd["dram_cap"]:
                eff_feed_users = max(500, int(feed_cache_requested_users * 0.10))
                feed_cache_ram_truncated = True
            elif feed_cache_ram_gb > avail_fc:
                feed_cache_ram_truncated = True
                eff_feed_users = max(1000, int(avail_fc * 4096))
                fc_nd["dram_breakdown"]["feed_cache"] = avail_fc
                alerts.append(
                    {
                        "severity": "warning",
                        "node": "feed_cache",
                        "title": f"Feed Cache RAM Truncated on {fc_nd['node_id']} ({avail_fc:.1f}G avail vs {feed_cache_ram_gb:.1f}G req)",
                        "detail": f"Cacheable user capacity capped at {eff_feed_users:,} users on {fc_nd['node_id']}.",
                        "action": "Increase host RAM or add nodes to restore Feed cache hit rate.",
                    }
                )
            else:
                eff_feed_users = min(feed_cache_requested_users, max(1000, int(feed_cache_ram_gb * 4096)))
                fc_nd["dram_breakdown"]["feed_cache"] = feed_cache_ram_gb

    # 7. Evaluate Per-Node Physical Hard Constraints (GPU Nodes)
    single_gpu_pcie = INTERCONNECT_BW_GBPS.get(hw.intra_node_interconnect, 12.23)
    physical_reports: List[PhysicalNodeReport] = []
    any_gpu_dram_oom = False
    any_local_gpu_oom = False
    kv_degraded = False
    llm_kv_eff_per_rep: Dict[str, List[float]] = {lid: [] for lid in llm_instances}
    instance_pcie_factor: Dict[str, float] = {}
    instance_cpu_oversub: Dict[str, float] = {}
    worst_pcie_factor = 1.0

    total_gpu_mandatory_dram = sum(nd["mandatory_dram"] for nd in gpu_nodes)
    total_gpu_dram_cap = float(fp["gpu_node_total_dram_gb"])
    cluster_gpu_dram_exhausted = n_gpu_nodes > 0 and (total_gpu_mandatory_dram > total_gpu_dram_cap)

    for nd in gpu_nodes:
        nid = nd["node_id"]
        dram_cap = nd["dram_cap"]
        mand_dram = nd["mandatory_dram"]
        local_oom = mand_dram > dram_cap
        if local_oom:
            any_gpu_dram_oom = True
            any_local_gpu_oom = True
            culprit = next((x for x in nd["instances"] if x in dlrm_instances), nd["instances"][0] if nd["instances"] else "dlrm_ranker")
            deficit_gb = round(mand_dram - dram_cap, 1)
            shortfalls.append(
                {
                    "type": "node_dram_oom",
                    "node_id": nid,
                    "component_id": culprit,
                    "deficit_gb": deficit_gb,
                    "message": f"{nid} short by {deficit_gb:.0f} GB Host DRAM ({mand_dram:.0f}/{dram_cap:.0f} GB); colocated: {nd['instances']}.",
                }
            )
            alerts.append(
                {
                    "severity": "critical",
                    "node": culprit,
                    "title": f"Local GPU-Node Host DRAM OOM on {nid} ({mand_dram:.0f} / {dram_cap:.0f} GB)",
                    "detail": (
                        f"Instances {nd['instances']} on {nid} demand {mand_dram:.0f} GB Host DRAM, "
                        f"exceeding {nid}'s {dram_cap:.0f} GB physical RAM."
                    ),
                    "action": f"Reassign instances off {nid}, add GPU/CPU node, increase host DRAM, or switch DLRM to remote_ps.",
                }
            )
        if nd["gpus_used"] > nd["gpus_cap"]:
            culprit = nd["instances"][0] if nd["instances"] else "small_llm_pool"
            g_def = int(nd["gpus_used"] - nd["gpus_cap"])
            shortfalls.append(
                {
                    "type": "node_gpu_oversub",
                    "node_id": nid,
                    "component_id": culprit,
                    "deficit": g_def,
                    "message": f"{nid} GPU slots oversubscribed by {g_def} ({nd['gpus_used']}/{nd['gpus_cap']} GPUs).",
                }
            )
            alerts.append(
                {
                    "severity": "critical",
                    "node": culprit,
                    "title": f"Local GPU Slot Oversubscription on {nid} ({nd['gpus_used']} / {nd['gpus_cap']} GPUs)",
                    "detail": f"GPU services {nd['instances']} on {nid} exceed {nid}'s {nd['gpus_cap']} physical GPUs.",
                    "action": f"Add GPU nodes, unpin services off {nid}, or reduce replicas.",
                }
            )

        avail_kv = 0.0 if cluster_gpu_dram_exhausted else max(0.0, dram_cap - mand_dram)
        req_kv = nd["kv_req_dram"]
        kv_alloc_node = min(req_kv, avail_kv)
        nd["dram_breakdown"]["kv_offload_pool"] = kv_alloc_node
        if req_kv > avail_kv and req_kv > 0:
            kv_degraded = True
            ratio = avail_kv / max(req_kv, 1e-6)
            for lid, (reps, l_req) in nd["kv_req_by_llm"].items():
                llm_kv_eff_per_rep[lid].append((l_req * ratio) / max(1, reps))
            if not local_oom:
                first_llm = next(iter(nd["kv_req_by_llm"].keys()), "small_llm_pool")
                alerts.append(
                    {
                        "severity": "warning",
                        "node": first_llm,
                        "title": f"KV DRAM-Offload Clamped on {nid} ({avail_kv:.0f}G avail vs {req_kv:.0f}G req)",
                        "detail": f"Host DRAM budget on {nid} reduced KV offload capacity; overflow sessions degrade to KV Recompute.",
                        "action": "Increase gpu_node_host_dram_gb or separate DLRM and LLM onto different GPU nodes.",
                    }
                )
        else:
            for lid, (reps, l_req) in nd["kv_req_by_llm"].items():
                llm_kv_eff_per_rep[lid].append(l_req / max(1, reps))

        cpu_ov = nd["cpu_used"] / max(1, nd["cpu_cap"])
        if cpu_ov > 1.0:
            culprit = nd["instances"][0] if nd["instances"] else "small_llm_pool"
            c_def = int(nd["cpu_used"] - nd["cpu_cap"])
            shortfalls.append(
                {
                    "type": "node_cpu_oversub",
                    "node_id": nid,
                    "component_id": culprit,
                    "deficit_cores": c_def,
                    "message": f"{nid} short by {c_def} CPU cores ({nd['cpu_used']}/{nd['cpu_cap']} cores).",
                }
            )
            alerts.append(
                {
                    "severity": "warning",
                    "node": culprit,
                    "title": f"GPU-Node Host CPU Oversubscription on {nid} ({nd['cpu_used']} / {nd['cpu_cap']} cores)",
                    "detail": f"Host CPU workers for {nd['instances']} contend on {nid}.",
                    "action": "Increase gpu_node_cpu_cores, offload CPU stages to CPU nodes, or add a GPU node.",
                }
            )

        nom_bw = min(float(nd["gpus_cap"]), float(nd["pcie_active_gpus"])) * single_gpu_pcie
        pcie_f = max(1.0, nom_bw / max(float(hw.pcie_agg_bw_gbps), 4.0))
        worst_pcie_factor = max(worst_pcie_factor, pcie_f)
        if pcie_f > 1.25:
            culprit = nd["instances"][0] if nd["instances"] else "small_llm_pool"
            alerts.append(
                {
                    "severity": "warning",
                    "node": culprit,
                    "title": f"Local PCIe / Host-DRAM Contention on {nid} ({pcie_f:.2f}x slowdown)",
                    "detail": f"{nd['pcie_active_gpus']} active PCIe GPUs on {nid} demand {nom_bw:.1f} GB/s over {hw.pcie_agg_bw_gbps:.1f} GB/s bus.",
                    "action": "Upgrade PCIe/NVLink, spread active workloads across nodes, or use DLRM HBM / Hybrid Cache.",
                }
            )

        for inst in nd["instances"]:
            instance_pcie_factor[inst] = max(instance_pcie_factor.get(inst, 1.0), pcie_f)
            instance_cpu_oversub[inst] = max(instance_cpu_oversub.get(inst, 1.0), cpu_ov)

        used_dram = min(dram_cap * 1.5, mand_dram + kv_alloc_node + nd["dram_breakdown"].get("feed_cache", 0.0))
        physical_reports.append(
            PhysicalNodeReport(
                node_id=nid,
                node_type="gpu",
                gpu_type=str(nd.get("gpu_type", hw.gpu_type)),
                gpu_hbm_gb=float(nd.get("gpu_hbm_gb", hw.gpu_hbm_gb)),
                gpus_used=int(nd["gpus_used"]),
                gpus_capacity=int(nd["gpus_cap"]),
                cpu_cores_used=int(nd["cpu_used"]),
                cpu_cores_capacity=int(nd["cpu_cap"]),
                cpu_oversub_ratio=cpu_ov,
                dram_used_gb=used_dram,
                dram_capacity_gb=dram_cap,
                dram_oom=local_oom,
                pcie_active_gpus=int(nd["pcie_active_gpus"]),
                pcie_contention_factor=pcie_f,
                assigned_instances=list(nd["instances"]),
                dram_breakdown_gb=dict(nd["dram_breakdown"]),
            )
        )

    # 8. Evaluate Per-Node Physical Hard Constraints (CPU Nodes)
    any_cpu_dram_oom = False
    any_local_cpu_oom = False
    for nd in cpu_nodes:
        nid = nd["node_id"]
        dram_cap = nd["dram_cap"]
        mand_dram = nd["mandatory_dram"]
        local_oom = mand_dram > dram_cap
        if local_oom:
            any_cpu_dram_oom = True
            any_local_cpu_oom = True
            culprit = next((x for x in nd["instances"] if x != "control_plane"), "control_plane")
            deficit_gb = round(mand_dram - dram_cap, 1)
            shortfalls.append(
                {
                    "type": "node_dram_oom",
                    "node_id": nid,
                    "component_id": culprit,
                    "deficit_gb": deficit_gb,
                    "message": f"{nid} short by {deficit_gb:.0f} GB RAM ({mand_dram:.0f}/{dram_cap:.0f} GB).",
                }
            )
            alerts.append(
                {
                    "severity": "critical",
                    "node": culprit,
                    "title": f"Local CPU-Node Host RAM OOM on {nid} ({mand_dram:.0f} / {dram_cap:.0f} GB)",
                    "detail": f"Instances {nd['instances']} on {nid} require {mand_dram:.0f} GB RAM > {dram_cap:.0f} GB capacity.",
                    "action": f"Reassign instances off {nid}, add CPU nodes, or increase cpu_node_ram_gb.",
                }
            )
        cpu_ov = nd["cpu_used"] / max(1, nd["cpu_cap"])
        if cpu_ov > 1.0:
            c_def = int(nd["cpu_used"] - nd["cpu_cap"])
            shortfalls.append(
                {
                    "type": "node_cpu_oversub",
                    "node_id": nid,
                    "component_id": nd["instances"][0] if nd["instances"] else "control_plane",
                    "deficit_cores": c_def,
                    "message": f"{nid} short by {c_def} CPU cores ({nd['cpu_used']}/{nd['cpu_cap']} cores).",
                }
            )
            alerts.append(
                {
                    "severity": "critical" if cpu_ov >= 1.35 else "warning",
                    "node": "control_plane",
                    "title": f"CPU-Node Core Oversubscription on {nid} ({nd['cpu_used']} / {nd['cpu_cap']} cores, {cpu_ov:.2f}x)",
                    "detail": f"Instances {nd['instances']} contend for CPU cores on {nid}, injecting queueing & event-loop lag.",
                    "action": "Add CPU nodes, increase cpu_node_cores, or colocate onto idle GPU node CPUs.",
                }
            )
        for inst in nd["instances"]:
            instance_cpu_oversub[inst] = max(instance_cpu_oversub.get(inst, 1.0), cpu_ov)

        used_dram = mand_dram + nd["dram_breakdown"].get("feed_cache", 0.0)
        physical_reports.append(
            PhysicalNodeReport(
                node_id=nid,
                node_type="cpu",
                gpus_used=0,
                gpus_capacity=0,
                cpu_cores_used=int(nd["cpu_used"]),
                cpu_cores_capacity=int(nd["cpu_cap"]),
                cpu_oversub_ratio=cpu_ov,
                dram_used_gb=used_dram,
                dram_capacity_gb=dram_cap,
                dram_oom=local_oom,
                pcie_active_gpus=0,
                pcie_contention_factor=1.0,
                assigned_instances=list(nd["instances"]),
                dram_breakdown_gb=dict(nd["dram_breakdown"]),
            )
        )

    # 9. Aggregate cluster summary fields (backward compatible with v2/v3 UI & tests)
    gpu_dram_cap = float(fp["gpu_node_total_dram_gb"])
    gpu_dram_used = sum(r.dram_used_gb for r in physical_reports if r.node_type == "gpu")
    cpu_dram_cap = float(fp["cpu_node_total_dram_gb"])
    cpu_dram_used = sum(r.dram_used_gb for r in physical_reports if r.node_type == "cpu")

    gpu_dram_bd = {
        "os_reserve": round(sum(r.dram_breakdown_gb.get("os_reserve", 0.0) for r in physical_reports if r.node_type == "gpu"), 1),
        "dlrm_host_emb": round(sum(r.dram_breakdown_gb.get("dlrm_host_emb", 0.0) for r in physical_reports if r.node_type == "gpu"), 1),
        "gpu_proc_dram": round(sum(r.dram_breakdown_gb.get("gpu_proc_dram", 0.0) for r in physical_reports if r.node_type == "gpu"), 1),
        "kv_offload_pool": round(sum(r.dram_breakdown_gb.get("kv_offload_pool", 0.0) for r in physical_reports if r.node_type == "gpu"), 1),
        "colocated_cpu_services": round(
            sum(
                r.dram_breakdown_gb.get("ann_index", 0.0)
                + r.dram_breakdown_gb.get("feature_store", 0.0)
                + r.dram_breakdown_gb.get("coarse_and_rerank", 0.0)
                + r.dram_breakdown_gb.get("custom_stages", 0.0)
                + r.dram_breakdown_gb.get("feed_cache", 0.0)
                for r in physical_reports
                if r.node_type == "gpu"
            ),
            1,
        ),
    }
    cpu_dram_bd = {
        "os_reserve": round(sum(r.dram_breakdown_gb.get("os_reserve", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
        "ann_index": round(sum(r.dram_breakdown_gb.get("ann_index", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
        "feature_store": round(sum(r.dram_breakdown_gb.get("feature_store", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
        "remote_ps": round(sum(r.dram_breakdown_gb.get("remote_ps", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
        "coarse_and_rerank": round(sum(r.dram_breakdown_gb.get("coarse_and_rerank", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
        "custom_stages": round(sum(r.dram_breakdown_gb.get("custom_stages", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
        "feed_cache": round(sum(r.dram_breakdown_gb.get("feed_cache", 0.0) for r in physical_reports if r.node_type == "cpu"), 1),
    }

    gpu_cpu_alloc = sum(r.cpu_cores_used for r in physical_reports if r.node_type == "gpu")
    gpu_cpu_cap = max(0, int(fp["gpu_node_total_cpus"]))
    gpu_cpu_oversub = max((r.cpu_oversub_ratio for r in physical_reports if r.node_type == "gpu"), default=0.0)
    cpu_cpu_alloc = sum(r.cpu_cores_used for r in physical_reports if r.node_type == "cpu")
    cpu_cpu_cap = int(fp["cpu_node_total_cpus"])
    cpu_cpu_oversub = max((r.cpu_oversub_ratio for r in physical_reports if r.node_type == "cpu"), default=0.0)

    llm_eff_kv_map: Dict[str, float] = {}
    for lid, lspec in llm_instances.items():
        if cluster_gpu_dram_exhausted and lspec.kv_policy == "dram_offload":
            llm_eff_kv_map[lid] = 0.0
            kv_degraded = True
        else:
            vals = llm_kv_eff_per_rep.get(lid) or []
            llm_eff_kv_map[lid] = round(min(vals), 2) if vals else float(lspec.dram_offload_gb_per_replica)

    first_llm_kv = next(iter(llm_eff_kv_map.values()), 64.0)
    first_dlrm_pl = next(iter(dlrm_eff_placements.values()), "gpu_hbm")
    any_gpu_slot_oom = any(r.gpus_used > r.gpus_capacity for r in physical_reports if r.node_type == "gpu")
    any_llm_hbm_oom = any("LLM GPU HBM OOM" in a["title"] for a in alerts)

    any_missing_gpu_type = any(sf.get("type") == "gpu_type_missing" for sf in shortfalls)
    schedulable = not (
        fleet_gpu_deficit > 0
        or single_replica_gpu_violation
        or pin_out_of_bounds
        or any_gpu_slot_oom
        or len(unplaced_instances) > 0
        or any_gpu_dram_oom
        or any_cpu_dram_oom
        or any_llm_hbm_oom
        or any_missing_gpu_type
    )
    is_feasible = schedulable and len(dlrm_oom_ids) == 0

    return ResourceAccountingReport(
        cluster_footprint=fp,
        gpu_allocation=gpu_alloc,
        dlrm_hbm_oom=(len(dlrm_oom_ids) > 0),
        dlrm_effective_placement=first_dlrm_pl,
        gpu_node_dram_breakdown_gb=gpu_dram_bd,
        cpu_node_dram_breakdown_gb=cpu_dram_bd,
        gpu_host_dram_used_gb=round(gpu_dram_used, 1),
        gpu_host_dram_capacity_gb=round(gpu_dram_cap, 1),
        gpu_host_dram_oom=any_gpu_dram_oom,
        cpu_host_dram_used_gb=round(cpu_dram_used, 1),
        cpu_host_dram_capacity_gb=round(cpu_dram_cap, 1),
        cpu_host_dram_oom=any_cpu_dram_oom,
        effective_kv_offload_gb_per_replica=first_llm_kv,
        kv_offload_degraded_to_recompute=kv_degraded,
        effective_feed_cache_users=eff_feed_users,
        feed_cache_ram_truncated=feed_cache_ram_truncated,
        gpu_node_cpu_allocated=gpu_cpu_alloc,
        gpu_node_cpu_capacity=gpu_cpu_cap,
        gpu_node_cpu_oversub_ratio=round(gpu_cpu_oversub, 3),
        cpu_node_cpu_allocated=cpu_cpu_alloc,
        cpu_node_cpu_capacity=cpu_cpu_cap,
        cpu_node_cpu_oversub_ratio=round(cpu_cpu_oversub, 3),
        pcie_contention_factor=round(worst_pcie_factor, 3),
        hardware_alerts=alerts,
        physical_nodes=physical_reports,
        instance_node_map=instance_node_map,
        dlrm_effective_placements=dlrm_eff_placements,
        dlrm_hbm_oom_instances=dlrm_oom_ids,
        llm_effective_kv_offload_gb=llm_eff_kv_map,
        instance_pcie_factor=instance_pcie_factor,
        instance_cpu_oversub=instance_cpu_oversub,
        local_node_oom=(any_local_gpu_oom or any_local_cpu_oom),
        is_physically_feasible=is_feasible,
        fleet_mode=hw.fleet_mode,
        schedulable=schedulable,
        resource_shortfalls=shortfalls,
        cross_node_sharded_instances=cross_node_sharded,
        instance_gpu_types=instance_gpu_types,
        heterogeneous_gpu_pool=is_hetero_gpu,
    )
