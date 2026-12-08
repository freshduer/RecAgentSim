"""Configuration loaders and validators for RecAgentSim."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {p}, got {type(data).__name__}")
    return data


@dataclass
class SmallLLMPoolConfig:
    model_name: str
    gpu_type: str
    tp_size: int = 1
    num_replicas: int = 1
    chunked_prefill_size: int = 512
    max_num_seqs: int = 32
    kv_retention_policy: str = "cdf_lease"
    dram_offload_gb_per_replica: float = 64.0

    def __post_init__(self) -> None:
        if self.tp_size != 1:
            raise ValueError(
                f"Small-LLM regime enforces TP=1 single-GPU replicas; got tp_size={self.tp_size}."
            )
        valid_policies = {"lru_recompute", "cdf_lease", "semantic_hint", "dram_offload"}
        if self.kv_retention_policy not in valid_policies:
            raise ValueError(
                f"Invalid kv_retention_policy={self.kv_retention_policy!r}; "
                f"must be one of {sorted(valid_policies)}."
            )


@dataclass
class ToolNodeConfig:
    name: str
    enabled: bool = True
    num_replicas: int = 1
    gpu_type: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TopologyConfig:
    cluster_mode: str
    orchestrator: Dict[str, Any]
    small_llm_pool: SmallLLMPoolConfig
    tool_nodes: Dict[str, ToolNodeConfig]
    feed_cache: Dict[str, Any]

    @property
    def gr_enabled(self) -> bool:
        gr = self.tool_nodes.get("gr_onerec")
        return bool(gr and gr.enabled)

    def enabled_tools(self) -> List[str]:
        return [name for name, cfg in self.tool_nodes.items() if cfg.enabled]


def load_topology_config(path: str | Path = "configs/topology_dual_mode.yaml") -> TopologyConfig:
    raw = load_yaml(path)
    llm_raw = raw["small_llm_pool"]
    llm_cfg = SmallLLMPoolConfig(
        model_name=str(llm_raw["model_name"]),
        gpu_type=str(llm_raw["gpu_type"]),
        tp_size=int(llm_raw.get("tp_size", 1)),
        num_replicas=int(llm_raw.get("num_replicas", 1)),
        chunked_prefill_size=int(llm_raw.get("chunked_prefill_size", 512)),
        max_num_seqs=int(llm_raw.get("max_num_seqs", 32)),
        kv_retention_policy=str(llm_raw.get("kv_retention_policy", "cdf_lease")),
        dram_offload_gb_per_replica=float(llm_raw.get("dram_offload_gb_per_replica", 64.0)),
    )

    tool_nodes: Dict[str, ToolNodeConfig] = {}
    for name, node_raw in raw.get("tool_nodes", {}).items():
        node_dict = dict(node_raw)
        enabled = bool(node_dict.pop("enabled", True))
        num_replicas = int(node_dict.pop("num_replicas", 1))
        gpu_type = node_dict.pop("gpu_type", None)
        tool_nodes[name] = ToolNodeConfig(
            name=name,
            enabled=enabled,
            num_replicas=num_replicas,
            gpu_type=gpu_type,
            extra=node_dict,
        )

    for required in ("ann_search", "dlrm_ranker"):
        if required not in tool_nodes:
            raise ValueError(f"Required tool node '{required}' missing in {path}")

    return TopologyConfig(
        cluster_mode=str(raw.get("cluster_mode", "dual_mode_shared")),
        orchestrator=dict(raw.get("orchestrator", {})),
        small_llm_pool=llm_cfg,
        tool_nodes=tool_nodes,
        feed_cache=dict(raw.get("feed_cache", {})),
    )


def load_cluster_config(path: str | Path = "configs/slurm_cluster.yaml") -> Dict[str, Any]:
    return load_yaml(path)


def load_workload_config(path: str | Path = "configs/workload_poisson.yaml") -> Dict[str, Any]:
    return load_yaml(path)
