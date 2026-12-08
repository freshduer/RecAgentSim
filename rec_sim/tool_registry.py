"""Pluggable RecTools Registry (ToolNode abstraction).

Unifies heterogeneous recommendation tools (required ANN/Search + DLRM/MF,
optional toggleable GR OneRec/SID generative retrieval, and future plugins such
as ShoppingBench or GPU cuVS) behind a single registry interface used by both
Phase 1 real hardware profilers and Phase 2 discrete-event simulation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Type

from rec_sim.config import ToolNodeConfig, TopologyConfig


@dataclass
class ToolRequest:
    """Standardized request payload passed to a ToolPlugin."""

    session_id: str
    turn_idx: int
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResponse:
    """Standardized response payload returned by a ToolPlugin."""

    tool_name: str
    items: List[Any]
    latency_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolPlugin(ABC):
    """Abstract base class for every pluggable RecTool backend."""

    tool_name: str = "base_tool"
    required: bool = False

    def __init__(self, config: Optional[ToolNodeConfig] = None) -> None:
        self.config = config or ToolNodeConfig(name=self.tool_name, enabled=True)
        self._is_ready = False

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def setup(self) -> None:
        """Initialize index, model weights, or runtime resources."""
        self._is_ready = True

    def teardown(self) -> None:
        """Release runtime resources cleanly."""
        self._is_ready = False

    @abstractmethod
    def execute(self, request: ToolRequest) -> Dict[str, Any]:
        """Run the actual tool computation and return {'items': [...], 'metadata': {...}}."""

    def invoke(self, request: ToolRequest) -> ToolResponse:
        if not self.enabled:
            raise RuntimeError(f"Tool '{self.tool_name}' is disabled in topology configuration.")
        if not self._is_ready:
            self.setup()
        t0 = time.perf_counter()
        result = self.execute(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ToolResponse(
            tool_name=self.tool_name,
            items=list(result.get("items", [])),
            latency_ms=elapsed_ms,
            metadata=dict(result.get("metadata", {})),
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "required": self.required,
            "enabled": self.enabled,
            "num_replicas": self.config.num_replicas,
            "gpu_type": self.config.gpu_type,
            "extra": dict(self.config.extra),
        }


class RecToolRegistry:
    """Registry managing pluggable RecTools with one-click config toggling."""

    def __init__(self) -> None:
        self._factories: Dict[str, Callable[[ToolNodeConfig], ToolPlugin]] = {}
        self._instances: Dict[str, ToolPlugin] = {}

    def register_factory(
        self,
        tool_name: str,
        factory: Callable[[ToolNodeConfig], ToolPlugin],
    ) -> None:
        self._factories[tool_name] = factory

    def register_plugin_class(self, cls: Type[ToolPlugin]) -> None:
        self._factories[cls.tool_name] = lambda cfg: cls(config=cfg)

    def register_instance(self, plugin: ToolPlugin) -> None:
        self._instances[plugin.tool_name] = plugin

    def build_from_topology(
        self,
        topology: TopologyConfig,
        only_enabled: bool = False,
    ) -> List[str]:
        """Instantiate registered plugins according to topology_dual_mode.yaml."""
        built: List[str] = []
        for name, node_cfg in topology.tool_nodes.items():
            if only_enabled and not node_cfg.enabled:
                continue
            if name not in self._factories:
                continue
            self._instances[name] = self._factories[name](node_cfg)
            built.append(name)
        return built

    def set_enabled(self, tool_name: str, enabled: bool) -> None:
        if tool_name not in self._instances:
            raise KeyError(f"Tool '{tool_name}' is not instantiated in registry.")
        self._instances[tool_name].config.enabled = bool(enabled)

    def is_enabled(self, tool_name: str) -> bool:
        plugin = self._instances.get(tool_name)
        return bool(plugin and plugin.enabled)

    def get(self, tool_name: str) -> ToolPlugin:
        if tool_name not in self._instances:
            raise KeyError(
                f"Tool '{tool_name}' not found in registry. Available: {sorted(self._instances)}"
            )
        return self._instances[tool_name]

    def list_tools(self, only_enabled: bool = False) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for name in sorted(self._instances):
            plugin = self._instances[name]
            if only_enabled and not plugin.enabled:
                continue
            out.append(plugin.describe())
        return out

    def teardown_all(self) -> None:
        for plugin in self._instances.values():
            plugin.teardown()
