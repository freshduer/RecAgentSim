"""Phase 3 Auto-Planner & Vidur-Search Multi-Core Topology Optimizer."""

from rec_sim.planner.rec_search import (
    CandidateConfig,
    GPU_HOURLY_USD,
    RecAutoPlanner,
    SLAConstraints,
    SearchResult,
    compute_pareto_frontier_3d,
)

__all__ = [
    "CandidateConfig",
    "GPU_HOURLY_USD",
    "RecAutoPlanner",
    "SLAConstraints",
    "SearchResult",
    "compute_pareto_frontier_3d",
]
