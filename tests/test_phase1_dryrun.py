"""CPU-only dry-run validation for Phase 1 configs, registry, and guardrails.

Uses standard-library `unittest` so it runs cleanly under both `python -m unittest`
and `pytest` without requiring extra test dependencies. Does NOT load any GPU
model, touch CUDA, or fabricate any profile CSV data.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict
import unittest
from unittest import mock

from profiler.common import ensure_slurm_or_explicit_override
from rec_sim.config import (
    SmallLLMPoolConfig,
    load_cluster_config,
    load_topology_config,
    load_workload_config,
)
from rec_sim.tool_registry import RecToolRegistry, ToolPlugin, ToolRequest


class _DummyPlugin(ToolPlugin):
    tool_name = "gr_onerec"
    required = False

    def execute(self, request: ToolRequest) -> Dict[str, Any]:
        return {"items": [1, 2, 3], "metadata": {"echo": request.session_id}}


class Phase1DryRunTests(unittest.TestCase):
    def test_cluster_config_valid(self) -> None:
        cfg = load_cluster_config("configs/slurm_cluster.yaml")
        self.assertEqual(cfg["cluster"]["scheduler"], "slurm")
        self.assertTrue(cfg["storage"]["scratch_cache_root"].startswith("/tmp/"))
        self.assertFalse(cfg["storage"]["hf_home"].startswith(cfg["storage"]["home_dir"]))
        self.assertEqual(cfg["python_environment"]["recommended_env"], "onerec-infer")

    def test_topology_config_and_gr_toggle(self) -> None:
        topo = load_topology_config("configs/topology_dual_mode.yaml")
        self.assertEqual(topo.small_llm_pool.tp_size, 1)
        self.assertIn("ann_search", topo.tool_nodes)
        self.assertIn("dlrm_ranker", topo.tool_nodes)
        self.assertIn("gr_onerec", topo.tool_nodes)
        self.assertTrue(topo.gr_enabled)

        registry = RecToolRegistry()
        registry.register_plugin_class(_DummyPlugin)
        registry.build_from_topology(topo)
        self.assertTrue(registry.is_enabled("gr_onerec"))
        resp = registry.get("gr_onerec").invoke(ToolRequest("s1", 0))
        self.assertEqual(resp.items, [1, 2, 3])

        # Toggle off cleanly
        registry.set_enabled("gr_onerec", False)
        self.assertFalse(registry.is_enabled("gr_onerec"))
        with self.assertRaises(RuntimeError):
            registry.get("gr_onerec").invoke(ToolRequest("s1", 0))

    def test_tp_gt_1_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "TP=1"):
            SmallLLMPoolConfig(model_name="Qwen2.5-7B-Instruct", gpu_type="L40S", tp_size=2)

    def test_workload_config_open_loop(self) -> None:
        wl = load_workload_config("configs/workload_poisson.yaml")
        self.assertEqual(wl["arrival_process"]["type"], "open_loop_inhomogeneous_poisson")
        self.assertGreater(wl["arrival_process"]["lc_chat_qps"], 0)
        self.assertLessEqual(wl["sla_targets"]["feed_fallback_p99_ms"], 100.0)

    def test_slurm_guardrail_blocks_non_slurm(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SLURM_JOB_ID"):
                ensure_slurm_or_explicit_override(allow_non_slurm=False, require_gpu=True)

    def test_sbatch_scripts_exist(self) -> None:
        for script in (
            "slurm/01_profile_small_llm.sbatch",
            "slurm/02_profile_tools.sbatch",
            "slurm/03_record_traces.sbatch",
        ):
            text = Path(script).read_text(encoding="utf-8")
            self.assertIn("#SBATCH --gres=gpu:", text)
            self.assertIn("HF_HOME=", text)
            self.assertIn("conda activate onerec-infer", text)


if __name__ == "__main__":
    unittest.main()
