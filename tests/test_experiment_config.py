from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from construction_bid.drf.pipeline import DRFPipelineError
from construction_bid.experiments.config import experiment_config_hash, load_experiment_config
from construction_bid.experiments.registry import load_registry, register_run


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = (
    PROJECT_ROOT / "configs" / "experiments" / "ironcon_under400m_drf.json"
)
RANGE_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "experiments"
    / "ironcon_under400m_drf_range_position.json"
)


class ExperimentConfigTest(unittest.TestCase):
    def test_example_config_defines_data_scope_model_and_search(self) -> None:
        config = load_experiment_config(EXAMPLE_CONFIG)
        self.assertEqual(config["model"]["type"], "drf")
        self.assertEqual(config["scope"]["max_estimated_price_exclusive"], 400_000_000)
        self.assertEqual(len(config["tuning"]["search_space"]), 9)
        self.assertEqual(experiment_config_hash(config), experiment_config_hash(config))

    def test_range_config_uses_a_separate_normalized_experiment(self) -> None:
        config = load_experiment_config(RANGE_CONFIG)
        self.assertEqual(
            config["model"]["target_coordinate"],
            "floor_range_position",
        )
        self.assertNotEqual(
            config["experiment_name"],
            load_experiment_config(EXAMPLE_CONFIG)["experiment_name"],
        )
        self.assertEqual(config["tuning"]["validation_method"], "kfold")
        self.assertEqual(config["tuning"]["folds"], 5)
        self.assertTrue(config["tuning"]["shuffle"])

    def test_kfold_config_rejects_fewer_than_two_folds(self) -> None:
        config = load_experiment_config(RANGE_CONFIG)
        invalid = deepcopy(config)
        invalid["tuning"]["folds"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            path.write_text(
                json.dumps(invalid, ensure_ascii=False),
                encoding="utf-8",
            )
            with self.assertRaises(DRFPipelineError):
                load_experiment_config(path)

    def test_search_space_rejects_a_missing_parameter(self) -> None:
        config = load_experiment_config(EXAMPLE_CONFIG)
        invalid = deepcopy(config)
        del invalid["tuning"]["search_space"]["alpha"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            path.write_text(
                json.dumps(invalid, ensure_ascii=False),
                encoding="utf-8",
            )
            with self.assertRaises(DRFPipelineError):
                load_experiment_config(path)

    def test_scope_rejects_blank_site_region_prefix(self) -> None:
        config = load_experiment_config(RANGE_CONFIG)
        invalid = deepcopy(config)
        invalid["scope"]["site_region_prefix"] = "   "
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            path.write_text(
                json.dumps(invalid, ensure_ascii=False),
                encoding="utf-8",
            )
            with self.assertRaises(DRFPipelineError):
                load_experiment_config(path)

    def test_registry_tracks_latest_completed_run_without_dropping_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registry.json"
            first = {
                "run_id": "run-1",
                "experiment_name": "experiment-a",
                "status": "failed",
            }
            second = {
                "run_id": "run-2",
                "experiment_name": "experiment-a",
                "status": "complete",
            }
            register_run(path, first)
            register_run(path, second)
            registry = load_registry(path)
            self.assertEqual(set(registry["runs"]), {"run-1", "run-2"})
            self.assertEqual(registry["latest_completed"]["experiment-a"], "run-2")


if __name__ == "__main__":
    unittest.main()
