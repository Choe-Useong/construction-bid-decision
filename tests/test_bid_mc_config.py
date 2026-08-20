from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from construction_bid.bid_mc.config import load_bid_mc_config
from construction_bid.drf.pipeline import DRFPipelineError


VALID_CONFIG: dict[str, Any] = {
    "schema_version": 2,
    "data": {
        "events": "data/derived/bidder_events.parquet",
        "participant_history_glob": "data/processed/*/opening_master.csv",
        "train_end_exclusive": "2025-01-01",
        "validation_end_exclusive": "2025-07-01",
    },
    "scope": {
        "name": "ironcon_under400m",
        "required_license": "철근ㆍ콘크리트공사업/4994",
        "site_region_prefix": None,
        "max_estimated_price_exclusive": 400_000_000,
        "reserve_rule": "local_pm3_8down_7up_v1",
        "reserve_range_tolerance_pct": 0.05,
    },
    "model": {
        "type": "catboost_censored_bid_mc",
        "random_state": 42,
        "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9],
    },
    "participants": {
        "mode": "historical_anonymous",
        "regional_min_notices": 20,
        "min_count": 2,
        "max_count": 500,
    },
    "simulation": {
        "search_samples": 5_000,
        "final_samples": 50_000,
        "seed": 43,
    },
    "tuning": {
        "method": "optuna_tpe_expanding_time",
        "trials": 50,
        "folds": 4,
        "initial_fraction": 0.5,
        "decision_validation_limit": None,
        "search_space": {
            "depth": {"type": "int", "low": 4, "high": 10},
            "learning_rate": {
                "type": "float",
                "low": 0.01,
                "high": 0.2,
                "log": True,
            },
            "l2_leaf_reg": {
                "type": "float",
                "low": 0.1,
                "high": 30.0,
                "log": True,
            },
            "random_strength": {
                "type": "float",
                "low": 0.0,
                "high": 5.0,
            },
            "bagging_temperature": {
                "type": "float",
                "low": 0.0,
                "high": 5.0,
            },
            "border_count": {
                "type": "categorical",
                "choices": [64, 128, 254],
            },
            "iterations": {
                "type": "int",
                "low": 200,
                "high": 1000,
                "step": 50,
            },
            "effective_count_power": {
                "type": "float",
                "low": 0.25,
                "high": 1.0,
            },
        },
    },
    "backtest": {
        "test_limit": None,
        "bootstrap_resamples": 10_000,
        "random_state": 44,
        "confidence": 0.95,
    },
    "output": {"artifact_root": "artifacts/bid_mc"},
}


class BidMCConfigTest(unittest.TestCase):
    def _write(self, values: Any, directory: str) -> Path:
        path = Path(directory) / "bid_mc.json"
        path.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
        return path

    def _assert_invalid(self, mutate: Callable[[dict[str, Any]], None]) -> None:
        values = deepcopy(VALID_CONFIG)
        mutate(values)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(DRFPipelineError):
                load_bid_mc_config(self._write(values, temporary))

    def test_loads_complete_schema_v2_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            loaded = load_bid_mc_config(self._write(VALID_CONFIG, temporary))
        self.assertEqual(loaded, VALID_CONFIG)
        self.assertEqual(loaded["model"]["quantiles"][2], 0.5)
        self.assertEqual(
            loaded["data"]["participant_history_glob"],
            "data/processed/*/opening_master.csv",
        )

    def test_nullable_fields_accept_null(self) -> None:
        values = deepcopy(VALID_CONFIG)
        values["scope"]["required_license"] = None
        values["scope"]["max_estimated_price_exclusive"] = None
        values["backtest"]["test_limit"] = None
        with tempfile.TemporaryDirectory() as temporary:
            loaded = load_bid_mc_config(self._write(values, temporary))
        self.assertIsNone(loaded["scope"]["required_license"])

    def test_rejects_missing_unknown_and_non_object_sections(self) -> None:
        mutations = (
            lambda config: config.pop("simulation"),
            lambda config: config.update({"unknown": {}}),
            lambda config: config["scope"].update({"unknown": 1}),
            lambda config: config.update({"model": []}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_rejects_wrong_schema_and_fixed_modes(self) -> None:
        mutations = (
            lambda config: config.update({"schema_version": 1}),
            lambda config: config.update({"schema_version": True}),
            lambda config: config["scope"].update({"reserve_rule": "other"}),
            lambda config: config["model"].update({"type": "catboost"}),
            lambda config: config["participants"].update({"mode": "known"}),
            lambda config: config["tuning"].update({"method": "random"}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_rejects_bad_dates_and_split_order(self) -> None:
        mutations = (
            lambda config: config["data"].update(
                {"train_end_exclusive": "20250101"}
            ),
            lambda config: config["data"].update(
                {"train_end_exclusive": "2025-02-30"}
            ),
            lambda config: config["data"].update(
                {"train_end_exclusive": "2025-07-01"}
            ),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_rejects_blank_paths_and_nullable_strings(self) -> None:
        mutations = (
            lambda config: config["data"].update({"events": " "}),
            lambda config: config["data"].update(
                {"participant_history_glob": " "}
            ),
            lambda config: config["scope"].update({"required_license": " "}),
            lambda config: config["scope"].update({"site_region_prefix": 123}),
            lambda config: config["output"].update({"artifact_root": ""}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_rejects_invalid_quantiles(self) -> None:
        invalid_quantiles = (
            [0.1, 0.5],
            [0.0, 0.5, 0.9],
            [0.1, 0.9, 1.0],
            [0.1, 0.5, 0.5],
            [0.1, 0.9, 0.5],
            [0.1, True, 0.9],
            [0.1, "0.5", 0.9],
        )
        for quantiles in invalid_quantiles:
            with self.subTest(quantiles=quantiles):
                self._assert_invalid(
                    lambda config, values=quantiles: config["model"].update(
                        {"quantiles": values}
                    )
                )

    def test_rejects_invalid_integer_ranges_and_booleans(self) -> None:
        mutations = (
            lambda config: config["model"].update({"random_state": True}),
            lambda config: config["tuning"]["search_space"].update(
                {"iterations": {"type": "int", "low": 0, "high": 1_000}}
            ),
            lambda config: config["participants"].update({"min_count": 501}),
            lambda config: config["simulation"].update({"search_samples": True}),
            lambda config: config["simulation"].update({"final_samples": 4_999}),
            lambda config: config["tuning"].update({"folds": 1}),
            lambda config: config["backtest"].update({"bootstrap_resamples": 0}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_rejects_invalid_fraction_percentage_and_confidence(self) -> None:
        mutations = (
            lambda config: config["scope"].update(
                {"reserve_range_tolerance_pct": -0.1}
            ),
            lambda config: config["scope"].update(
                {"reserve_range_tolerance_pct": float("inf")}
            ),
            lambda config: config["scope"].update(
                {"reserve_range_tolerance_pct": 0.100001}
            ),
            lambda config: config["tuning"].update({"initial_fraction": 1.0}),
            lambda config: config["backtest"].update({"confidence": 0.0}),
            lambda config: config["backtest"].update({"confidence": True}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_search_space_requires_exact_parameters_and_valid_specs(self) -> None:
        mutations = (
            lambda config: config["tuning"]["search_space"].pop("depth"),
            lambda config: config["tuning"]["search_space"].update(
                {"extra": {"type": "int", "low": 1, "high": 2}}
            ),
            lambda config: config["tuning"]["search_space"].update(
                {"depth": {"type": "float", "low": 4.0, "high": 10.0}}
            ),
            lambda config: config["tuning"]["search_space"].update(
                {"learning_rate": {"type": "float", "low": 0.2, "high": 0.1}}
            ),
            lambda config: config["tuning"]["search_space"].update(
                {
                    "l2_leaf_reg": {
                        "type": "float",
                        "low": 0.1,
                        "high": 10.0,
                        "log": True,
                        "step": 0.1,
                    }
                }
            ),
            lambda config: config["tuning"]["search_space"].update(
                {
                    "border_count": {
                        "type": "categorical",
                        "choices": [64, 64],
                    }
                }
            ),
            lambda config: config["tuning"]["search_space"].update(
                {
                    "effective_count_power": {
                        "type": "float",
                        "low": 0.25,
                        "high": 1.1,
                    }
                }
            ),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self._assert_invalid(mutate)

    def test_missing_and_malformed_files_raise_pipeline_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing.json"
            with self.assertRaises(DRFPipelineError):
                load_bid_mc_config(missing)
            malformed = Path(temporary) / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            with self.assertRaises(DRFPipelineError):
                load_bid_mc_config(malformed)


if __name__ == "__main__":
    unittest.main()
