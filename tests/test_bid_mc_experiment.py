from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from construction_bid.bid_mc.experiment import (
    CATEGORICAL_FEATURES,
    BidModels,
    HistoricalParticipantSampler,
    ParticipantHistory,
    build_notice_table,
    event_indices_for_notices,
    expanding_notice_folds,
    load_participant_history,
    recommend_notice,
)


class _ClearanceModel:
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        probabilities = np.full(len(features), 0.8, dtype=np.float64)
        return np.column_stack((1.0 - probabilities, probabilities))


class _GapModel:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.tile(np.asarray([1.0, 5.0, 12.0]), (len(features), 1))


def _synthetic_rows() -> dict[str, np.ndarray]:
    rows: dict[str, np.ndarray] = {
        "notice_no": np.asarray(["A", "A", "B", "B", "B"], dtype=object),
        "notice_order": np.asarray(["000"] * 5, dtype=object),
        "classification_no": np.asarray(["0"] * 5, dtype=object),
        "rebid_no": np.asarray(["0"] * 5, dtype=object),
        "opening_date": np.asarray(
            ["2025-01-01"] * 2 + ["2025-02-01"] * 3,
            dtype="datetime64[us]",
        ),
        "participants": np.asarray([2, 2, 3, 3, 3]),
        "basis_amount": np.asarray([100_000_000.0] * 5),
        "estimated_price": np.asarray([90_000_000.0] * 5),
        "lower_rate": np.asarray([87.745] * 5),
        "a_value_total": np.asarray([5_000_000.0] * 5),
        "a_value_ratio": np.asarray([0.05] * 5),
        "floor_range_min": np.asarray([0.852] * 5),
        "floor_range_max": np.asarray([0.903] * 5),
        "license_limit_count": np.asarray([1.0] * 5),
        "site_region": np.asarray(["강원특별자치도 춘천시"] * 5, dtype=object),
    }
    for name in CATEGORICAL_FEATURES:
        rows.setdefault(name, np.asarray(["x"] * 5, dtype=object))
    return rows


class BidMCExperimentTests(unittest.TestCase):
    @staticmethod
    def _write_opening_master(path: Path, rows: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(dict.fromkeys(name for row in rows for name in row))
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _opening_row(
        key: str,
        opening_date: str,
        participants: int,
        status: str,
        **overrides: str,
    ) -> dict[str, str]:
        row = {
            "bidNtceNo": key,
            "bidNtceOrd": "000",
            "bidClsfcNo": "0",
            "rbidNo": "000",
            "opening_opengDt": opening_date,
            "opening_prtcptCnum": str(participants),
            "opening_progrsDivCdNm": status,
            "has_period_notice": "Y",
            "notice_cnstrtsiteRgnNm": "강원특별자치도 춘천시",
            "notice_presmptPrce": "120000000",
            "notice_sucsfbidMthdCd": "METHOD-A",
            "notice_prearngPrceDcsnMthdNm": "복수예가",
            "notice_totPrdprcNum": "15",
            "notice_drwtPrdprcNum": "4",
            "basis_rsrvtnPrceRngBgnRate": "-3",
            "basis_rsrvtnPrceRngEndRate": "+3",
            "license_names": "철근ㆍ콘크리트공사업/4994",
        }
        row.update(overrides)
        return row

    def test_notice_table_and_event_expansion_preserve_groups(self) -> None:
        rows = _synthetic_rows()
        notices = build_notice_table(rows)

        self.assertEqual(len(notices), 2)
        self.assertEqual(notices.participant_counts.tolist(), [2, 3])
        self.assertEqual(
            event_indices_for_notices(notices, np.asarray([1]), 5).tolist(),
            [2, 3, 4],
        )

    def test_expanding_folds_never_use_future_training_dates(self) -> None:
        row_count = 18
        rows = {
            "notice_no": np.asarray([str(index) for index in range(row_count)]),
            "notice_order": np.asarray(["000"] * row_count),
            "classification_no": np.asarray(["0"] * row_count),
            "rebid_no": np.asarray(["0"] * row_count),
            "opening_date": np.arange(
                np.datetime64("2025-01-01"),
                np.datetime64("2025-01-19"),
                dtype="datetime64[D]",
            ),
            "participants": np.ones(row_count, dtype=np.int64),
        }
        notices = build_notice_table(rows)
        folds = expanding_notice_folds(
            notices,
            np.arange(row_count),
            folds=3,
            initial_fraction=0.5,
        )

        self.assertEqual(len(folds), 3)
        for train, validation in folds:
            self.assertLess(
                notices.opening_dates[train].max(),
                notices.opening_dates[validation].min(),
            )

    def test_recommendation_is_seed_reproducible_without_current_n(self) -> None:
        rows = _synthetic_rows()
        notices = build_notice_table(rows)
        sampler = HistoricalParticipantSampler(
            rows,
            notices,
            np.asarray([0, 1]),
            regional_min_notices=2,
            minimum=1,
            maximum=20,
        )
        restored_sampler = HistoricalParticipantSampler.from_dict(sampler.to_dict())
        models = BidModels(
            clearance=_ClearanceModel(),  # type: ignore[arg-type]
            gap=_GapModel(),  # type: ignore[arg-type]
            clearance_iterations=1,
            gap_iterations=1,
        )
        keyword = {
            "quantiles": (0.1, 0.5, 0.9),
            "samples": 128,
            "seed": 81,
            "rule_version": "local_pm3_8down_7up_v1",
            "effective_count_power": 0.8,
        }

        first = recommend_notice(rows, 0, models, sampler, **keyword)
        second = recommend_notice(rows, 0, models, restored_sampler, **keyword)

        self.assertEqual(first, second)
        self.assertGreater(first.bid_amount, 0)
        self.assertGreater(first.estimated_success_probability, 0.0)
        self.assertEqual(first.scenarios, 128)

    def test_participant_history_loader_keeps_all_statuses_and_applies_scope(self) -> None:
        included = [
            self._opening_row("A", "2025-01-01 10:00:00", 8, "개찰완료"),
            self._opening_row("B", "2025-01-02 10:00:00", 3, "재입찰"),
            self._opening_row("C", "2025-01-03 10:00:00", 5, "유찰"),
            self._opening_row("D", "2025-01-03 12:00:00", 0, "유찰"),
            self._opening_row("E", "2025-01-04 00:00:00", 9, "개찰완료"),
        ]
        excluded = [
            self._opening_row(
                "X1",
                "2025-01-01 10:00:00",
                7,
                "유찰",
                notice_cnstrtsiteRgnNm="경기도 수원시",
            ),
            self._opening_row(
                "X2",
                "2025-01-01 10:00:00",
                7,
                "유찰",
                notice_presmptPrce="400000000",
            ),
            self._opening_row(
                "X3",
                "2025-01-01 10:00:00",
                7,
                "유찰",
                notice_totPrdprcNum="14",
            ),
            self._opening_row(
                "X4",
                "2025-01-01 10:00:00",
                7,
                "유찰",
                license_names="건축공사업/0002",
            ),
        ]
        test_root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=test_root) as temporary:
            root = Path(temporary)
            self._write_opening_master(
                root / "month_a" / "opening_master.csv", included[:3]
            )
            self._write_opening_master(
                root / "month_b" / "opening_master.csv", included[3:] + excluded
            )
            history = load_participant_history(
                str(root / "*" / "opening_master.csv"),
                required_license="철근ㆍ콘크리트공사업/4994",
                site_region_prefix="강원",
                max_estimated_price_exclusive=400_000_000,
                reserve_range_tolerance_pct=0.02,
            )

        self.assertEqual(len(history), 5)
        self.assertEqual(history.participant_counts.tolist(), [8, 3, 5, 0, 9])
        self.assertEqual(set(history.statuses.tolist()), {"개찰완료", "재입찰", "유찰"})
        self.assertEqual(set(history.award_method_codes.tolist()), {"METHOD-A"})

    def test_history_sampler_filters_minimum_and_cutoff_strictly(self) -> None:
        history = ParticipantHistory(
            notice_keys=np.asarray(["A", "B", "C", "D"]),
            opening_dates=np.asarray(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
                dtype="datetime64[us]",
            ),
            participant_counts=np.asarray([1, 5, 7, 9]),
            site_regions=np.asarray(["R"] * 4),
            estimated_prices=np.asarray([80_000_000.0] * 4),
            award_method_codes=np.asarray(["A"] * 4),
            statuses=np.asarray(["개찰완료", "재입찰", "유찰", "개찰완료"]),
        )
        sampler = HistoricalParticipantSampler.from_history(
            history,
            np.datetime64("2025-01-03"),
            regional_min_notices=1,
            minimum=2,
            maximum=100,
        )

        # N=1 is below minimum; the row exactly at the cutoff is also excluded.
        self.assertEqual(sampler.global_counts.tolist(), [5])
        self.assertEqual(sampler.cutoff_exclusive, "2025-01-03T00:00:00.000000")

    def test_participant_sampler_hierarchy_and_serialization(self) -> None:
        regions = [
            "강원특별자치도 춘천시",
            "강원특별자치도 춘천시",
            "강원특별자치도 춘천시",
            "강원특별자치도 춘천시",
            "강원특별자치도 춘천시",
            "강원특별자치도 춘천시",
            "강원특별자치도 원주시",
            "강원특별자치도 원주시",
            "강원특별자치도 원주시",
            "강원특별자치도 원주시",
        ]
        history = ParticipantHistory(
            notice_keys=np.asarray([f"K{index}" for index in range(10)]),
            opening_dates=np.arange(
                np.datetime64("2025-01-01"),
                np.datetime64("2025-01-11"),
                dtype="datetime64[D]",
            ),
            participant_counts=np.asarray([11, 11, 12, 12, 13, 13, 14, 14, 15, 15]),
            site_regions=np.asarray(regions),
            estimated_prices=np.asarray(
                [30e6, 30e6, 30e6, 30e6, 150e6, 150e6, 30e6, 30e6, 300e6, 300e6]
            ),
            award_method_codes=np.asarray(
                ["X", "X", "Y", "Y", "X", "X", "X", "X", "Y", "Y"]
            ),
            statuses=np.asarray(["개찰완료"] * 10),
        )
        sampler = HistoricalParticipantSampler.from_history(
            history,
            "2025-02-01",
            regional_min_notices=2,
            minimum=1,
            maximum=100,
        )

        def values(region: str, price: float, award: str) -> set[int]:
            return set(
                sampler.sample(
                    region,
                    estimated_price=price,
                    award_method_code=award,
                    size=1_000,
                    random_state=17,
                ).tolist()
            )

        self.assertEqual(values("강원특별자치도 춘천시", 30e6, "X"), {11})
        self.assertEqual(values("강원특별자치도 춘천시", 150e6, "Z"), {13})
        self.assertEqual(
            values("강원특별자치도 춘천시", 300e6, "Z"), {11, 12, 13}
        )
        self.assertEqual(values("다른 지역", 30e6, "Z"), {11, 12, 14})
        self.assertEqual(values("다른 지역", 700e6, "Z"), {11, 12, 13, 14, 15})

        artifact = sampler.to_dict()
        restored = HistoricalParticipantSampler.from_dict(artifact)
        self.assertEqual(artifact["schema_version"], 2)
        np.testing.assert_array_equal(
            sampler.sample(
                "강원특별자치도 춘천시",
                estimated_price=30e6,
                award_method_code="X",
                size=100,
                random_state=91,
            ),
            restored.sample(
                "강원특별자치도 춘천시",
                estimated_price=30e6,
                award_method_code="X",
                size=100,
                random_state=91,
            ),
        )


if __name__ == "__main__":
    unittest.main()
