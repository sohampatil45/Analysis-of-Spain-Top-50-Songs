"""Unit and dataset integrity tests for the Atlantic Spain Top 50 pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import (
    STAGE_ORDER,
    build_song_lifecycle_table,
    compute_kpis,
    compute_playlist_churn,
    load_and_validate_data,
)


class TestAtlanticSpainPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.validation = load_and_validate_data()
        cls.lifecycle = build_song_lifecycle_table(cls.df)
        cls.daily_churn, cls.monthly_churn = compute_playlist_churn(cls.df)
        cls.kpis = compute_kpis(cls.df, cls.lifecycle, cls.daily_churn)

    def test_exact_50_per_day_and_deduplication(self) -> None:
        self.assertTrue(self.validation.all_observed_dates_have_50)
        self.assertEqual(self.validation.cleaned_rows, self.validation.observed_dates * 50)
        self.assertEqual(self.validation.duplicate_snapshot_rows_removed, 50)
        self.assertTrue((self.df.groupby("date").size() == 50).all())

    def test_normalization_and_lifecycle_completeness(self) -> None:
        self.assertEqual(len(self.lifecycle), self.validation.normalized_unique_songs)
        self.assertTrue((self.lifecycle["observed_days"] >= 1).all())
        self.assertTrue((self.lifecycle["peak_position"] >= 1).all())
        self.assertTrue((self.lifecycle["peak_position"] <= 50).all())
        self.assertTrue((self.lifecycle["time_to_peak_days"] >= 0).all())

    def test_all_five_lifecycle_stages_present(self) -> None:
        observed_stages = set(self.df["lifecycle_stage"].unique())
        self.assertEqual(observed_stages, set(STAGE_ORDER))

    def test_churn_and_kpis_bounds(self) -> None:
        self.assertEqual(len(self.daily_churn), self.validation.observed_dates)
        self.assertGreater(self.kpis["avg_days_on_playlist"], 0)
        self.assertGreater(self.kpis["playlist_churn_rate_pct"], 0)
        self.assertLessEqual(self.kpis["retention_stability_index"], 100.0)
        self.assertGreater(self.kpis["single_vs_album_longevity_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
