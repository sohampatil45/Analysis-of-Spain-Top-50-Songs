"""Data validation, song lifecycle construction, stage classification, and KPI engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

STAGE_ORDER = [
    "New Entry",
    "Growth Phase",
    "Peak Phase",
    "Mature Phase",
    "Decline Phase",
]

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "Atlantic_Spain.csv.gz"
)


def normalize_text(value: Any) -> str:
    """Normalize song or artist text using Unicode NFC, whitespace collapse, and lowercase."""
    text = unicodedata.normalize("NFC", str(value)).strip()
    return " ".join(text.split()).lower()


def clean_display_text(value: Any) -> str:
    """Clean display text while preserving original casing."""
    text = unicodedata.normalize("NFC", str(value)).strip()
    return " ".join(text.split())


@dataclass
class ValidationReport:
    raw_rows: int
    cleaned_rows: int
    duplicate_snapshot_rows_removed: int
    observed_dates: int
    calendar_span_days: int
    missing_calendar_dates: list[str]
    all_observed_dates_have_50: bool
    raw_unique_songs: int
    normalized_unique_songs: int
    popularity_zero_rows: int
    album_type_transition_songs: int
    explicit_transition_songs: int


def load_and_validate_data(
    data_path: str | Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Load dataset, enforce 50 entries/day, normalize song/artist identities, and audit anomalies."""
    raw = pd.read_csv(data_path)
    raw_rows = int(len(raw))

    raw["date"] = pd.to_datetime(raw["date"], format="%d-%m-%Y")
    raw["song_display"] = raw["song"].map(clean_display_text)
    raw["artist_display"] = raw["artist"].map(clean_display_text)
    raw["song_norm"] = raw["song"].map(normalize_text)
    raw["artist_norm"] = raw["artist"].map(normalize_text)
    raw["song_key"] = raw["song_norm"] + " || " + raw["artist_norm"]

    raw_unique_songs = int(raw[["song", "artist"]].drop_duplicates().shape[0])
    normalized_unique_songs = int(raw["song_key"].nunique())

    # Deduplicate same-date snapshots (e.g., 2025-03-01 double snapshot) keeping latest row per (date, position)
    df = (
        raw.sort_values(["date", "position"])
        .drop_duplicates(subset=["date", "position"], keep="last")
        .sort_values(["date", "position"])
        .reset_index(drop=True)
    )
    cleaned_rows = int(len(df))
    dup_removed = raw_rows - cleaned_rows

    counts_per_day = df.groupby("date").size()
    all_50 = bool((counts_per_day == 50).all())

    full_calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    observed_index = pd.DatetimeIndex(df["date"].unique()).sort_values()
    missing_dates = [d.strftime("%Y-%m-%d") for d in full_calendar.difference(observed_index)]

    # Track metadata transitions across a song's chart run
    grouped_song = df.groupby("song_key")
    album_transitions = int((grouped_song["album_type"].nunique() > 1).sum())
    explicit_transitions = int((grouped_song["is_explicit"].nunique() > 1).sum())

    # Map canonical display names (mode) and entry date
    canonical_song = grouped_song["song_display"].agg(lambda s: s.mode().iloc[0])
    canonical_artist = grouped_song["artist_display"].agg(lambda s: s.mode().iloc[0])
    entry_dates = grouped_song["date"].min()
    exit_dates = grouped_song["date"].max()

    df["canonical_song"] = df["song_key"].map(canonical_song)
    df["canonical_artist"] = df["song_key"].map(canonical_artist)
    df["entry_date"] = df["song_key"].map(entry_dates)
    df["exit_date"] = df["song_key"].map(exit_dates)
    df["days_since_entry"] = (df["date"] - df["entry_date"]).dt.days + 1
    df["duration_sec"] = df["duration_ms"] / 1000.0
    df["duration_min"] = df["duration_ms"] / 60000.0
    df["popularity_valid"] = df["popularity"].where(df["popularity"] > 0, np.nan)
    df["year_month"] = df["date"].dt.to_period("M").astype(str)

    # Sort by song & date to compute daily rank momentum
    df = df.sort_values(["song_key", "date"]).reset_index(drop=True)
    df["prev_position"] = df.groupby("song_key")["position"].shift(1)
    df["rank_change"] = df["prev_position"] - df["position"]  # positive = improved rank
    df["rolling_3d_pos"] = (
        df.groupby("song_key")["position"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    df["rolling_7d_pos"] = (
        df.groupby("song_key")["position"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    df["peak_so_far"] = df.groupby("song_key")["position"].cummin()

    # Classify each daily appearance into the 5 lifecycle stages
    df["lifecycle_stage"] = _classify_daily_stage(df)
    df = df.sort_values(["date", "position"]).reset_index(drop=True)

    report = ValidationReport(
        raw_rows=raw_rows,
        cleaned_rows=cleaned_rows,
        duplicate_snapshot_rows_removed=dup_removed,
        observed_dates=int(len(observed_index)),
        calendar_span_days=int(len(full_calendar)),
        missing_calendar_dates=missing_dates,
        all_observed_dates_have_50=all_50,
        raw_unique_songs=raw_unique_songs,
        normalized_unique_songs=normalized_unique_songs,
        popularity_zero_rows=int((df["popularity"] == 0).sum()),
        album_type_transition_songs=album_transitions,
        explicit_transition_songs=explicit_transitions,
    )
    return df, report


def _classify_daily_stage(df: pd.DataFrame) -> pd.Series:
    """Assign each song-day snapshot to one of the 5 lifecycle stages.

    Priority order:
    1. New Entry: within first 7 calendar days of entry (`days_since_entry <= 7`).
    2. Peak Phase: Top 10 rank stability (`position <= 10`).
    3. Growth Phase: improving rank momentum (`rolling_3d_pos < rolling_7d_pos - 0.5` or `rank_change > 0` while approaching peak).
    4. Decline Phase: rank deterioration (`position > 35` or `rolling_3d_pos > rolling_7d_pos + 1.0`).
    5. Mature Phase: stable mid-chart persistence (`11 <= position <= 35` with stable trajectory).
    """
    is_new = df["days_since_entry"] <= 7
    is_peak = df["position"] <= 10
    is_growth = (df["rolling_3d_pos"] < df["rolling_7d_pos"] - 0.5) | (
        (df["rank_change"].fillna(0) >= 2) & (df["position"] <= 35)
    )
    is_decline = (df["position"] > 35) | (
        df["rolling_3d_pos"] > df["rolling_7d_pos"] + 1.0
    )

    conditions = [is_new, is_peak, is_growth, is_decline]
    choices = ["New Entry", "Peak Phase", "Growth Phase", "Decline Phase"]
    return pd.Series(
        np.select(conditions, choices, default="Mature Phase"),
        index=df.index,
    )


def build_song_lifecycle_table(df: pd.DataFrame) -> pd.DataFrame:
    """Construct song-level lifecycle metrics for all normalized tracks."""
    observed_dates = pd.Index(sorted(df["date"].unique()))
    date_to_idx = {d: i for i, d in enumerate(observed_dates)}
    max_observed_date = observed_dates[-1]

    work = df.sort_values(["song_key", "date"]).copy()
    work["obs_idx"] = work["date"].map(date_to_idx)

    rows: list[dict[str, Any]] = []
    for song_key, grp in work.groupby("song_key", sort=False):
        grp = grp.sort_values("date")
        entry_date = grp["date"].iloc[0]
        exit_date = grp["date"].iloc[-1]
        observed_days = int(len(grp))
        calendar_span = int((exit_date - entry_date).days + 1)

        peak_pos = int(grp["position"].min())
        peak_row = grp.loc[grp["position"].idxmin()]
        peak_date = peak_row["date"]
        time_to_peak = int((peak_date - entry_date).days)

        # Popularity metrics ignoring 0-value API dropouts where possible
        valid_pop = grp["popularity_valid"].dropna()
        if len(valid_pop) > 0:
            mean_pop = float(valid_pop.mean())
            peak_pop = float(valid_pop.max())
            peak_pop_idx = valid_pop.idxmax()
            peak_pop_date = grp.loc[peak_pop_idx, "date"]
            time_to_peak_pop = int((peak_pop_date - entry_date).days)
            entry_pop = float(valid_pop.iloc[0])
            exit_pop = float(valid_pop.iloc[-1])
        else:
            mean_pop = 0.0
            peak_pop = 0.0
            time_to_peak_pop = 0
            entry_pop = 0.0
            exit_pop = 0.0

        # Re-entry count: number of snapshot gaps > 1 observed day
        idx_diffs = grp["obs_idx"].diff().fillna(1)
        re_entry_count = int((idx_diffs > 1).sum())

        # Rank volatility (std of daily rank) & linear rank slope
        rank_std = float(grp["position"].std(ddof=0)) if observed_days > 1 else 0.0
        if observed_days > 1:
            x = np.arange(observed_days, dtype=float)
            slope = float(np.polyfit(x, grp["position"].to_numpy(dtype=float), 1)[0])
        else:
            slope = 0.0

        # Dominant stage (excluding New Entry when song survived >7 days to show mature profile)
        stage_counts = grp["lifecycle_stage"].value_counts()
        dominant_stage = str(stage_counts.index[0])
        latest_stage = str(grp["lifecycle_stage"].iloc[-1])

        top10_days = int((grp["position"] <= 10).sum())
        top25_days = int((grp["position"] <= 25).sum())

        # Canonical song metadata (mode for categorical attributes)
        album_type = str(grp["album_type"].mode().iloc[0])
        entry_album_type = str(grp["album_type"].iloc[0])
        is_explicit = bool(grp["is_explicit"].mode().iloc[0])
        total_tracks = int(grp["total_tracks"].median())
        duration_ms = int(grp["duration_ms"].median())
        cover_url = str(grp["album_cover_url"].iloc[-1])

        rows.append(
            {
                "song_key": song_key,
                "song": str(grp["canonical_song"].iloc[0]),
                "artist": str(grp["canonical_artist"].iloc[0]),
                "entry_date": entry_date,
                "exit_date": exit_date,
                "is_censored_end": bool(exit_date == max_observed_date),
                "observed_days": observed_days,
                "calendar_span_days": calendar_span,
                "entry_position": int(grp["position"].iloc[0]),
                "exit_position": int(grp["position"].iloc[-1]),
                "peak_position": peak_pos,
                "peak_date": peak_date,
                "time_to_peak_days": time_to_peak,
                "mean_position": float(grp["position"].mean()),
                "rank_volatility": rank_std,
                "rank_slope": slope,
                "top10_days": top10_days,
                "top25_days": top25_days,
                "re_entry_count": re_entry_count,
                "mean_popularity": mean_pop,
                "peak_popularity": peak_pop,
                "entry_popularity": entry_pop,
                "exit_popularity": exit_pop,
                "time_to_peak_pop_days": time_to_peak_pop,
                "album_type": album_type,
                "entry_album_type": entry_album_type,
                "is_explicit": is_explicit,
                "total_tracks": total_tracks,
                "duration_ms": duration_ms,
                "duration_sec": duration_ms / 1000.0,
                "dominant_stage": dominant_stage,
                "latest_stage": latest_stage,
                "album_cover_url": cover_url,
            }
        )

    lifecycle_df = pd.DataFrame(rows)
    lifecycle_df["entry_month"] = lifecycle_df["entry_date"].dt.to_period("M").astype(str)
    lifecycle_df["stability_score"] = (
        lifecycle_df["observed_days"] / (1.0 + lifecycle_df["rank_volatility"])
    )
    return lifecycle_df.sort_values(
        ["observed_days", "peak_position"], ascending=[False, True]
    ).reset_index(drop=True)


def compute_playlist_churn(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily entry/exit churn metrics and monthly rotation summary."""
    dates = sorted(df["date"].unique())
    by_date = {
        d: set(g["song_key"].tolist())
        for d, g in df.groupby("date", sort=True)
    }
    pos_by_date = {
        d: g.set_index("song_key")["position"].to_dict()
        for d, g in df.groupby("date", sort=True)
    }

    daily_rows: list[dict[str, Any]] = []
    for idx, d in enumerate(dates):
        cur_set = by_date[d]
        cur_pos = pos_by_date[d]
        if idx == 0:
            entries = 0
            exits = 0
            retained = len(cur_set)
            churn_rate = 0.0
            mean_abs_rank_shift = 0.0
        else:
            prev_d = dates[idx - 1]
            prev_set = by_date[prev_d]
            prev_pos = pos_by_date[prev_d]
            entered_keys = cur_set - prev_set
            exited_keys = prev_set - cur_set
            retained_keys = cur_set & prev_set
            entries = len(entered_keys)
            exits = len(exited_keys)
            retained = len(retained_keys)
            churn_rate = entries / 50.0
            shifts = [abs(cur_pos[k] - prev_pos[k]) for k in retained_keys]
            mean_abs_rank_shift = float(np.mean(shifts)) if shifts else 0.0

        day_slice = df[df["date"] == d]
        daily_rows.append(
            {
                "date": d,
                "entries": entries,
                "exits": exits,
                "retained": retained,
                "churn_rate": churn_rate,
                "churn_pct": churn_rate * 100.0,
                "mean_abs_rank_shift": mean_abs_rank_shift,
                "explicit_share": float(day_slice["is_explicit"].mean()),
                "single_share": float((day_slice["album_type"] == "single").mean()),
                "mean_popularity": float(day_slice["popularity_valid"].mean()),
            }
        )

    daily_churn = pd.DataFrame(daily_rows)
    daily_churn["rolling_14d_churn_pct"] = (
        daily_churn["churn_pct"].rolling(14, min_periods=1).mean()
    )
    daily_churn["year_month"] = daily_churn["date"].dt.to_period("M").astype(str)

    # Monthly summary (exclude day-0 baseline from churn average)
    churn_valid = daily_churn.iloc[1:].copy()
    monthly_churn = (
        churn_valid.groupby("year_month", as_index=False)
        .agg(
            observed_days=("date", "count"),
            total_entries=("entries", "sum"),
            total_exits=("exits", "sum"),
            avg_daily_entries=("entries", "mean"),
            avg_churn_pct=("churn_pct", "mean"),
            avg_rank_shift=("mean_abs_rank_shift", "mean"),
            explicit_share=("explicit_share", "mean"),
            single_share=("single_share", "mean"),
        )
    )
    unique_by_month = (
        df.groupby("year_month")["song_key"].nunique().rename("unique_songs")
    )
    monthly_churn = monthly_churn.merge(unique_by_month, on="year_month", how="left")
    monthly_churn["stability_index"] = (
        (100.0 - monthly_churn["avg_churn_pct"])
        / (1.0 + monthly_churn["avg_rank_shift"] / 10.0)
    )
    return daily_churn, monthly_churn


def compute_kpis(
    df: pd.DataFrame,
    lifecycle_df: pd.DataFrame,
    daily_churn: pd.DataFrame,
) -> dict[str, Any]:
    """Compute the 6 core strategic KPIs required by Atlantic Recording Corporation."""
    avg_days = float(lifecycle_df["observed_days"].mean())
    median_days = float(lifecycle_df["observed_days"].median())
    avg_time_to_peak = float(lifecycle_df["time_to_peak_days"].mean())
    median_time_to_peak = float(lifecycle_df["time_to_peak_days"].median())

    valid_churn = daily_churn.iloc[1:] if len(daily_churn) > 1 else daily_churn
    churn_rate_pct = float(valid_churn["churn_pct"].mean()) if len(valid_churn) else 0.0
    avg_daily_entries = float(valid_churn["entries"].mean()) if len(valid_churn) else 0.0

    # Retention Stability Index (0-100): combines 30-day survival rate, retention complement, and Top-25 dwell share
    survival_30d = float((lifecycle_df["observed_days"] >= 30).mean())
    retention_complement = max(0.0, 1.0 - churn_rate_pct / 100.0)
    top25_dwell = float((df["position"] <= 25).mean())
    avg_rank_shift = float(valid_churn["mean_abs_rank_shift"].mean()) if len(valid_churn) else 0.0
    rank_stability_component = 1.0 / (1.0 + avg_rank_shift / 5.0)
    retention_stability_index = round(
        100.0 * (0.4 * survival_30d + 0.35 * retention_complement + 0.25 * rank_stability_component),
        2,
    )

    # Explicit Content Lifecycle Score: relative longevity & stability composite (Explicit vs Clean)
    exp_df = lifecycle_df[lifecycle_df["is_explicit"]]
    clean_df = lifecycle_df[~lifecycle_df["is_explicit"]]
    exp_days = float(exp_df["observed_days"].mean()) if len(exp_df) else 0.0
    clean_days = float(clean_df["observed_days"].mean()) if len(clean_df) else 0.0
    exp_peak = float(exp_df["peak_position"].mean()) if len(exp_df) else 50.0
    clean_peak = float(clean_df["peak_position"].mean()) if len(clean_df) else 50.0
    explicit_lifecycle_score = round(
        100.0 * (exp_days / clean_days) * (clean_peak / exp_peak)
        if clean_days > 0 and exp_peak > 0
        else 0.0,
        2,
    )
    explicit_longevity_ratio = round(exp_days / clean_days, 3) if clean_days > 0 else 0.0

    # Single vs Album Longevity Ratio
    single_df = lifecycle_df[lifecycle_df["album_type"] == "single"]
    album_df = lifecycle_df[lifecycle_df["album_type"] == "album"]
    single_days = float(single_df["observed_days"].mean()) if len(single_df) else 0.0
    album_days = float(album_df["observed_days"].mean()) if len(album_df) else 0.0
    single_vs_album_ratio = round(single_days / album_days, 3) if album_days > 0 else 0.0

    return {
        "total_songs": int(len(lifecycle_df)),
        "total_snapshots": int(df["date"].nunique()),
        "avg_days_on_playlist": round(avg_days, 2),
        "median_days_on_playlist": round(median_days, 2),
        "entry_to_peak_days_mean": round(avg_time_to_peak, 2),
        "entry_to_peak_days_median": round(median_time_to_peak, 2),
        "playlist_churn_rate_pct": round(churn_rate_pct, 2),
        "avg_daily_entries": round(avg_daily_entries, 2),
        "avg_daily_rank_shift": round(avg_rank_shift, 2),
        "survival_30d_pct": round(survival_30d * 100.0, 2),
        "retention_stability_index": retention_stability_index,
        "explicit_lifecycle_score": explicit_lifecycle_score,
        "explicit_longevity_ratio": explicit_longevity_ratio,
        "explicit_avg_days": round(exp_days, 2),
        "clean_avg_days": round(clean_days, 2),
        "single_vs_album_longevity_ratio": single_vs_album_ratio,
        "single_avg_days": round(single_days, 2),
        "album_avg_days": round(album_days, 2),
        "top25_dwell_pct": round(top25_dwell * 100.0, 2),
    }


if __name__ == "__main__":
    data, validation = load_and_validate_data()
    lifecycle = build_song_lifecycle_table(data)
    daily_c, monthly_c = compute_playlist_churn(data)
    kpis = compute_kpis(data, lifecycle, daily_c)
    print("Validation:", validation)
    print("KPIs:", kpis)
    print("Stage breakdown:\n", data["lifecycle_stage"].value_counts())
