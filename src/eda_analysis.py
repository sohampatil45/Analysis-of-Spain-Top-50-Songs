"""Exploratory Data Analysis, statistical testing, JSON metrics export, and figure generation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

STAGE_COLORS = {
    "New Entry": "#0ea5e9",
    "Growth Phase": "#10b981",
    "Peak Phase": "#f59e0b",
    "Mature Phase": "#6366f1",
    "Decline Phase": "#ef4444",
}

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _safe_mannwhitney(a: pd.Series, b: pd.Series) -> dict[str, float]:
    a_clean = a.dropna()
    b_clean = b.dropna()
    if len(a_clean) < 2 or len(b_clean) < 2:
        return {"u_stat": 0.0, "p_value": 1.0}
    stat, p_val = stats.mannwhitneyu(a_clean, b_clean, alternative="two-sided")
    return {"u_stat": round(float(stat), 2), "p_value": float(p_val)}


def run_statistical_audit(
    df: pd.DataFrame,
    lifecycle_df: pd.DataFrame,
    daily_churn: pd.DataFrame,
    monthly_churn: pd.DataFrame,
) -> dict[str, Any]:
    """Compute hypothesis tests, segment breakdowns, and lifecycle correlations."""
    exp = lifecycle_df[lifecycle_df["is_explicit"]]
    clean = lifecycle_df[~lifecycle_df["is_explicit"]]
    single = lifecycle_df[lifecycle_df["album_type"] == "single"]
    album = lifecycle_df[lifecycle_df["album_type"] == "album"]

    # Duration buckets
    dur_bins = [0, 150, 180, 210, 240, 1000]
    dur_labels = ["<2.5 min", "2.5-3.0 min", "3.0-3.5 min", "3.5-4.0 min", ">4.0 min"]
    lc_dur = lifecycle_df.copy()
    lc_dur["duration_bucket"] = pd.cut(
        lc_dur["duration_sec"], bins=dur_bins, labels=dur_labels
    )
    duration_summary = (
        lc_dur.groupby("duration_bucket", observed=False)
        .agg(
            song_count=("song_key", "count"),
            mean_days=("observed_days", "mean"),
            median_days=("observed_days", "median"),
            mean_peak=("peak_position", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Album size buckets (total_tracks)
    track_bins = [0, 1, 5, 12, 20, 100]
    track_labels = ["1 (Single)", "2-5 (EP)", "6-12 (Std Album)", "13-20 (LP)", "21+ (Deluxe)"]
    lc_trk = lifecycle_df.copy()
    lc_trk["track_bucket"] = pd.cut(
        lc_trk["total_tracks"], bins=track_bins, labels=track_labels
    )
    album_size_summary = (
        lc_trk.groupby("track_bucket", observed=False)
        .agg(
            song_count=("song_key", "count"),
            mean_days=("observed_days", "mean"),
            median_days=("observed_days", "median"),
            mean_stability=("stability_score", "mean"),
            mean_peak=("peak_position", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Correlations
    dur_corr_r, dur_corr_p = stats.spearmanr(
        lifecycle_df["duration_sec"], lifecycle_df["observed_days"]
    )
    trk_corr_r, trk_corr_p = stats.spearmanr(
        lifecycle_df["total_tracks"], lifecycle_df["stability_score"]
    )
    pop_valid = df.dropna(subset=["popularity_valid"])
    pop_pos_r, pop_pos_p = stats.spearmanr(
        pop_valid["popularity_valid"], pop_valid["position"]
    )

    # Stage summary
    stage_summary = (
        df.groupby("lifecycle_stage")
        .agg(
            snapshot_rows=("song_key", "count"),
            unique_songs=("song_key", "nunique"),
            mean_position=("position", "mean"),
            mean_popularity=("popularity_valid", "mean"),
            explicit_pct=("is_explicit", "mean"),
            single_pct=("album_type", lambda s: (s == "single").mean()),
        )
        .reindex(STAGE_ORDER)
        .reset_index()
    )
    stage_summary["share_pct"] = stage_summary["snapshot_rows"] / len(df) * 100.0
    stage_summary["explicit_pct"] *= 100.0
    stage_summary["single_pct"] *= 100.0

    # Top artists & top longest-running songs
    top_songs = (
        lifecycle_df.head(10)[
            [
                "song",
                "artist",
                "observed_days",
                "peak_position",
                "time_to_peak_days",
                "album_type",
                "is_explicit",
                "mean_popularity",
            ]
        ]
        .to_dict(orient="records")
    )
    top_artists = (
        df.groupby("canonical_artist")
        .agg(
            chart_appearances=("song_key", "count"),
            unique_songs=("song_key", "nunique"),
            best_peak=("position", "min"),
            mean_position=("position", "mean"),
        )
        .sort_values("chart_appearances", ascending=False)
        .head(10)
        .reset_index()
        .to_dict(orient="records")
    )

    # Freshness vs catalog cohort share
    fresh_share = float((df["days_since_entry"] <= 30).mean() * 100.0)
    catalog_90d_share = float((df["days_since_entry"] > 90).mean() * 100.0)
    debut_at_peak_pct = float((lifecycle_df["time_to_peak_days"] == 0).mean() * 100.0)

    return {
        "explicit_vs_clean": {
            "explicit_song_count": int(len(exp)),
            "clean_song_count": int(len(clean)),
            "explicit_chart_share_pct": round(float(df["is_explicit"].mean() * 100.0), 2),
            "explicit_mean_days": round(float(exp["observed_days"].mean()), 2),
            "clean_mean_days": round(float(clean["observed_days"].mean()), 2),
            "explicit_median_days": round(float(exp["observed_days"].median()), 2),
            "clean_median_days": round(float(clean["observed_days"].median()), 2),
            "explicit_mean_peak": round(float(exp["peak_position"].mean()), 2),
            "clean_mean_peak": round(float(clean["peak_position"].mean()), 2),
            "explicit_mean_pop": round(float(exp["mean_popularity"].mean()), 2),
            "clean_mean_pop": round(float(clean["mean_popularity"].mean()), 2),
            "mannwhitney_days": _safe_mannwhitney(exp["observed_days"], clean["observed_days"]),
            "mannwhitney_peak": _safe_mannwhitney(exp["peak_position"], clean["peak_position"]),
        },
        "single_vs_album": {
            "single_song_count": int(len(single)),
            "album_song_count": int(len(album)),
            "single_chart_share_pct": round(float((df["album_type"] == "single").mean() * 100.0), 2),
            "single_mean_days": round(float(single["observed_days"].mean()), 2),
            "album_mean_days": round(float(album["observed_days"].mean()), 2),
            "single_median_days": round(float(single["observed_days"].median()), 2),
            "album_median_days": round(float(album["observed_days"].median()), 2),
            "single_mean_peak": round(float(single["peak_position"].mean()), 2),
            "album_mean_peak": round(float(album["peak_position"].mean()), 2),
            "mannwhitney_days": _safe_mannwhitney(single["observed_days"], album["observed_days"]),
        },
        "correlations": {
            "duration_vs_longevity_spearman_r": round(float(dur_corr_r), 4),
            "duration_vs_longevity_p": float(dur_corr_p),
            "total_tracks_vs_stability_spearman_r": round(float(trk_corr_r), 4),
            "total_tracks_vs_stability_p": float(trk_corr_p),
            "popularity_vs_position_spearman_r": round(float(pop_pos_r), 4),
            "popularity_vs_position_p": float(pop_pos_p),
        },
        "market_freshness": {
            "fresh_le30d_chart_share_pct": round(fresh_share, 2),
            "mature_gt90d_chart_share_pct": round(catalog_90d_share, 2),
            "debut_at_peak_pct": round(debut_at_peak_pct, 2),
            "one_week_exit_pct": round(float((lifecycle_df["observed_days"] <= 7).mean() * 100.0), 2),
            "re_entry_song_pct": round(float((lifecycle_df["re_entry_count"] > 0).mean() * 100.0), 2),
        },
        "duration_buckets": duration_summary,
        "album_size_buckets": album_size_summary,
        "stage_summary": stage_summary.round(2).to_dict(orient="records"),
        "monthly_churn": monthly_churn.round(2).to_dict(orient="records"),
        "top_longest_songs": top_songs,
        "top_artists": top_artists,
    }


def generate_figures(
    df: pd.DataFrame,
    lifecycle_df: pd.DataFrame,
    daily_churn: pd.DataFrame,
    monthly_churn: pd.DataFrame,
) -> list[Path]:
    """Create 7 publication-ready PNG figures for the research paper and dashboard."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Daily churn & rolling rotation
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    valid = daily_churn.iloc[1:]
    ax1.bar(valid["date"], valid["entries"], width=1.0, alpha=0.35, color="#0ea5e9", label="Daily Entries (New Tracks)")
    ax1.plot(valid["date"], valid["rolling_14d_churn_pct"], color="#0f172a", linewidth=2, label="14-Day Rolling Churn (%)")
    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.set_ylim(0, max(valid["entries"].max() * 1.2, 10))
    ax1_r.set_ylabel("Daily Entries")
    ax1.set_title("Spain Top 50 Daily Playlist Churn & 14-Day Rolling Rotation Rate")
    ax1.set_ylabel("Churn Rate (%) / Entries")
    ax1.legend(loc="upper left")

    x_m = np.arange(len(monthly_churn))
    ax2.bar(x_m - 0.18, monthly_churn["avg_daily_entries"], width=0.36, color="#6366f1", label="Avg Daily Entries")
    ax2.bar(x_m + 0.18, monthly_churn["avg_churn_pct"], width=0.36, color="#f59e0b", label="Avg Churn Rate (%)")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(monthly_churn["year_month"], rotation=45, ha="right")
    ax2.set_title("Monthly Playlist Rotation Intensity (May 2024 – Nov 2025)")
    ax2.legend()
    plt.tight_layout()
    p1 = FIGURES_DIR / "fig1_daily_churn_rotation.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    generated.append(p1)

    # 2. Lifecycle stage distribution & average rank/popularity
    stage_stats = (
        df.groupby("lifecycle_stage")
        .agg(
            share=("song_key", lambda s: len(s) / len(df) * 100),
            mean_pos=("position", "mean"),
            mean_pop=("popularity_valid", "mean"),
        )
        .reindex(STAGE_ORDER)
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    colors = [STAGE_COLORS[s] for s in STAGE_ORDER]
    bars = ax1.barh(STAGE_ORDER[::-1], stage_stats["share"].iloc[::-1], color=colors[::-1])
    for b, val in zip(bars, stage_stats["share"].iloc[::-1]):
        ax1.text(val + 0.4, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold")
    ax1.set_xlim(0, stage_stats["share"].max() * 1.18)
    ax1.set_xlabel("Share of All Playlist Snapshots (%)")
    ax1.set_title("Lifecycle Stage Share Across Spain Top 50")

    x_s = np.arange(len(STAGE_ORDER))
    ax2.plot(x_s, stage_stats["mean_pos"], marker="o", linewidth=2.4, color="#ef4444", label="Mean Rank (Lower = Better)")
    ax2.invert_yaxis()
    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x_s, stage_stats["mean_pop"], marker="s", linewidth=2.4, color="#10b981", label="Mean Popularity")
    ax2.set_xticks(x_s)
    ax2.set_xticklabels(STAGE_ORDER, rotation=25, ha="right")
    ax2.set_ylabel("Mean Playlist Rank")
    ax2_r.set_ylabel("Mean Popularity Score")
    ax2.set_title("Rank & Popularity Profile Across Lifecycle Stages")
    plt.tight_layout()
    p2 = FIGURES_DIR / "fig2_lifecycle_stage_distribution.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    generated.append(p2)

    # 3. Song lifecycle trajectories (Top 6 longest-charting tracks)
    top6 = lifecycle_df.head(6)["song_key"].tolist()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    palette = ["#0ea5e9", "#10b981", "#f59e0b", "#6366f1", "#ec4899", "#ef4444"]
    for idx, sk in enumerate(top6):
        sub = df[df["song_key"] == sk].sort_values("date")
        label = f"{sub['canonical_song'].iloc[0]} — {sub['canonical_artist'].iloc[0]}"
        ax.plot(sub["days_since_entry"], sub["rolling_7d_pos"], linewidth=2.0, color=palette[idx], label=label[:42])
    ax.invert_yaxis()
    ax.set_ylim(51, 0)
    ax.set_xlabel("Days Since Chart Entry")
    ax.set_ylabel("7-Day Smoothed Rank (1 = Top)")
    ax.set_title("Lifecycle Trajectories of Top 6 Longest-Surviving Spain Top 50 Songs")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    p3 = FIGURES_DIR / "fig3_song_lifecycle_trajectories.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    generated.append(p3)

    # 4. Explicit vs Clean content maturity comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    exp_days = lifecycle_df.loc[lifecycle_df["is_explicit"], "observed_days"]
    cln_days = lifecycle_df.loc[~lifecycle_df["is_explicit"], "observed_days"]
    bp = ax1.boxplot([cln_days, exp_days], tick_labels=["Clean (Non-Explicit)", "Explicit"], patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#0ea5e9", "#ef4444"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax1.set_ylabel("Observed Days on Playlist")
    ax1.set_title(f"Longevity Distribution: Clean (Mean {cln_days.mean():.1f}d) vs Explicit ({exp_days.mean():.1f}d)")

    stage_exp = (
        pd.crosstab(df["lifecycle_stage"], df["is_explicit"], normalize="index")
        .reindex(STAGE_ORDER)
        * 100.0
    )
    x_st = np.arange(len(STAGE_ORDER))
    ax2.bar(x_st, stage_exp[False], label="Clean (%)", color="#0ea5e9")
    ax2.bar(x_st, stage_exp[True], bottom=stage_exp[False], label="Explicit (%)", color="#ef4444")
    ax2.set_xticks(x_st)
    ax2.set_xticklabels(STAGE_ORDER, rotation=25, ha="right")
    ax2.set_ylabel("Share Within Stage (%)")
    ax2.set_title("Explicit vs Clean Composition by Lifecycle Stage")
    ax2.legend()
    plt.tight_layout()
    p4 = FIGURES_DIR / "fig4_explicit_vs_clean_maturity.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    generated.append(p4)

    # 5. Single vs Album longevity & Album Size (total_tracks) stability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    s_days = lifecycle_df.loc[lifecycle_df["album_type"] == "single", "observed_days"]
    a_days = lifecycle_df.loc[lifecycle_df["album_type"] == "album", "observed_days"]
    bp2 = ax1.boxplot([s_days, a_days], tick_labels=["Single", "Album"], patch_artist=True, showfliers=False)
    for patch, color in zip(bp2["boxes"], ["#10b981", "#6366f1"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax1.set_ylabel("Observed Days on Playlist")
    ax1.set_title(f"Single (Mean {s_days.mean():.1f}d) vs Album ({a_days.mean():.1f}d) Longevity")

    trk_bins = [0, 1, 5, 12, 20, 100]
    trk_labels = ["1\n(Single)", "2-5\n(EP)", "6-12\n(Album)", "13-20\n(LP)", "21+\n(Deluxe)"]
    lc_tmp = lifecycle_df.copy()
    lc_tmp["trk_grp"] = pd.cut(lc_tmp["total_tracks"], bins=trk_bins, labels=trk_labels)
    grp_stab = lc_tmp.groupby("trk_grp", observed=False)["observed_days"].mean()
    ax2.bar(trk_labels, grp_stab.values, color="#6366f1", alpha=0.85)
    for i, v in enumerate(grp_stab.values):
        ax2.text(i, v + 1.2, f"{v:.1f}d", ha="center", fontweight="bold", fontsize=9)
    ax2.set_ylabel("Mean Days on Playlist")
    ax2.set_title("Release Track Count vs Playlist Longevity")
    plt.tight_layout()
    p5 = FIGURES_DIR / "fig5_single_vs_album_longevity.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    generated.append(p5)

    # 6. Duration vs retention & Popularity vs Chart Age
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    dur_bins = [0, 150, 180, 210, 240, 1000]
    dur_labels = ["<2.5m", "2.5-3.0m", "3.0-3.5m", "3.5-4.0m", ">4.0m"]
    lc_tmp["dur_grp"] = pd.cut(lc_tmp["duration_sec"], bins=dur_bins, labels=dur_labels)
    dur_mean = lc_tmp.groupby("dur_grp", observed=False)["observed_days"].mean()
    ax1.bar(dur_labels, dur_mean.values, color="#0ea5e9", alpha=0.85)
    for i, v in enumerate(dur_mean.values):
        ax1.text(i, v + 1.0, f"{v:.1f}d", ha="center", fontweight="bold", fontsize=9)
    ax1.set_ylabel("Mean Days on Playlist")
    ax1.set_xlabel("Song Duration Bracket")
    ax1.set_title("Song Duration vs Playlist Retention")

    pop_age = (
        df.dropna(subset=["popularity_valid"])
        .assign(age_week=((df["days_since_entry"] - 1) // 7) + 1)
        .query("age_week <= 26")
        .groupby("age_week")
        .agg(mean_pop=("popularity_valid", "mean"), mean_pos=("position", "mean"))
    )
    ax2.plot(pop_age.index, pop_age["mean_pop"], marker="o", color="#10b981", linewidth=2.2, label="Mean Popularity")
    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(pop_age.index, pop_age["mean_pos"], marker="s", color="#ef4444", linewidth=2.0, linestyle="--", label="Mean Rank")
    ax2_r.invert_yaxis()
    ax2.set_xlabel("Weeks Since Chart Entry")
    ax2.set_ylabel("Mean Popularity Score", color="#10b981")
    ax2_r.set_ylabel("Mean Chart Rank", color="#ef4444")
    ax2.set_title("Popularity Maturity & Rank Decay Over First 26 Weeks")
    plt.tight_layout()
    p6 = FIGURES_DIR / "fig6_duration_and_popularity_dynamics.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    generated.append(p6)

    # 7. Monthly Stability Index vs Unique Songs
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    x_m = np.arange(len(monthly_churn))
    ax1.bar(x_m, monthly_churn["unique_songs"], color="#cbd5e1", label="Unique Songs in Month")
    ax1.set_ylabel("Unique Songs Charting", color="#475569")
    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x_m, monthly_churn["stability_index"], marker="o", linewidth=2.4, color="#6366f1", label="Stability Index")
    ax1_r.set_ylabel("Monthly Stability Index", color="#6366f1")
    ax1.set_xticks(x_m)
    ax1.set_xticklabels(monthly_churn["year_month"], rotation=45, ha="right")
    ax1.set_title("Monthly Playlist Stability Index vs Catalog Breadth (Unique Songs)")
    plt.tight_layout()
    p7 = FIGURES_DIR / "fig7_monthly_rotation_volatility.png"
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    generated.append(p7)

    return generated


def main() -> None:
    df, validation = load_and_validate_data()
    lifecycle_df = build_song_lifecycle_table(df)
    daily_churn, monthly_churn = compute_playlist_churn(df)
    kpis = compute_kpis(df, lifecycle_df, daily_churn)
    audit = run_statistical_audit(df, lifecycle_df, daily_churn, monthly_churn)
    figs = generate_figures(df, lifecycle_df, daily_churn, monthly_churn)

    payload = {
        "validation": asdict(validation),
        "kpis": kpis,
        "audit": audit,
        "figures": [f.name for f in figs],
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "eda_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to {out_path} and {len(figs)} figures.")


if __name__ == "__main__":
    main()
