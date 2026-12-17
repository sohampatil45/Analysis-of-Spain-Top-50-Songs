"""Interactive Streamlit Dashboard: Spain Top 50 Content Maturity, Release Lifecycle & Playlist Rotation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import (
    STAGE_ORDER,
    build_song_lifecycle_table,
    compute_kpis,
    compute_playlist_churn,
    load_and_validate_data,
)

STAGE_COLORS = {
    "New Entry": "#0ea5e9",
    "Growth Phase": "#10b981",
    "Peak Phase": "#f59e0b",
    "Mature Phase": "#818cf8",
    "Decline Phase": "#f43f5e",
}

st.set_page_config(
    page_title="Atlantic Spain Top 50 — Lifecycle & Rotation Intelligence",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading Spain Top 50 lifecycle dataset...")
def load_pipeline_bundle():
    df, validation = load_and_validate_data()
    lifecycle_df = build_song_lifecycle_table(df)
    daily_churn, monthly_churn = compute_playlist_churn(df)
    kpis = compute_kpis(df, lifecycle_df, daily_churn)
    metrics_path = PROJECT_ROOT / "reports" / "eda_metrics.json"
    audit = {}
    if metrics_path.exists():
        audit = json.loads(metrics_path.read_text(encoding="utf-8")).get("audit", {})
    return df, validation, lifecycle_df, daily_churn, monthly_churn, kpis, audit


def main() -> None:
    df, validation, lifecycle_df, daily_churn, monthly_churn, kpis, audit = load_pipeline_bundle()

    # Header
    st.title("🎵 Spain Top 50: Content Maturity, Release Lifecycle & Playlist Rotation")
    st.caption(
        "Atlantic Recording Corporation · Daily Chart Intelligence "
        f"({df['date'].min().strftime('%d %b %Y')} – {df['date'].max().strftime('%d %b %Y')} · "
        f"{validation.observed_dates} snapshots · {validation.normalized_unique_songs} normalized songs)"
    )

    # Sidebar Controls (All Required User Capabilities)
    st.sidebar.header("🎛️ Analytical Filters")
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range Selector",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_dt, end_dt = pd.Timestamp(min_date), pd.Timestamp(max_date)

    selected_stages = st.sidebar.multiselect(
        "Lifecycle Stage Filter",
        options=STAGE_ORDER,
        default=STAGE_ORDER,
    )

    explicit_mode = st.sidebar.radio(
        "Explicit Content Toggle",
        options=["All Content", "Explicit Only", "Clean (Non-Explicit) Only"],
        index=0,
    )

    album_types = sorted(df["album_type"].unique().tolist())
    selected_album_types = st.sidebar.multiselect(
        "Album Type Filter",
        options=album_types,
        default=album_types,
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        f"**Data Quality Guardrails**\n"
        f"- Exact `50` tracks/day enforced across `{validation.observed_dates}` snapshots\n"
        f"- `{validation.duplicate_snapshot_rows_removed}` duplicate snapshot rows removed (`2025-03-01`)\n"
        f"- `{validation.raw_unique_songs}` raw → `{validation.normalized_unique_songs}` normalized tracks"
    )

    # Apply Filters
    mask = (
        (df["date"] >= start_dt)
        & (df["date"] <= end_dt)
        & (df["lifecycle_stage"].isin(selected_stages or STAGE_ORDER))
        & (df["album_type"].isin(selected_album_types or album_types))
    )
    if explicit_mode == "Explicit Only":
        mask &= df["is_explicit"]
    elif explicit_mode == "Clean (Non-Explicit) Only":
        mask &= ~df["is_explicit"]

    filtered_df = df.loc[mask].copy()
    if filtered_df.empty:
        st.warning("No records match the current sidebar filter combination. Broaden your filters.")
        return

    filtered_lifecycle = build_song_lifecycle_table(filtered_df)
    filtered_daily_churn, filtered_monthly_churn = compute_playlist_churn(filtered_df)
    filtered_kpis = compute_kpis(filtered_df, filtered_lifecycle, filtered_daily_churn)

    # Top KPI Strip (All 6 Required KPIs)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Avg Days on Playlist",
        f"{filtered_kpis['avg_days_on_playlist']:.1f} d",
        f"Median {filtered_kpis['median_days_on_playlist']:.0f} d",
    )
    k2.metric(
        "Entry-to-Peak Time",
        f"{filtered_kpis['entry_to_peak_days_mean']:.1f} d",
        f"Median {filtered_kpis['entry_to_peak_days_median']:.0f} d",
    )
    k3.metric(
        "Playlist Churn Rate",
        f"{filtered_kpis['playlist_churn_rate_pct']:.2f}%",
        f"{filtered_kpis['avg_daily_entries']:.2f} entries/day",
    )
    k4.metric(
        "Retention Stability Index",
        f"{filtered_kpis['retention_stability_index']:.1f} / 100",
        f"30d Survival {filtered_kpis['survival_30d_pct']:.1f}%",
    )
    k5.metric(
        "Explicit Lifecycle Score",
        f"{filtered_kpis['explicit_lifecycle_score']:.1f}",
        f"Ratio {filtered_kpis['explicit_longevity_ratio']:.2f}x",
    )
    k6.metric(
        "Single / Album Ratio",
        f"{filtered_kpis['single_vs_album_longevity_ratio']:.2f}x",
        f"{filtered_kpis['single_avg_days']:.1f}d vs {filtered_kpis['album_avg_days']:.1f}d",
    )

    # Core Modules Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📈 Song Lifecycle Timeline",
            "🔄 Entry vs Exit & Churn",
            "🧬 Lifecycle Stage Distribution",
            "⚖️ Content Maturity Comparisons",
            "🏆 Top Songs & Artists",
            "📄 Research Paper & Summary",
        ]
    )

    # TAB 1: Song Lifecycle Timeline Visualizer
    with tab1:
        st.subheader("Song Lifecycle Timeline Visualizer")
        song_options = (
            filtered_lifecycle.assign(
                label=lambda x: x["song"] + " — " + x["artist"] + " (" + x["observed_days"].astype(str) + "d)"
            )
            .sort_values(["observed_days", "peak_position"], ascending=[False, True])
        )
        selected_label = st.selectbox(
            "Select a Song to Inspect Full Lifecycle Trajectory",
            options=song_options["label"].tolist(),
            index=0,
        )
        selected_row = song_options.loc[song_options["label"] == selected_label].iloc[0]
        song_key = selected_row["song_key"]
        song_hist = filtered_df[filtered_df["song_key"] == song_key].sort_values("date")

        c_img, c_info = st.columns([1, 4])
        with c_img:
            if selected_row["album_cover_url"]:
                st.image(selected_row["album_cover_url"], width=150)
        with c_info:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Peak Rank", f"#{int(selected_row['peak_position'])}")
            m2.metric("Days on Chart", f"{int(selected_row['observed_days'])} d")
            m3.metric("Time to Peak", f"{int(selected_row['time_to_peak_days'])} d")
            m4.metric("Format", f"{selected_row['album_type'].title()} ({int(selected_row['total_tracks'])} trk)")
            m5.metric("Content Flag", "Explicit" if selected_row["is_explicit"] else "Clean")
            st.caption(
                f"**Entry:** {selected_row['entry_date'].strftime('%Y-%m-%d')} (Rank #{int(selected_row['entry_position'])}) · "
                f"**Last Seen:** {selected_row['exit_date'].strftime('%Y-%m-%d')} (Rank #{int(selected_row['exit_position'])}) · "
                f"**Re-entries:** {int(selected_row['re_entry_count'])} · "
                f"**Duration:** {selected_row['duration_sec']:.0f}s"
            )

        rank_chart = (
            alt.Chart(song_hist)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("position:Q", title="Playlist Rank (1 = Top)", scale=alt.Scale(domain=[50, 1])),
                color=alt.Color(
                    "lifecycle_stage:N",
                    scale=alt.Scale(domain=STAGE_ORDER, range=[STAGE_COLORS[s] for s in STAGE_ORDER]),
                    title="Lifecycle Stage",
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("position:Q", title="Rank"),
                    alt.Tooltip("lifecycle_stage:N", title="Stage"),
                    alt.Tooltip("popularity:Q", title="API Popularity"),
                    alt.Tooltip("days_since_entry:Q", title="Days Since Entry"),
                ],
            )
            .properties(height=360, title=f"Daily Rank & Lifecycle Stage Progression — {selected_row['song']}")
            .interactive()
        )
        st.altair_chart(rank_chart, use_container_width=True)

        pop_hist = song_hist[song_hist["popularity"] > 0]
        if not pop_hist.empty:
            pop_chart = (
                alt.Chart(pop_hist)
                .mark_area(line={"color": "#10b981"}, color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(16,185,129,0.45)", offset=0),
                        alt.GradientStop(color="rgba(16,185,129,0.05)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ))
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("popularity:Q", title="Popularity Score (0–100)", scale=alt.Scale(domain=[0, 100])),
                    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("popularity:Q"), alt.Tooltip("position:Q", title="Rank")],
                )
                .properties(height=220, title="Popularity Trajectory (Excluding API 0-Dropouts)")
            )
            st.altair_chart(pop_chart, use_container_width=True)

    # TAB 2: Entry vs Exit & Playlist Churn Analytics
    with tab2:
        st.subheader("Playlist Churn & Entry vs Exit Flow Analytics")
        churn_plot_df = filtered_daily_churn.iloc[1:].copy()
        if not churn_plot_df.empty:
            flow_long = churn_plot_df.melt(
                id_vars=["date"],
                value_vars=["entries", "exits"],
                var_name="Flow",
                value_name="Songs",
            )
            flow_chart = (
                alt.Chart(flow_long)
                .mark_bar(opacity=0.75)
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("Songs:Q", title="Daily Track Count"),
                    color=alt.Color("Flow:N", scale=alt.Scale(domain=["entries", "exits"], range=["#10b981", "#f43f5e"])),
                    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("Flow:N"), alt.Tooltip("Songs:Q")],
                )
                .properties(height=280, title="Daily Playlist Entries vs Exits")
            )
            rolling_chart = (
                alt.Chart(churn_plot_df)
                .mark_line(color="#f59e0b", strokeWidth=2.5)
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("rolling_14d_churn_pct:Q", title="14-Day Rolling Churn (%)"),
                    tooltip=[
                        alt.Tooltip("date:T"),
                        alt.Tooltip("rolling_14d_churn_pct:Q", format=".2f", title="14d Churn %"),
                        alt.Tooltip("mean_abs_rank_shift:Q", format=".2f", title="Mean Rank Shift"),
                    ],
                )
                .properties(height=240, title="14-Day Rolling Playlist Churn Rate (%)")
            )
            st.altair_chart(flow_chart, use_container_width=True)
            st.altair_chart(rolling_chart, use_container_width=True)

        st.markdown("#### Monthly Rotation & Stability Comparison")
        m_chart = (
            alt.Chart(filtered_monthly_churn)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("year_month:N", title="Month", sort=None),
                y=alt.Y("avg_churn_pct:Q", title="Avg Daily Churn (%)"),
                color=alt.Color("stability_index:Q", scale=alt.Scale(scheme="viridis"), title="Stability Index"),
                tooltip=[
                    "year_month",
                    alt.Tooltip("observed_days:Q", title="Days"),
                    alt.Tooltip("unique_songs:Q", title="Unique Songs"),
                    alt.Tooltip("total_entries:Q", title="Total Entries"),
                    alt.Tooltip("avg_churn_pct:Q", format=".2f", title="Avg Churn %"),
                    alt.Tooltip("stability_index:Q", format=".2f", title="Stability Index"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(m_chart, use_container_width=True)
        st.dataframe(filtered_monthly_churn.round(2), use_container_width=True, hide_index=True)

    # TAB 3: Lifecycle Stage Distribution
    with tab3:
        st.subheader("Lifecycle Stage Distribution & Maturity Profile")
        stage_agg = (
            filtered_df.groupby("lifecycle_stage")
            .agg(
                snapshots=("song_key", "count"),
                unique_songs=("song_key", "nunique"),
                mean_rank=("position", "mean"),
                mean_popularity=("popularity_valid", "mean"),
                explicit_pct=("is_explicit", lambda s: s.mean() * 100.0),
                single_pct=("album_type", lambda s: (s == "single").mean() * 100.0),
            )
            .reindex([s for s in STAGE_ORDER if s in filtered_df["lifecycle_stage"].unique()])
            .reset_index()
        )
        stage_agg["share_pct"] = stage_agg["snapshots"] / len(filtered_df) * 100.0

        c_left, c_right = st.columns(2)
        with c_left:
            bar_stage = (
                alt.Chart(stage_agg)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    y=alt.Y("lifecycle_stage:N", sort=STAGE_ORDER, title="Lifecycle Stage"),
                    x=alt.X("share_pct:Q", title="Share of Chart Snapshots (%)"),
                    color=alt.Color(
                        "lifecycle_stage:N",
                        scale=alt.Scale(domain=STAGE_ORDER, range=[STAGE_COLORS[s] for s in STAGE_ORDER]),
                        legend=None,
                    ),
                    tooltip=[
                        "lifecycle_stage",
                        alt.Tooltip("snapshots:Q", title="Snapshots"),
                        alt.Tooltip("share_pct:Q", format=".2f", title="Share %"),
                        alt.Tooltip("unique_songs:Q", title="Unique Songs"),
                    ],
                )
                .properties(height=320, title="Snapshot Volume by Lifecycle Stage")
            )
            st.altair_chart(bar_stage, use_container_width=True)

        with c_right:
            rank_pop_stage = (
                alt.Chart(stage_agg)
                .mark_circle(size=260)
                .encode(
                    x=alt.X("mean_rank:Q", title="Mean Rank (Lower = Higher Chart Position)", scale=alt.Scale(reverse=True)),
                    y=alt.Y("mean_popularity:Q", title="Mean Popularity Score", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "lifecycle_stage:N",
                        scale=alt.Scale(domain=STAGE_ORDER, range=[STAGE_COLORS[s] for s in STAGE_ORDER]),
                    ),
                    tooltip=[
                        "lifecycle_stage",
                        alt.Tooltip("mean_rank:Q", format=".2f"),
                        alt.Tooltip("mean_popularity:Q", format=".2f"),
                        alt.Tooltip("explicit_pct:Q", format=".1f", title="Explicit %"),
                        alt.Tooltip("single_pct:Q", format=".1f", title="Single %"),
                    ],
                )
                .properties(height=320, title="Stage Positioning: Mean Rank vs Mean Popularity")
            )
            st.altair_chart(rank_pop_stage, use_container_width=True)

        st.dataframe(stage_agg.round(2), use_container_width=True, hide_index=True)

    # TAB 4: Content Maturity Comparisons
    with tab4:
        st.subheader("Content Maturity: Explicitness, Release Type, Duration & Album Size")
        col_a, col_b = st.columns(2)
        with col_a:
            exp_comp = (
                filtered_lifecycle.assign(
                    content_type=np.where(filtered_lifecycle["is_explicit"], "Explicit", "Clean")
                )
                .groupby("content_type", as_index=False)
                .agg(
                    songs=("song_key", "count"),
                    mean_days=("observed_days", "mean"),
                    median_days=("observed_days", "median"),
                    mean_peak=("peak_position", "mean"),
                )
            )
            chart_exp = (
                alt.Chart(exp_comp)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("content_type:N", title="Content Maturity"),
                    y=alt.Y("mean_days:Q", title="Mean Days on Playlist"),
                    color=alt.Color("content_type:N", scale=alt.Scale(domain=["Clean", "Explicit"], range=["#0ea5e9", "#f43f5e"]), legend=None),
                    tooltip=["content_type", "songs", alt.Tooltip("mean_days:Q", format=".2f"), "median_days", alt.Tooltip("mean_peak:Q", format=".2f")],
                )
                .properties(height=280, title="Explicit vs Clean Longevity")
            )
            st.altair_chart(chart_exp, use_container_width=True)
            st.dataframe(exp_comp.round(2), use_container_width=True, hide_index=True)

        with col_b:
            alb_comp = (
                filtered_lifecycle.groupby("album_type", as_index=False)
                .agg(
                    songs=("song_key", "count"),
                    mean_days=("observed_days", "mean"),
                    median_days=("observed_days", "median"),
                    mean_peak=("peak_position", "mean"),
                )
            )
            chart_alb = (
                alt.Chart(alb_comp)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("album_type:N", title="Release Type"),
                    y=alt.Y("mean_days:Q", title="Mean Days on Playlist"),
                    color=alt.Color("album_type:N", scale=alt.Scale(domain=["single", "album"], range=["#10b981", "#818cf8"]), legend=None),
                    tooltip=["album_type", "songs", alt.Tooltip("mean_days:Q", format=".2f"), "median_days", alt.Tooltip("mean_peak:Q", format=".2f")],
                )
                .properties(height=280, title="Single vs Album Track Longevity")
            )
            st.altair_chart(chart_alb, use_container_width=True)
            st.dataframe(alb_comp.round(2), use_container_width=True, hide_index=True)

        col_c, col_d = st.columns(2)
        with col_c:
            dur_bins = [0, 150, 180, 210, 240, 1000]
            dur_labels = ["<2.5 min", "2.5-3.0 min", "3.0-3.5 min", "3.5-4.0 min", ">4.0 min"]
            dur_df = filtered_lifecycle.copy()
            dur_df["duration_bracket"] = pd.cut(dur_df["duration_sec"], bins=dur_bins, labels=dur_labels)
            dur_agg = (
                dur_df.groupby("duration_bracket", observed=False, as_index=False)
                .agg(songs=("song_key", "count"), mean_days=("observed_days", "mean"))
            )
            dur_chart = (
                alt.Chart(dur_agg)
                .mark_bar(color="#0ea5e9", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("duration_bracket:N", sort=dur_labels, title="Song Duration"),
                    y=alt.Y("mean_days:Q", title="Mean Days on Playlist"),
                    tooltip=["duration_bracket", "songs", alt.Tooltip("mean_days:Q", format=".2f")],
                )
                .properties(height=270, title="Song Duration vs Retention")
            )
            st.altair_chart(dur_chart, use_container_width=True)

        with col_d:
            trk_bins = [0, 1, 5, 12, 20, 100]
            trk_labels = ["1 (Single)", "2-5 (EP)", "6-12 (Album)", "13-20 (LP)", "21+ (Deluxe)"]
            trk_df = filtered_lifecycle.copy()
            trk_df["track_bracket"] = pd.cut(trk_df["total_tracks"], bins=trk_bins, labels=trk_labels)
            trk_agg = (
                trk_df.groupby("track_bracket", observed=False, as_index=False)
                .agg(songs=("song_key", "count"), mean_days=("observed_days", "mean"), stability=("stability_score", "mean"))
            )
            trk_chart = (
                alt.Chart(trk_agg)
                .mark_bar(color="#818cf8", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("track_bracket:N", sort=trk_labels, title="Album Track Count Bracket"),
                    y=alt.Y("mean_days:Q", title="Mean Days on Playlist"),
                    tooltip=["track_bracket", "songs", alt.Tooltip("mean_days:Q", format=".2f"), alt.Tooltip("stability:Q", format=".2f")],
                )
                .properties(height=270, title="Album Size (total_tracks) vs Longevity")
            )
            st.altair_chart(trk_chart, use_container_width=True)

    # TAB 5: Top Songs & Artists + Export
    with tab5:
        st.subheader("Top Longest-Surviving Songs & Leading Artists")
        st.dataframe(
            filtered_lifecycle[
                [
                    "song",
                    "artist",
                    "observed_days",
                    "peak_position",
                    "time_to_peak_days",
                    "album_type",
                    "total_tracks",
                    "is_explicit",
                    "mean_popularity",
                    "dominant_stage",
                    "re_entry_count",
                ]
            ].head(30).round(2),
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = filtered_lifecycle.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Song Lifecycle Table (CSV)",
            data=csv_bytes,
            file_name="spain_top50_lifecycle_filtered.csv",
            mime="text/csv",
        )

        artist_agg = (
            filtered_df.groupby("canonical_artist", as_index=False)
            .agg(
                chart_appearances=("song_key", "count"),
                unique_songs=("song_key", "nunique"),
                best_peak=("position", "min"),
                mean_rank=("position", "mean"),
            )
            .sort_values("chart_appearances", ascending=False)
            .head(15)
        )
        st.markdown("#### Top 15 Artists by Total Top 50 Chart Days")
        st.dataframe(artist_agg.round(2), use_container_width=True, hide_index=True)

    # TAB 6: Research Paper & Executive Summary
    with tab6:
        doc_choice = st.radio(
            "Select Deliverable Document",
            options=["Executive Summary", "Full Research Paper"],
            horizontal=True,
        )
        doc_file = (
            PROJECT_ROOT / "reports" / "Executive_Summary.md"
            if doc_choice == "Executive Summary"
            else PROJECT_ROOT / "reports" / "Research_Paper.md"
        )
        if doc_file.exists():
            content = doc_file.read_text(encoding="utf-8")
            st.markdown(content)
            st.download_button(
                f"⬇️ Download {doc_file.name}",
                data=content.encode("utf-8"),
                file_name=doc_file.name,
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
