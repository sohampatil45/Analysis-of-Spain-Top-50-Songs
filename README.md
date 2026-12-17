# Content Maturity, Release Lifecycle & Playlist Rotation Analysis of Spain Top 50 Songs

End-to-end data engineering, lifecycle modeling, statistical EDA, executive reporting, and interactive **Streamlit** analytics dashboard built for **Atlantic Recording Corporation** (Unified Mentor analytics project).

## Project Structure

```text
Atlantic_Spain_Top50_Analytics/
├── app.py                          # Interactive Streamlit dashboard (6 analytical modules)
├── requirements.txt                # Python dependencies
├── .streamlit/config.toml          # Dashboard theme configuration
├── data/
│   └── Atlantic_Spain.csv.gz       # Compressed daily Spain Top 50 snapshots (May 2024 – Nov 2025)
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py            # Validation, normalization, 5-stage lifecycle & KPI engine
│   └── eda_analysis.py             # Statistical hypothesis tests, JSON metrics & 7 EDA figures
├── reports/
│   ├── eda_metrics.json            # Full quantitative audit & statistical outputs
│   ├── Research_Paper.md           # Complete analytical research paper
│   ├── Executive_Summary.md        # Executive & government stakeholder brief
│   └── figures/                    # 7 high-resolution analytical charts
└── tests/
    └── test_pipeline.py            # Dataset integrity & lifecycle unit tests
```

## Key Quantitative Findings

- **Validated Dataset:** `27,750` rank-consistent rows across `555` daily snapshots (`50` songs/day; `50` duplicate snapshot rows on `2025-03-01` deduplicated; `583` raw song-artist pairs normalized to `575` unique tracks).
- **Barbell Survival Profile:** Mean survival is `48.26` days (median `13.0` days); `41.22%` exit within 7 days and `51.48%` peak on Day 1, while `36.17%` survive `>= 30` days.
- **Single vs. Album Disparity:** Singles average `58.13` days (median `25.0` days) vs `39.21` days (median `7.0` days) for album tracks (`1.482x` ratio; Mann–Whitney $p = 1.00 \times 10^{-6}$).
- **Explicit vs. Clean Parity:** Explicit Content Lifecycle Score = `96.26` (`45.94` vs `50.10` mean days, $p = 0.371$).
- **Playlist Churn:** Averages `3.44%` daily (`1.72` entries/day), peaking at `6.74%` in November 2025 and stabilizing at `2.00%–2.40%` during summer months.

## Quick Start

1. **Run the data pipeline audit**:
   ```bash
   python src/data_pipeline.py
   ```
2. **Regenerate EDA figures & statistical metrics**:
   ```bash
   python src/eda_analysis.py
   ```
3. **Run unit & integrity tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```
4. **Launch the Streamlit Analytics Dashboard**:
   ```bash
   streamlit run app.py
   ```
