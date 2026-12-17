# Content Maturity, Release Lifecycle & Playlist Rotation Analysis of Spain Top 50 Songs

End-to-end data engineering, lifecycle modeling, statistical EDA, executive reporting, and interactive **Streamlit** analytics dashboard built for **Atlantic Recording Corporation** (Unified Mentor analytics project).

## Deliverables

- **Interactive Dashboard:** `app.py` (6 analytical modules + sidebar filters)
- **Full Research Paper:** [reports/Research_Paper.md](reports/Research_Paper.md)
- **Executive Summary (Stakeholder Brief):** [reports/Executive_Summary.md](reports/Executive_Summary.md)
- **Quantitative Audit JSON:** [reports/eda_metrics.json](reports/eda_metrics.json)

## Key Performance Indicators (KPIs)

| KPI Name | Value | Insight |
| :--- | :---: | :--- |
| **Average Days on Playlist** | **48.26 days** (Median: `13.0 d`) | Barbell survival: `41.22%` exit <=7d while `36.17%` survive >=30d |
| **Entry-to-Peak Time** | **9.49 days** (Median: `0.0 d`) | `51.48%` of songs peak on Day 1 |
| **Playlist Churn Rate** | **3.44% / day** (`1.72` entries/day) | Spikes to `6.74%` in Nov 2025; stabilizes at `2.00%–2.40%` in summer |
| **Retention Stability Index** | **66.41 / 100** | Combines 30-day survival, daily retention, and rank stability |
| **Explicit Content Lifecycle Score** | **96.26** (Parity = 100) | Explicit tracks (`45.94d`) perform at near-parity with clean (`50.10d`, $p=0.371$) |
| **Single vs Album Longevity Ratio** | **1.482x** | Singles average `58.13d` (median `25.0d`) vs album tracks `39.21d` (median `7.0d`, $p=1.00\times 10^{-6}$) |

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
