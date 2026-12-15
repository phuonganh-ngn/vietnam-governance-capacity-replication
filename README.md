# Governance capacity and citizen satisfaction in Vietnam

Replication code and data for **Beyond a General Capacity Gradient: Subnational Governance Configurations and Citizen Satisfaction in Vietnam**.

The study covers 34 provincial-level units using six PII/PAR capacity indicators, overall SIPAS and 11 satisfaction domains/components, official GRDP per capita, and Index 766 service-execution indicators.

## Run

Use Python 3.10 and install the pinned dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_analysis.py --stage check
.venv\Scripts\python run_analysis.py
```

On macOS/Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.

`--stage check` validates the data, source documents and main numerical results. The default command runs every analysis at its original resampling counts and writes results to `outputs/`. A full run took approximately 32 minutes on the original computer, mostly in the revision bootstrap.

The generated tables are already included in [outputs/](outputs/README.md) and can be downloaded without running the code. [manuscript_tables.xlsx](outputs/manuscript_tables/manuscript_tables.xlsx) contains Tables 1–5 and Supplementary Tables S1–S7; individual CSVs and supporting numerical outputs are included alongside it.

## Contents

| Path | Contents |
| --- | --- |
| `src/` | Analysis modules and data checks |
| `run_analysis.py` | Ordered runner and execution logs |
| `outputs/` | Downloadable manuscript tables, numerical analysis outputs and figures |
| `requirements.txt` | Pinned Python dependencies |
| `data/final/` | Primary analysis data and Index 766 indicators |
| `data/context/` | SIPAS components, GRDP and infrastructure components |
| `data/raw/` | Six official source PDFs and archived Index 766 response/request |
| `data/SOURCES.csv` | Institutions, URLs, archived files and extraction locations |
| `data/DATA_DICTIONARY.csv` | Variable descriptions, units and source identifiers |
| `data/PII_COMPONENT_YEARS.csv` | Actual reference periods and providers for all 12 components of the selected PII pillars |
| `data/README.md` | Data construction and joining instructions |

## Analysis stages

Run a single stage with `python run_analysis.py --stage NAME`. Individual stages require their inputs from earlier stages; the default command handles the full order.

| Stage | Purpose | Earlier stages needed |
| --- | --- | --- |
| `check` | Data completeness, sources and main numerical results | None |
| `baseline` | Six-indicator PCA, clustering and stability | None |
| `constructs` | Enabling/administrative constructs and descriptive profiles | `baseline` |
| `validation` | PDF extraction, SIPAS components and GRDP models | `baseline`, `constructs` |
| `structure` | Structural sensitivity and HC3 models | `baseline` |
| `pca` | PCA and 1,000-repetition parallel analysis | `baseline` |
| `revision` | Incremental relevance, matched pairs, profile-selection uncertainty and sensitivity | None |
| `revision-extra` | Index 766 and province-influence checks | `revision` |
| `revision-infrastructure` | Infrastructure without the two PAPI-derived components | None |
| `figures` | Main manuscript Figures 2–4 | `constructs`, `validation` |
| `verify` | Generated-table coverage, PCA, revision reconstruction and extracted data | Analysis stages above |
| `tables` | Export manuscript presentation tables to CSV and Excel | Included table-only LaTeX source |

The revision stages read packaged context CSVs. Validation also re-extracts GRDP and SIPAS components from the included PDFs. All stages run offline after installing dependencies. Original seeds and resampling counts are preserved.

The analyses use official provincial indicators and supporting data. Sources and reference periods are documented in the data folder. Results should be interpreted alongside the methods and robustness analyses presented in the manuscript.
