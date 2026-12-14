# Data and sources

These aggregate data cover all 34 provincial-level units under Vietnam's 2025 administrative geography. Nominal editions are 2025; underlying measurement and publication periods differ. `SOURCES.csv` records source institutions, URLs, archived documents and exact extraction locations. `DATA_DICTIONARY.csv` describes every column in the five research CSV tables and links it to a source.

## Reference periods used in the manuscript

| Analytical input | Edition | Underlying data actually represented |
| --- | --- | --- |
| PII Human Capital and R&D | 2025 | 2021–2023; 2023; 2024; school year 2024–2025 |
| PII Infrastructure | 2025 | 2023 and 2024, including the two PAPI 2024 components |
| Four PAR components | 2025 | 2025 administrative-reform assessment cycle |
| SIPAS overall and components | 2025 | 2025 survey/reporting cycle |
| GRDP per capita | Yearbook 2025 | 2025 estimate; the source table also retains its 2020–2024 series |
| Index 766 | December 2025 snapshot | December 2025 |

`PII_COMPONENT_YEARS.csv` records the underlying period and provider for each of the 12 components of the two PII pillars used in the models. These entries are transcribed from Table 2, printed p. 24 (PDF p. 28), of the archived PII report and checked against its text layer. The source report contains the official 34-unit pillar/component scores; earlier reference periods are embedded in those published 2025 composites. They are not separate annual province observations in this study.

The entire 52-indicator PII index includes other periods, including 2020 and 2018–2024, but those indicators do not belong to the two selected pillars. The article's statement about 39 of 52 indicators using 2023/2024 data describes that wider index. The models use the two published pillar scores documented here.

## Source materials

| Source | Variables | Archived file in `raw/` | Extraction location |
| --- | --- | --- | --- |
| PII, Ministry of Science and Technology | Human Capital and R&D; Infrastructure; infrastructure components | `Bao-cao-PII-2025_22.10.2025.pdf` | Actual Tables 18–19, printed pp. 39–41 (PDF pp. 43–45) |
| PAR, Ministry of Home Affairs | Institutional, organizational, civil-service and public-finance reform | `3.Slide_PAR INDEX 2025 cap tinh.pdf` | Provincial component slides 5–38 |
| PAR methodology, Ministry of Home Affairs | Assessment design and selected-component scope | `4.PAR Index 2025_dang web_view_Final.pdf` | Methodology pp. 15–19; Appendix 4, pp. 378–386 |
| SIPAS, Ministry of Home Affairs | Overall satisfaction; two domains and nine subcomponents | `1.Bao cao SIPAS 2025 FIN web light.pdf` | Overall: printed p. 69; components: provincial appendix Tables 1–34, starting PDF p. 107 |
| SIPAS summary, Ministry of Home Affairs | Independent cross-check of all 34 overall scores | `2.Bao cao SIPAS 2025 tom tat FIN.pdf` | Overall ranking: printed p. 10 (PDF p. 11) in this archived version |
| GRDP, National Statistics Office / Ministry of Finance | GRDP per capita, official 2025 estimate | `NG-TOAN-QUOC-2025_WM-1.pdf` | Appendix Table 43, printed pp. 1229–1230 (PDF pp. 1230–1231) |
| Index 766, National Public Service Portal / Office of Government | Four service-execution dimensions | `index766_2025_12_raw.json`; `index766_request_metadata.json` | National December 2025 snapshot; archived request parameters |
| Province identifiers, Government Portal | Official codes and Vietnamese names | Source link in `SOURCES.csv` | Decision 19/2025/QD-TTg; English labels are supplied by the researchers |

The PII report's contents page uses different appendix numbers; citations above refer to the headings attached to the actual tables. PII Infrastructure includes two PAPI-derived indicators, which are omitted in a separate sensitivity analysis.

## Tables and joins

| File | Contents |
| --- | --- |
| `final/vietnam_governance_capacity_citizen_value_v3.csv` | Identifiers, six capacity indicators and overall SIPAS |
| `final/vietnam_governance_capacity_citizen_value_v3.xlsx` | Same primary data in `analysis_master`; construction notes in `derivation_audit` |
| `final/vietnam_provincial_governance_dataset_v2.csv` | Same core values plus four Index 766 indicators |
| `context/grdp_per_capita_official.csv` | GRDP per person and source metadata |
| `context/sipas_components_2025.csv` | SIPAS overall, 11 domains/components and source pages |
| `context/pii_table19_infrastructure_components.csv` | Published infrastructure pillar, subgroup and component scores |

CSV files use UTF-8, sometimes with a byte-order mark. Read `province_id` as text to preserve leading zeros. Join primary, execution, GRDP and SIPAS tables on `province_id`, requiring a one-to-one match. Each contains 34 complete records. The infrastructure table contains no province code: join `pillar3` to the primary table's `pii_infrastructure`, requiring a one-to-one match; do not join by row order.

The historical primary filename contains `citizen_value`; the outcome is citizen satisfaction, measured by SIPAS.

## Construction and units

The two PII pillars form the enabling block and the four PAR components form the administrative block. Analysis code standardizes the six published indicators with population standard deviations and averages within each block. SIPAS is held out of capacity construction, PCA, clustering and profile selection.

Index 766 values are raw awarded points. Maxima are 18 for transparency, 20 for processing, 22 for digitalization and 22 for online services. Online services combine backend fields `CLGQ + TTTT`. Revision analyses convert each dimension to a percentage of its maximum before averaging the four percentages.

GRDP is in million current VND per person; contextual models use its natural logarithm. The official yearbook supplies the harmonized 34-unit series. Researchers did not aggregate legacy 63-province values.

The infrastructure sensitivity omits PAPI-derived `i312` and `i323`. Its alternative pillar is `(i311 + (i321 + i322) / 2) / 2`. The published pillar is approximately `((i311 + i312) / 2 + (i321 + i322 + i323) / 3) / 2`, allowing for source rounding.

The six-indicator primary table was assembled from the cited PII/PAR publications and SIPAS report. The pipeline starts from that assembled table, then re-extracts GRDP and SIPAS components from the archived PDFs. Infrastructure components preserve the revision's transcription of PII Table 19. No province was removed or imputed. No individual-level records are included.
