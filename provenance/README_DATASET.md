# Vietnam Provincial Governance Dataset v2

Project: **From Governance Capacity to Citizen Value: A Data-Driven Typology of Provincial Governance in Vietnam**

Dataset status: **READY_FULL**

The publication-ready v2 dataset contains exactly 34 provincial-level units under Vietnam's post-2025 administrative structure. All eleven main analytical variables are complete. Official scores are preserved without imputation, synthetic weighting, or researcher aggregation.

## Measurement Architecture

The dataset deliberately separates **Capacity -> Execution -> Citizen Value**.

Capacity cluster formation uses only PII Human Capital and R&D, PII Infrastructure, PAR Institutional Reform, PAR Organizational Reform, PAR Civil Service Reform, and PAR Public Finance Reform. The two PII pillars represent enabling capacity; the four PAR components represent administrative capacity.

Execution is held out during cluster formation and evaluated using four separate Index 766 operational dimensions: transparency, processing progress/results, digitalization, and online public services. No operational composite is constructed.

Citizen value is independently evaluated using SIPAS overall. SIPAS is excluded from PCA, scaling for clustering, cluster formation, cluster-number selection, and all clustering agreement checks.

## Official Sources and Reference Periods

- PII 2025: Ministry of Science and Technology official PII report, 34-province geography.
- PAR Index 2025: Ministry of Home Affairs official provincial results slide deck.
- SIPAS 2025: Ministry of Home Affairs official national report.
- Index 766: Vietnam National Public Service Portal / Office of the Government, one national backend query for December 2025 (`p_nam=2025`, `p_thang=12`, `p_tinh_id=0`).
- Province master: Government Portal publication of the official post-2025 code list under Decision 19/2025/QD-TTg.

Index 766 was retrieved from `POST https://vpcp.dichvucong.gov.vn/jsp/rest.jsp`. The form field `params` contains the JSON produced by the dashboard's `filter766()` function, with service `report_tinh_766_service`. The endpoint is public: a no-cookie national request also returned HTTP 200 and 34 rows.

## Index 766 Field Mapping and Scale

The backend values are raw awarded points, not 0-100 normalized sub-index percentages. This is verified because each provincial `TONG_SCORE` equals the sum of the five awarded components and all values respect the official maxima.

| Analytical variable | Backend field | Maximum |
|---|---:|---:|
| `idx766_transparency` | `CKMB` | 18 |
| `idx766_processing` | `TDGQ` | 20 |
| `idx766_digitalization` | `MDSH` | 22 |
| `idx766_online_services` | `CLGQ + TTTT` | 22 |
| `idx766_satisfaction` | `MDHL` | 18 |
| Supplementary overall | `TONG_SCORE` | 100 |

The official dashboard itself renders online services as `CLGQ + TTTT`. Percentage-of-maximum versions are retained only in `index766_raw`; the four official raw point values remain in `analysis_master`.

## PII Table Reference Audit

The complete Human Capital and R&D table is headed **Bảng 18** on printed pages 39-40 (PDF pages 43-44). The complete Infrastructure table is headed **Bảng 19** on printed pages 40-41 (PDF pages 44-45).

The report's table of contents calls these appendix items Bảng 26 and Bảng 27, but the actual table headings in the body are Bảng 18 and Bảng 19. Provenance therefore cites the headings physically attached to the extracted values and documents the report's internal numbering inconsistency.

## Measurement Overlap and Variable Selection

### PII Overall

Excluded because it combines multiple input and output pillars and may incorporate indicators originating from other governance systems. It is not a pure capacity component.

### PII Institution

Excluded because the official PII methodology uses governance-adjacent indicators, including measures associated with PAR and other governance indices, creating direct measurement-overlap risk.

### PAR Overall

Excluded because it combines all PAR dimensions, including outcome/effect measures that are intentionally outside the capacity construct.

### PAR Administrative Procedure Reform

Excluded because it overlaps conceptually with Index 766 administrative service processing and execution.

### PAR Digital Transformation

Excluded because it overlaps with Index 766 digitalization and online public-service execution.

### PAR Reform Impact

Excluded because citizen satisfaction and SIPAS-related information may enter this impact block, creating outcome leakage.

### Index 766 Overall

Excluded because it includes the satisfaction component and would mix execution with citizen-side outcomes.

### Index 766 Satisfaction

Retained only in `index766_raw` and excluded from execution validation because SIPAS is the designated independent citizen-side outcome.

### SIPAS

Treated exclusively as the held-out citizen outcome and completely excluded from clustering.

## Reproduction

The v2 workbook and CSV are reproduced from archived official raw files with:

```powershell
python scripts/build_dataset_v2.py
```

To repeat the official Index 766 retrieval in a clean raw directory, use `python scripts/retrieve_index766.py`. The retrieval utility intentionally refuses to overwrite an existing raw response.

Outputs:

- `data/final/vietnam_provincial_governance_dataset_v2.xlsx`
- `data/final/vietnam_provincial_governance_dataset_v2.csv`

The unversioned v1 Excel and CSV files were not deleted or overwritten. The v1 documentation is preserved as `docs/README_DATASET_V1.md` and `docs/BLOCKERS_V1.md`.
