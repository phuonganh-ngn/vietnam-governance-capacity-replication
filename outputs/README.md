# Results

These files can be downloaded directly. Running the analysis code is not required to view the tables.

## Tables in the article

[Download the Excel workbook](manuscript_tables/manuscript_tables.xlsx) containing all five main tables and seven supplementary tables. Multi-panel tables occupy separate worksheets. The workbook also includes a contents sheet and table notes.

| Table | Subject | CSV |
| --- | --- | --- |
| 1 | Measurement architecture | [Table 1](manuscript_tables/Table_1.csv) |
| 2 | Capacity representation and construct diagnostics | [Table 2](manuscript_tables/Table_2.csv) |
| 3 | Structural evidence across representations | [Table 3](manuscript_tables/Table_3.csv) |
| 4 | Capacity–satisfaction associations and economic robustness | [Table 4](manuscript_tables/Table_4.csv) |
| 5 | Incremental value of composition | [Table 5](manuscript_tables/Table_5.csv) |
| S1 | Measurement and reference-period audit | [Table S1](manuscript_tables/Table_S1.csv) |
| S2 | Structural validation | [Panel A](manuscript_tables/Table_S2_A.csv), [Panel B](manuscript_tables/Table_S2_B.csv) |
| S3 | Profile-level SIPAS results | [Panel A](manuscript_tables/Table_S3_A.csv), [Panel B](manuscript_tables/Table_S3_B.csv) |
| S4 | Capacity–satisfaction robustness | [Panel A](manuscript_tables/Table_S4_A.csv), [Panel B](manuscript_tables/Table_S4_B.csv) |
| S5 | Province-level analytical results | [Table S5](manuscript_tables/Table_S5.csv) |
| S6 | Sensitivity analyses | [Table S6](manuscript_tables/Table_S6.csv) |
| S7 | Matched province pairs | [Table S7](manuscript_tables/Table_S7.csv) |

The presentation tables preserve the values and rounding printed in the article. They are exported from the included [table-only LaTeX source](manuscript_tables/tables.tex); this export formats existing manuscript values rather than recalculating statistical estimates. The numerical stage outputs below retain their original specifications and precision.

## Numerical outputs and figures

| Folder | Contents |
| --- | --- |
| [tables/](tables/) | Descriptive statistics, correlations, PCA, clustering and validation workbooks |
| [pca/](pca/) | Component scores, explained variance, loadings and parallel analysis |
| [experiment_b/](experiment_b/) | Construct scores, profile membership, stability, held-out SIPAS tables and figures |
| [experiment_c/](experiment_c/) | Extracted context data, economic robustness, SIPAS component models, alignment tables and figures |
| [blocker_audit/](blocker_audit/) | Structural diagnostics and the GRDP-adjusted model using t-reference HC3 inference |
| [revision/](revision/) | Nested models, adjusted SIPAS comparisons, matched pairs, indicator/weight/scaling sensitivity, Index 766 and infrastructure checks |
| [manuscript_figures/](manuscript_figures/) | Main manuscript figures |

The revision CSVs are accompanied by three numerical summary JSON files covering analyses that do not produce a separate CSV. Execution logs, model pickle files and packaging records are excluded.

Run `python run_analysis.py` to reproduce the numerical stages. Run `python run_analysis.py --stage tables` to export the included presentation source again. When manuscript table values change, update `manuscript_tables/tables.tex` before exporting.
