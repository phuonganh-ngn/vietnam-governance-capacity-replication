# Packaging notes

The package was assembled from the research workspace on 11 December 2026 for the revised manuscript. `code_origin.json` records each source module and its SHA-256 hash before packaging. `input_manifest.json` records hashes of every packaged input.

Packaging changes:

- Move analysis modules into `src/` and resolve the project root from their installed location.
- Route generated artifacts to `outputs/`, preserving original result names.
- Resolve revision context inputs from `data/context/`.
- Read the two archived source PDFs from `data/raw/`.
- Add an ordered command-line runner, logging, input QA and reference comparisons.
- Add import guards to revision scripts and an execution entry point to the baseline module.
- Remove superseded editorial recommendations from the validation module, while retaining its statistical computations and numerical QA.
- Preserve original analysis seeds, resampling counts, model specifications and RNG draw order.
- Format Python files consistently with Black 25.1.0.
- Pin PDF extraction to the locally validated PyMuPDF 1.28.0; retain original extraction results for comparison.

Original automatic interpretations in baseline/construct reports are historical diagnostics. The revised manuscript's conclusions depend on the revision-stage analyses; read those outputs alongside the main workflow.

The original source/provenance documents are archival records. Their publication dates, retrieval dates and external URLs have not been re-verified as part of packaging.
