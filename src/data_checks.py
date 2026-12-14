"""Check dataset coverage, source documentation and the main reported results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import fitz
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
CAPACITY = [
    "pii_hc_rd",
    "pii_infrastructure",
    "par_institution",
    "par_organization",
    "par_civil_service",
    "par_public_finance",
]
# Numerical benchmarks reported in the manuscript; no external audit files needed.
BENCHMARKS = {
    "PC1_variance": 0.5298360449572888,
    "PC1_SIPAS_rho": 0.7152024446142092,
    "PC1_coefficient": 1.1060130682076972,
    "adjusted_R2": 0.5039296750976867,
    "construct_k5_silhouette": 0.4228395959498382,
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"province_id": str})


def primary_results(frame: pd.DataFrame) -> dict:
    z = StandardScaler().fit_transform(frame[CAPACITY])
    pca = PCA().fit(z)
    pc1 = pca.transform(z)[:, 0]
    if pca.components_[0].sum() < 0:
        pc1 = -pc1
    constructs = np.column_stack([z[:, :2].mean(axis=1), z[:, 2:].mean(axis=1)])
    labels = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(
        constructs
    )
    model = sm.OLS(frame.sipas_overall, sm.add_constant(pc1)).fit(
        cov_type="HC3", use_t=True
    )
    result = {
        "N": len(frame),
        "PC1_variance": float(pca.explained_variance_ratio_[0]),
        "PC1_SIPAS_rho": float(spearmanr(pc1, frame.sipas_overall).statistic),
        "PC1_coefficient": float(model.params.iloc[1]),
        "adjusted_R2": float(model.rsquared_adj),
        "construct_k5_silhouette": float(silhouette_score(constructs, labels)),
        "profile_sizes_sorted": sorted(np.bincount(labels).tolist()),
    }
    for name, expected in BENCHMARKS.items():
        np.testing.assert_allclose(
            result[name], expected, atol=1e-10, rtol=1e-10, err_msg=name
        )
    if result["profile_sizes_sorted"] != [5, 5, 5, 9, 10]:
        raise ValueError("Profile sizes differ from the reported solution")
    return result


def check_inputs() -> dict:
    frame = read_csv(DATA / "final/vietnam_governance_capacity_citizen_value_v3.csv")
    workbook = pd.read_excel(
        DATA / "final/vietnam_governance_capacity_citizen_value_v3.xlsx",
        sheet_name="analysis_master",
        dtype={"province_id": str},
    )
    pd.testing.assert_frame_equal(frame, workbook[frame.columns], check_dtype=False)
    execution = read_csv(DATA / "final/vietnam_provincial_governance_dataset_v2.csv")
    pd.testing.assert_frame_equal(frame, execution[frame.columns], check_dtype=False)
    for table in [frame, execution]:
        if (
            len(table) != 34
            or not table.province_id.is_unique
            or table.isna().any().any()
        ):
            raise ValueError(
                "Core tables must contain 34 unique, complete provincial records"
            )
    for name in ["grdp_per_capita_official.csv", "sipas_components_2025.csv"]:
        context = read_csv(DATA / "context" / name)
        if len(context) != 34 or not context.province_id.is_unique:
            raise ValueError(f"Province IDs are not unique in {name}")
        if (
            set(context.province_id) != set(frame.province_id)
            or context.isna().any().any()
        ):
            raise ValueError(f"Incomplete provincial alignment: {name}")
    components = read_csv(DATA / "context/sipas_components_2025.csv")
    aligned = frame[["province_id", "sipas_overall"]].merge(
        components[["province_id", "sipas_overall"]],
        on="province_id",
        validate="one_to_one",
    )
    np.testing.assert_allclose(
        aligned.sipas_overall_x, aligned.sipas_overall_y, atol=1e-12
    )
    if (
        not read_csv(DATA / "context/grdp_per_capita_official.csv")
        .grdp_per_capita.gt(0)
        .all()
    ):
        raise ValueError("GRDP must be positive for the logarithm")
    infrastructure = read_csv(
        DATA / "context/pii_table19_infrastructure_components.csv"
    )
    merged = frame.merge(
        infrastructure,
        left_on="pii_infrastructure",
        right_on="pillar3",
        validate="one_to_one",
    )
    if len(merged) != 34:
        raise ValueError("Infrastructure components must match all 34 provinces")
    reconstructed = (
        (merged.i311 + merged.i312) / 2 + (merged.i321 + merged.i322 + merged.i323) / 3
    ) / 2
    if np.max(np.abs(reconstructed - merged.pillar3)) > 0.011:
        raise ValueError("Infrastructure reconstruction exceeds published rounding")

    sources = pd.read_csv(DATA / "SOURCES.csv").fillna("")
    expected_sources = {
        "PII",
        "PAR",
        "SIPAS",
        "GRDP",
        "Index 766",
        "Province identifiers",
    }
    if set(sources.source) != expected_sources:
        raise ValueError("Source catalogue does not cover every data source")
    for row in sources.itertuples():
        if not row.url.startswith("https://") or not row.location_or_snapshot:
            raise ValueError(f"Incomplete source citation: {row.source}")
        if int(row.nominal_edition) != 2025 or not row.underlying_reference_period:
            raise ValueError(
                f"Missing distinction between edition and data period: {row.source}"
            )
        for name in row.archived_file.split(";"):
            if name.strip() and not (DATA / name.strip()).is_file():
                raise FileNotFoundError(f"Missing archived source: {name.strip()}")
    dictionary = pd.read_csv(DATA / "DATA_DICTIONARY.csv").fillna("")
    if (
        not set(dictionary.source).issubset(expected_sources)
        or not dictionary.source.ne("").all()
    ):
        raise ValueError("Every documented variable must identify its source")
    for path in [
        *sorted((DATA / "final").glob("*.csv")),
        *sorted((DATA / "context").glob("*.csv")),
    ]:
        documented = dictionary[dictionary.file == path.relative_to(DATA).as_posix()]
        if set(documented.column) != set(read_csv(path).columns):
            raise ValueError(f"Incomplete data dictionary: {path.name}")
    for path in (DATA / "raw").glob("*.pdf"):
        with path.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                raise ValueError(f"Invalid PDF source: {path.name}")
    snapshot = json.loads(
        (DATA / "raw/index766_2025_12_raw.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(snapshot, list) or len(snapshot) != 34:
        raise ValueError("Index 766 snapshot must contain 34 provincial rows")
    periods = pd.read_csv(DATA / "PII_COMPONENT_YEARS.csv")
    expected_codes = {
        "2.1.1",
        "2.1.2",
        "2.1.3",
        "2.2.1",
        "2.2.2",
        "2.2.3",
        "2.2.4",
        "3.1.1",
        "3.1.2",
        "3.2.1",
        "3.2.2",
        "3.2.3",
    }
    if len(periods) != 12 or set(periods.component_code) != expected_codes:
        raise ValueError(
            "Reference periods must cover all 12 components of the selected PII pillars"
        )
    with fitz.open(DATA / "raw/Bao-cao-PII-2025_22.10.2025.pdf") as document:
        text = document[27].get_text(clip=fitz.Rect(40, 245, 296, 565))
    anchors = list(re.finditer(r"(?m)^(\d\.\d\.\d)\.\s*", text))
    for index, anchor in enumerate(anchors):
        code = anchor.group(1)
        if code not in expected_codes:
            continue
        segment = text[
            anchor.end() : (
                anchors[index + 1].start() if index + 1 < len(anchors) else len(text)
            )
        ]
        found = re.search(r"20\d{2}(?:\s*[-–]\s*20\d{2})?", segment)
        if found is None:
            raise ValueError(f"Cannot locate the source year for PII component {code}")
        years = [int(value) for value in re.findall(r"20\d{2}", found.group())]
        row = periods.loc[periods.component_code == code].iloc[0]
        if (row.year_start, row.year_end) != (years[0], years[-1]):
            raise ValueError(f"PII source period differs from Table 2: {code}")
    with fitz.open(DATA / "raw/2.Bao cao SIPAS 2025 tom tat FIN.pdf") as document:
        summary_scores = [
            float(value.replace(",", "."))
            for value in re.findall(
                r"(?m)^\s*(\d{2}[.,]\d{2})%\s*$", document[10].get_text()
            )
        ]
    if len(summary_scores) != 34:
        raise ValueError("SIPAS summary ranking must contain 34 provincial scores")
    np.testing.assert_allclose(
        sorted(summary_scores), sorted(frame.sipas_overall), atol=1e-12
    )
    result = primary_results(frame)
    print(json.dumps(result, indent=2))
    print(
        "PASS: 34-unit coverage, variable sources, archived documents and main numerical results"
    )
    return result


def verify_outputs() -> None:
    actual = check_inputs()
    revision = json.loads(
        (OUTPUT / "revision/summary.json").read_text(encoding="utf-8")
    )
    np.testing.assert_allclose(
        revision["reproduction"]["pc1_var"], actual["PC1_variance"], atol=1e-10
    )
    np.testing.assert_allclose(
        revision["reproduction"]["silhouette_k5"],
        actual["construct_k5_silhouette"],
        atol=1e-10,
    )
    if (
        sorted(revision["reproduction"]["profile_sizes"])
        != actual["profile_sizes_sorted"]
    ):
        raise ValueError("Revision profile sizes differ from the input reconstruction")
    for name in ["grdp_per_capita_official.csv", "sipas_components_2025.csv"]:
        regenerated = (
            read_csv(OUTPUT / "experiment_c/data" / name)
            .sort_values("province_id")
            .reset_index(drop=True)
        )
        packaged = (
            read_csv(DATA / "context" / name)
            .sort_values("province_id")
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            regenerated, packaged, check_dtype=False, atol=1e-8, rtol=1e-8
        )
    eigen = read_csv(OUTPUT / "pca/pca_eigenvalues_variance_final.csv")
    np.testing.assert_allclose(
        eigen.iloc[0].explained_variance_ratio, actual["PC1_variance"], atol=1e-10
    )
    for folder, prefix, sheet in [
        ("experiment_b", "table_B8_", 0),
        ("experiment_c", "table_C9_", 0),
    ]:
        path = next((OUTPUT / folder / "tables").glob(f"{prefix}*.xlsx"))
        table = pd.read_excel(path, sheet_name=sheet, dtype={"province_id": str})
        if len(table) != 34 or not table.province_id.is_unique:
            raise ValueError(
                f"Generated table has incomplete provincial coverage: {path.name}"
            )
    print(
        "PASS: generated PCA, profile coverage, revision reconstruction and PDF-extracted context data"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Also check generated analysis outputs"
    )
    args = parser.parse_args()
    if args.verify:
        verify_outputs()
    else:
        check_inputs()


if __name__ == "__main__":
    main()
