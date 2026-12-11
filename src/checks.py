"""Validate packaged inputs and compare regenerated results with frozen references."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
CAPACITY = [
    "pii_hc_rd",
    "pii_infrastructure",
    "par_institution",
    "par_organization",
    "par_civil_service",
    "par_public_finance",
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"province_id": str})


def check_inputs() -> None:
    manifest = json.loads(
        (ROOT / "provenance/input_manifest.json").read_text(encoding="utf-8")
    )
    for record in manifest:
        path = ROOT / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Input checksum mismatch: {record['path']}")
    frame = read_csv(
        ROOT / "data/final/vietnam_governance_capacity_citizen_value_v3.csv"
    )
    workbook = pd.read_excel(
        ROOT / "data/final/vietnam_governance_capacity_citizen_value_v3.xlsx",
        sheet_name="analysis_master",
        dtype={"province_id": str},
    )
    pd.testing.assert_frame_equal(
        frame, workbook[frame.columns], check_dtype=False, atol=1e-12
    )
    if (
        len(frame) != 34
        or not frame.province_id.is_unique
        or frame[CAPACITY + ["sipas_overall"]].isna().any().any()
    ):
        raise ValueError(
            "Core dataset must contain 34 unique provinces with complete numeric values"
        )
    for name in ["grdp_per_capita_official.csv", "sipas_components_2025.csv"]:
        context = read_csv(ROOT / "data/context" / name)
        if (
            len(context) != 34
            or not context.province_id.is_unique
            or set(context.province_id) != set(frame.province_id)
        ):
            raise ValueError(f"Province alignment failed: {name}")
        if context.select_dtypes("number").isna().any().any():
            raise ValueError(f"Missing numeric context values: {name}")
    components = read_csv(ROOT / "data/context/sipas_components_2025.csv")
    aligned = frame[["province_id", "sipas_overall"]].merge(
        components[["province_id", "sipas_overall"]],
        on="province_id",
        validate="one_to_one",
    )
    np.testing.assert_allclose(
        aligned.sipas_overall_x, aligned.sipas_overall_y, atol=1e-12
    )
    grdp = read_csv(ROOT / "data/context/grdp_per_capita_official.csv")
    if not grdp.grdp_per_capita.gt(0).all():
        raise ValueError("GRDP per capita must be positive for the logarithm")
    infrastructure = read_csv(
        ROOT / "data/context/pii_table19_infrastructure_components.csv"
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
        raise ValueError(
            "Infrastructure reconstruction differs beyond published rounding"
        )

    z = StandardScaler().fit_transform(frame[CAPACITY])
    pca = PCA().fit(z)
    pc1 = pca.transform(z)[:, 0] * (1 if pca.components_[0].sum() > 0 else -1)
    constructs = np.column_stack([z[:, :2].mean(axis=1), z[:, 2:].mean(axis=1)])
    labels = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(
        constructs
    )
    model = sm.OLS(frame.sipas_overall, sm.add_constant(pc1)).fit(
        cov_type="HC3", use_t=True
    )
    actual = {
        "N": len(frame),
        "PC1_variance": float(pca.explained_variance_ratio_[0]),
        "PC1_SIPAS_rho": float(spearmanr(pc1, frame.sipas_overall).statistic),
        "PC1_coefficient": float(model.params.iloc[1]),
        "adjusted_R2": float(model.rsquared_adj),
        "construct_k5_silhouette": float(silhouette_score(constructs, labels)),
        "profile_sizes_sorted": sorted(np.bincount(labels).tolist()),
    }
    reference = json.loads(
        (ROOT / "reference_results/revision/summary_c4.json").read_text(
            encoding="utf-8"
        )
    )["main"]
    for actual_key, expected in {
        "PC1_variance": reference["pc1_var"],
        "PC1_SIPAS_rho": reference["rho"],
        "PC1_coefficient": reference["PC1"][0],
        "adjusted_R2": reference["adjR2"],
    }.items():
        np.testing.assert_allclose(
            actual[actual_key], expected, atol=1e-10, rtol=1e-10, err_msg=actual_key
        )
    if actual["profile_sizes_sorted"] != [5, 5, 5, 9, 10]:
        raise ValueError("Five-profile sizes differ from the frozen reference")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "input_check.json").write_text(
        json.dumps(actual, indent=2) + "\n", encoding="utf-8"
    )
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "openpyxl",
        "adjustText",
        "PyMuPDF",
    ]
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
    (OUTPUT / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(actual, indent=2))
    print("PASS: input checksums, 34-unit alignment, core numerical reproduction")


def compare_json(actual, expected, key="root") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"JSON keys differ: {key}")
        for name in expected:
            compare_json(actual[name], expected[name], f"{key}.{name}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"JSON list length differs: {key}")
        for index, value in enumerate(expected):
            compare_json(actual[index], value, f"{key}[{index}]")
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        np.testing.assert_allclose(
            actual, expected, atol=1e-8, rtol=1e-8, equal_nan=True, err_msg=key
        )
    elif actual != expected:
        raise AssertionError(f"JSON value differs: {key}: {actual!r} != {expected!r}")


def verify_outputs() -> None:
    checks = []
    for name in ["summary.json", "summary_extra.json", "summary_c4.json"]:
        actual = json.loads((OUTPUT / "revision" / name).read_text(encoding="utf-8"))
        expected = json.loads(
            (ROOT / "reference_results/revision" / name).read_text(encoding="utf-8")
        )
        compare_json(actual, expected, name)
        checks.append(f"revision/{name}")
    for folder, output_folder, names in [
        (
            "pca",
            "pca",
            [
                "pca_eigenvalues_variance_final.csv",
                "pca_loadings_final.csv",
                "parallel_analysis_final.csv",
            ],
        ),
        (
            "structure",
            "blocker_audit",
            ["table_s2_panel_a_rerun.csv", "grdp_adjusted_model_rerun.csv"],
        ),
    ]:
        for name in names:
            actual = pd.read_csv(OUTPUT / output_folder / name)
            expected = pd.read_csv(ROOT / "reference_results" / folder / name)
            pd.testing.assert_frame_equal(
                actual, expected, check_dtype=False, atol=1e-8, rtol=1e-8
            )
            checks.append(f"{output_folder}/{name}")
    for name in ["grdp_per_capita_official.csv", "sipas_components_2025.csv"]:
        actual = (
            read_csv(OUTPUT / "experiment_c/data" / name)
            .sort_values("province_id")
            .reset_index(drop=True)
        )
        expected = (
            read_csv(ROOT / "data/context" / name)
            .sort_values("province_id")
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            actual, expected, check_dtype=False, atol=1e-8, rtol=1e-8
        )
        checks.append(f"experiment_c/data/{name}")
    for folder, output_folder, prefixes in [
        (
            "constructs",
            "experiment_b",
            ["table_B4_", "table_B6_", "table_B7_", "table_B8_", "table_B11_"],
        ),
        (
            "validation",
            "experiment_c",
            ["table_C6_", "table_C7_", "table_C8_", "table_C9_", "table_C10_"],
        ),
    ]:
        for prefix in prefixes:
            reference = next(
                (ROOT / "reference_results" / folder).glob(f"{prefix}*.xlsx")
            )
            expected_sheets = pd.read_excel(reference, sheet_name=None)
            actual_sheets = pd.read_excel(
                OUTPUT / output_folder / "tables" / reference.name, sheet_name=None
            )
            if actual_sheets.keys() != expected_sheets.keys():
                raise AssertionError(f"Workbook sheet names differ: {reference.name}")
            for sheet in expected_sheets:
                pd.testing.assert_frame_equal(
                    actual_sheets[sheet],
                    expected_sheets[sheet],
                    check_dtype=False,
                    atol=1e-8,
                    rtol=1e-8,
                    obj=f"{reference.name}/{sheet}",
                )
            checks.append(f"{output_folder}/tables/{reference.name}")
    (OUTPUT / "verification.json").write_text(
        json.dumps({"status": "PASS", "compared": checks}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"PASS: {len(checks)} regenerated result files match frozen references")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify_outputs()
    else:
        check_inputs()


if __name__ == "__main__":
    main()
