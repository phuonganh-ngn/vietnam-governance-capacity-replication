from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from adjustText import adjust_text
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


SEED = 2026
BOOTSTRAP_REPETITIONS = 5000
COMPONENT_BOOTSTRAP_REPETITIONS = 2000
PERMUTATION_REPETITIONS = 10000

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiment_c"
DATA_DIR = OUT / "data"
RAW_DIR = ROOT / "data" / "raw"
TABLE_DIR = OUT / "tables"
FIGURE_DIR = OUT / "figures"
MODEL_DIR = OUT / "models"
PROVENANCE_DIR = OUT / "provenance"
REPORT_DIR = OUT / "reports"

V3 = ROOT / "data" / "final" / "vietnam_governance_capacity_citizen_value_v3.xlsx"
PCA_SCORES = ROOT / "outputs" / "pca" / "province_pc_scores.csv"
PCA_EXPLAINED = (
    ROOT / "outputs" / "tables" / "table_03_pca_eigenvalues_explained_variance.xlsx"
)
PCA_LOADINGS = ROOT / "outputs" / "tables" / "table_04_pca_loadings.xlsx"
STANDARDIZED_CAPACITY = ROOT / "outputs" / "data" / "X_capacity_standardized.csv"
EXPERIMENT_A_SUMMARY = ROOT / "outputs" / "reports" / "executive_summary.json"
EXPERIMENT_B_DATA = ROOT / "outputs" / "experiment_b" / "data" / "theory_constructs.csv"
EXPERIMENT_B_COMPARISON = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B13_experiment_A_vs_B_comparison.xlsx"
)
EXPERIMENT_B_CONFIG = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B11_overall_capacity_configuration_diagnostics.xlsx"
)
EXPERIMENT_B_MEMBERSHIP = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B8_province_cluster_membership.xlsx"
)
EXPERIMENT_B_METRICS = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B4_construct_clustering_metrics_by_k.xlsx"
)
EXPERIMENT_B_RESIDUAL = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "supplementary_residual_configuration_analysis.xlsx"
)
EXPERIMENT_B_STABILITY = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B7_leave_one_province_out_stability.xlsx"
)

GRDP_PDF = RAW_DIR / "NG-TOAN-QUOC-2025_WM-1.pdf"
SIPAS_PDF = RAW_DIR / "1.Bao cao SIPAS 2025 FIN web light.pdf"

IDS = ["province_id", "province_name_vi", "province_name_en"]
CAPACITY = [
    "pii_hc_rd",
    "pii_infrastructure",
    "par_institution",
    "par_organization",
    "par_civil_service",
    "par_public_finance",
]

GRDP_SOURCE_URL = (
    "https://www.nso.gov.vn/wp-content/uploads/2026/07/NG-TOAN-QUOC-2025_WM-1.pdf"
)
GRDP_LANDING_URL = "https://www.nso.gov.vn/default/2026/07/nien-giam-thong-ke-2025/"
SIPAS_SOURCE_URL = "https://moha.gov.vn/tin-tuc/tai-lieu-cong-bo-chi-so-sipas-chi-so-par-index-2025---id19459"
PAPI_REPORTS_URL = "https://papi.org.vn/eng/bao-cao/"
UNDP_PAPI_2024_URL = "https://www.undp.org/vietnam/publications/2024-provincial-governance-and-public-administration-performance-index-papi-report"

COMPONENTS = {
    "sipas_policy_domain": (
        r"I\.\s*XÂY DỰNG,\s*TỔ CHỨC THỰC HIỆN CHÍNH SÁCH",
        "Satisfaction with policy formulation and implementation",
        "Xây dựng, tổ chức thực hiện chính sách",
    ),
    "sipas_policy_accountability": (
        r"I\.\s*A\.\s*Trách nhiệm giải trình của chính quyền về chính sách",
        "Policy accountability",
        "Trách nhiệm giải trình của chính quyền về chính sách",
    ),
    "sipas_policy_participation": (
        r"I\.\s*B\.\s*Cơ hội tham gia của ND vào quá trình xây dựng,\s*tổ chức thực hiện CS",
        "Citizen participation opportunities in policy processes",
        "Cơ hội tham gia của người dân vào quá trình xây dựng, tổ chức thực hiện chính sách",
    ),
    "sipas_policy_implementation_quality": (
        r"I\.\s*C\.\s*Chất lượng tổ chức thực hiện CS",
        "Quality of policy implementation",
        "Chất lượng tổ chức thực hiện chính sách",
    ),
    "sipas_policy_results_impacts": (
        r"I\.\s*D\.\s*Kết quả,\s*tác động của CS",
        "Policy results and perceived effects",
        "Kết quả, tác động của chính sách",
    ),
    "sipas_admin_service_domain": (
        r"II\.\s*CUNG ỨNG DỊCH VỤ HÀNH CHÍNH CÔNG",
        "Satisfaction with public administrative service provision",
        "Cung ứng dịch vụ hành chính công",
    ),
    "sipas_service_access": (
        r"II\.\s*A\.\s*Tiếp cận dịch vụ",
        "Service access",
        "Tiếp cận dịch vụ",
    ),
    "sipas_admin_procedures": (
        r"II\.\s*B\.\s*Thủ tục hành chính",
        "Administrative procedures",
        "Thủ tục hành chính",
    ),
    "sipas_civil_servants": (
        r"II\.\s*C\.\s*Công chức trực tiếp giải quyết công việc cho ND tại BPMC",
        "Civil servants handling citizen requests",
        "Công chức trực tiếp giải quyết công việc cho người dân tại Bộ phận Một cửa",
    ),
    "sipas_service_results": (
        r"II\.\s*D\.\s*Kết quả dịch vụ",
        "Administrative service results",
        "Kết quả dịch vụ",
    ),
    "sipas_complaint_handling": (
        r"II\.\s*E\.\s*Việc tiếp nhận,\s*xử lý phản ánh,\s*kiến nghị của ND",
        "Receipt and handling of citizen feedback and complaints",
        "Tiếp nhận, xử lý phản ánh, kiến nghị của người dân",
    ),
}


def ensure_directories() -> None:
    for path in (
        OUT,
        DATA_DIR,
        RAW_DIR,
        TABLE_DIR,
        FIGURE_DIR,
        MODEL_DIR,
        PROVENANCE_DIR,
        REPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def short_vi(name: str) -> str:
    return re.sub(r"^(Tỉnh|Thành phố)\s+", "", name).strip()


def normalized_name(value: str) -> str:
    value = unicodedata.normalize("NFD", value)
    value = "".join(
        character for character in value if unicodedata.category(character) != "Mn"
    )
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def save_figure(fig: plt.Figure, name: str, vector: bool = False) -> None:
    fig.savefig(
        FIGURE_DIR / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white"
    )
    if vector:
        fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight", facecolor="white")
        fig.savefig(FIGURE_DIR / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_locked_inputs() -> tuple[pd.DataFrame, dict[str, str]]:
    paths = [
        V3,
        PCA_SCORES,
        PCA_EXPLAINED,
        PCA_LOADINGS,
        STANDARDIZED_CAPACITY,
        EXPERIMENT_B_DATA,
        EXPERIMENT_B_MEMBERSHIP,
        GRDP_PDF,
        SIPAS_PDF,
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required locked inputs are missing: {missing}")
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    core = pd.read_excel(V3, sheet_name="analysis_master", dtype={"province_id": str})
    core["province_id"] = core["province_id"].str.zfill(2)
    if len(core) != 34 or not core["province_id"].is_unique:
        raise ValueError("V3 province integrity failed")
    if core[CAPACITY + ["sipas_overall"]].isna().any().any():
        raise ValueError("V3 contains missing core values")

    pc = pd.read_csv(PCA_SCORES, dtype={"province_id": str})
    pc["province_id"] = pc["province_id"].str.zfill(2)
    constructs = pd.read_csv(EXPERIMENT_B_DATA, dtype={"province_id": str})
    constructs["province_id"] = constructs["province_id"].str.zfill(2)
    membership = pd.read_excel(EXPERIMENT_B_MEMBERSHIP, dtype={"province_id": str})
    membership["province_id"] = membership["province_id"].str.zfill(2)
    standardized = pd.read_csv(STANDARDIZED_CAPACITY, dtype={"province_id": str})
    standardized["province_id"] = standardized["province_id"].str.zfill(2)

    analysis = core.merge(
        pc[["province_id", "PC1", "PC2", "PC3"]],
        on="province_id",
        validate="one_to_one",
    )
    analysis = analysis.merge(
        constructs[["province_id", "enabling_capacity", "administrative_capacity"]],
        on="province_id",
        validate="one_to_one",
    )
    analysis = analysis.merge(
        membership[["province_id", "cluster_id", "profile_name", "stability_class"]],
        on="province_id",
        validate="one_to_one",
    )
    analysis = analysis.merge(
        standardized[["province_id"] + CAPACITY],
        on="province_id",
        suffixes=("", "_z"),
        validate="one_to_one",
    )
    z_columns = [f"{variable}_z" for variable in CAPACITY]
    analysis["general_capacity_mean_z"] = analysis[z_columns].mean(axis=1)
    analysis["capacity_balance"] = (
        analysis["enabling_capacity"] - analysis["administrative_capacity"]
    )
    if len(analysis) != 34 or analysis.isna().any().any():
        raise ValueError("Locked Experiment A/B merge failed")
    return analysis, hashes


def extract_grdp(ids: pd.DataFrame) -> pd.DataFrame:
    document = fitz.open(GRDP_PDF)
    if len(document) < 1231:
        raise ValueError("Unexpected NSO yearbook length")
    page_text = document[1229].get_text() + "\n" + document[1230].get_text()
    aliases = {
        short_vi(row.province_name_vi): short_vi(row.province_name_vi)
        for row in ids.itertuples()
    }
    aliases["Hồ Chí Minh"] = "TP. Hồ Chí Minh"
    rows = []
    for row in ids.itertuples():
        short_name = short_vi(row.province_name_vi)
        alias = aliases[short_name]
        match = re.search(rf"(?m)^{re.escape(alias)}[ \t]*$", page_text)
        if not match:
            raise ValueError(f"GRDP province not found in official appendix: {alias}")
        values = re.findall(r"\d+[,.]\d+", page_text[match.end() : match.end() + 260])
        if len(values) < 6:
            raise ValueError(f"GRDP year series incomplete for {alias}: {values}")
        grdp_2025 = float(values[5].replace(",", "."))
        rows.append(
            {
                "province_id": row.province_id,
                "province_name_vi": row.province_name_vi,
                "province_name_en": row.province_name_en,
                "grdp_per_capita": grdp_2025,
                "grdp_unit": "million current VND per person",
                "data_year": 2025,
                "reference_period": "Calendar year 2025 estimate",
                "source_document": "Niên giám thống kê 2025 / Statistical Yearbook 2025",
                "source_url": GRDP_SOURCE_URL,
                "source_page_table": "Appendix Table 43, printed pp. 1229-1230; PDF pp. 1230-1231",
            }
        )
    result = pd.DataFrame(rows)
    if (
        len(result) != 34
        or result["province_id"].nunique() != 34
        or result["grdp_per_capita"].isna().any()
    ):
        raise ValueError("GRDP extraction failed 34-unit completeness")
    if not result["grdp_per_capita"].between(0, 1000).all():
        raise ValueError("GRDP values outside plausible official table scale")
    result.to_csv(
        DATA_DIR / "grdp_per_capita_official.csv", index=False, encoding="utf-8-sig"
    )
    return result


def identify_sipas_start_pages(document: fitz.Document) -> list[tuple[int, str]]:
    starts = []
    marker = "CHỈ SỐ HÀI LÒNG NĂM 2025 CỦA"
    for page_number, page in enumerate(document):
        text = " ".join(page.get_text().split())
        if marker in text:
            title_match = re.search(
                r"CHỈ SỐ HÀI LÒNG NĂM 2025 CỦA (.+?) I\. XÂY DỰNG", text
            )
            if title_match:
                starts.append((page_number, title_match.group(1).strip()))
    return starts


def extract_first_percentage(
    text: str, heading_pattern: str, variable: str, province: str
) -> float:
    # Official headings sometimes append an abbreviation such as "(CS)" or "(TTHC)" before the score.
    match = re.search(
        heading_pattern + r".{0,100}?(\d{2}\.\d{2})%", text, flags=re.IGNORECASE
    )
    if not match:
        raise ValueError(f"Could not extract {variable} for {province}")
    return float(match.group(1))


def extract_sipas_components(
    ids: pd.DataFrame, official_overall: pd.Series
) -> pd.DataFrame:
    document = fitz.open(SIPAS_PDF)
    starts = identify_sipas_start_pages(document)
    if len(starts) != 34:
        raise ValueError(
            f"Expected 34 official SIPAS provincial tables, found {len(starts)}"
        )
    rows = []
    unmatched_ids = set(ids["province_id"])
    for page_number, title in starts:
        title_key = normalized_name(title.replace("TỈNH", "").replace("THÀNH PHỐ", ""))
        candidates = ids[
            ids["province_name_vi"].map(lambda value: normalized_name(short_vi(value)))
            == title_key
        ]
        if len(candidates) != 1:
            raise ValueError(f"SIPAS title mapping failed: {title}")
        province = candidates.iloc[0]
        text = " ".join(
            (
                document[page_number].get_text()
                + "\n"
                + document[page_number + 1].get_text()
            ).split()
        )
        extracted = {
            "province_id": province["province_id"],
            "province_name_vi": province["province_name_vi"],
            "province_name_en": province["province_name_en"],
        }
        for variable, (pattern, _, _) in COMPONENTS.items():
            extracted[variable] = extract_first_percentage(
                text, pattern, variable, title
            )
        # One official PDF text layer omits the percent glyph (Lâm Đồng); the numeric score is still followed by its rank.
        overall_pattern = r"CHỈ SỐ HÀI LÒNG CỦA NGƯỜI DÂN VỀ\s+SỰ PHỤC VỤ HÀNH CHÍNH NÓI CHUNG\s+(\d{2}[.,]\d{2})%?"
        overall_match = re.search(overall_pattern, text, flags=re.IGNORECASE)
        if not overall_match:
            raise ValueError(f"SIPAS overall not found in appendix table for {title}")
        extracted["sipas_overall"] = float(overall_match.group(1).replace(",", "."))
        extracted["source_pdf_pages"] = f"PDF pp. {page_number + 1}-{page_number + 2}"
        rows.append(extracted)
        unmatched_ids.discard(province["province_id"])
    result = pd.DataFrame(rows).sort_values("province_id").reset_index(drop=True)
    expected = ids[["province_id"]].merge(
        result[["province_id", "sipas_overall"]],
        on="province_id",
        validate="one_to_one",
    )
    aligned_official = ids[["province_id"]].copy()
    aligned_official["core_sipas"] = official_overall.to_numpy()
    check = aligned_official.merge(expected, on="province_id", validate="one_to_one")
    max_difference = (check["core_sipas"] - check["sipas_overall"]).abs().max()
    if (
        unmatched_ids
        or len(result) != 34
        or result[list(COMPONENTS) + ["sipas_overall"]].isna().any().any()
    ):
        raise ValueError(
            f"SIPAS component completeness failed; unmatched={unmatched_ids}"
        )
    if max_difference > 0.001:
        raise ValueError(
            f"SIPAS appendix overall conflicts with locked V3; max difference={max_difference}"
        )
    if (
        not result[list(COMPONENTS) + ["sipas_overall"]]
        .apply(lambda series: series.between(0, 100).all())
        .all()
    ):
        raise ValueError("SIPAS component values outside official percentage scale")
    result.to_csv(
        DATA_DIR / "sipas_components_2025.csv", index=False, encoding="utf-8-sig"
    )
    return result


def fit_hc3(y: pd.Series | np.ndarray, predictors: pd.DataFrame) -> object:
    design = sm.add_constant(predictors.astype(float), has_constant="add")
    return sm.OLS(np.asarray(y, dtype=float), design).fit(cov_type="HC3")


def coefficient_table(model: object, model_name: str) -> pd.DataFrame:
    confidence = np.asarray(model.conf_int())
    return pd.DataFrame(
        {
            "model": model_name,
            "term": model.params.index,
            "coefficient": model.params.to_numpy(),
            "hc3_standard_error": model.bse.to_numpy(),
            "t_statistic": model.tvalues.to_numpy(),
            "p_value": model.pvalues.to_numpy(),
            "ci_lower_95": confidence[:, 0],
            "ci_upper_95": confidence[:, 1],
        }
    )


def bootstrap_regression_beta(
    frame: pd.DataFrame,
    predictor_columns: list[str],
    target_term: str,
    repetitions: int,
    seed_offset: int,
) -> np.ndarray:
    rng = np.random.default_rng(SEED + seed_offset)
    n = len(frame)
    coefficients = np.empty(repetitions)
    for iteration in range(repetitions):
        sample = frame.iloc[rng.integers(0, n, n)]
        design = sm.add_constant(
            sample[predictor_columns].astype(float), has_constant="add"
        )
        coefficients[iteration] = (
            sm.OLS(sample["sipas_overall"].to_numpy(), design).fit().params[target_term]
        )
    return coefficients


def freedman_lane_pc1_test(
    frame: pd.DataFrame, repetitions: int = PERMUTATION_REPETITIONS
) -> dict:
    rng = np.random.default_rng(SEED + 320)
    reduced = sm.OLS(
        frame["sipas_overall"].to_numpy(),
        sm.add_constant(frame[["log_grdp_per_capita"]], has_constant="add"),
    ).fit()
    full = sm.OLS(
        frame["sipas_overall"].to_numpy(),
        sm.add_constant(frame[["PC1", "log_grdp_per_capita"]], has_constant="add"),
    ).fit()
    observed_increment = full.rsquared - reduced.rsquared
    increments = np.empty(repetitions)
    for iteration in range(repetitions):
        pseudo_y = reduced.fittedvalues + rng.permutation(reduced.resid)
        pseudo_reduced = sm.OLS(
            pseudo_y,
            sm.add_constant(frame[["log_grdp_per_capita"]], has_constant="add"),
        ).fit()
        pseudo_full = sm.OLS(
            pseudo_y,
            sm.add_constant(frame[["PC1", "log_grdp_per_capita"]], has_constant="add"),
        ).fit()
        increments[iteration] = pseudo_full.rsquared - pseudo_reduced.rsquared
    p_value = (1 + np.sum(increments >= observed_increment)) / (repetitions + 1)
    pd.DataFrame({"permuted_incremental_r2": increments}).to_csv(
        MODEL_DIR / "grdp_pc1_freedman_lane_permutations.csv", index=False
    )
    return {
        "observed_incremental_r2": float(observed_increment),
        "permutation_p_value": float(p_value),
        "repetitions": repetitions,
        "method": "Freedman-Lane residual permutation under SIPAS ~ log(GRDP per capita)",
    }


def contextual_models(analysis: pd.DataFrame, grdp: pd.DataFrame) -> dict:
    frame = analysis.merge(
        grdp[["province_id", "grdp_per_capita"]],
        on="province_id",
        validate="one_to_one",
    )
    frame["log_grdp_per_capita"] = np.log(frame["grdp_per_capita"])
    c0 = fit_hc3(frame["sipas_overall"], frame[["PC1"]])
    c1 = fit_hc3(frame["sipas_overall"], frame[["PC1", "log_grdp_per_capita"]])
    reduced = fit_hc3(frame["sipas_overall"], frame[["log_grdp_per_capita"]])
    partial_r2 = max(0.0, (reduced.ssr - c1.ssr) / reduced.ssr)
    boot_c0 = bootstrap_regression_beta(
        frame, ["PC1"], "PC1", BOOTSTRAP_REPETITIONS, 300
    )
    boot_c1 = bootstrap_regression_beta(
        frame, ["PC1", "log_grdp_per_capita"], "PC1", BOOTSTRAP_REPETITIONS, 310
    )
    permutation = freedman_lane_pc1_test(frame)
    coefficient = pd.concat(
        [
            coefficient_table(c0, "C0: SIPAS ~ PC1"),
            coefficient_table(c1, "C1: SIPAS ~ PC1 + log(GRDPpc)"),
        ]
    )
    summary = pd.DataFrame(
        [
            {
                "model": "C0: SIPAS ~ PC1",
                "N": len(frame),
                "R_squared": c0.rsquared,
                "adjusted_R_squared": c0.rsquared_adj,
                "PC1_coefficient": c0.params["PC1"],
                "PC1_HC3_p": c0.pvalues["PC1"],
                "PC1_HC3_CI_lower": c0.conf_int().loc["PC1", 0],
                "PC1_HC3_CI_upper": c0.conf_int().loc["PC1", 1],
                "PC1_bootstrap_CI_lower": np.quantile(boot_c0, 0.025),
                "PC1_bootstrap_CI_upper": np.quantile(boot_c0, 0.975),
                "partial_R_squared_PC1": c0.rsquared,
            },
            {
                "model": "C1: SIPAS ~ PC1 + log(GRDPpc)",
                "N": len(frame),
                "R_squared": c1.rsquared,
                "adjusted_R_squared": c1.rsquared_adj,
                "PC1_coefficient": c1.params["PC1"],
                "PC1_HC3_p": c1.pvalues["PC1"],
                "PC1_HC3_CI_lower": c1.conf_int().loc["PC1", 0],
                "PC1_HC3_CI_upper": c1.conf_int().loc["PC1", 1],
                "PC1_bootstrap_CI_lower": np.quantile(boot_c1, 0.025),
                "PC1_bootstrap_CI_upper": np.quantile(boot_c1, 0.975),
                "partial_R_squared_PC1": partial_r2,
            },
        ]
    )
    summary["PC1_change_from_C0"] = (
        summary["PC1_coefficient"] - summary.iloc[0]["PC1_coefficient"]
    )
    bootstrap_summary = pd.DataFrame(
        [
            {
                "model": "C0",
                "term": "PC1",
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "mean": boot_c0.mean(),
                "standard_deviation": boot_c0.std(ddof=1),
                "ci_lower_95": np.quantile(boot_c0, 0.025),
                "ci_upper_95": np.quantile(boot_c0, 0.975),
            },
            {
                "model": "C1",
                "term": "PC1",
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "mean": boot_c1.mean(),
                "standard_deviation": boot_c1.std(ddof=1),
                "ci_lower_95": np.quantile(boot_c1, 0.025),
                "ci_upper_95": np.quantile(boot_c1, 0.975),
            },
        ]
    )
    for output_name in [
        "table_C7_grdp_contextual_robustness.xlsx",
        "grdp_context_robustness.xlsx",
    ]:
        with pd.ExcelWriter(TABLE_DIR / output_name, engine="openpyxl") as writer:
            summary.to_excel(writer, sheet_name="model_summary", index=False)
            coefficient.to_excel(writer, sheet_name="coefficients", index=False)
            bootstrap_summary.to_excel(writer, sheet_name="bootstrap_PC1", index=False)
            pd.DataFrame([permutation]).to_excel(
                writer, sheet_name="permutation_test", index=False
            )
            frame[
                IDS + ["PC1", "sipas_overall", "grdp_per_capita", "log_grdp_per_capita"]
            ].to_excel(writer, sheet_name="model_data", index=False)
    return {
        "frame": frame,
        "c0": c0,
        "c1": c1,
        "summary": summary,
        "coefficients": coefficient,
        "bootstrap": bootstrap_summary,
        "permutation": permutation,
    }


def alignment_category(value: float) -> str:
    if value >= 2:
        return "Strong Positive Alignment"
    if value >= 1:
        return "Moderate Positive Alignment"
    if value > -1:
        return "Near Expected"
    if value > -2:
        return "Moderate Negative Gap"
    return "Strong Negative Gap"


def alignment_analysis(context: dict) -> dict:
    frame = context["frame"].copy()
    c0 = context["c0"]
    c1 = context["c1"]
    frame["expected_sipas"] = c0.predict(
        sm.add_constant(frame[["PC1"]], has_constant="add")
    )
    frame["alignment_residual"] = frame["sipas_overall"] - frame["expected_sipas"]
    frame["standardized_residual"] = c0.get_influence().resid_studentized_internal
    frame["alignment_category"] = frame["standardized_residual"].map(alignment_category)
    alignment = frame[
        IDS
        + [
            "PC1",
            "sipas_overall",
            "expected_sipas",
            "alignment_residual",
            "standardized_residual",
            "alignment_category",
        ]
    ].rename(columns={"sipas_overall": "observed_sipas"})
    alignment.to_excel(TABLE_DIR / "capacity_satisfaction_alignment.xlsx", index=False)
    alignment.to_excel(
        TABLE_DIR / "table_C9_capacity_satisfaction_alignment.xlsx", index=False
    )

    frame["context_expected_sipas"] = c1.predict(
        sm.add_constant(frame[["PC1", "log_grdp_per_capita"]], has_constant="add")
    )
    frame["context_alignment_residual"] = (
        frame["sipas_overall"] - frame["context_expected_sipas"]
    )
    frame["context_standardized_residual"] = (
        c1.get_influence().resid_studentized_internal
    )
    frame["context_alignment_category"] = frame["context_standardized_residual"].map(
        alignment_category
    )
    sensitivity = frame[
        IDS
        + [
            "PC1",
            "grdp_per_capita",
            "sipas_overall",
            "alignment_residual",
            "standardized_residual",
            "alignment_category",
            "context_alignment_residual",
            "context_standardized_residual",
            "context_alignment_category",
        ]
    ].copy()
    sensitivity["large_case_main_abs_std_ge_1_5"] = (
        sensitivity["standardized_residual"].abs() >= 1.5
    )
    sensitivity["large_case_context_abs_std_ge_1_5"] = (
        sensitivity["context_standardized_residual"].abs() >= 1.5
    )
    sensitivity["large_case_preserved"] = (
        sensitivity["large_case_main_abs_std_ge_1_5"]
        & sensitivity["large_case_context_abs_std_ge_1_5"]
        & (
            np.sign(sensitivity["standardized_residual"])
            == np.sign(sensitivity["context_standardized_residual"])
        )
    )
    sensitivity.to_excel(TABLE_DIR / "alignment_context_sensitivity.xlsx", index=False)
    return {"alignment": alignment, "sensitivity": sensitivity, "frame": frame}


def spearman_bootstrap(
    x: np.ndarray, y: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    estimates = []
    for _ in range(repetitions):
        sample = rng.integers(0, n, n)
        estimate = spearmanr(x[sample], y[sample]).statistic
        if np.isfinite(estimate):
            estimates.append(estimate)
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def component_validation(
    analysis: pd.DataFrame, components: pd.DataFrame
) -> pd.DataFrame:
    frame = analysis.merge(
        components[["province_id"] + list(COMPONENTS)],
        on="province_id",
        validate="one_to_one",
    )
    predictors = {
        "General Governance Capacity PC1": "PC1",
        "Governance Enabling Conditions": "enabling_capacity",
        "Administrative Capacity": "administrative_capacity",
    }
    rows = []
    counter = 0
    for predictor_label, predictor in predictors.items():
        for component, (_, label_en, label_vi) in COMPONENTS.items():
            test = spearmanr(frame[predictor], frame[component])
            lower, upper = spearman_bootstrap(
                frame[predictor].to_numpy(),
                frame[component].to_numpy(),
                COMPONENT_BOOTSTRAP_REPETITIONS,
                SEED + 500 + counter,
            )
            rows.append(
                {
                    "predictor": predictor_label,
                    "predictor_variable": predictor,
                    "component_variable": component,
                    "component_label_en": label_en,
                    "component_label_vi": label_vi,
                    "N": len(frame),
                    "spearman_rho": test.statistic,
                    "raw_p_value": test.pvalue,
                    "bootstrap_ci_lower_95": lower,
                    "bootstrap_ci_upper_95": upper,
                    "bootstrap_repetitions": COMPONENT_BOOTSTRAP_REPETITIONS,
                }
            )
            counter += 1
    result = pd.DataFrame(rows)
    result["fdr_p_global_33_tests"] = multipletests(
        result["raw_p_value"], method="fdr_bh"
    )[1]
    result["fdr_p_within_predictor_11_tests"] = result.groupby("predictor")[
        "raw_p_value"
    ].transform(lambda values: multipletests(values, method="fdr_bh")[1])
    with pd.ExcelWriter(
        TABLE_DIR / "table_C8_sipas_component_validation.xlsx", engine="openpyxl"
    ) as writer:
        result.to_excel(writer, sheet_name="associations", index=False)
        components.to_excel(writer, sheet_name="official_component_data", index=False)
        pd.DataFrame(
            [
                {
                    "component_variable": variable,
                    "component_label_en": labels[1],
                    "component_label_vi": labels[2],
                    "official_scale": "0-100 percent",
                    "analytical_role": "SECONDARY_HELD_OUT_OUTCOME",
                }
                for variable, labels in COMPONENTS.items()
            ]
        ).to_excel(writer, sheet_name="component_dictionary", index=False)
    with pd.ExcelWriter(
        TABLE_DIR / "sipas_component_validation.xlsx", engine="openpyxl"
    ) as writer:
        result.to_excel(writer, sheet_name="associations", index=False)
        components.to_excel(writer, sheet_name="official_data", index=False)
    return result


def standardized_specification_model(
    y: pd.Series, predictors: pd.DataFrame, target: str
) -> dict:
    standardized = predictors.copy().astype(float)
    standardized = (standardized - standardized.mean()) / standardized.std(ddof=0)
    model = fit_hc3(y, standardized)
    return {
        "estimate": model.params[target],
        "ci_lower_95": model.conf_int().loc[target, 0],
        "ci_upper_95": model.conf_int().loc[target, 1],
        "raw_p_value": model.pvalues[target],
        "R_squared": model.rsquared,
        "adjusted_R_squared": model.rsquared_adj,
        "model": model,
    }


def specification_robustness(context: dict) -> pd.DataFrame:
    frame = context["frame"].copy()
    representations = [
        ("S1", "General Governance Capacity PC1", ["PC1"], "PC1"),
        (
            "S2",
            "Simple mean of six standardized indicators",
            ["general_capacity_mean_z"],
            "general_capacity_mean_z",
        ),
        (
            "S3",
            "Governance Enabling Conditions",
            ["enabling_capacity"],
            "enabling_capacity",
        ),
        (
            "S4",
            "Administrative Capacity",
            ["administrative_capacity"],
            "administrative_capacity",
        ),
        (
            "S5",
            "PC1 adjusted for log(GRDP per capita)",
            ["PC1", "log_grdp_per_capita"],
            "PC1",
        ),
    ]
    rows = []
    for specification, label, predictors, target in representations:
        result = standardized_specification_model(
            frame["sipas_overall"], frame[predictors], target
        )
        rho = spearmanr(frame[target], frame["sipas_overall"])
        rho_lower, rho_upper = spearman_bootstrap(
            frame[target].to_numpy(),
            frame["sipas_overall"].to_numpy(),
            5000,
            SEED + 700 + len(rows),
        )
        rows.append(
            {
                "specification": specification,
                "representation": label,
                "coefficient_definition": "SIPAS-point change per one population-SD increase in focal capacity representation",
                "standardized_predictor_coefficient": result["estimate"],
                "hc3_ci_lower_95": result["ci_lower_95"],
                "hc3_ci_upper_95": result["ci_upper_95"],
                "raw_p_value": result["raw_p_value"],
                "R_squared": result["R_squared"],
                "adjusted_R_squared": result["adjusted_R_squared"],
                "unadjusted_spearman_rho": rho.statistic,
                "spearman_raw_p": rho.pvalue,
                "spearman_bootstrap_ci_lower_95": rho_lower,
                "spearman_bootstrap_ci_upper_95": rho_upper,
                "note": (
                    "Coefficient is conditional on log(GRDPpc); Spearman rho is the unadjusted PC1 benchmark."
                    if specification == "S5"
                    else ""
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_excel(TABLE_DIR / "table_C10_specification_robustness.xlsx", index=False)
    return table


def configuration_classification() -> dict:
    config_summary = pd.read_excel(EXPERIMENT_B_CONFIG, sheet_name="summary")
    metrics = pd.read_excel(EXPERIMENT_B_METRICS, sheet_name="capacity_only_selection")
    selected = metrics.loc[metrics["selected"] == True].iloc[0]
    residual = pd.read_excel(EXPERIMENT_B_RESIDUAL)
    lopo = pd.read_excel(EXPERIMENT_B_STABILITY, sheet_name="summary")
    selected_lopo = lopo.loc[lopo["k"] == int(selected["k"])].iloc[0]
    get_value = lambda label: float(
        config_summary.loc[config_summary["diagnostic"] == label, "value"].iloc[0]
    )
    balance_eta = get_value("Balance between-cluster eta-squared")
    balance_range = get_value("Range of cluster balance means in balance SD units")
    pc1_variance = get_value("Six-indicator PC1 explained variance")
    residual_eligible = residual[residual["minimum_cluster_size"] >= 3]
    residual_best = residual_eligible.sort_values(
        ["ward_kmeans_ari", "silhouette"], ascending=False
    ).iloc[0]
    hard_thresholds = {
        "silhouette_ge_0_35": selected["silhouette"] >= 0.35,
        "cross_algorithm_ari_ge_0_70": min(
            selected["ward_kmeans_ari"], selected["ward_kmedoids_ari"]
        )
        >= 0.70,
        "bootstrap_jaccard_ge_0_70": selected["bootstrap_weakest_median_jaccard"]
        >= 0.70,
        "lopo_ari_ge_0_70": selected_lopo["lopo_ari_median"] >= 0.70,
        "minimum_size_ge_3": selected["minimum_cluster_size"] >= 3,
    }
    configuration_thresholds = {
        "balance_eta_squared_ge_0_14": balance_eta >= 0.14,
        "balance_range_ge_0_75_sd": balance_range >= 0.75,
        "residual_silhouette_ge_0_25": residual_best["silhouette"] >= 0.25,
        "residual_cross_algorithm_ari_ge_0_70": residual_best["ward_kmeans_ari"]
        >= 0.70,
        "residual_minimum_size_ge_3": residual_best["minimum_cluster_size"] >= 3,
    }
    if all(hard_thresholds.values()) and all(configuration_thresholds.values()):
        classification = "GENUINE_CONFIGURATION"
    elif (
        sum(hard_thresholds.values()) >= 3
        and sum(configuration_thresholds.values()) >= 2
    ):
        classification = "PARTIAL_CONFIGURATION"
    else:
        classification = "MOSTLY_LEVEL_DISCRETIZATION"
    return {
        "classification": classification,
        "selected_k": int(selected["k"]),
        "silhouette": float(selected["silhouette"]),
        "ward_kmeans_ari": float(selected["ward_kmeans_ari"]),
        "ward_kmedoids_ari": float(selected["ward_kmedoids_ari"]),
        "bootstrap_jaccard": float(selected["bootstrap_weakest_median_jaccard"]),
        "lopo_ari": float(selected_lopo["lopo_ari_median"]),
        "minimum_size": int(selected["minimum_cluster_size"]),
        "balance_eta_squared": balance_eta,
        "balance_range_sd": balance_range,
        "pc1_variance": pc1_variance,
        "residual_k": int(residual_best["k"]),
        "residual_silhouette": float(residual_best["silhouette"]),
        "residual_ari": float(residual_best["ward_kmeans_ari"]),
        "hard_thresholds": hard_thresholds,
        "configuration_thresholds": configuration_thresholds,
        "caveat": "Experiment B Gap one-standard-error rule favored k=2 while the pre-specified joint rank selected k=5.",
    }


def create_manuscript_tables(
    analysis: pd.DataFrame,
    grdp: pd.DataFrame,
    components: pd.DataFrame,
    context: dict,
    component_results: pd.DataFrame,
    alignment: dict,
    specifications: pd.DataFrame,
    configuration: dict,
) -> None:
    architecture = pd.DataFrame(
        [
            {
                "tier": "Tier I",
                "construct": "Governance Enabling Conditions",
                "machine_readable_name": "enabling_capacity",
                "indicators": "PII Human Capital & R&D; PII Infrastructure",
                "role": "Theory-defined capacity representation",
                "outcome_access": "None",
            },
            {
                "tier": "Tier I",
                "construct": "Administrative Capacity",
                "machine_readable_name": "administrative_capacity",
                "indicators": "PAR Institution; PAR Organization; PAR Civil Service; PAR Public Finance",
                "role": "Theory-defined capacity representation",
                "outcome_access": "None",
            },
            {
                "tier": "Tier I",
                "construct": "General Governance Capacity Gradient",
                "machine_readable_name": "PC1",
                "indicators": "PCA of six standardized capacity indicators",
                "role": "Primary continuous capacity representation",
                "outcome_access": "None",
            },
            {
                "tier": "Tier II",
                "construct": "Provincial Governance Structure",
                "machine_readable_name": "Experiment A/B frozen outputs",
                "indicators": "Indicator-level profiles and construct-level configurations",
                "role": "Capacity-only structural discovery and stability",
                "outcome_access": "SIPAS held out until structure frozen",
            },
            {
                "tier": "Tier III",
                "construct": "Citizen Satisfaction",
                "machine_readable_name": "sipas_overall; official SIPAS components",
                "indicators": "MOHA SIPAS 2025",
                "role": "Primary and secondary held-out citizen outcomes",
                "outcome_access": "Validation only",
            },
            {
                "tier": "Tier III",
                "construct": "Economic-development context",
                "machine_readable_name": "grdp_per_capita",
                "indicators": "Official 2025 GRDP per capita",
                "role": "Contextual robustness only; never a capacity feature",
                "outcome_access": "Post-estimation model",
            },
        ]
    )
    architecture.to_excel(
        TABLE_DIR / "table_C1_final_measurement_architecture.xlsx", index=False
    )

    sources = pd.DataFrame(
        [
            {
                "institution": "Ministry of Science and Technology",
                "document_title": "Provincial Innovation Index 2025 report",
                "data_year": 2025,
                "variables": "PII Human Capital & R&D; PII Infrastructure",
                "geography": "34 provincial-level units",
                "source_file": "data/raw/Bao-cao-PII-2025_22.10.2025.pdf",
                "URL": "https://doimoisangtao.gov.vn/wp-content/uploads/2025/10/Bao-cao-PII-2025_22.10.2025.pdf",
                "page_table": "Actual Tables 18-19, printed pp. 39-41",
                "status": "Existing validated source; unchanged",
            },
            {
                "institution": "Ministry of Home Affairs",
                "document_title": "PAR Index 2025 provincial results",
                "data_year": 2025,
                "variables": "Four PAR administrative-capacity components",
                "geography": "34 provincial-level units",
                "source_file": "data/raw/3.Slide_PAR INDEX 2025 cap tinh.pdf",
                "URL": SIPAS_SOURCE_URL,
                "page_table": "Provincial component slides 5-38",
                "status": "Existing validated source; unchanged",
            },
            {
                "institution": "Ministry of Home Affairs",
                "document_title": "Báo cáo Chỉ số hài lòng SIPAS năm 2025",
                "data_year": 2025,
                "variables": "SIPAS overall and 11 official component/domain scores",
                "geography": "34 provincial-level units",
                "source_file": str(SIPAS_PDF.relative_to(ROOT)),
                "URL": SIPAS_SOURCE_URL,
                "page_table": "Provincial appendix Tables 1-34; PDF pp. 107-240",
                "status": "Official component extraction accepted",
            },
            {
                "institution": "National Statistics Office / Ministry of Finance",
                "document_title": "Niên giám thống kê 2025 / Statistical Yearbook 2025",
                "data_year": 2025,
                "variables": "GRDP per capita at current prices",
                "geography": "Official harmonized appendix for 34 provincial-level units",
                "source_file": str(GRDP_PDF.relative_to(ROOT)),
                "URL": GRDP_SOURCE_URL,
                "page_table": "Appendix Table 43, printed pp. 1229-1230",
                "status": "Official contextual variable accepted",
            },
            {
                "institution": "UNDP / PAPI programme",
                "document_title": "Latest official report located: PAPI 2024",
                "data_year": 2024,
                "variables": "Not used",
                "geography": "Former 63-unit geography",
                "source_file": "Not archived as an accepted numeric source",
                "URL": UNDP_PAPI_2024_URL,
                "page_table": "Not applicable",
                "status": "Blocked: no official 2025 harmonized 34-unit report/data located",
            },
        ]
    )
    sources.to_excel(
        TABLE_DIR / "table_C2_official_sources_provenance.xlsx", index=False
    )

    explained = pd.read_excel(PCA_EXPLAINED, sheet_name="explained_variance")
    loadings = pd.read_excel(PCA_LOADINGS, sheet_name="loadings")
    with pd.ExcelWriter(
        TABLE_DIR / "table_C3_primary_pca_general_capacity.xlsx", engine="openpyxl"
    ) as writer:
        explained.to_excel(writer, sheet_name="explained_variance", index=False)
        loadings.to_excel(writer, sheet_name="loadings", index=False)
        analysis[IDS + ["PC1", "PC2", "PC3"]].to_excel(
            writer, sheet_name="province_scores", index=False
        )

    comparison = pd.read_excel(EXPERIMENT_B_COMPARISON)
    comparison.to_excel(
        TABLE_DIR / "table_C4_experiment_A_vs_B_summary.xlsx", index=False
    )

    config_province = pd.read_excel(
        EXPERIMENT_B_CONFIG, sheet_name="province_diagnostics"
    )
    config_cluster = pd.read_excel(
        EXPERIMENT_B_CONFIG, sheet_name="cluster_diagnostics"
    )
    config_summary = pd.read_excel(EXPERIMENT_B_CONFIG, sheet_name="summary")
    classification = pd.DataFrame(
        [
            {"item": "classification", "value": configuration["classification"]},
            {
                "item": "decision_rule",
                "value": "Hard stability guidance plus balance and residual-configuration thresholds",
            },
            {"item": "caveat", "value": configuration["caveat"]},
        ]
    )
    with pd.ExcelWriter(
        TABLE_DIR / "table_C5_configuration_diagnostic.xlsx", engine="openpyxl"
    ) as writer:
        classification.to_excel(writer, sheet_name="classification", index=False)
        config_summary.to_excel(writer, sheet_name="summary", index=False)
        config_cluster.to_excel(writer, sheet_name="cluster_diagnostics", index=False)
        config_province.to_excel(writer, sheet_name="province_diagnostics", index=False)
        pd.DataFrame([configuration["hard_thresholds"]]).to_excel(
            writer, sheet_name="hard_thresholds", index=False
        )
        pd.DataFrame([configuration["configuration_thresholds"]]).to_excel(
            writer, sheet_name="configuration_thresholds", index=False
        )

    c0_row = context["summary"].iloc[0]
    overall_validation = pd.DataFrame(
        [
            {
                "outcome": "Citizen Satisfaction (SIPAS overall)",
                "representation": "General Governance Capacity PC1",
                "N": 34,
                "coefficient": c0_row["PC1_coefficient"],
                "HC3_p_value": c0_row["PC1_HC3_p"],
                "HC3_CI_lower_95": c0_row["PC1_HC3_CI_lower"],
                "HC3_CI_upper_95": c0_row["PC1_HC3_CI_upper"],
                "bootstrap_CI_lower_95": c0_row["PC1_bootstrap_CI_lower"],
                "bootstrap_CI_upper_95": c0_row["PC1_bootstrap_CI_upper"],
                "R_squared": c0_row["R_squared"],
                "adjusted_R_squared": c0_row["adjusted_R_squared"],
                "interpretation": "Held-out cross-sectional association; not causal",
            }
        ]
    )
    overall_validation.to_excel(
        TABLE_DIR / "table_C6_sipas_overall_validation.xlsx", index=False
    )

    # C7-C10 are generated by their analytical functions; these assertions protect the manuscript sequence.
    required = [
        TABLE_DIR / "table_C7_grdp_contextual_robustness.xlsx",
        TABLE_DIR / "table_C8_sipas_component_validation.xlsx",
        TABLE_DIR / "table_C9_capacity_satisfaction_alignment.xlsx",
        TABLE_DIR / "table_C10_specification_robustness.xlsx",
    ]
    if not all(path.exists() for path in required):
        raise FileNotFoundError(
            "One or more analytical manuscript tables C7-C10 were not generated"
        )


def three_tier_figure() -> None:
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(11, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")
    boxes = [
        (
            1.1,
            11.3,
            7.8,
            1.0,
            "OFFICIAL PII + PAR\nSix non-overlapping governance-capacity indicators",
            "#DCEAF1",
        ),
        (
            0.8,
            9.5,
            8.4,
            1.2,
            "TIER I — GOVERNANCE CAPACITY REPRESENTATION\nGeneral Governance Capacity Gradient (PCA)\n+ Governance Enabling Conditions / Administrative Capacity",
            "#E8EFE4",
        ),
        (
            0.8,
            7.2,
            8.4,
            1.4,
            "TIER II — STRUCTURAL DISCOVERY & STABILITY\nIndicator-level structure vs construct-level configurations\nWard / robustness / bootstrap / leave-one-out",
            "#F3E8D6",
        ),
        (2.8, 5.7, 4.4, 0.8, "FREEZE GOVERNANCE STRUCTURE", "#E6E0EE"),
        (
            0.8,
            3.3,
            8.4,
            1.5,
            "TIER III — INDEPENDENT CITIZEN-SIDE VALIDATION\nSIPAS overall + official SIPAS components\nGRDP contextual robustness",
            "#F1DEDC",
        ),
        (
            1.5,
            1.2,
            7.0,
            1.1,
            "CAPACITY–SATISFACTION ALIGNMENT\nDescriptive residual diagnostic, bootstrap and permutation evidence",
            "#DDE9E7",
        ),
    ]
    for x, y, width, height, text, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.025",
                facecolor=color,
                edgecolor="#2E3A42",
                linewidth=1.2,
            )
        )
        ax.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=10.5,
            linespacing=1.35,
        )
    arrows = [
        ((5, 11.3), (5, 10.72)),
        ((5, 9.5), (5, 8.62)),
        ((5, 7.2), (5, 6.52)),
        ((5, 5.7), (5, 4.82)),
        ((5, 3.3), (5, 2.32)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=1.2,
                color="#2E3A42",
            )
        )
    ax.text(5.35, 10.95, "representation", fontsize=8, color="#555555")
    ax.text(5.35, 8.9, "capacity-only discovery", fontsize=8, color="#555555")
    ax.text(5.35, 5.1, "held-out validation", fontsize=8, color="#555555")
    ax.text(5.35, 2.6, "association and alignment", fontsize=8, color="#555555")
    ax.set_title(
        "Three-Tier Methodological Framework", fontsize=17, weight="bold", pad=16
    )
    save_figure(fig, "three_tier_methodological_framework", vector=True)
    for suffix in ("png", "pdf", "svg"):
        source = FIGURE_DIR / f"three_tier_methodological_framework.{suffix}"
        target = FIGURE_DIR / f"figure_C1_three_tier_methodological_framework.{suffix}"
        target.write_bytes(source.read_bytes())


def pca_map_figure(analysis: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 8))
    scatter = ax.scatter(
        analysis["PC1"],
        analysis["PC2"],
        c=analysis["PC1"],
        cmap="viridis",
        s=75,
        edgecolor="white",
        linewidth=0.8,
    )
    texts = [
        ax.text(row.PC1, row.PC2, row.province_name_en, fontsize=6.5)
        for row in analysis.itertuples()
    ]
    adjust_text(
        texts,
        ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.35},
        time_lim=2,
    )
    ax.axhline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xlabel("PC1 — General Governance Capacity Gradient (52.98%)")
    ax.set_ylabel("PC2 (20.20%)")
    ax.set_title("General Governance Capacity Gradient Across All 34 Provinces")
    fig.colorbar(scatter, ax=ax, label="PC1 position")
    save_figure(fig, "figure_C2_general_governance_capacity_pca_map")


def configuration_map_figure(analysis: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    profiles = sorted(analysis["profile_name"].unique())
    palette = dict(zip(profiles, sns.color_palette("colorblind", len(profiles))))
    fig, ax = plt.subplots(figsize=(11, 8))
    for profile in profiles:
        group = analysis[analysis["profile_name"] == profile]
        ax.scatter(
            group["enabling_capacity"],
            group["administrative_capacity"],
            s=75,
            color=palette[profile],
            label=profile,
            edgecolor="white",
            linewidth=0.8,
        )
        ax.scatter(
            group["enabling_capacity"].mean(),
            group["administrative_capacity"].mean(),
            marker="X",
            s=200,
            color=palette[profile],
            edgecolor="black",
            linewidth=0.9,
        )
    texts = [
        ax.text(
            row.enabling_capacity,
            row.administrative_capacity,
            row.province_name_en,
            fontsize=6.5,
        )
        for row in analysis.itertuples()
    ]
    adjust_text(
        texts,
        ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.35},
        time_lim=2,
    )
    ax.axhline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xlabel(
        "Governance Enabling Conditions\n(machine variable: enabling_capacity)"
    )
    ax.set_ylabel("Administrative Capacity")
    ax.set_title("Governance Enabling Conditions × Administrative Capacity")
    ax.legend(fontsize=7.5, loc="best")
    save_figure(fig, "figure_C3_governance_configuration_map")


def alignment_figure(context: dict, alignment: dict) -> None:
    sns.set_theme(style="whitegrid")
    frame = alignment["frame"].sort_values("PC1").copy()
    prediction = (
        context["c0"]
        .get_prediction(sm.add_constant(frame[["PC1"]], has_constant="add"))
        .summary_frame(alpha=0.05)
    )
    fig, ax = plt.subplots(figsize=(11, 8))
    large = frame["standardized_residual"].abs() >= 1.5
    colors = np.where(
        frame["standardized_residual"] >= 1.5,
        "#2A7F62",
        np.where(frame["standardized_residual"] <= -1.5, "#C44E52", "#4C78A8"),
    )
    sizes = np.where(large, 95, 58)
    ax.scatter(
        frame["PC1"],
        frame["sipas_overall"],
        c=colors,
        s=sizes,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.plot(
        frame["PC1"],
        prediction["mean"],
        color="#252525",
        linewidth=1.8,
        label="OLS expected SIPAS from PC1",
    )
    ax.fill_between(
        frame["PC1"],
        prediction["mean_ci_lower"],
        prediction["mean_ci_upper"],
        color="#999999",
        alpha=0.22,
        label="95% mean confidence band",
    )
    for row, expected in zip(frame.itertuples(), prediction["mean"]):
        if abs(row.standardized_residual) >= 1.5:
            ax.plot(
                [row.PC1, row.PC1],
                [expected, row.sipas_overall],
                color="#666666",
                linewidth=0.9,
                linestyle=":",
            )
    texts = [
        ax.text(row.PC1, row.sipas_overall, row.province_name_en, fontsize=6.5)
        for row in frame.itertuples()
    ]
    adjust_text(
        texts,
        ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.35},
        time_lim=2,
    )
    ax.set_xlabel("General Governance Capacity PC1")
    ax.set_ylabel("Citizen Satisfaction (SIPAS overall)")
    ax.set_title("Capacity–Satisfaction Alignment Across Vietnam’s 34 Provinces")
    ax.legend(fontsize=8)
    save_figure(fig, "capacity_satisfaction_alignment")
    source = FIGURE_DIR / "capacity_satisfaction_alignment.png"
    (FIGURE_DIR / "figure_C4_capacity_satisfaction_alignment.png").write_bytes(
        source.read_bytes()
    )


def specification_figure(specifications: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    table = specifications.iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(table))
    estimates = table["standardized_predictor_coefficient"].to_numpy()
    lower = estimates - table["hc3_ci_lower_95"].to_numpy()
    upper = table["hc3_ci_upper_95"].to_numpy() - estimates
    ax.errorbar(
        estimates,
        y,
        xerr=np.vstack([lower, upper]),
        fmt="o",
        color="#3274A1",
        ecolor="#555555",
        capsize=4,
        markersize=7,
    )
    ax.axvline(0, color="#444444", linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{row.specification}: {row.representation}" for row in table.itertuples()],
        fontsize=9,
    )
    ax.set_xlabel(
        "SIPAS-point coefficient per 1 SD of focal capacity representation (HC3 95% CI)"
    )
    ax.set_title("Pre-Specified Capacity–Satisfaction Robustness Map")
    save_figure(fig, "specification_robustness")
    source = FIGURE_DIR / "specification_robustness.png"
    (FIGURE_DIR / "figure_C5_specification_robustness.png").write_bytes(
        source.read_bytes()
    )


def component_figure(component_results: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    pc1 = component_results[
        component_results["predictor_variable"] == "PC1"
    ].sort_values("spearman_rho")
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(pc1))
    estimates = pc1["spearman_rho"].to_numpy()
    lower = estimates - pc1["bootstrap_ci_lower_95"].to_numpy()
    upper = pc1["bootstrap_ci_upper_95"].to_numpy() - estimates
    colors = np.where(
        pc1["fdr_p_within_predictor_11_tests"] < 0.05, "#2A7F62", "#7A7A7A"
    )
    for index in range(len(pc1)):
        ax.errorbar(
            estimates[index],
            y[index],
            xerr=[[lower[index]], [upper[index]]],
            fmt="o",
            color=colors[index],
            ecolor=colors[index],
            capsize=3,
        )
    ax.axvline(0, color="#444444", linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(pc1["component_label_en"], fontsize=8.5)
    ax.set_xlabel(
        "Spearman association with General Governance Capacity PC1 (bootstrap 95% CI)"
    )
    ax.set_title("Secondary Held-Out SIPAS Component Validation")
    save_figure(fig, "figure_C6_sipas_component_validation")


def write_provenance(hashes: dict[str, str]) -> None:
    retrieval_date = datetime.now().date().isoformat()
    grdp_text = f"""# GRDP Provenance

- Institution: National Statistics Office (Cục Thống kê), Ministry of Finance of Vietnam
- Official document: *Niên giám thống kê 2025 / Statistical Yearbook 2025*
- Landing page: {GRDP_LANDING_URL}
- Official PDF: {GRDP_SOURCE_URL}
- Archived file: `{GRDP_PDF.relative_to(ROOT)}`
- Publication date: 30 June 2026
- Data year: 2025 estimate
- Reference period: calendar year 2025
- Official table: Appendix Table 43, printed pages 1229-1230, PDF pages 1230-1231
- Unit: million current-price VND per person
- Geography: official harmonized appendix for the 34 provincial-level units after the 2025 restructuring
- Download date: {retrieval_date}
- SHA256: `{sha256(GRDP_PDF)}`
- Extraction method: deterministic text extraction from the two official national appendix pages, matched through the existing `province_id` master; six-year row series checked and the sixth value (2025) retained.

No researcher aggregation from former 63-province values was performed. The yearbook itself states that its appendix converts available statistics to the new 34-unit architecture. Values are official 2025 estimates, not final audited accounts.
"""
    (PROVENANCE_DIR / "GRDP_PROVENANCE.md").write_text(grdp_text, encoding="utf-8")

    sipas_text = f"""# SIPAS Component Provenance

- Institution: Ministry of Home Affairs of Vietnam
- Official document: *Báo cáo Chỉ số hài lòng của người dân đối với sự phục vụ của cơ quan hành chính nhà nước năm 2025 (SIPAS 2025)*
- Official URL: {SIPAS_SOURCE_URL}
- Archived file: `{SIPAS_PDF.relative_to(ROOT)}`
- Publication: April 2026; attached to Decision 429/QĐ-BNV dated 14 April 2026
- Data year: 2025
- Geography: 34 provincial-level units
- Source tables: official provincial appendix Tables 1-34, beginning at PDF page 107
- Download/archive date for Experiment C: {retrieval_date}
- SHA256: `{sha256(SIPAS_PDF)}`
- Extraction method: deterministic heading-based extraction of the two official satisfaction domains and nine officially defined subcomponents from each province's satisfaction table. Appendix overall values were required to match locked V3 SIPAS exactly.

The extracted components are secondary held-out outcomes. They were not used in PCA, feature construction, clustering, stability assessment, or governance-structure selection.
"""
    (PROVENANCE_DIR / "SIPAS_COMPONENTS_PROVENANCE.md").write_text(
        sipas_text, encoding="utf-8"
    )

    papi_text = f"""# PAPI Availability Audit

Status: **PAPI_2025_34_UNIT_DATA_NOT_AVAILABLE**

Official locations checked on {retrieval_date}:

- PAPI reports portal: {PAPI_REPORTS_URL}
- UNDP publication portal, latest report located: {UNDP_PAPI_2024_URL}
- PAPI data portal and official search results

The latest official annual PAPI report located was PAPI 2024, based on the former 63-province architecture. No official PAPI 2025 report or documented, harmonized 34-unit 2025 provincial score table was located. The current PAPI website acknowledges the transition from 63 to 34 units, but that interface statement is not a substitute for an official 2025 score publication with documented comparability.

Accordingly, Experiment C does not aggregate legacy PAPI data, does not infer post-merger scores, and does not perform PAPI external validation.
"""
    (PROVENANCE_DIR / "PAPI_AVAILABILITY_AUDIT.md").write_text(
        papi_text, encoding="utf-8"
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_input_hashes": hashes,
        "accepted_new_sources": [
            {
                "institution": "National Statistics Office / Ministry of Finance",
                "document_title": "Statistical Yearbook 2025",
                "url": GRDP_SOURCE_URL,
                "publication_date": "2026-06-30",
                "data_year": 2025,
                "reference_period": "Calendar year 2025 estimate",
                "page_table": "Appendix Table 43, printed pp. 1229-1230",
                "download_date": retrieval_date,
                "extraction_method": "PyMuPDF text extraction and explicit province-ID crosswalk",
            },
            {
                "institution": "Ministry of Home Affairs",
                "document_title": "SIPAS 2025 report",
                "url": SIPAS_SOURCE_URL,
                "publication_date": "2026-04-14",
                "data_year": 2025,
                "reference_period": "SIPAS 2025 survey",
                "page_table": "Provincial appendix Tables 1-34",
                "download_date": retrieval_date,
                "extraction_method": "PyMuPDF heading-based component extraction; exact overall cross-check against V3",
            },
        ],
        "blocked_source": {
            "variable": "PAPI 2025",
            "reason": "No official harmonized 34-unit 2025 provincial dataset located",
            "latest_official_report": "PAPI 2024, former 63-unit geography",
        },
    }
    (PROVENANCE_DIR / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def top_alignment_cases(alignment: pd.DataFrame, positive: bool, n: int = 3) -> str:
    ordered = alignment.sort_values("alignment_residual", ascending=not positive).head(
        n
    )
    return ", ".join(
        f"{row.province_name_en} ({row.alignment_residual:+.2f})"
        for row in ordered.itertuples()
    )


def write_environment(hashes: dict[str, str]) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "statsmodels": sm.__version__,
        "scipy": __import__("scipy").__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": sns.__version__,
        "pymupdf": fitz.VersionBind,
        "adjustText": __import__("adjustText").__version__,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "component_bootstrap_repetitions": COMPONENT_BOOTSTRAP_REPETITIONS,
        "permutation_repetitions": PERMUTATION_REPETITIONS,
        "locked_hashes": hashes,
    }
    (OUT / "environment.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )


def format_workbooks() -> None:
    for path in TABLE_DIR.glob("*.xlsx"):
        workbook = load_workbook(path)
        for sheet in workbook.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="315B6B")
                cell.alignment = Alignment(
                    horizontal="center", vertical="center", wrap_text=True
                )
            for column in sheet.columns:
                width = min(
                    55,
                    max(
                        10,
                        max(
                            len(str(cell.value)) if cell.value is not None else 0
                            for cell in column
                        )
                        + 2,
                    ),
                )
                sheet.column_dimensions[column[0].column_letter].width = width
        workbook.save(path)


def final_qa(
    hashes: dict[str, str],
    analysis: pd.DataFrame,
    components: pd.DataFrame,
    grdp: pd.DataFrame,
) -> None:
    required_files = [
        TABLE_DIR / "capacity_satisfaction_alignment.xlsx",
        FIGURE_DIR / "capacity_satisfaction_alignment.png",
        FIGURE_DIR / "specification_robustness.png",
        FIGURE_DIR / "three_tier_methodological_framework.png",
        DATA_DIR / "grdp_per_capita_official.csv",
        TABLE_DIR / "grdp_context_robustness.xlsx",
        DATA_DIR / "sipas_components_2025.csv",
        TABLE_DIR / "sipas_component_validation.xlsx",
    ]
    checks = {
        "N_equals_34": len(analysis) == 34,
        "unique_province_id": analysis["province_id"].nunique() == 34,
        "GRDP_34_complete": len(grdp) == 34
        and not grdp["grdp_per_capita"].isna().any(),
        "SIPAS_components_34_complete": len(components) == 34
        and not components[list(COMPONENTS)].isna().any().any(),
        "SIPAS_overall_matches_locked_V3": np.allclose(
            components.sort_values("province_id")["sipas_overall"],
            analysis.sort_values("province_id")["sipas_overall"],
        ),
        "all_locked_hashes_unchanged": all(
            sha256(ROOT / relative) == value for relative, value in hashes.items()
        ),
        "all_required_files_exist": all(path.exists() for path in required_files),
        "manuscript_tables_C1_C10_exist": all(
            list(TABLE_DIR.glob(f"table_C{number}_*.xlsx")) for number in range(1, 11)
        ),
        "figures_C1_C6_exist": all(
            list(FIGURE_DIR.glob(f"figure_C{number}_*.png")) for number in range(1, 7)
        ),
        "no_PAPI_numeric_file_created": not (
            DATA_DIR / "papi_2025_official.csv"
        ).exists(),
        "no_province_removed": set(analysis["province_id"])
        == set(grdp["province_id"])
        == set(components["province_id"]),
    }
    qa = pd.DataFrame(
        [
            {"check": key, "status": "PASS" if value else "FAIL"}
            for key, value in checks.items()
        ]
    )
    qa.to_excel(TABLE_DIR / "experiment_c_final_qa.xlsx", index=False)
    if not all(checks.values()):
        raise AssertionError(f"Experiment C QA failed: {checks}")


def main() -> None:
    ensure_directories()
    analysis, hashes = load_locked_inputs()
    grdp = extract_grdp(analysis[IDS])

    # SIPAS is not used to alter any saved Experiment A/B representation or frozen structure.
    components = extract_sipas_components(analysis[IDS], analysis["sipas_overall"])
    context = contextual_models(analysis, grdp)
    alignment = alignment_analysis(context)
    component_results = component_validation(analysis, components)
    specifications = specification_robustness(context)
    configuration = configuration_classification()

    create_manuscript_tables(
        analysis,
        grdp,
        components,
        context,
        component_results,
        alignment,
        specifications,
        configuration,
    )
    three_tier_figure()
    pca_map_figure(analysis)
    configuration_map_figure(analysis)
    alignment_figure(context, alignment)
    specification_figure(specifications)
    component_figure(component_results)

    write_provenance(hashes)
    write_environment(hashes)
    format_workbooks()
    final_qa(hashes, analysis, components, grdp)
    format_workbooks()

    c0, c1 = context["summary"].iloc[0], context["summary"].iloc[1]
    strongest = (
        component_results[component_results["predictor_variable"] == "PC1"]
        .sort_values("spearman_rho", key=lambda values: values.abs(), ascending=False)
        .iloc[0]
    )
    print("CORE SAMPLE")
    print(f"N = {len(analysis)}")
    print("\nPRIMARY OUTCOME")
    print("Citizen Satisfaction / SIPAS = confirmed")
    print("\nGRDP")
    print("AVAILABLE")
    print(
        "Source = National Statistics Office Statistical Yearbook 2025, Appendix Table 43"
    )
    print(
        f"34/34 complete = {len(grdp) == 34 and not grdp.grdp_per_capita.isna().any()}"
    )
    print(f"PC1 coefficient before GRDP = {c0.PC1_coefficient:.4f}")
    print(f"PC1 coefficient after GRDP = {c1.PC1_coefficient:.4f}")
    print("\nSIPAS COMPONENTS")
    print("AVAILABLE")
    print(f"Number = {len(COMPONENTS)}")
    print(
        f"Strongest component association = {strongest.component_label_en}, rho={strongest.spearman_rho:.4f}"
    )
    print("\nCAPACITY–SATISFACTION ALIGNMENT")
    print(
        f"Largest positive residual cases = {top_alignment_cases(alignment['alignment'], True)}"
    )
    print(
        f"Largest negative residual cases = {top_alignment_cases(alignment['alignment'], False)}"
    )
    print("\nPAPI")
    print("NOT AVAILABLE")
    print(
        "Validation result = skipped; no official harmonized 34-unit PAPI 2025 dataset"
    )
    print("\nEXPERIMENT B")
    print("Historical diagnostic rule:", configuration["classification"])
    print("\nGENERATED FILES")
    for path in [
        TABLE_DIR / "capacity_satisfaction_alignment.xlsx",
        FIGURE_DIR / "capacity_satisfaction_alignment.png",
        FIGURE_DIR / "specification_robustness.png",
        FIGURE_DIR / "three_tier_methodological_framework.png",
        DATA_DIR / "grdp_per_capita_official.csv",
        TABLE_DIR / "grdp_context_robustness.xlsx",
        DATA_DIR / "sipas_components_2025.csv",
        TABLE_DIR / "sipas_component_validation.xlsx",
    ]:
        print(path)


if __name__ == "__main__":
    main()
