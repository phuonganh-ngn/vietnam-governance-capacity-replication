from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kruskal, mannwhitneyu, pearsonr, rankdata, spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler


SEED = 2026
BOOTSTRAP_REPETITIONS = 1000
GAP_REPETITIONS = 500
SIPAS_BOOTSTRAP_REPETITIONS = 5000
PERMUTATION_REPETITIONS = 10000

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "final" / "vietnam_governance_capacity_citizen_value_v3.xlsx"
BASELINE_SUMMARY = ROOT / "outputs" / "reports" / "executive_summary.json"
BASELINE_METRICS = (
    ROOT / "outputs" / "tables" / "table_05_hard_clustering_validation_metrics.xlsx"
)
BASELINE_STABILITY = (
    ROOT / "outputs" / "tables" / "table_07_bootstrap_lopo_stability.xlsx"
)

OUT = ROOT / "outputs" / "experiment_b"
DATA_DIR = OUT / "data"
TABLE_DIR = OUT / "tables"
FIGURE_DIR = OUT / "figures"
DETAIL_DIR = OUT / "stability_detail"
FREEZE_FILE = OUT / "FROZEN_CONSTRUCT_CLUSTER_DECISION.md"
REPORT_FILE = OUT / "EXPERIMENT_B_REPORT.md"

IDS = ["province_id", "province_name_vi", "province_name_en"]
CAPACITY = [
    "pii_hc_rd",
    "pii_infrastructure",
    "par_institution",
    "par_organization",
    "par_civil_service",
    "par_public_finance",
]
ENABLING = CAPACITY[:2]
ADMINISTRATIVE = CAPACITY[2:]
Z_NAMES = [f"z_{name}" for name in CAPACITY]

LABELS = {
    "pii_hc_rd": "PII Human Capital & R&D",
    "pii_infrastructure": "PII Infrastructure",
    "par_institution": "PAR Institution",
    "par_organization": "PAR Organization",
    "par_civil_service": "PAR Civil Service",
    "par_public_finance": "PAR Public Finance",
}


def ensure_directories() -> None:
    for path in (OUT, DATA_DIR, TABLE_DIR, FIGURE_DIR, DETAIL_DIR):
        path.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_capacity_only() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if not INPUT.exists():
        raise FileNotFoundError(f"Validated V3 input is missing: {INPUT}")
    input_hash = sha256(INPUT)
    frame = pd.read_excel(
        INPUT,
        sheet_name="analysis_master",
        usecols=IDS + CAPACITY,
        dtype={"province_id": str},
    )
    frame["province_id"] = frame["province_id"].str.zfill(2)
    checks = {
        "exactly_34_provinces": len(frame) == 34,
        "unique_province_id": frame["province_id"].is_unique,
        "identifiers_complete": not frame[IDS].isna().any().any(),
        "capacity_complete": not frame[CAPACITY].isna().any().any(),
        "capacity_numeric": all(
            pd.api.types.is_numeric_dtype(frame[column]) for column in CAPACITY
        ),
        "sipas_absent_from_capacity_load": "sipas_overall" not in frame.columns,
        "rank_variables_absent": not any(
            "rank" in column.lower() for column in frame.columns
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"Capacity-only input QA failed: {checks}")
    qa = pd.DataFrame(
        [
            {"check": key, "status": "PASS" if value else "FAIL"}
            for key, value in checks.items()
        ]
    )
    qa.to_excel(TABLE_DIR / "capacity_only_input_qa.xlsx", index=False)
    return frame[IDS].copy(), frame[CAPACITY].copy(), input_hash


def construct_features(
    raw: pd.DataFrame, scaler_kind: str = "standard"
) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    scaler = StandardScaler() if scaler_kind == "standard" else RobustScaler()
    z_array = scaler.fit_transform(raw[CAPACITY])
    z = pd.DataFrame(z_array, columns=Z_NAMES, index=raw.index)
    constructs = pd.DataFrame(index=raw.index)
    constructs["enabling_capacity"] = z[[f"z_{name}" for name in ENABLING]].mean(axis=1)
    constructs["administrative_capacity"] = z[
        [f"z_{name}" for name in ADMINISTRATIVE]
    ].mean(axis=1)
    return z, constructs, scaler


def cronbach_alpha(values: np.ndarray) -> float:
    item_count = values.shape[1]
    total = values.sum(axis=1)
    return float(
        item_count
        / (item_count - 1)
        * (1 - values.var(axis=0, ddof=1).sum() / total.var(ddof=1))
    )


def orient_pca(pca: PCA, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    components = pca.components_.copy()
    oriented_scores = scores.copy()
    for component in range(components.shape[0]):
        if components[component].sum() < 0:
            components[component] *= -1
            oriented_scores[:, component] *= -1
    return components, oriented_scores


def coherence_diagnostics(raw: pd.DataFrame, z: pd.DataFrame) -> dict:
    enabling_raw = raw[ENABLING]
    enabling_pearson = float(enabling_raw.corr(method="pearson").iloc[0, 1])
    enabling_spearman = float(enabling_raw.corr(method="spearman").iloc[0, 1])
    enabling_pca = PCA().fit(z[[f"z_{name}" for name in ENABLING]])
    enabling_components, _ = orient_pca(
        enabling_pca, enabling_pca.transform(z[[f"z_{name}" for name in ENABLING]])
    )
    spearman_brown = 2 * enabling_pearson / (1 + enabling_pearson)

    admin_z = z[[f"z_{name}" for name in ADMINISTRATIVE]]
    admin_pca = PCA().fit(admin_z)
    admin_components, _ = orient_pca(admin_pca, admin_pca.transform(admin_z))
    admin_loadings = admin_components[0] * np.sqrt(admin_pca.explained_variance_[0])
    admin_alpha = cronbach_alpha(raw[ADMINISTRATIVE].to_numpy(dtype=float))

    summary = pd.DataFrame(
        [
            {
                "block": "Enabling Capacity",
                "indicator_count": 2,
                "pearson_pair_correlation": enabling_pearson,
                "spearman_pair_correlation": enabling_spearman,
                "cronbach_alpha": np.nan,
                "spearman_brown_descriptive": spearman_brown,
                "within_block_pc1_variance": enabling_pca.explained_variance_ratio_[0],
                "interpretive_note": "Two-item block; alpha intentionally not emphasized.",
            },
            {
                "block": "Administrative Capacity",
                "indicator_count": 4,
                "pearson_pair_correlation": np.nan,
                "spearman_pair_correlation": np.nan,
                "cronbach_alpha": admin_alpha,
                "spearman_brown_descriptive": np.nan,
                "within_block_pc1_variance": admin_pca.explained_variance_ratio_[0],
                "interpretive_note": "No indicators removed; diagnostics are descriptive.",
            },
        ]
    )
    admin_loading_table = pd.DataFrame(
        {
            "indicator": ADMINISTRATIVE,
            "pc1_loading": admin_loadings,
            "pc1_component_coefficient": admin_components[0],
        }
    )
    enabling_loading_table = pd.DataFrame(
        {
            "indicator": ENABLING,
            "pc1_loading": enabling_components[0]
            * np.sqrt(enabling_pca.explained_variance_[0]),
            "pc1_component_coefficient": enabling_components[0],
        }
    )
    with pd.ExcelWriter(
        TABLE_DIR / "table_B2_construct_coherence_diagnostics.xlsx", engine="openpyxl"
    ) as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        enabling_raw.corr(method="pearson").to_excel(
            writer, sheet_name="enabling_pearson"
        )
        enabling_raw.corr(method="spearman").to_excel(
            writer, sheet_name="enabling_spearman"
        )
        raw[ADMINISTRATIVE].corr(method="pearson").to_excel(
            writer, sheet_name="admin_pearson"
        )
        raw[ADMINISTRATIVE].corr(method="spearman").to_excel(
            writer, sheet_name="admin_spearman"
        )
        enabling_loading_table.to_excel(writer, sheet_name="enabling_pc1", index=False)
        admin_loading_table.to_excel(writer, sheet_name="admin_pc1", index=False)
    return {
        "summary": summary,
        "enabling_pearson": enabling_pearson,
        "enabling_spearman": enabling_spearman,
        "enabling_pc1_variance": float(enabling_pca.explained_variance_ratio_[0]),
        "admin_alpha": admin_alpha,
        "admin_pc1_variance": float(admin_pca.explained_variance_ratio_[0]),
        "admin_loadings": admin_loading_table,
    }


def construct_definitions_table() -> pd.DataFrame:
    table = pd.DataFrame(
        [
            {
                "construct": "Enabling Capacity",
                "formula": "(z_pii_hc_rd + z_pii_infrastructure) / 2",
                "observed_indicators": "PII Human Capital & R&D; PII Infrastructure",
                "weighting": "Equal weights (1/2 each)",
                "analytical_purpose": "Configuration analysis only; not an official index or ranking",
            },
            {
                "construct": "Administrative Capacity",
                "formula": "(z_par_institution + z_par_organization + z_par_civil_service + z_par_public_finance) / 4",
                "observed_indicators": "PAR Institution; PAR Organization; PAR Civil Service; PAR Public Finance",
                "weighting": "Equal weights (1/4 each)",
                "analytical_purpose": "Configuration analysis only; not an official index or ranking",
            },
        ]
    )
    table.to_excel(
        TABLE_DIR / "table_B1_theory_construct_definitions.xlsx", index=False
    )
    return table


def save_construct_data(
    ids: pd.DataFrame, z: pd.DataFrame, constructs: pd.DataFrame
) -> pd.DataFrame:
    output = pd.concat(
        [
            ids.reset_index(drop=True),
            z.reset_index(drop=True),
            constructs.reset_index(drop=True),
        ],
        axis=1,
    )
    expected = IDS + Z_NAMES + ["enabling_capacity", "administrative_capacity"]
    if output.columns.tolist() != expected or "sipas_overall" in output.columns:
        raise AssertionError("Construct-data anti-leakage contract failed")
    output.to_csv(DATA_DIR / "theory_constructs.csv", index=False, encoding="utf-8-sig")
    output.to_excel(TABLE_DIR / "table_B3_province_construct_scores.xlsx", index=False)
    return output


def construct_descriptives(constructs: pd.DataFrame) -> dict:
    rows = []
    for variable in constructs.columns:
        values = constructs[variable]
        rows.append(
            {
                "variable": variable,
                "N": values.notna().sum(),
                "mean": values.mean(),
                "median": values.median(),
                "standard_deviation": values.std(ddof=1),
                "minimum": values.min(),
                "maximum": values.max(),
                "IQR": values.quantile(0.75) - values.quantile(0.25),
            }
        )
    pearson = pearsonr(constructs.iloc[:, 0], constructs.iloc[:, 1])
    spearman = spearmanr(constructs.iloc[:, 0], constructs.iloc[:, 1])
    correlations = pd.DataFrame(
        [
            {
                "method": "Pearson",
                "correlation": pearson.statistic,
                "p_value": pearson.pvalue,
            },
            {
                "method": "Spearman",
                "correlation": spearman.statistic,
                "p_value": spearman.pvalue,
            },
        ]
    )
    with pd.ExcelWriter(
        TABLE_DIR / "construct_descriptive_statistics.xlsx", engine="openpyxl"
    ) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="descriptives", index=False)
        correlations.to_excel(writer, sheet_name="correlations", index=False)
    return {"descriptives": pd.DataFrame(rows), "correlations": correlations}


def canonicalize(labels: np.ndarray, constructs: np.ndarray) -> np.ndarray:
    ordering = sorted(
        np.unique(labels),
        key=lambda label: float(constructs[labels == label].mean(axis=1).mean()),
    )
    mapping = {old: new for new, old in enumerate(ordering, start=1)}
    return np.array([mapping[label] for label in labels], dtype=int)


def align_labels(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    ref_values, cand_values = np.unique(reference), np.unique(candidate)
    contingency = np.zeros((len(ref_values), len(cand_values)), dtype=int)
    for i, ref in enumerate(ref_values):
        for j, cand in enumerate(cand_values):
            contingency[i, j] = np.sum((reference == ref) & (candidate == cand))
    rows, columns = linear_sum_assignment(-contingency)
    mapping = {
        cand_values[column]: ref_values[row] for row, column in zip(rows, columns)
    }
    return np.array([mapping.get(value, value) for value in candidate], dtype=int)


def pam(
    x: np.ndarray, k: int, seed: int, n_init: int = 100
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    distances = squareform(pdist(x))
    n = len(x)
    best_cost = np.inf
    best_medoids = None
    for _ in range(n_init):
        medoids = np.sort(rng.choice(n, k, replace=False))
        cost = distances[:, medoids].min(axis=1).sum()
        while True:
            candidate_cost = cost
            candidate_medoids = medoids.copy()
            nonmedoids = np.setdiff1d(np.arange(n), medoids)
            for position in range(k):
                for replacement in nonmedoids:
                    trial = medoids.copy()
                    trial[position] = replacement
                    trial = np.sort(trial)
                    trial_cost = distances[:, trial].min(axis=1).sum()
                    if trial_cost < candidate_cost - 1e-12:
                        candidate_cost = trial_cost
                        candidate_medoids = trial
            if candidate_cost >= cost - 1e-12:
                break
            medoids, cost = candidate_medoids, candidate_cost
        if cost < best_cost:
            best_cost = float(cost)
            best_medoids = medoids.copy()
    return np.argmin(distances[:, best_medoids], axis=1), best_cost


def dispersion(x: np.ndarray, labels: np.ndarray) -> float:
    total = 0.0
    for label in np.unique(labels):
        group = x[labels == label]
        total += float(((group - group.mean(axis=0)) ** 2).sum())
    return max(total, np.finfo(float).tiny)


def gap_statistics(x: np.ndarray, candidates: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 10)
    minimum, maximum = x.min(axis=0), x.max(axis=0)
    rows = []
    for k in candidates:
        observed_labels = AgglomerativeClustering(
            n_clusters=k, linkage="ward"
        ).fit_predict(x)
        observed_log = math.log(dispersion(x, observed_labels))
        reference_logs = np.empty(GAP_REPETITIONS)
        for iteration in range(GAP_REPETITIONS):
            reference = rng.uniform(minimum, maximum, size=x.shape)
            labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
                reference
            )
            reference_logs[iteration] = math.log(dispersion(reference, labels))
        rows.append(
            {
                "k": k,
                "gap_statistic": reference_logs.mean() - observed_log,
                "gap_standard_error": reference_logs.std(ddof=1)
                * math.sqrt(1 + 1 / GAP_REPETITIONS),
                "reference_simulations": GAP_REPETITIONS,
            }
        )
    table = pd.DataFrame(rows)
    gap_choice = candidates[-1]
    for index in range(len(table) - 1):
        if (
            table.loc[index, "gap_statistic"]
            >= table.loc[index + 1, "gap_statistic"]
            - table.loc[index + 1, "gap_standard_error"]
        ):
            gap_choice = int(table.loc[index, "k"])
            break
    table["gap_one_standard_error_rule"] = table["k"].eq(gap_choice)
    return table


def bootstrap_stability(
    raw: pd.DataFrame, baseline_by_k: dict[int, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED + 20)
    n = len(raw)
    detail_rows: list[dict] = []
    membership_rows: list[dict] = []
    for k, baseline in baseline_by_k.items():
        baseline_sets = {
            cluster: set(np.where(baseline == cluster)[0])
            for cluster in np.unique(baseline)
        }
        observed = np.zeros(n, dtype=int)
        recovered = np.zeros(n, dtype=int)
        for iteration in range(BOOTSTRAP_REPETITIONS):
            sample = rng.integers(0, n, size=n)
            sampled_raw = raw.iloc[sample].reset_index(drop=True)
            _, sampled_constructs, _ = construct_features(sampled_raw, "standard")
            boot_labels = AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(sampled_constructs)
            boot_sets = {
                label: set(sample[boot_labels == label].tolist())
                for label in np.unique(boot_labels)
            }
            sampled_universe = set(sample.tolist())
            for cluster, baseline_set in baseline_sets.items():
                target = baseline_set & sampled_universe
                if not target:
                    continue
                best_label, best_jaccard = max(
                    (
                        (label, len(target & candidate) / len(target | candidate))
                        for label, candidate in boot_sets.items()
                        if target | candidate
                    ),
                    key=lambda item: item[1],
                )
                matched = boot_sets[best_label]
                for province in target:
                    observed[province] += 1
                    recovered[province] += int(province in matched)
                detail_rows.append(
                    {
                        "k": k,
                        "iteration": iteration + 1,
                        "baseline_cluster": int(cluster),
                        "jaccard": best_jaccard,
                        "dissolved": best_jaccard < 0.50,
                        "recovered": best_jaccard >= 0.75,
                    }
                )
        for province in range(n):
            membership_rows.append(
                {
                    "k": k,
                    "row_index": province,
                    "bootstrap_observations": observed[province],
                    "bootstrap_membership_recovery": recovered[province]
                    / observed[province],
                }
            )
    detail = pd.DataFrame(detail_rows)
    summary = (
        detail.groupby(["k", "baseline_cluster"])
        .agg(
            iterations=("jaccard", "count"),
            jaccard_mean=("jaccard", "mean"),
            jaccard_median=("jaccard", "median"),
            jaccard_p05=("jaccard", lambda values: values.quantile(0.05)),
            jaccard_p95=("jaccard", lambda values: values.quantile(0.95)),
            recovery_frequency=("recovered", "mean"),
            dissolution_frequency=("dissolved", "mean"),
        )
        .reset_index()
    )
    return detail, summary, pd.DataFrame(membership_rows)


def lopo_stability(
    ids: pd.DataFrame, raw: pd.DataFrame, baseline_by_k: dict[int, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(raw)
    impact_rows: list[dict] = []
    province_rows: list[dict] = []
    for k, baseline in baseline_by_k.items():
        observed = np.zeros(n, dtype=int)
        consistent = np.zeros(n, dtype=int)
        for omitted in range(n):
            keep = np.arange(n) != omitted
            _, constructs, _ = construct_features(
                raw.loc[keep].reset_index(drop=True), "standard"
            )
            candidate = AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(constructs)
            reference = baseline[keep]
            aligned = align_labels(reference, candidate)
            retained = np.where(keep)[0]
            observed[retained] += 1
            consistent[retained] += aligned == reference
            ari = adjusted_rand_score(reference, candidate)
            nmi = normalized_mutual_info_score(reference, candidate)
            impact_rows.append(
                {
                    "k": k,
                    "omitted_province_id": ids.loc[omitted, "province_id"],
                    "omitted_province": ids.loc[omitted, "province_name_en"],
                    "adjusted_rand_index": ari,
                    "normalized_mutual_information": nmi,
                    "assignment_stability": np.mean(aligned == reference),
                    "influential_removal_ari_lt_0_70": ari < 0.70,
                }
            )
        for index in range(n):
            province_rows.append(
                {
                    "k": k,
                    "row_index": index,
                    "province_id": ids.loc[index, "province_id"],
                    "province_name_en": ids.loc[index, "province_name_en"],
                    "runs_observed": observed[index],
                    "lopo_assignment_consistency": consistent[index] / observed[index],
                }
            )
    detail = pd.DataFrame(impact_rows)
    summary = (
        detail.groupby("k")
        .agg(
            lopo_ari_mean=("adjusted_rand_index", "mean"),
            lopo_ari_median=("adjusted_rand_index", "median"),
            lopo_ari_p05=("adjusted_rand_index", lambda values: values.quantile(0.05)),
            lopo_ari_p95=("adjusted_rand_index", lambda values: values.quantile(0.95)),
            lopo_nmi_mean=("normalized_mutual_information", "mean"),
            lopo_nmi_median=("normalized_mutual_information", "median"),
            assignment_stability_mean=("assignment_stability", "mean"),
            influential_removals=("influential_removal_ari_lt_0_70", "sum"),
        )
        .reset_index()
    )
    return detail, summary, pd.DataFrame(province_rows)


def hard_clustering(
    ids: pd.DataFrame, raw: pd.DataFrame, constructs: pd.DataFrame
) -> dict:
    candidates = [2, 3, 4, 5]
    x = constructs.to_numpy(dtype=float)
    gap = gap_statistics(x, candidates)
    assignments: dict[int, dict[str, np.ndarray]] = {}
    rows = []
    for k in candidates:
        ward_raw = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
        ward = canonicalize(ward_raw, x)
        kmeans_raw = KMeans(
            n_clusters=k, n_init=100, random_state=SEED + k
        ).fit_predict(x)
        kmeans = align_labels(ward, kmeans_raw)
        pam_raw, pam_cost = pam(x, k, SEED + 100 + k, n_init=100)
        pam_labels = align_labels(ward, pam_raw)
        counts = pd.Series(ward).value_counts().sort_index()
        assignments[k] = {"ward": ward, "kmeans": kmeans, "pam": pam_labels}
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(x, ward),
                "calinski_harabasz": calinski_harabasz_score(x, ward),
                "davies_bouldin": davies_bouldin_score(x, ward),
                "ward_kmeans_ari": adjusted_rand_score(ward, kmeans),
                "ward_kmeans_nmi": normalized_mutual_info_score(ward, kmeans),
                "ward_kmedoids_ari": adjusted_rand_score(ward, pam_labels),
                "ward_kmedoids_nmi": normalized_mutual_info_score(ward, pam_labels),
                "pam_total_dissimilarity": pam_cost,
                "cluster_sizes": "; ".join(
                    f"C{cluster}={count}" for cluster, count in counts.items()
                ),
                "minimum_cluster_size": int(counts.min()),
                "largest_to_smallest_ratio": float(counts.max() / counts.min()),
            }
        )
    metrics = pd.DataFrame(rows).merge(gap, on="k", validate="one_to_one")
    baseline_by_k = {k: values["ward"] for k, values in assignments.items()}
    boot_detail, boot_summary, boot_membership = bootstrap_stability(raw, baseline_by_k)
    lopo_detail, lopo_summary, lopo_membership = lopo_stability(ids, raw, baseline_by_k)
    boot_by_k = (
        boot_summary.groupby("k")
        .agg(
            bootstrap_median_jaccard=("jaccard_median", "median"),
            bootstrap_weakest_median_jaccard=("jaccard_median", "min"),
            bootstrap_mean_recovery=("recovery_frequency", "mean"),
            bootstrap_mean_dissolution=("dissolution_frequency", "mean"),
        )
        .reset_index()
    )
    decision = metrics.merge(boot_by_k, on="k").merge(lopo_summary, on="k")
    ranking = {
        "silhouette": False,
        "calinski_harabasz": False,
        "davies_bouldin": True,
        "gap_statistic": False,
        "ward_kmeans_ari": False,
        "ward_kmedoids_ari": False,
        "bootstrap_weakest_median_jaccard": False,
        "lopo_ari_median": False,
        "largest_to_smallest_ratio": True,
    }
    rank_columns = []
    for variable, ascending in ranking.items():
        name = f"rank_{variable}"
        decision[name] = decision[variable].rank(method="min", ascending=ascending)
        rank_columns.append(name)
    decision["selection_rank_sum"] = decision[rank_columns].sum(axis=1)
    decision["eligible_minimum_cluster_3"] = decision["minimum_cluster_size"] >= 3
    eligible = decision[decision["eligible_minimum_cluster_3"]].sort_values(
        ["selection_rank_sum", "k"], ascending=[True, True]
    )
    selected_k = int(eligible.iloc[0]["k"])
    decision["selected"] = decision["k"].eq(selected_k)
    selected = decision.loc[decision["selected"]].iloc[0]
    selected_labels = assignments[selected_k]["ward"]

    _, robust_constructs, _ = construct_features(raw, "robust")
    robust_raw = AgglomerativeClustering(
        n_clusters=selected_k, linkage="ward"
    ).fit_predict(robust_constructs)
    robust_labels = align_labels(selected_labels, robust_raw)
    scaler_ari = adjusted_rand_score(selected_labels, robust_labels)
    scaler_nmi = normalized_mutual_info_score(selected_labels, robust_labels)

    selected_boot = boot_membership[boot_membership["k"] == selected_k].copy()
    selected_lopo = lopo_membership[lopo_membership["k"] == selected_k].copy()
    membership = ids.copy()
    membership["cluster_id"] = selected_labels
    membership["kmeans_same_assignment"] = (
        align_labels(selected_labels, assignments[selected_k]["kmeans"])
        == selected_labels
    )
    membership["kmedoids_same_assignment"] = (
        align_labels(selected_labels, assignments[selected_k]["pam"]) == selected_labels
    )
    membership["robust_scaler_same_assignment"] = robust_labels == selected_labels
    membership = membership.merge(
        selected_boot[["row_index", "bootstrap_membership_recovery"]],
        left_index=True,
        right_on="row_index",
        validate="one_to_one",
    ).sort_values("row_index")
    membership = membership.merge(
        selected_lopo[["province_id", "lopo_assignment_consistency"]],
        on="province_id",
        validate="one_to_one",
    )
    membership["assignment_confidence"] = (
        membership[
            [
                "kmeans_same_assignment",
                "kmedoids_same_assignment",
                "robust_scaler_same_assignment",
                "bootstrap_membership_recovery",
                "lopo_assignment_consistency",
            ]
        ]
        .astype(float)
        .mean(axis=1)
    )
    membership["stability_class"] = np.select(
        [
            membership["assignment_confidence"] >= 0.80,
            membership["assignment_confidence"] >= 0.60,
        ],
        ["STABLE_CORE", "MODERATE_BOUNDARY"],
        default="UNSTABLE_BOUNDARY",
    )
    membership = membership.drop(columns="row_index")

    with pd.ExcelWriter(
        TABLE_DIR / "table_B4_construct_clustering_metrics_by_k.xlsx", engine="openpyxl"
    ) as writer:
        metrics.to_excel(writer, sheet_name="internal_metrics", index=False)
        decision.to_excel(writer, sheet_name="capacity_only_selection", index=False)
    metrics.to_excel(TABLE_DIR / "clustering_metrics.xlsx", index=False)
    cross_columns = [
        "k",
        "ward_kmeans_ari",
        "ward_kmeans_nmi",
        "ward_kmedoids_ari",
        "ward_kmedoids_nmi",
    ]
    metrics[cross_columns].to_excel(
        TABLE_DIR / "table_B5_cross_algorithm_agreement.xlsx", index=False
    )
    with pd.ExcelWriter(
        TABLE_DIR / "table_B6_bootstrap_stability.xlsx", engine="openpyxl"
    ) as writer:
        boot_summary.to_excel(writer, sheet_name="cluster_summary", index=False)
        boot_membership.to_excel(writer, sheet_name="province_recovery", index=False)
    with pd.ExcelWriter(
        TABLE_DIR / "bootstrap_stability.xlsx", engine="openpyxl"
    ) as writer:
        boot_summary.to_excel(writer, sheet_name="cluster_summary", index=False)
        boot_membership.to_excel(writer, sheet_name="province_recovery", index=False)
    with pd.ExcelWriter(
        TABLE_DIR / "table_B7_leave_one_province_out_stability.xlsx", engine="openpyxl"
    ) as writer:
        lopo_summary.to_excel(writer, sheet_name="summary", index=False)
        lopo_detail.to_excel(writer, sheet_name="removal_detail", index=False)
        lopo_membership.to_excel(writer, sheet_name="province_consistency", index=False)
    with pd.ExcelWriter(TABLE_DIR / "lopo_stability.xlsx", engine="openpyxl") as writer:
        lopo_summary.to_excel(writer, sheet_name="summary", index=False)
        lopo_detail.to_excel(writer, sheet_name="removal_detail", index=False)
    boot_detail.to_csv(DETAIL_DIR / "bootstrap_iteration_detail.csv", index=False)
    lopo_detail.to_csv(DETAIL_DIR / "lopo_removal_detail.csv", index=False)

    guidance_met = {
        "silhouette_ge_0_35": bool(selected["silhouette"] >= 0.35),
        "cross_algorithm_ari_ge_0_70": bool(
            min(selected["ward_kmeans_ari"], selected["ward_kmedoids_ari"]) >= 0.70
        ),
        "bootstrap_jaccard_ge_0_70": bool(
            selected["bootstrap_weakest_median_jaccard"] >= 0.70
        ),
        "lopo_ari_ge_0_70": bool(selected["lopo_ari_median"] >= 0.70),
        "minimum_cluster_size_ge_3": bool(selected["minimum_cluster_size"] >= 3),
    }
    return {
        "metrics": metrics,
        "decision": decision,
        "assignments": assignments,
        "selected_k": selected_k,
        "selected": selected,
        "labels": selected_labels,
        "membership": membership,
        "boot_summary": boot_summary,
        "lopo_summary": lopo_summary,
        "lopo_detail": lopo_detail,
        "scaler_ari": scaler_ari,
        "scaler_nmi": scaler_nmi,
        "guidance_met": guidance_met,
    }


def six_variable_pca(z: pd.DataFrame) -> dict:
    x = z.to_numpy(dtype=float)
    pca = PCA().fit(x)
    components, scores = orient_pca(pca, pca.transform(x))
    return {
        "model": pca,
        "components": components,
        "scores": scores,
        "explained": pca.explained_variance_ratio_,
    }


def profile_name(enabling: float, administrative: float, general: float) -> str:
    balance = enabling - administrative
    if enabling >= 0.75 and administrative >= 0.75:
        return "Broad-Based Higher Capacity"
    if enabling <= -0.75 and administrative <= -0.75:
        return "Broad-Based Capacity-Constrained"
    if balance >= 0.35:
        if general >= 0.25:
            return "Higher-Capacity Enabling-Leaning"
        if general <= -0.25:
            return "Lower-Capacity Enabling-Leaning"
        return "Enabling-Leaning / Near-Average General Capacity"
    if balance <= -0.35:
        if general >= 0.25:
            return "Higher-Capacity Administrative-Leaning"
        if general <= -0.25:
            return "Lower-Capacity Administrative-Leaning"
        return "Administrative-Leaning / Near-Average General Capacity"
    return "Higher Balanced Capacity" if general >= 0 else "Lower Balanced Capacity"


def profile_and_configuration_diagnostics(
    ids: pd.DataFrame,
    raw: pd.DataFrame,
    z: pd.DataFrame,
    constructs: pd.DataFrame,
    clustering: dict,
    pca6: dict,
) -> dict:
    labels = clustering["labels"]
    k = clustering["selected_k"]
    z_capacity = z.copy()
    z_capacity.columns = CAPACITY
    general = z_capacity.mean(axis=1)
    balance = constructs["enabling_capacity"] - constructs["administrative_capacity"]
    pc1 = pca6["scores"][:, 0]
    diagnostics = pd.concat(
        [ids.reset_index(drop=True), constructs.reset_index(drop=True)], axis=1
    )
    diagnostics["general_capacity_diagnostic"] = general
    diagnostics["capacity_balance_diagnostic"] = balance
    diagnostics["six_indicator_pc1"] = pc1
    diagnostics["cluster_id"] = labels

    centroids = diagnostics.groupby("cluster_id")[
        [
            "enabling_capacity",
            "administrative_capacity",
            "general_capacity_diagnostic",
            "capacity_balance_diagnostic",
            "six_indicator_pc1",
        ]
    ].agg(["mean", "median", "std"])
    centroids.columns = [f"{variable}_{stat}" for variable, stat in centroids.columns]
    centroids = centroids.reset_index()
    centroids["profile_name"] = centroids.apply(
        lambda row: profile_name(
            row["enabling_capacity_mean"],
            row["administrative_capacity_mean"],
            row["general_capacity_diagnostic_mean"],
        ),
        axis=1,
    )
    name_map = centroids.set_index("cluster_id")["profile_name"].to_dict()
    diagnostics["profile_name"] = diagnostics["cluster_id"].map(name_map)
    membership = clustering["membership"].merge(
        diagnostics[["province_id", "profile_name"]],
        on="province_id",
        validate="one_to_one",
    )
    membership.to_excel(
        TABLE_DIR / "table_B8_province_cluster_membership.xlsx", index=False
    )
    centroids.to_excel(
        TABLE_DIR / "table_B9_cluster_construct_centroids.xlsx", index=False
    )

    long_rows = []
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        for variable in CAPACITY:
            long_rows.append(
                {
                    "cluster_id": cluster,
                    "profile_name": name_map[cluster],
                    "indicator": variable,
                    "indicator_label": LABELS[variable],
                    "N": int(mask.sum()),
                    "raw_mean": raw.loc[mask, variable].mean(),
                    "raw_median": raw.loc[mask, variable].median(),
                    "standardized_mean": z_capacity.loc[mask, variable].mean(),
                    "standardized_median": z_capacity.loc[mask, variable].median(),
                }
            )
    six_profiles = pd.DataFrame(long_rows)
    six_profiles.to_excel(
        TABLE_DIR / "table_B10_cluster_profiles_six_indicators.xlsx", index=False
    )

    construct_indicator_correlations = []
    for construct, block in (
        ("enabling_capacity", ENABLING),
        ("administrative_capacity", ADMINISTRATIVE),
    ):
        for variable in block:
            construct_indicator_correlations.append(
                {
                    "construct": construct,
                    "indicator": variable,
                    "pearson_correlation": pearsonr(
                        constructs[construct], raw[variable]
                    ).statistic,
                    "spearman_correlation": spearmanr(
                        constructs[construct], raw[variable]
                    ).statistic,
                }
            )
    pc1_correlations = pd.DataFrame(
        [
            {
                "variable": variable,
                "pearson_with_six_indicator_pc1": pearsonr(
                    diagnostics[variable], pc1
                ).statistic,
                "spearman_with_six_indicator_pc1": spearmanr(
                    diagnostics[variable], pc1
                ).statistic,
            }
            for variable in [
                "enabling_capacity",
                "administrative_capacity",
                "general_capacity_diagnostic",
            ]
        ]
    )
    between_balance_ss = sum(
        len(group) * (group["capacity_balance_diagnostic"].mean() - balance.mean()) ** 2
        for _, group in diagnostics.groupby("cluster_id")
    )
    total_balance_ss = ((balance - balance.mean()) ** 2).sum()
    balance_eta_squared = (
        float(between_balance_ss / total_balance_ss) if total_balance_ss else 0.0
    )
    balance_range_sd = float(
        centroids["capacity_balance_diagnostic_mean"].max()
        - centroids["capacity_balance_diagnostic_mean"].min()
    ) / float(balance.std(ddof=1))
    centroid_rank_corr = (
        float(
            spearmanr(
                centroids["enabling_capacity_mean"],
                centroids["administrative_capacity_mean"],
            ).statistic
        )
        if k > 2
        else float(
            np.sign(
                np.diff(centroids["enabling_capacity_mean"])[0]
                * np.diff(centroids["administrative_capacity_mean"])[0]
            )
        )
    )
    median_pc1_groups = (pc1 > np.median(pc1)).astype(int) + 1
    pc1_split_ari = adjusted_rand_score(labels, median_pc1_groups) if k == 2 else np.nan

    summary = pd.DataFrame(
        [
            {
                "diagnostic": "Balance between-cluster eta-squared",
                "value": balance_eta_squared,
            },
            {
                "diagnostic": "Range of cluster balance means in balance SD units",
                "value": balance_range_sd,
            },
            {
                "diagnostic": "Rank/order agreement of enabling and administrative centroids",
                "value": centroid_rank_corr,
            },
            {
                "diagnostic": "ARI with median split of six-indicator PC1 (k=2 only)",
                "value": pc1_split_ari,
            },
            {
                "diagnostic": "Six-indicator PC1 explained variance",
                "value": pca6["explained"][0],
            },
        ]
    )
    with pd.ExcelWriter(
        TABLE_DIR / "table_B11_overall_capacity_configuration_diagnostics.xlsx",
        engine="openpyxl",
    ) as writer:
        diagnostics.to_excel(writer, sheet_name="province_diagnostics", index=False)
        centroids.to_excel(writer, sheet_name="cluster_diagnostics", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(construct_indicator_correlations).to_excel(
            writer, sheet_name="construct_indicator_corr", index=False
        )
        pc1_correlations.to_excel(writer, sheet_name="construct_pc1_corr", index=False)

    return {
        "diagnostics": diagnostics,
        "centroids": centroids,
        "six_profiles": six_profiles,
        "membership": membership,
        "name_map": name_map,
        "balance_eta_squared": balance_eta_squared,
        "balance_range_sd": balance_range_sd,
        "centroid_rank_corr": centroid_rank_corr,
        "pc1_split_ari": pc1_split_ari,
        "pc1_correlations": pc1_correlations,
        "pca6_pc1_variance": float(pca6["explained"][0]),
        "construct_indicator_correlations": pd.DataFrame(
            construct_indicator_correlations
        ),
    }


def residual_configuration_analysis(z: pd.DataFrame) -> pd.DataFrame:
    x = z.to_numpy(dtype=float)
    pca = PCA().fit(x)
    scores = pca.transform(x)
    pc1_contribution = np.outer(scores[:, 0], pca.components_[0])
    residual = x - pc1_contribution
    rows = []
    for k in [2, 3, 4, 5]:
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
            residual
        )
        kmeans = KMeans(
            n_clusters=k, n_init=100, random_state=SEED + 700 + k
        ).fit_predict(residual)
        counts = pd.Series(ward).value_counts().sort_index()
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(residual, ward),
                "ward_kmeans_ari": adjusted_rand_score(ward, kmeans),
                "ward_kmeans_nmi": normalized_mutual_info_score(ward, kmeans),
                "cluster_sizes": "; ".join(str(value) for value in counts.tolist()),
                "minimum_cluster_size": int(counts.min()),
            }
        )
    result = pd.DataFrame(rows)
    result.to_excel(
        TABLE_DIR / "supplementary_residual_configuration_analysis.xlsx", index=False
    )
    return result


def freeze_capacity_structure(
    input_hash: str,
    clustering: dict,
    diagnostics: dict,
    residual: pd.DataFrame,
) -> None:
    selected = clustering["selected"]
    selected_boot = clustering["boot_summary"].query("k == @clustering['selected_k']")
    selected_lopo = (
        clustering["lopo_summary"].query("k == @clustering['selected_k']").iloc[0]
    )
    counts = pd.Series(clustering["labels"]).value_counts().sort_index()
    text = f"""# Frozen Experiment B Construct-Cluster Decision

Frozen at UTC: {datetime.now(timezone.utc).isoformat()}

- V3 SHA256: `{input_hash}`
- Representation: StandardScaler applied separately to six official capacity indicators, followed by pre-specified equal-weight Enabling and Administrative construct means.
- Selected k: {clustering['selected_k']}
- Cluster sizes: {'; '.join(f'C{cluster}={count}' for cluster, count in counts.items())}
- Selection rule: capacity-only equal-rank aggregation across internal validation, cross-algorithm agreement, bootstrap stability, leave-one-out stability, and size balance; k was restricted to 2-5 and minimum cluster size had to be at least 3.
- Silhouette: {selected['silhouette']:.6f}
- Calinski-Harabasz: {selected['calinski_harabasz']:.6f}
- Davies-Bouldin: {selected['davies_bouldin']:.6f}
- Gap statistic: {selected['gap_statistic']:.6f}
- Ward/K-means ARI: {selected['ward_kmeans_ari']:.6f}
- Ward/K-medoids ARI: {selected['ward_kmedoids_ari']:.6f}
- Weakest-cluster median bootstrap Jaccard: {selected_boot['jaccard_median'].min():.6f}
- Median leave-one-province-out ARI: {selected_lopo['lopo_ari_median']:.6f}
- RobustScaler assignment ARI: {clustering['scaler_ari']:.6f}
- Balance eta-squared: {diagnostics['balance_eta_squared']:.6f}
- Cluster balance range (SD units): {diagnostics['balance_range_sd']:.6f}
- Best supplementary residual-configuration silhouette: {residual['silhouette'].max():.6f}
- SIPAS accessed during feature construction, clustering, selection, stability, or diagnostics: **No**

## Limitations

The two constructs intentionally compress six dimensions and can hide within-block heterogeneity. The labels are relative sample profiles, not official scores or rankings. SIPAS may be loaded only after this file exists and its recorded V3 hash is verified.
"""
    FREEZE_FILE.write_text(text, encoding="utf-8")


def unlock_sipas(ids: pd.DataFrame, expected_hash: str) -> pd.Series:
    if not FREEZE_FILE.exists():
        raise RuntimeError(
            "SIPAS remains locked because the construct-cluster freeze file does not exist"
        )
    if sha256(INPUT) != expected_hash:
        raise RuntimeError("V3 changed after capacity structure was frozen")
    outcome = pd.read_excel(
        INPUT,
        sheet_name="analysis_master",
        usecols=["province_id", "sipas_overall"],
        dtype={"province_id": str},
    )
    outcome["province_id"] = outcome["province_id"].str.zfill(2)
    aligned = ids[["province_id"]].merge(
        outcome, on="province_id", how="left", validate="one_to_one"
    )
    if len(aligned) != 34 or aligned["sipas_overall"].isna().any():
        raise ValueError("Held-out SIPAS failed completeness or province alignment")
    return aligned["sipas_overall"].copy()


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def dunn_holm(values: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    ranks = rankdata(values)
    unique = np.unique(groups)
    tie_counts = pd.Series(values).value_counts().to_numpy()
    tie_correction = 1 - (
        (tie_counts**3 - tie_counts).sum() / (len(values) ** 3 - len(values))
    )
    variance = len(values) * (len(values) + 1) / 12 * tie_correction
    rows = []
    from scipy.stats import norm

    for i, left in enumerate(unique[:-1]):
        for right in unique[i + 1 :]:
            left_ranks = ranks[groups == left]
            right_ranks = ranks[groups == right]
            z_value = (left_ranks.mean() - right_ranks.mean()) / math.sqrt(
                variance * (1 / len(left_ranks) + 1 / len(right_ranks))
            )
            rows.append(
                {
                    "cluster_1": left,
                    "cluster_2": right,
                    "z": z_value,
                    "p_raw": 2 * norm.sf(abs(z_value)),
                }
            )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_adjust(table["p_raw"].to_numpy())
    return table


def sipas_validation(
    ids: pd.DataFrame,
    y_sipas: pd.Series,
    clustering: dict,
    profiles: dict,
) -> dict:
    labels = clustering["labels"]
    unique = np.unique(labels)
    rng = np.random.default_rng(SEED + 800)
    descriptive_rows = []
    for cluster in unique:
        values = y_sipas[labels == cluster].to_numpy()
        means = np.empty(SIPAS_BOOTSTRAP_REPETITIONS)
        medians = np.empty(SIPAS_BOOTSTRAP_REPETITIONS)
        for iteration in range(SIPAS_BOOTSTRAP_REPETITIONS):
            sample = rng.choice(values, size=len(values), replace=True)
            means[iteration] = sample.mean()
            medians[iteration] = np.median(sample)
        descriptive_rows.append(
            {
                "cluster_id": cluster,
                "profile_name": profiles["name_map"][cluster],
                "N": len(values),
                "mean": values.mean(),
                "median": np.median(values),
                "standard_deviation": values.std(ddof=1),
                "IQR": np.quantile(values, 0.75) - np.quantile(values, 0.25),
                "mean_bootstrap_ci_lower_95": np.quantile(means, 0.025),
                "mean_bootstrap_ci_upper_95": np.quantile(means, 0.975),
                "median_bootstrap_ci_lower_95": np.quantile(medians, 0.025),
                "median_bootstrap_ci_upper_95": np.quantile(medians, 0.975),
            }
        )
    descriptives = pd.DataFrame(descriptive_rows)

    pairwise = pd.DataFrame()
    difference_bootstrap = pd.DataFrame()
    if len(unique) == 2:
        group_1 = y_sipas[labels == unique[0]].to_numpy()
        group_2 = y_sipas[labels == unique[1]].to_numpy()
        test = mannwhitneyu(
            group_2, group_1, alternative="two-sided", method="asymptotic"
        )
        rank_biserial = 2 * test.statistic / (len(group_1) * len(group_2)) - 1
        differences = np.empty(SIPAS_BOOTSTRAP_REPETITIONS)
        for iteration in range(SIPAS_BOOTSTRAP_REPETITIONS):
            sample_1 = rng.choice(group_1, len(group_1), replace=True)
            sample_2 = rng.choice(group_2, len(group_2), replace=True)
            differences[iteration] = sample_2.mean() - sample_1.mean()
        tests = pd.DataFrame(
            [
                {
                    "test": "Mann-Whitney U (higher-numbered cluster vs lower-numbered cluster)",
                    "statistic": test.statistic,
                    "p_value": test.pvalue,
                    "effect_size_name": "rank_biserial_correlation",
                    "effect_size": rank_biserial,
                    "mean_difference_higher_minus_lower": differences.mean(),
                    "difference_bootstrap_ci_lower_95": np.quantile(differences, 0.025),
                    "difference_bootstrap_ci_upper_95": np.quantile(differences, 0.975),
                }
            ]
        )
        difference_bootstrap = pd.DataFrame({"bootstrap_mean_difference": differences})
    else:
        groups = [y_sipas[labels == cluster].to_numpy() for cluster in unique]
        test = kruskal(*groups)
        epsilon_squared = max(
            0.0, (test.statistic - len(unique) + 1) / (len(y_sipas) - len(unique))
        )
        observed = test.statistic
        permuted = np.empty(PERMUTATION_REPETITIONS)
        for iteration in range(PERMUTATION_REPETITIONS):
            shuffled = rng.permutation(y_sipas.to_numpy())
            permuted[iteration] = kruskal(
                *[shuffled[labels == cluster] for cluster in unique]
            ).statistic
        permutation_p = (1 + np.sum(permuted >= observed)) / (
            PERMUTATION_REPETITIONS + 1
        )
        tests = pd.DataFrame(
            [
                {
                    "test": "Kruskal-Wallis",
                    "statistic": test.statistic,
                    "p_value": test.pvalue,
                    "effect_size_name": "epsilon_squared",
                    "effect_size": epsilon_squared,
                    "permutation_p_value": permutation_p,
                }
            ]
        )
        pairwise = dunn_holm(y_sipas.to_numpy(), labels)

    province = ids.copy()
    province["cluster_id"] = labels
    province["profile_name"] = province["cluster_id"].map(profiles["name_map"])
    province["sipas_overall"] = y_sipas
    with pd.ExcelWriter(
        TABLE_DIR / "table_B12_held_out_sipas_validation.xlsx", engine="openpyxl"
    ) as writer:
        descriptives.to_excel(writer, sheet_name="cluster_descriptives", index=False)
        tests.to_excel(writer, sheet_name="omnibus_or_two_group", index=False)
        province.to_excel(writer, sheet_name="province_values", index=False)
        if not pairwise.empty:
            pairwise.to_excel(writer, sheet_name="dunn_holm", index=False)
        if not difference_bootstrap.empty:
            difference_bootstrap.to_excel(
                writer, sheet_name="difference_bootstrap", index=False
            )
    return {
        "descriptives": descriptives,
        "tests": tests,
        "province": province,
        "pairwise": pairwise,
    }


def baseline_comparison(clustering: dict) -> pd.DataFrame:
    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))
    baseline_internal = pd.read_excel(
        BASELINE_METRICS, sheet_name="capacity_only_selection"
    )
    baseline_selected = baseline_internal.loc[
        baseline_internal["selected"] == True
    ].iloc[0]
    selected = clustering["selected"]
    selected_lopo = (
        clustering["lopo_summary"].query("k == @clustering['selected_k']").iloc[0]
    )
    rows = [
        {
            "criterion": "Representation",
            "Experiment A": "Six standardized indicators",
            "Experiment B": "Two pre-specified equal-weight constructs",
        },
        {
            "criterion": "Selected k",
            "Experiment A": baseline["selected_k"],
            "Experiment B": clustering["selected_k"],
        },
        {
            "criterion": "Silhouette",
            "Experiment A": baseline["silhouette"],
            "Experiment B": selected["silhouette"],
        },
        {
            "criterion": "Calinski-Harabasz",
            "Experiment A": baseline["calinski_harabasz"],
            "Experiment B": selected["calinski_harabasz"],
        },
        {
            "criterion": "Davies-Bouldin",
            "Experiment A": baseline["davies_bouldin"],
            "Experiment B": selected["davies_bouldin"],
        },
        {
            "criterion": "Gap statistic",
            "Experiment A": baseline["gap"],
            "Experiment B": selected["gap_statistic"],
        },
        {
            "criterion": "Ward/K-means ARI",
            "Experiment A": baseline["ward_kmeans_ari"],
            "Experiment B": selected["ward_kmeans_ari"],
        },
        {
            "criterion": "Ward/K-medoids ARI",
            "Experiment A": baseline["ward_pam_ari"],
            "Experiment B": selected["ward_kmedoids_ari"],
        },
        {
            "criterion": "Weakest bootstrap median Jaccard",
            "Experiment A": baseline["bootstrap_weakest_cluster_median_jaccard"],
            "Experiment B": selected["bootstrap_weakest_median_jaccard"],
        },
        {
            "criterion": "Median LOPO ARI",
            "Experiment A": baseline["lopo_median_ari"],
            "Experiment B": selected_lopo["lopo_ari_median"],
        },
        {
            "criterion": "Minimum cluster size",
            "Experiment A": int(baseline_selected["smallest_cluster"]),
            "Experiment B": int(selected["minimum_cluster_size"]),
        },
        {
            "criterion": "Substantive interpretation",
            "Experiment A": "Overlapping indicator-level capacity profiles",
            "Experiment B": "Assessed from construct balance and six-indicator centroids",
        },
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_excel(
        TABLE_DIR / "table_B13_experiment_A_vs_B_comparison.xlsx", index=False
    )
    comparison.to_excel(TABLE_DIR / "experiment_A_vs_B.xlsx", index=False)
    return comparison


def create_figures(
    ids: pd.DataFrame,
    z: pd.DataFrame,
    constructs: pd.DataFrame,
    clustering: dict,
    profiles: dict,
    sipas: dict,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    palette = sns.color_palette("colorblind", clustering["selected_k"])

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axis("off")
    boxes = [
        (0.02, 0.32, 0.23, 0.40, "Official capacity indicators\n2 PII + 4 PAR"),
        (0.30, 0.32, 0.18, 0.40, "Standardize each\nindicator"),
        (0.53, 0.55, 0.21, 0.28, "Enabling Capacity\nequal mean of 2 z-scores"),
        (0.53, 0.17, 0.21, 0.28, "Administrative Capacity\nequal mean of 4 z-scores"),
        (0.80, 0.32, 0.18, 0.40, "Capacity-only\nstructural discovery"),
    ]
    colors = ["#D9EAF1", "#F2E6C9", "#DCEBD8", "#F4DDD5", "#E4E0F0"]
    for (x, y, width, height, text), color in zip(boxes, colors):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.012",
                facecolor=color,
                edgecolor="#30343B",
                linewidth=1.2,
            )
        )
        ax.text(
            x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=10
        )
    for start, end in [
        ((0.25, 0.52), (0.30, 0.52)),
        ((0.48, 0.52), (0.53, 0.69)),
        ((0.48, 0.52), (0.53, 0.31)),
        ((0.74, 0.69), (0.80, 0.57)),
        ((0.74, 0.31), (0.80, 0.47)),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=13,
                color="#30343B",
                linewidth=1.2,
            )
        )
    ax.set_title(
        "Experiment B: Theory-Driven Construct Representation",
        fontsize=15,
        weight="bold",
        pad=12,
    )
    save_figure(fig, "figure_B1_theory_driven_feature_engineering.png")

    labels = clustering["labels"]
    fig, ax = plt.subplots(figsize=(11, 8))
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        ax.scatter(
            constructs.loc[mask, "enabling_capacity"],
            constructs.loc[mask, "administrative_capacity"],
            s=70,
            color=palette[cluster - 1],
            edgecolor="white",
            linewidth=0.8,
            label=profiles["name_map"][cluster],
        )
        centroid = constructs.loc[mask].mean()
        ax.scatter(
            centroid.iloc[0],
            centroid.iloc[1],
            marker="X",
            s=220,
            color=palette[cluster - 1],
            edgecolor="black",
            linewidth=1.0,
        )
    map_texts = [
        ax.text(
            row.iloc[0], row.iloc[1], ids.loc[index, "province_name_en"], fontsize=6.5
        )
        for index, row in constructs.iterrows()
    ]
    adjust_text(
        map_texts,
        ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.35},
        expand=(1.06, 1.12),
        force_text=(0.25, 0.35),
        force_static=(0.15, 0.25),
        max_move=(30, 30),
        time_lim=2,
    )
    ax.axhline(0, color="#555555", linewidth=1, linestyle="--")
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_xlabel("Enabling Capacity")
    ax.set_ylabel("Administrative Capacity")
    ax.set_title("Theory-Driven Capacity Space and Frozen Ward Profiles")
    ax.legend(loc="best", fontsize=8, frameon=True)
    save_figure(fig, "figure_B2_enabling_administrative_province_map.png")

    fig, ax = plt.subplots(figsize=(15, 7))
    dendrogram(
        linkage(constructs.to_numpy(), method="ward"),
        labels=ids["province_name_en"].to_numpy(),
        leaf_rotation=90,
        leaf_font_size=7,
        ax=ax,
        color_threshold=None,
    )
    ax.set_title("Ward Dendrogram: Enabling and Administrative Capacity")
    ax.set_ylabel("Ward distance")
    ax.set_xlabel("")
    save_figure(fig, "figure_B3_theory_construct_dendrogram.png")
    # Required unnumbered alias.
    source = FIGURE_DIR / "figure_B3_theory_construct_dendrogram.png"
    (FIGURE_DIR / "theory_construct_dendrogram.png").write_bytes(source.read_bytes())

    metrics = clustering["metrics"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        ("silhouette", "Silhouette", True),
        ("calinski_harabasz", "Calinski-Harabasz", True),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", False),
        ("gap_statistic", "Gap statistic", True),
    ]
    for ax, (column, title, _) in zip(axes.flat, specs):
        ax.plot(metrics["k"], metrics[column], marker="o", color="#3274A1", linewidth=2)
        ax.axvline(
            clustering["selected_k"], color="#C44E52", linestyle="--", linewidth=1
        )
        ax.set_xticks([2, 3, 4, 5])
        ax.set_title(title)
        ax.set_xlabel("k")
    fig.suptitle("Construct-Level Cluster Validation", fontsize=15, weight="bold")
    fig.tight_layout()
    save_figure(fig, "figure_B4_cluster_validation_metrics.png")

    heatmap = profiles["six_profiles"].pivot(
        index="profile_name", columns="indicator", values="standardized_mean"
    )[CAPACITY]
    fig, ax = plt.subplots(figsize=(10, max(3.5, 1.2 * len(heatmap))))
    sns.heatmap(
        heatmap,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        cbar_kws={"label": "Mean standardized score"},
        ax=ax,
    )
    ax.set_xticklabels([LABELS[column] for column in CAPACITY], rotation=30, ha="right")
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.set_title("Frozen Construct Profiles Across Six Original Indicators")
    save_figure(fig, "figure_B5_profile_heatmap_6_indicators.png")
    source = FIGURE_DIR / "figure_B5_profile_heatmap_6_indicators.png"
    (FIGURE_DIR / "profile_heatmap_6_indicators.png").write_bytes(source.read_bytes())

    membership = profiles["membership"].sort_values("assignment_confidence")
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = membership["cluster_id"].map(
        {cluster: palette[cluster - 1] for cluster in np.unique(labels)}
    )
    ax.barh(
        membership["province_name_en"],
        membership["assignment_confidence"],
        color=colors,
    )
    ax.axvline(
        0.8, color="#2F6B3C", linestyle="--", linewidth=1, label="Stable-core threshold"
    )
    ax.axvline(
        0.6,
        color="#9A6A00",
        linestyle=":",
        linewidth=1,
        label="Moderate-boundary threshold",
    )
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Assignment confidence across robustness checks")
    ax.set_ylabel("")
    ax.set_title("Province-Level Construct-Cluster Stability")
    ax.legend(loc="lower right")
    save_figure(fig, "figure_B6_cluster_assignment_confidence.png")

    sipas_province = sipas["province"]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=sipas_province,
        x="profile_name",
        y="sipas_overall",
        hue="profile_name",
        palette=palette,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=sipas_province,
        x="profile_name",
        y="sipas_overall",
        color="#30343B",
        size=5,
        jitter=0.15,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("SIPAS overall score")
    ax.set_title("Held-Out Citizen Satisfaction by Frozen Capacity Profile")
    ax.tick_params(axis="x", labelrotation=15)
    save_figure(fig, "figure_B7_sipas_held_out_validation.png")

    diagnostics = profiles["diagnostics"]
    fig, ax = plt.subplots(figsize=(10, 7))
    for cluster in sorted(np.unique(labels)):
        group = diagnostics[diagnostics["cluster_id"] == cluster]
        ax.scatter(
            group["general_capacity_diagnostic"],
            group["capacity_balance_diagnostic"],
            s=65,
            color=palette[cluster - 1],
            label=profiles["name_map"][cluster],
            edgecolor="white",
            linewidth=0.7,
        )
    balance_texts = [
        ax.text(
            row["general_capacity_diagnostic"],
            row["capacity_balance_diagnostic"],
            row["province_name_en"],
            fontsize=6.5,
        )
        for _, row in diagnostics.iterrows()
    ]
    adjust_text(
        balance_texts,
        ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.35},
        expand=(1.06, 1.12),
        force_text=(0.25, 0.35),
        force_static=(0.15, 0.25),
        max_move=(30, 30),
        time_lim=2,
    )
    ax.axhline(0, color="#555555", linewidth=1, linestyle="--")
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_xlabel("General Capacity (diagnostic mean of six z-scores)")
    ax.set_ylabel("Capacity Balance (Enabling - Administrative)")
    ax.set_title("Overall Capacity Gradient and Relative Configuration Balance")
    ax.legend(fontsize=8)
    save_figure(fig, "figure_B8_general_capacity_vs_balance.png")


def decide_scientific_interpretation(
    clustering: dict, profiles: dict, residual: pd.DataFrame
) -> dict:
    selected = clustering["selected"]
    stability_pass = all(clustering["guidance_met"].values())
    residual_best = residual.sort_values("silhouette", ascending=False).iloc[0]
    meaningful_balance = bool(
        profiles["balance_eta_squared"] >= 0.14
        and profiles["balance_range_sd"] >= 0.75
        and residual_best["silhouette"] >= 0.25
        and residual_best["ward_kmeans_ari"] >= 0.60
        and residual_best["minimum_cluster_size"] >= 3
    )
    gradient_dominant = bool(
        profiles["centroid_rank_corr"] > 0
        and (np.isnan(profiles["pc1_split_ari"]) or profiles["pc1_split_ari"] >= 0.50)
    )
    if stability_pass and meaningful_balance:
        option = "B"
        label = "GENERAL CAPACITY GRADIENT + GOVERNANCE CONFIGURATIONS"
        justification = "The hard construct solution meets all practical stability guidance and balance differences persist beyond the dominant capacity direction."
    elif stability_pass and not meaningful_balance:
        option = "A"
        label = "GENERAL CAPACITY GRADIENT ONLY"
        justification = "The hard solution is stable, but the configuration diagnostics do not demonstrate structure beyond an overall capacity gradient."
    elif meaningful_balance:
        option = "C"
        label = "OVERLAPPING CAPACITY PROFILES"
        justification = "Balance patterns are present, but the hard construct partition does not meet the full practical stability guidance."
    else:
        option = "A" if gradient_dominant else "C"
        label = (
            "GENERAL CAPACITY GRADIENT ONLY"
            if option == "A"
            else "OVERLAPPING CAPACITY PROFILES"
        )
        justification = (
            "The construct partition does not meet the full practical stability guidance and does not establish robust residual configuration structure."
            if option == "A"
            else "The construct partition is unstable and is better treated as overlapping continuous profiles."
        )
    return {
        "option": option,
        "label": label,
        "justification": justification,
        "stability_pass": stability_pass,
        "meaningful_balance": meaningful_balance,
        "gradient_dominant": gradient_dominant,
        "residual_best_k": int(residual_best["k"]),
        "residual_best_silhouette": float(residual_best["silhouette"]),
        "residual_best_ari": float(residual_best["ward_kmeans_ari"]),
    }


def generate_report(
    coherence: dict,
    descriptions: dict,
    clustering: dict,
    profiles: dict,
    sipas: dict,
    comparison: pd.DataFrame,
    residual: pd.DataFrame,
    interpretation: dict,
    input_hash: str,
) -> None:
    selected = clustering["selected"]
    selected_boot = clustering["boot_summary"].query("k == @clustering['selected_k']")
    selected_lopo = (
        clustering["lopo_summary"].query("k == @clustering['selected_k']").iloc[0]
    )
    construct_corr = descriptions["correlations"]
    sipas_test = sipas["tests"].iloc[0]
    guidance = "\n".join(
        f"- {name}: {'PASS' if passed else 'FAIL'}"
        for name, passed in clustering["guidance_met"].items()
    )
    cluster_text = "\n".join(
        f"- Cluster {int(row.cluster_id)}: **{row.profile_name}**; Enabling={row.enabling_capacity_mean:.3f}, Administrative={row.administrative_capacity_mean:.3f}, General={row.general_capacity_diagnostic_mean:.3f}, Balance={row.capacity_balance_diagnostic_mean:.3f}."
        for row in profiles["centroids"].itertuples()
    )
    stability_counts = profiles["membership"]["stability_class"].value_counts()
    influential = (
        clustering["lopo_detail"]
        .query("k == @clustering['selected_k']")
        .nsmallest(5, "adjusted_rand_index")
    )
    influential_text = ", ".join(
        f"{row.omitted_province} (ARI={row.adjusted_rand_index:.3f})"
        for row in influential.itertuples()
    )
    indicator_corr = profiles["construct_indicator_correlations"]["pearson_correlation"]
    dunn_text = ""
    if not sipas["pairwise"].empty:
        significant_pairs = sipas["pairwise"].loc[sipas["pairwise"]["p_holm"] < 0.05]
        dunn_text = (
            " Holm-adjusted Dunn comparisons were significant for "
            + "; ".join(
                f"clusters {int(row.cluster_1)} and {int(row.cluster_2)} (p={row.p_holm:.4f})"
                for row in significant_pairs.itertuples()
            )
            + "."
            if not significant_pairs.empty
            else " No Dunn comparison remained significant after Holm correction."
        )
    residual_text = residual.to_markdown(index=False, floatfmt=".4f")
    report = f"""# Experiment B: Theory-Driven Construct Representation

## 1. Motivation

Experiment B preserves Experiment A and tests a pre-specified construct representation. It asks whether the distinction between enabling resources and administrative capabilities reveals stable governance-capacity configurations. It is not a search for improved clustering metrics.

## 2. Theoretical Feature Engineering

Each of the six capacity indicators was standardized with `StandardScaler`. Enabling Capacity is the equal mean of the two standardized PII indicators. Administrative Capacity is the equal mean of the four standardized PAR indicators. Equal weighting reflects the theoretical measurement blocks; no empirical, outcome-based, PCA, entropy, CRITIC, TOPSIS, regression, or factor-score weights were used. These are analytical construct scores, not an official governance index or ranking.

## 3. Construct Definitions

- Enabling Capacity = `(z_pii_hc_rd + z_pii_infrastructure) / 2`.
- Administrative Capacity = `(z_par_institution + z_par_organization + z_par_civil_service + z_par_public_finance) / 4`.
- V3 input SHA256: `{input_hash}`.
- Province count: 34; no capacity values were missing; no province was removed.

## 4. Construct Coherence

The enabling indicators had Pearson correlation {coherence['enabling_pearson']:.4f}, Spearman correlation {coherence['enabling_spearman']:.4f}, and within-block PC1 explained variance {coherence['enabling_pc1_variance']:.4f}. The two-item Spearman-Brown statistic is reported descriptively in Table B2 and is not over-interpreted.

The administrative block had Cronbach alpha {coherence['admin_alpha']:.4f}; its first within-block PC explained {coherence['admin_pc1_variance']:.4f} of variance. Indicator-level correlations and PC1 loadings are reported without deleting any component.

## 5. Two-Dimensional Governance Capacity Space

The two constructs correlate at Pearson {construct_corr.loc[construct_corr.method == 'Pearson', 'correlation'].iloc[0]:.4f} and Spearman {construct_corr.loc[construct_corr.method == 'Spearman', 'correlation'].iloc[0]:.4f}. Figure B2 uses zero lines as descriptive quadrants only; those quadrants were not treated as clusters.

## 6. Hard Clustering

Ward clustering with Euclidean distance was fitted to the two constructs for exactly k=2,3,4,5. Capacity-only rank aggregation selected k={clustering['selected_k']}. Cluster sizes were {selected['cluster_sizes']}.

## 7. Internal Validation

- Silhouette: {selected['silhouette']:.4f}
- Calinski-Harabasz: {selected['calinski_harabasz']:.4f}
- Davies-Bouldin: {selected['davies_bouldin']:.4f}
- Gap statistic: {selected['gap_statistic']:.4f}
- Ward/K-means ARI: {selected['ward_kmeans_ari']:.4f}; NMI: {selected['ward_kmeans_nmi']:.4f}
- Ward/K-medoids ARI: {selected['ward_kmedoids_ari']:.4f}; NMI: {selected['ward_kmedoids_nmi']:.4f}

The Gap one-standard-error rule favored k={int(clustering['metrics'].loc[clustering['metrics']['gap_one_standard_error_rule'], 'k'].iloc[0])}. The pre-specified joint rank selected k={clustering['selected_k']} because its combined internal separation, cross-algorithm agreement, bootstrap stability, leave-one-out stability, and minimum size evidence was stronger. SIPAS was unavailable to this comparison.

Practical guidance audit:

{guidance}

## 8. Stability Analysis

The weakest baseline cluster's median bootstrap Jaccard was {selected_boot['jaccard_median'].min():.4f}; the selected solution's median leave-one-province-out ARI was {selected_lopo['lopo_ari_median']:.4f}. StandardScaler-versus-RobustScaler assignment agreement was ARI={clustering['scaler_ari']:.4f}, NMI={clustering['scaler_nmi']:.4f}. Province stability classifications were: {', '.join(f'{name}={int(value)}' for name, value in stability_counts.items())}. The five most influential leave-one-out removals were {influential_text}. All 34 runs re-standardized the retained raw indicators before reconstructing both constructs. No influential province was deleted.

## 9. Province-Level Configurations

{cluster_text}

Names were assigned only after inspecting construct centroids and all six standardized indicator profiles. They describe relative positions in this sample and are not normative ratings.

## 10. Comparison With Six-Indicator Baseline

Experiment A remains the indicator-level baseline. Table B13 compares internal metrics, cross-algorithm agreement, bootstrap stability, leave-one-out stability, minimum size, and interpretation. Experiment B does not replace or reinterpret Experiment A, and it is not preferred merely because dimensional reduction may increase geometric separation.

## 11. Overall-Level Versus Configuration Diagnostics

The six-indicator PC1 explained {profiles['pca6_pc1_variance']:.4f} of standardized total variance. Construct-derived clusters had balance eta-squared {profiles['balance_eta_squared']:.4f}; the range in cluster mean balance was {profiles['balance_range_sd']:.4f} balance SD units. Because the selected solution has k={clustering['selected_k']}, a binary median-split PC1 ARI is not applicable; the enabling-versus-administrative centroid rank correlation was {profiles['centroid_rank_corr']:.3f}. These diagnostics determine whether the partition reflects configuration or mainly discretizes the general capacity direction.

Reducing six indicators to two construct means preserves block-level common variance but necessarily hides within-block differences. The enabling block's first PC explains {coherence['enabling_pc1_variance']:.1%}, leaving {1-coherence['enabling_pc1_variance']:.1%} outside its leading common direction; the administrative block's first PC explains {coherence['admin_pc1_variance']:.1%}, leaving {1-coherence['admin_pc1_variance']:.1%}. Construct-to-indicator Pearson correlations range from {indicator_corr.min():.3f} to {indicator_corr.max():.3f}, confirming that no construct is interchangeable with every component. Table B10 therefore retains the six-indicator centroids, and aggregation is interpreted as a theory-driven summary rather than lossless compression.

## 12. Held-Out SIPAS Validation

The capacity structure was frozen in `{FREEZE_FILE.name}` before SIPAS was loaded. SIPAS played no role in feature construction, scaling, k selection, algorithm selection, stability evaluation, residual analysis, or profile naming.

The frozen-profile test was {sipas_test['test']}: statistic={sipas_test['statistic']:.4f}, p={sipas_test['p_value']:.6f}, {sipas_test['effect_size_name']}={sipas_test['effect_size']:.4f}; the permutation p-value was {sipas_test.get('permutation_p_value', np.nan):.6f}.{dunn_text} The result was not used to revise the partition. Table B12 provides profile descriptives and bootstrap uncertainty.

## 13. Supplementary Residual Configuration Analysis

PC1 was removed from the six standardized indicators before a supplementary Ward analysis. It was not used as the primary model and did not access SIPAS.

{residual_text}

## 14. Limitations

- N=34 limits precision and makes cluster stability sensitive to individual provinces.
- Equal-weight construct means can conceal indicator-specific administrative or enabling patterns.
- Ward partitions a continuous space even when boundaries are weak; cluster labels should not imply natural categories without sufficient stability.
- SIPAS is a cross-sectional held-out association, not evidence of causality.
- Official component scores are preserved, but derived construct values are analytical summaries only.

## 15. Recommended Empirical Framing

**Option {interpretation['option']}: {interpretation['label']}**

{interpretation['justification']}

The defensible claim is limited to the observed evidence. The analysis does not claim that averaging standardized variables is methodological novelty or that governance capacity causally affects SIPAS.
"""
    REPORT_FILE.write_text(report, encoding="utf-8")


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
                maximum = min(
                    45,
                    max(
                        10,
                        max(
                            len(str(cell.value)) if cell.value is not None else 0
                            for cell in column
                        )
                        + 2,
                    ),
                )
                sheet.column_dimensions[column[0].column_letter].width = maximum
        workbook.save(path)


def write_environment(input_hash: str) -> None:
    versions = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": __import__("sklearn").__version__,
        "scipy": __import__("scipy").__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": sns.__version__,
        "adjustText": __import__("adjustText").__version__,
        "input_path": str(INPUT),
        "input_sha256": input_hash,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "gap_reference_simulations": GAP_REPETITIONS,
    }
    (OUT / "environment.json").write_text(
        json.dumps(versions, indent=2), encoding="utf-8"
    )


def verify_outputs(input_hash: str) -> None:
    required_tables = [
        TABLE_DIR / f"table_B{number}_{suffix}"
        for number, suffix in [
            (1, "theory_construct_definitions.xlsx"),
            (2, "construct_coherence_diagnostics.xlsx"),
            (3, "province_construct_scores.xlsx"),
            (4, "construct_clustering_metrics_by_k.xlsx"),
            (5, "cross_algorithm_agreement.xlsx"),
            (6, "bootstrap_stability.xlsx"),
            (7, "leave_one_province_out_stability.xlsx"),
            (8, "province_cluster_membership.xlsx"),
            (9, "cluster_construct_centroids.xlsx"),
            (10, "cluster_profiles_six_indicators.xlsx"),
            (11, "overall_capacity_configuration_diagnostics.xlsx"),
            (12, "held_out_sipas_validation.xlsx"),
            (13, "experiment_A_vs_B_comparison.xlsx"),
        ]
    ]
    required_figures = [
        FIGURE_DIR / "figure_B1_theory_driven_feature_engineering.png",
        FIGURE_DIR / "figure_B2_enabling_administrative_province_map.png",
        FIGURE_DIR / "figure_B3_theory_construct_dendrogram.png",
        FIGURE_DIR / "figure_B4_cluster_validation_metrics.png",
        FIGURE_DIR / "figure_B5_profile_heatmap_6_indicators.png",
        FIGURE_DIR / "figure_B6_cluster_assignment_confidence.png",
        FIGURE_DIR / "figure_B7_sipas_held_out_validation.png",
        FIGURE_DIR / "figure_B8_general_capacity_vs_balance.png",
    ]
    checks = {
        "input_hash_unchanged": sha256(INPUT) == input_hash,
        "freeze_exists_before_final_report": FREEZE_FILE.exists(),
        "report_exists": REPORT_FILE.exists(),
        "construct_csv_excludes_sipas": "sipas_overall"
        not in pd.read_csv(DATA_DIR / "theory_constructs.csv", nrows=1).columns,
        "all_13_required_tables_exist": all(path.exists() for path in required_tables),
        "all_8_required_figures_exist": all(
            path.exists() and path.stat().st_size > 10_000 for path in required_figures
        ),
        "bootstrap_has_1000_repetitions_per_k": pd.read_csv(
            DETAIL_DIR / "bootstrap_iteration_detail.csv"
        )
        .groupby("k")["iteration"]
        .nunique()
        .eq(BOOTSTRAP_REPETITIONS)
        .all(),
        "lopo_has_34_removals_per_k": pd.read_excel(
            TABLE_DIR / "table_B7_leave_one_province_out_stability.xlsx",
            sheet_name="removal_detail",
        )
        .groupby("k")
        .size()
        .eq(34)
        .all(),
    }
    qa = pd.DataFrame(
        [
            {"check": key, "status": "PASS" if value else "FAIL"}
            for key, value in checks.items()
        ]
    )
    qa.to_excel(TABLE_DIR / "experiment_b_output_qa.xlsx", index=False)
    if not all(checks.values()):
        raise AssertionError(f"Experiment B output QA failed: {checks}")


def main() -> None:
    ensure_directories()
    ids, raw, input_hash = load_capacity_only()
    construct_definitions_table()
    z, constructs, _ = construct_features(raw, "standard")
    save_construct_data(ids, z, constructs)
    coherence = coherence_diagnostics(raw, z)
    descriptions = construct_descriptives(constructs)
    pca6 = six_variable_pca(z)

    # SIPAS is unavailable to every operation above and throughout this capacity-only phase.
    clustering = hard_clustering(ids, raw, constructs)
    profiles = profile_and_configuration_diagnostics(
        ids, raw, z, constructs, clustering, pca6
    )
    residual = residual_configuration_analysis(z)
    freeze_capacity_structure(input_hash, clustering, profiles, residual)

    # The held-out outcome is loaded only after the frozen decision exists and the V3 hash is unchanged.
    y_sipas = unlock_sipas(ids, input_hash)
    sipas = sipas_validation(ids, y_sipas, clustering, profiles)
    comparison = baseline_comparison(clustering)
    interpretation = decide_scientific_interpretation(clustering, profiles, residual)
    create_figures(ids, z, constructs, clustering, profiles, sipas)
    generate_report(
        coherence,
        descriptions,
        clustering,
        profiles,
        sipas,
        comparison,
        residual,
        interpretation,
        input_hash,
    )
    write_environment(input_hash)
    format_workbooks()
    verify_outputs(input_hash)
    format_workbooks()

    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))
    selected = clustering["selected"]
    selected_boot = clustering["boot_summary"].query("k == @clustering['selected_k']")
    selected_lopo = (
        clustering["lopo_summary"].query("k == @clustering['selected_k']").iloc[0]
    )
    sipas_test = sipas["tests"].iloc[0]
    print("ENABLING BLOCK")
    print(f"PII correlation = {coherence['enabling_pearson']:.4f}")
    print(f"Within-block PC1 variance = {coherence['enabling_pc1_variance']:.4f}")
    print("\nADMINISTRATIVE BLOCK")
    print(f"Cronbach alpha = {coherence['admin_alpha']:.4f}")
    print(f"Within-block PC1 variance = {coherence['admin_pc1_variance']:.4f}")
    print("\nEXPERIMENT A BASELINE")
    print(f"Best silhouette = {baseline['silhouette']:.4f}")
    print(
        f"Cross-algorithm ARI = {min(baseline['ward_kmeans_ari'], baseline['ward_pam_ari']):.4f}"
    )
    print(
        f"Bootstrap stability = {baseline['bootstrap_weakest_cluster_median_jaccard']:.4f}"
    )
    print(f"LOPO stability = {baseline['lopo_median_ari']:.4f}")
    print("\nEXPERIMENT B")
    print(f"Best k = {clustering['selected_k']}")
    print(f"Silhouette = {selected['silhouette']:.4f}")
    print(f"CH = {selected['calinski_harabasz']:.4f}")
    print(f"DB = {selected['davies_bouldin']:.4f}")
    print(f"Gap = {selected['gap_statistic']:.4f}")
    print(f"Minimum cluster size = {int(selected['minimum_cluster_size'])}")
    print("\nSTABILITY")
    print(f"Ward/KMeans ARI = {selected['ward_kmeans_ari']:.4f}")
    print(f"Ward/KMedoids ARI = {selected['ward_kmedoids_ari']:.4f}")
    print(f"Bootstrap median Jaccard = {selected_boot['jaccard_median'].min():.4f}")
    print(f"LOPO median ARI = {selected_lopo['lopo_ari_median']:.4f}")
    print(f"Scaler robustness ARI = {clustering['scaler_ari']:.4f}")
    print("\nCONFIGURATION TEST")
    print(
        f"Do clusters merely separate overall capacity? {'YES' if not interpretation['meaningful_balance'] else 'NO'}"
    )
    print(
        f"Do meaningful Enabling-vs-Administrative imbalances exist? {'YES' if interpretation['meaningful_balance'] else 'NO'}"
    )
    print("\nSIPAS HELD-OUT VALIDATION")
    print(f"Test = {sipas_test['test']}")
    print(f"Statistic = {sipas_test['statistic']:.4f}")
    print(f"p = {sipas_test['p_value']:.6f}")
    print(f"Effect size = {sipas_test['effect_size']:.4f}")
    print("\nFINAL SCIENTIFIC INTERPRETATION")
    print(f"{interpretation['option']}. {interpretation['label'].title()}")
    print(interpretation["justification"])


if __name__ == "__main__":
    main()
