from __future__ import annotations

import datetime as dt
import importlib.metadata
import json
import math
import pickle
import platform
import shutil
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import (
    chi2,
    kendalltau,
    kruskal,
    mannwhitneyu,
    norm,
    rankdata,
    spearmanr,
)
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs"
INPUT = ROOT / "data" / "final" / "vietnam_governance_capacity_citizen_value_v3.xlsx"
DATA_DIR = ANALYSIS / "data"
TABLE_DIR = ANALYSIS / "tables"
FIGURE_DIR = ANALYSIS / "figures"
DIAGNOSTIC_DIR = ANALYSIS / "diagnostics"
PCA_DIR = ANALYSIS / "pca"
CLUSTER_DIR = ANALYSIS / "clustering"
FUZZY_DIR = ANALYSIS / "fuzzy"
STABILITY_DIR = ANALYSIS / "stability"
CITIZEN_DIR = ANALYSIS / "citizen_validation"
ROBUSTNESS_DIR = ANALYSIS / "robustness"
MODEL_DIR = ANALYSIS / "models"
REPORT_DIR = ANALYSIS / "reports"

SEED = 2026
HOPKINS_REPETITIONS = 500
PARALLEL_REPETITIONS = 1000
GAP_REPETITIONS = 500
BOOTSTRAP_REPETITIONS = 1000
PERMUTATION_REPETITIONS = 10000
OUTCOME_BOOTSTRAPS = 5000

IDS = ["province_id", "province_name_vi", "province_name_en"]
CAPACITY = [
    "pii_hc_rd",
    "pii_infrastructure",
    "par_institution",
    "par_organization",
    "par_civil_service",
    "par_public_finance",
]
SIPAS = "sipas_overall"
CAPACITY_LABELS = {
    "pii_hc_rd": "PII HC&R&D",
    "pii_infrastructure": "PII Infrastructure",
    "par_institution": "PAR Institution",
    "par_organization": "PAR Organization",
    "par_civil_service": "PAR Civil Service",
    "par_public_finance": "PAR Public Finance",
}


def ensure_directories() -> None:
    for path in [
        DATA_DIR,
        TABLE_DIR,
        FIGURE_DIR,
        DIAGNOSTIC_DIR,
        PCA_DIR,
        CLUSTER_DIR,
        FUZZY_DIR,
        STABILITY_DIR,
        CITIZEN_DIR,
        ROBUSTNESS_DIR,
        MODEL_DIR,
        REPORT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_environment() -> None:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "openpyxl",
    ]
    lines = [
        f"python={platform.python_version()}",
        f"platform={platform.platform()}",
        f"random_seed={SEED}",
    ]
    for package in packages:
        try:
            lines.append(f"{package}={importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{package}=NOT_INSTALLED")
    (ANALYSIS / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_v3_and_load_capacity() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not INPUT.exists():
        raise FileNotFoundError(f"V3 input not found: {INPUT}")
    capacity_frame = pd.read_excel(
        INPUT,
        sheet_name="analysis_master",
        usecols=IDS + CAPACITY,
        dtype={"province_id": str},
    )
    capacity_frame["province_id"] = capacity_frame["province_id"].str.zfill(2)

    # Outcome availability is checked in an isolated object and then discarded.
    outcome_audit = pd.read_excel(
        INPUT,
        sheet_name="analysis_master",
        usecols=["province_id", SIPAS],
        dtype={"province_id": str},
    )
    outcome_audit["province_id"] = outcome_audit["province_id"].str.zfill(2)
    sipas_complete = outcome_audit[SIPAS].notna().all()
    sipas_numeric = pd.api.types.is_numeric_dtype(outcome_audit[SIPAS])
    del outcome_audit

    x_capacity = capacity_frame[CAPACITY].copy()
    qa_rows = [
        ("N_equals_34", len(capacity_frame) == 34, f"N={len(capacity_frame)}"),
        (
            "province_id_unique",
            capacity_frame.province_id.is_unique,
            f"unique={capacity_frame.province_id.nunique()}",
        ),
        (
            "capacity_complete",
            x_capacity.notna().all().all(),
            f"missing={int(x_capacity.isna().sum().sum())}",
        ),
        (
            "sipas_complete",
            sipas_complete,
            "availability checked in isolated outcome object",
        ),
        (
            "capacity_finite",
            np.isfinite(x_capacity.to_numpy(float)).all(),
            "all six capacity variables",
        ),
        (
            "capacity_numeric",
            all(pd.api.types.is_numeric_dtype(x_capacity[c]) for c in CAPACITY),
            "all six capacity variables",
        ),
        ("sipas_numeric", sipas_numeric, SIPAS),
        (
            "no_rank_variables",
            not any("rank" in c.lower() for c in x_capacity.columns),
            "; ".join(x_capacity.columns),
        ),
        (
            "no_index766_variables",
            not any("idx766" in c.lower() for c in capacity_frame.columns),
            "V3 capacity frame",
        ),
        (
            "anti_leakage_X_capacity",
            list(x_capacity.columns) == CAPACITY,
            "SIPAS absent from X_capacity",
        ),
    ]
    qa = pd.DataFrame(qa_rows, columns=["check", "passed", "details"])
    qa["status"] = np.where(qa.passed, "PASS", "FAIL")
    qa = qa[["check", "status", "details"]]
    qa.to_excel(TABLE_DIR / "qa_summary.xlsx", index=False)
    if (qa.status == "FAIL").any():
        raise ValueError(
            "Core QA failed; no imputation permitted:\n"
            + qa.loc[qa.status == "FAIL"].to_string(index=False)
        )
    capacity_frame.to_csv(
        DATA_DIR / "capacity_locked_input.csv", index=False, encoding="utf-8-sig"
    )
    return capacity_frame[IDS].copy(), x_capacity, qa


def descriptive_and_correlations(ids: pd.DataFrame, x_capacity: pd.DataFrame) -> dict:
    # SIPAS is intentionally unavailable in this function; seven-variable descriptives are completed after unlock.
    desc = pd.DataFrame(index=CAPACITY)
    desc["N"] = x_capacity.count()
    desc["mean"] = x_capacity.mean()
    desc["median"] = x_capacity.median()
    desc["standard_deviation"] = x_capacity.std(ddof=1)
    desc["variance"] = x_capacity.var(ddof=1)
    desc["minimum"] = x_capacity.min()
    desc["maximum"] = x_capacity.max()
    desc["Q1"] = x_capacity.quantile(0.25)
    desc["Q3"] = x_capacity.quantile(0.75)
    desc["IQR"] = desc.Q3 - desc.Q1
    desc["coefficient_of_variation"] = desc.standard_deviation / desc["mean"]
    desc["skewness"] = x_capacity.skew()
    desc["kurtosis"] = x_capacity.kurt()
    desc.index.name = "variable"
    pearson = x_capacity.corr(method="pearson")
    spearman = x_capacity.corr(method="spearman")
    flags = []
    for a, b in combinations(CAPACITY, 2):
        rho = spearman.loc[a, b]
        flags.append(
            {
                "variable_a": a,
                "variable_b": b,
                "spearman_rho": rho,
                "high_correlation_abs_ge_0_70": abs(rho) >= 0.70,
                "potential_redundancy_abs_ge_0_85": abs(rho) >= 0.85,
                "feature_removed": False,
            }
        )
    flags_df = pd.DataFrame(flags)
    with pd.ExcelWriter(
        TABLE_DIR / "table_02_capacity_correlations.xlsx", engine="openpyxl"
    ) as writer:
        pearson.to_excel(writer, sheet_name="pearson")
        spearman.to_excel(writer, sheet_name="spearman")
        flags_df.to_excel(writer, sheet_name="correlation_flags", index=False)

    sns.set_theme(style="white", context="paper", font_scale=0.9)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.boxplot(
        data=x_capacity.rename(columns=CAPACITY_LABELS),
        orient="h",
        color="#9CC4B2",
        ax=ax,
    )
    ax.set(
        title="Distribution of Governance Capacity Dimensions",
        xlabel="Official score",
        ylabel="",
    )
    fig.tight_layout()
    save_figure(fig, "capacity_dimension_boxplots.png")
    for matrix, title, filename in [
        (pearson, "Capacity Pearson Correlations", "capacity_pearson_heatmap.png"),
        (spearman, "Capacity Spearman Correlations", "capacity_spearman_heatmap.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.8, 6.5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="vlag",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.4,
            xticklabels=[CAPACITY_LABELS[c] for c in CAPACITY],
            yticklabels=[CAPACITY_LABELS[c] for c in CAPACITY],
            cbar_kws={"label": "Correlation"},
            ax=ax,
        )
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=38)
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        save_figure(fig, filename)
    return {
        "capacity_descriptive": desc.reset_index(),
        "pearson": pearson,
        "spearman": spearman,
        "flags": flags_df,
    }


def scale_capacity(ids: pd.DataFrame, x_capacity: pd.DataFrame) -> dict:
    standard_scaler = StandardScaler()
    robust_scaler = RobustScaler()
    x_standard = standard_scaler.fit_transform(x_capacity)
    x_robust = robust_scaler.fit_transform(x_capacity)
    standardized = pd.concat(
        [ids.reset_index(drop=True), pd.DataFrame(x_standard, columns=CAPACITY)], axis=1
    )
    robust = pd.concat(
        [ids.reset_index(drop=True), pd.DataFrame(x_robust, columns=CAPACITY)], axis=1
    )
    standardized.to_csv(
        DATA_DIR / "X_capacity_standardized.csv", index=False, encoding="utf-8-sig"
    )
    robust.to_csv(
        DATA_DIR / "X_capacity_robust_scaled.csv", index=False, encoding="utf-8-sig"
    )
    with (MODEL_DIR / "standard_scaler.pkl").open("wb") as handle:
        pickle.dump(standard_scaler, handle)
    with (MODEL_DIR / "robust_scaler.pkl").open("wb") as handle:
        pickle.dump(robust_scaler, handle)
    return {
        "standard_scaler": standard_scaler,
        "robust_scaler": robust_scaler,
        "x_standard": x_standard,
        "x_robust": x_robust,
    }


def hopkins_repeated(
    x: np.ndarray, repetitions: int = HOPKINS_REPETITIONS
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n, p = x.shape
    m = max(5, int(round(0.20 * n)))
    minima, maxima = x.min(axis=0), x.max(axis=0)
    pairwise = squareform(pdist(x))
    np.fill_diagonal(pairwise, np.inf)
    results = np.empty(repetitions)
    for iteration in range(repetitions):
        sampled = rng.choice(n, size=m, replace=False)
        artificial = rng.uniform(minima, maxima, size=(m, p))
        u_distances = cdist(artificial, x).min(axis=1)
        w_distances = pairwise[sampled].min(axis=1)
        results[iteration] = u_distances.sum() / (u_distances.sum() + w_distances.sum())
    return pd.DataFrame(
        {"iteration": np.arange(1, repetitions + 1), "hopkins": results}
    )


def pca_and_tendency(ids: pd.DataFrame, scaled: dict) -> dict:
    x = scaled["x_standard"]
    pca = PCA().fit(x)
    scores = pca.transform(x)
    n_pc80 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.80) + 1)
    loadings_matrix = pca.components_.T * np.sqrt(pca.explained_variance_)

    rng = np.random.default_rng(SEED + 1)
    parallel_eigenvalues = np.empty((PARALLEL_REPETITIONS, len(CAPACITY)))
    for iteration in range(PARALLEL_REPETITIONS):
        reference = StandardScaler().fit_transform(rng.normal(size=x.shape))
        parallel_eigenvalues[iteration] = PCA().fit(reference).explained_variance_
    parallel_95 = np.quantile(parallel_eigenvalues, 0.95, axis=0)
    parallel_mean = parallel_eigenvalues.mean(axis=0)

    explained = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, 7)],
            "eigenvalue": pca.explained_variance_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
            "kaiser_eigenvalue_gt_1": pca.explained_variance_ > 1,
            "parallel_mean_eigenvalue": parallel_mean,
            "parallel_95pct_eigenvalue": parallel_95,
            "exceeds_parallel_95pct": pca.explained_variance_ > parallel_95,
            "retained_for_pca_clustering_80pct": np.arange(1, 7) <= n_pc80,
        }
    )
    loadings = pd.DataFrame(
        loadings_matrix, index=CAPACITY, columns=explained.component
    )
    loadings.index.name = "variable"
    communalities = pd.DataFrame(
        {
            "variable": CAPACITY,
            f"communality_first_{n_pc80}_pcs": np.sum(
                loadings_matrix[:, :n_pc80] ** 2, axis=1
            ),
        }
    )
    score_df = ids.copy()
    for i in range(6):
        score_df[f"PC{i + 1}"] = scores[:, i]
    with pd.ExcelWriter(
        TABLE_DIR / "table_03_pca_eigenvalues_explained_variance.xlsx",
        engine="openpyxl",
    ) as writer:
        explained.to_excel(writer, sheet_name="explained_variance", index=False)
        pd.DataFrame(parallel_eigenvalues, columns=explained.component).to_excel(
            writer, sheet_name="parallel_simulations", index=False
        )
    with pd.ExcelWriter(
        TABLE_DIR / "table_04_pca_loadings.xlsx", engine="openpyxl"
    ) as writer:
        loadings.reset_index().to_excel(writer, sheet_name="loadings", index=False)
        communalities.to_excel(writer, sheet_name="communalities", index=False)
        score_df.to_excel(writer, sheet_name="province_scores", index=False)
    score_df.to_csv(
        PCA_DIR / "province_pc_scores.csv", index=False, encoding="utf-8-sig"
    )
    with (MODEL_DIR / "pca_model.pkl").open("wb") as handle:
        pickle.dump(pca, handle)

    hopkins = hopkins_repeated(x)
    hopkins_summary = {
        "repetitions": len(hopkins),
        "sample_fraction_per_repetition": 0.20,
        "mean": float(hopkins.hopkins.mean()),
        "median": float(hopkins.hopkins.median()),
        "empirical_interval_95_lower": float(hopkins.hopkins.quantile(0.025)),
        "empirical_interval_95_upper": float(hopkins.hopkins.quantile(0.975)),
        "interpretation": "Values above 0.5 indicate departure from spatial randomness, but do not alone establish discrete clusters.",
    }
    hopkins.to_csv(DIAGNOSTIC_DIR / "hopkins_repetitions.csv", index=False)
    (DIAGNOSTIC_DIR / "cluster_tendency.txt").write_text(
        "Cluster tendency diagnostics (capacity variables only)\n"
        f"Hopkins repetitions: {len(hopkins)}\n"
        f"Mean Hopkins: {hopkins_summary['mean']:.4f}\n"
        f"Median Hopkins: {hopkins_summary['median']:.4f}\n"
        f"95% empirical interval: [{hopkins_summary['empirical_interval_95_lower']:.4f}, {hopkins_summary['empirical_interval_95_upper']:.4f}]\n"
        "Interpretation must be combined with PCA scatter, Ward distances, dendrogram, internal validation, and stability.\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    components = np.arange(1, 7)
    ax.bar(
        components,
        pca.explained_variance_ratio_ * 100,
        color="#457B9D",
        label="Observed variance",
    )
    ax.plot(
        components,
        np.cumsum(pca.explained_variance_ratio_) * 100,
        marker="o",
        color="#C44536",
        label="Cumulative",
    )
    ax.axhline(80, color="#555555", linestyle="--", linewidth=1, label="80%")
    ax.set(
        xticks=components,
        xlabel="Principal component",
        ylabel="Explained variance (%)",
        title="Governance Capacity PCA Scree Plot",
        ylim=(0, 105),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "figure_03_pca_scree_plot.png")

    fig, ax = plt.subplots(figsize=(9, 6.4))
    ax.scatter(scores[:, 0], scores[:, 1], s=38, color="#2A9D8F", alpha=0.85)
    for i, name in enumerate(ids.province_name_en):
        ax.annotate(
            name,
            (scores[i, 0], scores[i, 1]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6.3,
        )
    ax.axhline(0, color="#BBBBBB", linewidth=0.7)
    ax.axvline(0, color="#BBBBBB", linewidth=0.7)
    ax.set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
        title="Province Map in Capacity PCA Space",
    )
    fig.tight_layout()
    save_figure(fig, "figure_04_pca_province_map.png")

    fig, ax = plt.subplots(figsize=(7, 7))
    circle = plt.Circle((0, 0), 1, fill=False, color="#888888", linestyle="--")
    ax.add_patch(circle)
    for i, variable in enumerate(CAPACITY):
        ax.arrow(
            0,
            0,
            loadings_matrix[i, 0],
            loadings_matrix[i, 1],
            color="#C44536",
            width=0.008,
            head_width=0.05,
            length_includes_head=True,
        )
        ax.text(
            loadings_matrix[i, 0] * 1.10,
            loadings_matrix[i, 1] * 1.10,
            CAPACITY_LABELS[variable],
            fontsize=7.5,
            ha="center",
        )
    ax.set(
        xlim=(-1.2, 1.2),
        ylim=(-1.2, 1.2),
        aspect="equal",
        xlabel="PC1 loading",
        ylabel="PC2 loading",
        title="PCA Loading Correlation Circle",
    )
    ax.axhline(0, color="#BBBBBB", linewidth=0.7)
    ax.axvline(0, color="#BBBBBB", linewidth=0.7)
    fig.tight_layout()
    save_figure(fig, "pca_loading_correlation_circle.png")

    fig, ax = plt.subplots(figsize=(9, 6.8))
    ax.scatter(scores[:, 0], scores[:, 1], s=28, color="#777777", alpha=0.65)
    for i, name in enumerate(ids.province_name_en):
        ax.annotate(
            name,
            (scores[i, 0], scores[i, 1]),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=5.8,
        )
    scale = max(np.ptp(scores[:, 0]), np.ptp(scores[:, 1])) * 0.33
    for i, variable in enumerate(CAPACITY):
        ax.arrow(
            0,
            0,
            loadings_matrix[i, 0] * scale,
            loadings_matrix[i, 1] * scale,
            color="#C44536",
            width=0.012,
            head_width=0.10,
            length_includes_head=True,
        )
        ax.text(
            loadings_matrix[i, 0] * scale * 1.08,
            loadings_matrix[i, 1] * scale * 1.08,
            CAPACITY_LABELS[variable],
            fontsize=7,
        )
    ax.set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
        title="Capacity PCA Biplot",
    )
    fig.tight_layout()
    save_figure(fig, "pca_biplot.png")
    return {
        "pca": pca,
        "scores": scores,
        "score_df": score_df,
        "loadings": loadings,
        "explained": explained,
        "n_pc80": n_pc80,
        "hopkins": hopkins,
        "hopkins_summary": hopkins_summary,
    }


def canonicalize(labels: np.ndarray, pc1: np.ndarray) -> np.ndarray:
    ordering = sorted(
        np.unique(labels), key=lambda label: float(pc1[labels == label].mean())
    )
    mapping = {old: new for new, old in enumerate(ordering, start=1)}
    return np.array([mapping[label] for label in labels], dtype=int)


def align_labels(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    ref_values, cand_values = np.unique(reference), np.unique(candidate)
    contingency = np.zeros((len(ref_values), len(cand_values)), dtype=int)
    for i, ref in enumerate(ref_values):
        for j, cand in enumerate(cand_values):
            contingency[i, j] = np.sum((reference == ref) & (candidate == cand))
    rows, cols = linear_sum_assignment(-contingency)
    mapping = {cand_values[col]: ref_values[row] for row, col in zip(rows, cols)}
    return np.array([mapping.get(value, value) for value in candidate])


def pam(
    x: np.ndarray, k: int, seed: int, n_init: int = 100
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    distance = squareform(pdist(x))
    n = len(x)
    best_cost, best_medoids = np.inf, None
    for _ in range(n_init):
        medoids = np.sort(rng.choice(n, k, replace=False))
        cost = distance[:, medoids].min(axis=1).sum()
        while True:
            candidate_cost, candidate_medoids = cost, medoids
            nonmedoids = np.setdiff1d(np.arange(n), medoids)
            for position in range(k):
                for replacement in nonmedoids:
                    trial = medoids.copy()
                    trial[position] = replacement
                    trial = np.sort(trial)
                    trial_cost = distance[:, trial].min(axis=1).sum()
                    if trial_cost < candidate_cost - 1e-10:
                        candidate_cost, candidate_medoids = trial_cost, trial
            if candidate_cost >= cost - 1e-10:
                break
            medoids, cost = candidate_medoids, candidate_cost
        if cost < best_cost:
            best_cost, best_medoids = cost, medoids.copy()
    return np.argmin(distance[:, best_medoids], axis=1), best_medoids, float(best_cost)


def dispersion(x: np.ndarray, labels: np.ndarray) -> float:
    total = 0.0
    for label in np.unique(labels):
        group = x[labels == label]
        total += ((group - group.mean(axis=0)) ** 2).sum()
    return max(float(total), np.finfo(float).tiny)


def calculate_gap(x: np.ndarray, candidates: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 10)
    minima, maxima = x.min(axis=0), x.max(axis=0)
    rows = []
    for k in candidates:
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
        log_observed = math.log(dispersion(x, labels))
        reference_logs = np.empty(GAP_REPETITIONS)
        for iteration in range(GAP_REPETITIONS):
            reference = rng.uniform(minima, maxima, size=x.shape)
            reference_labels = AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(reference)
            reference_logs[iteration] = math.log(
                dispersion(reference, reference_labels)
            )
        rows.append(
            {
                "k": k,
                "gap_statistic": reference_logs.mean() - log_observed,
                "gap_standard_error": reference_logs.std(ddof=1)
                * math.sqrt(1 + 1 / GAP_REPETITIONS),
                "reference_simulations": GAP_REPETITIONS,
            }
        )
    result = pd.DataFrame(rows)
    selected = candidates[-1]
    for i in range(len(result) - 1):
        if (
            result.loc[i, "gap_statistic"]
            >= result.loc[i + 1, "gap_statistic"]
            - result.loc[i + 1, "gap_standard_error"]
        ):
            selected = int(result.loc[i, "k"])
            break
    result["gap_one_standard_error_rule"] = result.k.eq(selected)
    return result


def bootstrap_stability(
    x_raw: pd.DataFrame,
    baseline_by_k: dict[int, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED + 20)
    n = len(x_raw)
    detail_rows = []
    membership_rows = []
    for k, baseline in baseline_by_k.items():
        original_sets = {
            cluster: set(np.where(baseline == cluster)[0])
            for cluster in np.unique(baseline)
        }
        observed = np.zeros(n, dtype=int)
        recovered = np.zeros(n, dtype=int)
        for iteration in range(BOOTSTRAP_REPETITIONS):
            sample = rng.integers(0, n, size=n)
            x_boot = StandardScaler().fit_transform(x_raw.iloc[sample])
            boot_labels = AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(x_boot)
            sampled_universe = set(sample.tolist())
            boot_sets = {
                label: set(sample[boot_labels == label].tolist())
                for label in np.unique(boot_labels)
            }
            for cluster, original_set in original_sets.items():
                target = original_set & sampled_universe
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
                matched_set = boot_sets[best_label]
                for province in target:
                    observed[province] += 1
                    recovered[province] += province in matched_set
                detail_rows.append(
                    {
                        "k": k,
                        "iteration": iteration + 1,
                        "original_cluster": int(cluster),
                        "jaccard": best_jaccard,
                        "dissolved": best_jaccard < 0.50,
                        "recovered_cluster": best_jaccard >= 0.75,
                    }
                )
        for province in range(n):
            membership_rows.append(
                {
                    "k": k,
                    "row_index": province,
                    "bootstrap_observations": observed[province],
                    "bootstrap_membership_recovery": (
                        recovered[province] / observed[province]
                        if observed[province]
                        else np.nan
                    ),
                }
            )
    detail = pd.DataFrame(detail_rows)
    summary = (
        detail.groupby(["k", "original_cluster"])
        .agg(
            iterations=("jaccard", "count"),
            jaccard_mean=("jaccard", "mean"),
            jaccard_median=("jaccard", "median"),
            jaccard_p05=("jaccard", lambda s: s.quantile(0.05)),
            jaccard_p95=("jaccard", lambda s: s.quantile(0.95)),
            dissolution_frequency=("dissolved", "mean"),
            cluster_recovery_frequency=("recovered_cluster", "mean"),
        )
        .reset_index()
    )
    return detail, summary, pd.DataFrame(membership_rows)


def leave_one_province_out(
    ids: pd.DataFrame,
    x_raw: pd.DataFrame,
    baseline_by_k: dict[int, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(x_raw)
    impact_rows, province_rows = [], []
    for k, baseline in baseline_by_k.items():
        observed = np.zeros(n, dtype=int)
        consistent = np.zeros(n, dtype=int)
        for omitted in range(n):
            keep = np.arange(n) != omitted
            x_remaining = StandardScaler().fit_transform(x_raw.iloc[keep])
            candidate = AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(x_remaining)
            reference = baseline[keep]
            aligned = align_labels(reference, candidate)
            kept_indices = np.where(keep)[0]
            observed[kept_indices] += 1
            consistent[kept_indices] += aligned == reference
            ari = adjusted_rand_score(reference, candidate)
            impact_rows.append(
                {
                    "k": k,
                    "omitted_province_id": ids.loc[omitted, "province_id"],
                    "omitted_province": ids.loc[omitted, "province_name_en"],
                    "adjusted_rand_index": ari,
                    "normalized_mutual_information": normalized_mutual_info_score(
                        reference, candidate
                    ),
                    "remaining_reassignment_rate": np.mean(aligned != reference),
                    "influential_removal_flag_ari_lt_0_75": ari < 0.75,
                }
            )
        for i in range(n):
            province_rows.append(
                {
                    "k": k,
                    "row_index": i,
                    "province_id": ids.loc[i, "province_id"],
                    "province_name_en": ids.loc[i, "province_name_en"],
                    "runs_observed": observed[i],
                    "lopo_assignment_consistency": consistent[i] / observed[i],
                    "lopo_reassignment_frequency": 1 - consistent[i] / observed[i],
                }
            )
    impact = pd.DataFrame(impact_rows)
    summary = (
        impact.groupby("k")
        .agg(
            lopo_ari_mean=("adjusted_rand_index", "mean"),
            lopo_ari_median=("adjusted_rand_index", "median"),
            lopo_ari_min=("adjusted_rand_index", "min"),
            lopo_nmi_mean=("normalized_mutual_information", "mean"),
            mean_reassignment_rate=("remaining_reassignment_rate", "mean"),
            influential_removals=("influential_removal_flag_ari_lt_0_75", "sum"),
        )
        .reset_index()
    )
    return impact, summary, pd.DataFrame(province_rows)


def hard_clustering_and_stability(
    ids: pd.DataFrame,
    x_capacity: pd.DataFrame,
    scaled: dict,
    pca_result: dict,
) -> dict:
    x = scaled["x_standard"]
    pc1 = pca_result["scores"][:, 0]
    candidates = [2, 3, 4, 5]
    gap = calculate_gap(x, candidates)
    assignments: dict[int, dict] = {}
    metric_rows = []
    for k in candidates:
        ward = canonicalize(
            AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x), pc1
        )
        kmeans = canonicalize(
            KMeans(n_clusters=k, n_init=500, random_state=SEED + k).fit_predict(x), pc1
        )
        pam_raw, medoids, pam_cost = pam(x, k, SEED + 100 + k)
        pam_labels = canonicalize(pam_raw, pc1)
        sizes = pd.Series(ward).value_counts().sort_index()
        assignments[k] = {
            "ward": ward,
            "kmeans": kmeans,
            "pam": pam_labels,
            "medoids": medoids,
        }
        metric_rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(x, ward),
                "calinski_harabasz": calinski_harabasz_score(x, ward),
                "davies_bouldin": davies_bouldin_score(x, ward),
                "ward_kmeans_ari": adjusted_rand_score(ward, kmeans),
                "ward_kmeans_nmi": normalized_mutual_info_score(ward, kmeans),
                "ward_pam_ari": adjusted_rand_score(ward, pam_labels),
                "ward_pam_nmi": normalized_mutual_info_score(ward, pam_labels),
                "pam_total_dissimilarity": pam_cost,
                "cluster_sizes": "; ".join(f"C{i}={n}" for i, n in sizes.items()),
                "smallest_cluster": int(sizes.min()),
                "largest_to_smallest_size_ratio": float(sizes.max() / sizes.min()),
                "singleton_present": bool(sizes.min() == 1),
            }
        )
    metrics = pd.DataFrame(metric_rows).merge(gap, on="k", validate="one_to_one")
    baseline_by_k = {k: assignments[k]["ward"] for k in candidates}
    boot_detail, boot_summary, boot_membership = bootstrap_stability(
        x_capacity, baseline_by_k
    )
    lopo_impact, lopo_summary, lopo_province = leave_one_province_out(
        ids, x_capacity, baseline_by_k
    )
    boot_k = (
        boot_summary.groupby("k")
        .agg(
            bootstrap_cluster_median=("jaccard_median", "median"),
            bootstrap_weakest_cluster_median=("jaccard_median", "min"),
            bootstrap_mean_recovery=("cluster_recovery_frequency", "mean"),
            bootstrap_mean_dissolution=("dissolution_frequency", "mean"),
        )
        .reset_index()
    )
    decision = metrics.merge(boot_k, on="k").merge(lopo_summary, on="k")
    rank_specs = {
        "silhouette": False,
        "calinski_harabasz": False,
        "davies_bouldin": True,
        "gap_statistic": False,
        "ward_kmeans_ari": False,
        "ward_pam_ari": False,
        "bootstrap_weakest_cluster_median": False,
        "lopo_ari_median": False,
        "largest_to_smallest_size_ratio": True,
    }
    rank_columns = []
    for metric, ascending in rank_specs.items():
        rank_column = f"rank_{metric}"
        decision[rank_column] = decision[metric].rank(
            ascending=ascending, method="average"
        )
        rank_columns.append(rank_column)
    decision["selection_rank_sum"] = decision[rank_columns].sum(axis=1)
    decision["eligible_no_small_cluster"] = decision.smallest_cluster.ge(3)
    eligible = decision[decision.eligible_no_small_cluster]
    if eligible.empty:
        eligible = decision
    selected_k = int(eligible.sort_values(["selection_rank_sum", "k"]).iloc[0].k)
    selected = decision.loc[decision.k == selected_k].iloc[0]
    cross_ari = min(selected.ward_kmeans_ari, selected.ward_pam_ari)
    hopkins_mean = pca_result["hopkins_summary"]["mean"]
    balanced = selected.smallest_cluster >= 3 and not selected.singleton_present
    if (
        selected.silhouette >= 0.35
        and cross_ari >= 0.75
        and selected.bootstrap_weakest_cluster_median >= 0.80
        and selected.lopo_ari_median >= 0.80
        and hopkins_mean >= 0.60
        and balanced
    ):
        quality = "STRONG"
    elif (
        selected.silhouette >= 0.25
        and cross_ari >= 0.60
        and selected.bootstrap_weakest_cluster_median >= 0.70
        and selected.lopo_ari_median >= 0.70
        and hopkins_mean >= 0.55
        and balanced
    ):
        quality = "MODERATE"
    else:
        quality = "WEAK"

    labels = assignments[selected_k]["ward"]
    robust_labels = canonicalize(
        AgglomerativeClustering(n_clusters=selected_k, linkage="ward").fit_predict(
            scaled["x_robust"]
        ),
        pc1,
    )
    pca_labels = canonicalize(
        AgglomerativeClustering(n_clusters=selected_k, linkage="ward").fit_predict(
            pca_result["scores"][:, : pca_result["n_pc80"]]
        ),
        pc1,
    )
    robustness_rows = [
        {
            "comparison": "Ward StandardScaler vs K-means StandardScaler",
            "ARI": adjusted_rand_score(labels, assignments[selected_k]["kmeans"]),
            "NMI": normalized_mutual_info_score(
                labels, assignments[selected_k]["kmeans"]
            ),
        },
        {
            "comparison": "Ward StandardScaler vs PAM StandardScaler",
            "ARI": adjusted_rand_score(labels, assignments[selected_k]["pam"]),
            "NMI": normalized_mutual_info_score(labels, assignments[selected_k]["pam"]),
        },
        {
            "comparison": "Ward StandardScaler vs Ward RobustScaler",
            "ARI": adjusted_rand_score(labels, robust_labels),
            "NMI": normalized_mutual_info_score(labels, robust_labels),
        },
        {
            "comparison": f"Ward original six features vs Ward first {pca_result['n_pc80']} PCs",
            "ARI": adjusted_rand_score(labels, pca_labels),
            "NMI": normalized_mutual_info_score(labels, pca_labels),
        },
    ]
    robustness = pd.DataFrame(robustness_rows)
    boot_selected = boot_membership[boot_membership.k == selected_k].copy()
    lopo_selected = lopo_province[lopo_province.k == selected_k].copy()
    province_stability = ids.copy()
    province_stability["baseline_cluster"] = labels
    province_stability = province_stability.merge(
        boot_selected[
            ["row_index", "bootstrap_observations", "bootstrap_membership_recovery"]
        ],
        left_index=True,
        right_on="row_index",
        validate="one_to_one",
    ).drop(columns="row_index")
    province_stability = province_stability.merge(
        lopo_selected[
            [
                "province_id",
                "lopo_assignment_consistency",
                "lopo_reassignment_frequency",
            ]
        ],
        on="province_id",
        validate="one_to_one",
    )
    deterministic_assignments = [
        assignments[selected_k]["kmeans"],
        assignments[selected_k]["pam"],
        robust_labels,
        pca_labels,
    ]
    deterministic_consistency = np.zeros(len(ids))
    for candidate in deterministic_assignments:
        aligned = align_labels(labels, candidate)
        deterministic_consistency += aligned == labels
    province_stability["deterministic_robustness_consistency"] = (
        deterministic_consistency / len(deterministic_assignments)
    )
    province_stability["combined_stability"] = province_stability[
        [
            "bootstrap_membership_recovery",
            "lopo_assignment_consistency",
            "deterministic_robustness_consistency",
        ]
    ].mean(axis=1)
    province_stability["stability_class"] = pd.cut(
        province_stability.combined_stability,
        bins=[-np.inf, 0.65, 0.85, np.inf],
        labels=["UNSTABLE_BOUNDARY", "MODERATE_BOUNDARY", "STABLE_CORE"],
        right=False,
    )

    decision["selected"] = decision.k.eq(selected_k)
    decision["hard_cluster_quality"] = np.where(decision.selected, quality, "")
    assignment = ids.copy()
    assignment["ward_cluster"] = labels
    assignment["kmeans_cluster"] = assignments[selected_k]["kmeans"]
    assignment["pam_cluster"] = assignments[selected_k]["pam"]
    assignment["robust_scaler_cluster"] = robust_labels
    assignment["pca_retained_cluster"] = pca_labels
    assignment = assignment.merge(
        province_stability[["province_id", "combined_stability", "stability_class"]],
        on="province_id",
        validate="one_to_one",
    )

    with pd.ExcelWriter(
        TABLE_DIR / "table_05_hard_clustering_validation_metrics.xlsx",
        engine="openpyxl",
    ) as writer:
        metrics.to_excel(writer, sheet_name="internal_metrics", index=False)
        decision.to_excel(writer, sheet_name="capacity_only_selection", index=False)
    robustness.to_excel(
        TABLE_DIR / "table_06_cross_algorithm_scaling_stability.xlsx", index=False
    )
    with pd.ExcelWriter(
        TABLE_DIR / "table_07_bootstrap_lopo_stability.xlsx", engine="openpyxl"
    ) as writer:
        boot_summary.to_excel(
            writer, sheet_name="bootstrap_cluster_summary", index=False
        )
        lopo_summary.to_excel(writer, sheet_name="lopo_summary", index=False)
        lopo_impact.to_excel(writer, sheet_name="lopo_removal_impact", index=False)
        province_stability.to_excel(
            writer, sheet_name="province_stability", index=False
        )
    boot_detail.to_csv(STABILITY_DIR / "bootstrap_iteration_detail.csv", index=False)
    lopo_impact.to_excel(
        TABLE_DIR / "leave_one_province_out_stability.xlsx", index=False
    )
    with pd.ExcelWriter(
        TABLE_DIR / "bootstrap_cluster_stability.xlsx", engine="openpyxl"
    ) as writer:
        boot_summary.to_excel(writer, sheet_name="cluster_summary", index=False)
        boot_detail.to_excel(writer, sheet_name="iteration_detail", index=False)
    assignment.to_csv(
        CLUSTER_DIR / "hard_cluster_assignments.csv", index=False, encoding="utf-8-sig"
    )

    frozen_text = f"""# Frozen Hard-Cluster Candidate Decision

Frozen at: {dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()}

- Selected k: {selected_k}
- Hard-cluster quality: {quality}
- Selection data: six capacity variables only
- SIPAS accessed during selection: No
- Selection rule: minimum equal-weight rank sum across internal validation, cross-algorithm agreement, bootstrap stability, leave-one-out stability, and cluster-size balance; candidate clusters smaller than three were ineligible when alternatives existed.
- Silhouette: {selected.silhouette:.4f}
- Calinski-Harabasz: {selected.calinski_harabasz:.4f}
- Davies-Bouldin: {selected.davies_bouldin:.4f}
- Gap statistic: {selected.gap_statistic:.4f}
- Ward/K-means ARI: {selected.ward_kmeans_ari:.4f}
- Ward/PAM ARI: {selected.ward_pam_ari:.4f}
- Weakest-cluster median bootstrap Jaccard: {selected.bootstrap_weakest_cluster_median:.4f}
- Median leave-one-province-out ARI: {selected.lopo_ari_median:.4f}
- Hopkins mean: {hopkins_mean:.4f}
- Smallest cluster: {int(selected.smallest_cluster)}

No outcome information or policy narrative entered this decision.
"""
    (CLUSTER_DIR / "FROZEN_CLUSTER_DECISION.md").write_text(
        frozen_text, encoding="utf-8"
    )

    z = linkage(x, method="ward", metric="euclidean")
    np.save(CLUSTER_DIR / "ward_linkage.npy", z)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    dendrogram(
        z,
        labels=ids.province_name_en.tolist(),
        leaf_rotation=90,
        leaf_font_size=7,
        ax=ax,
    )
    ax.set(
        title="Ward Dendrogram of Governance Capacity", ylabel="Ward linkage distance"
    )
    fig.tight_layout()
    save_figure(fig, "figure_05_ward_dendrogram.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    plot_specs = [
        ("silhouette", "Silhouette", True),
        ("calinski_harabasz", "Calinski-Harabasz", True),
        ("davies_bouldin", "Davies-Bouldin", False),
        ("gap_statistic", "Gap statistic", True),
    ]
    for ax, (column, title, higher_better) in zip(axes.flat, plot_specs):
        ax.plot(decision.k, decision[column], marker="o", color="#1D3557")
        ax.scatter(
            [selected_k],
            [selected[column]],
            color="#C44536",
            s=55,
            zorder=3,
            label=f"Selected k={selected_k}",
        )
        ax.set(
            xticks=candidates,
            xlabel="k",
            ylabel=title,
            title=f"{title} ({'higher' if higher_better else 'lower'} is better)",
        )
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_figure(fig, "figure_06_clustering_validation_across_k.png")

    silhouette_values = silhouette_samples(x, labels)
    fig, ax = plt.subplots(figsize=(7.4, 5.7))
    y_lower = 10
    colors = sns.color_palette("Set2", selected_k)
    for cluster in range(1, selected_k + 1):
        values = np.sort(silhouette_values[labels == cluster])
        y_upper = y_lower + len(values)
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            values,
            color=colors[cluster - 1],
            alpha=0.85,
        )
        ax.text(-0.05, y_lower + len(values) / 2, f"C{cluster}")
        y_lower = y_upper + 8
    ax.axvline(
        silhouette_values.mean(),
        color="#C44536",
        linestyle="--",
        label=f"Mean={silhouette_values.mean():.3f}",
    )
    ax.set(
        xlabel="Silhouette coefficient",
        yticks=[],
        title=f"Ward k={selected_k} Silhouette Plot",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "selected_solution_silhouette_plot.png")

    fig, ax = plt.subplots(figsize=(8.3, 7.8))
    stability_plot = province_stability.sort_values("combined_stability")
    palette = {
        "STABLE_CORE": "#2A9D8F",
        "MODERATE_BOUNDARY": "#E9C46A",
        "UNSTABLE_BOUNDARY": "#E76F51",
    }
    ax.barh(
        stability_plot.province_name_en,
        stability_plot.combined_stability,
        color=[palette[str(v)] for v in stability_plot.stability_class],
    )
    ax.axvline(0.65, color="#777777", linestyle="--", linewidth=1)
    ax.axvline(0.85, color="#777777", linestyle="--", linewidth=1)
    ax.set(
        xlim=(0, 1),
        xlabel="Combined capacity-structure stability",
        ylabel="",
        title="Province Assignment Stability",
    )
    ax.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout()
    save_figure(fig, "figure_10_assignment_stability.png")
    return {
        "selected_k": selected_k,
        "quality": quality,
        "labels": labels,
        "assignments": assignments,
        "metrics": metrics,
        "decision": decision,
        "selected_metrics": selected,
        "robustness": robustness,
        "province_stability": province_stability,
        "assignment": assignment,
        "bootstrap_summary": boot_summary,
        "lopo_summary": lopo_summary,
        "lopo_impact": lopo_impact,
    }


def fuzzy_cmeans(
    x: np.ndarray,
    c: int,
    m: float,
    seed: int,
    max_iter: int = 1000,
    tolerance: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    rng = np.random.default_rng(seed)
    membership = rng.random((len(x), c))
    membership /= membership.sum(axis=1, keepdims=True)
    for iteration in range(max_iter):
        previous = membership.copy()
        weights = membership**m
        centers = (weights.T @ x) / weights.sum(axis=0)[:, None]
        distances = np.maximum(cdist(x, centers), 1e-12)
        power = 2.0 / (m - 1.0)
        membership = 1.0 / np.sum(
            (distances[:, :, None] / distances[:, None, :]) ** power, axis=2
        )
        if np.max(np.abs(membership - previous)) < tolerance:
            break
    objective = float(np.sum((membership**m) * cdist(x, centers) ** 2))
    return centers, membership, objective, iteration + 1


def fuzzy_quality(
    x: np.ndarray, centers: np.ndarray, membership: np.ndarray, m: float
) -> dict:
    n = len(x)
    fpc = np.sum(membership**2) / n
    entropy = -np.sum(membership * np.log(np.maximum(membership, 1e-15))) / n
    numerator = np.sum((membership**m) * cdist(x, centers) ** 2)
    center_distances = squareform(pdist(centers))
    np.fill_diagonal(center_distances, np.inf)
    xie_beni = numerator / (n * np.min(center_distances) ** 2)
    return {
        "fuzzy_partition_coefficient": float(fpc),
        "partition_entropy": float(entropy),
        "xie_beni_index": float(xie_beni),
        "median_max_membership": float(np.median(membership.max(axis=1))),
        "mixed_membership_share_max_lt_0_60": float(
            np.mean(membership.max(axis=1) < 0.60)
        ),
    }


def run_best_fuzzy(
    x: np.ndarray, c: int, m: float, seed_offset: int, starts: int = 50
) -> dict:
    runs = [
        fuzzy_cmeans(x, c, m, SEED + seed_offset + start) for start in range(starts)
    ]
    best = min(runs, key=lambda result: result[2])
    centers, membership, objective, iterations = best
    best_labels = np.argmax(membership, axis=1)
    initialization_ari = [
        adjusted_rand_score(best_labels, np.argmax(run[1], axis=1)) for run in runs
    ]
    quality = fuzzy_quality(x, centers, membership, m)
    quality.update(
        {
            "c": c,
            "m": m,
            "objective": objective,
            "iterations": iterations,
            "median_initialization_ari": float(np.median(initialization_ari)),
            "minimum_initialization_ari": float(np.min(initialization_ari)),
        }
    )
    return {"centers": centers, "membership": membership, "quality": quality}


def fuzzy_fallback(
    ids: pd.DataFrame, scaled: dict, pca_result: dict, hard_result: dict
) -> dict:
    unstable_share = float(
        np.mean(
            hard_result["province_stability"].stability_class.astype(str)
            == "UNSTABLE_BOUNDARY"
        )
    )
    triggered = hard_result["quality"] == "WEAK" or unstable_share >= 0.20
    if not triggered:
        result = {
            "triggered": False,
            "adequate": False,
            "reason": f"Hard structure was {hard_result['quality']} and unstable-boundary share was {unstable_share:.1%}.",
        }
        (FUZZY_DIR / "fuzzy_fallback_status.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    x = scaled["x_standard"]
    candidates = []
    candidate_runs = {}
    for c in [2, 3, 4]:
        result = run_best_fuzzy(x, c, 2.0, 1000 * c)
        candidates.append(result["quality"])
        candidate_runs[c] = result
    metrics = pd.DataFrame(candidates)
    rank_specs = {
        "fuzzy_partition_coefficient": False,
        "partition_entropy": True,
        "xie_beni_index": True,
        "median_initialization_ari": False,
        "median_max_membership": False,
    }
    ranks = []
    for metric, ascending in rank_specs.items():
        column = f"rank_{metric}"
        metrics[column] = metrics[metric].rank(ascending=ascending)
        ranks.append(column)
    metrics["selection_rank_sum"] = metrics[ranks].sum(axis=1)
    selected_c = int(metrics.sort_values(["selection_rank_sum", "c"]).iloc[0].c)
    selected = candidate_runs[selected_c]

    sensitivity_rows = []
    baseline_labels = np.argmax(selected["membership"], axis=1)
    for m in [1.5, 2.0, 2.5]:
        result = run_best_fuzzy(x, selected_c, m, 10000 + int(m * 100))
        sensitivity_rows.append(
            {
                "scaling": "StandardScaler",
                "m": m,
                "ARI_vs_standard_m2": adjusted_rand_score(
                    baseline_labels, np.argmax(result["membership"], axis=1)
                ),
                **result["quality"],
            }
        )
    robust_result = run_best_fuzzy(scaled["x_robust"], selected_c, 2.0, 20000)
    sensitivity_rows.append(
        {
            "scaling": "RobustScaler",
            "m": 2.0,
            "ARI_vs_standard_m2": adjusted_rand_score(
                baseline_labels, np.argmax(robust_result["membership"], axis=1)
            ),
            **robust_result["quality"],
        }
    )
    sensitivity = pd.DataFrame(sensitivity_rows)
    selected_quality = selected["quality"]
    adequate = bool(
        selected_quality["fuzzy_partition_coefficient"] >= 0.55
        and selected_quality["median_max_membership"] >= 0.60
        and selected_quality["median_initialization_ari"] >= 0.70
        and sensitivity.ARI_vs_standard_m2.median() >= 0.70
    )

    centers = selected["centers"]
    membership = selected["membership"]
    center_pc1 = centers @ pca_result["pca"].components_[0]
    order = np.argsort(center_pc1)
    centers = centers[order]
    membership = membership[:, order]
    membership_df = ids.copy()
    for profile in range(selected_c):
        membership_df[f"profile_{profile + 1}_membership"] = membership[:, profile]
    membership_df["maximum_membership"] = membership.max(axis=1)
    membership_df["membership_class"] = pd.cut(
        membership_df.maximum_membership,
        bins=[-np.inf, 0.55, 0.70, np.inf],
        labels=["MIXED_PROFILE", "BOUNDARY_PROFILE", "CLEAR_MEMBERSHIP"],
        right=False,
    )
    center_df = pd.DataFrame(centers, columns=CAPACITY)
    center_df.insert(0, "profile", [f"Profile {i}" for i in range(1, selected_c + 1)])
    with pd.ExcelWriter(
        FUZZY_DIR / "fuzzy_cmeans_results.xlsx", engine="openpyxl"
    ) as writer:
        metrics.to_excel(writer, sheet_name="candidate_c_metrics", index=False)
        sensitivity.to_excel(writer, sheet_name="m_scaling_sensitivity", index=False)
        membership_df.to_excel(writer, sheet_name="province_membership", index=False)
        center_df.to_excel(writer, sheet_name="standardized_centers", index=False)
    result = {
        "triggered": True,
        "adequate": adequate,
        "selected_c": selected_c,
        "membership": membership,
        "membership_df": membership_df,
        "centers": centers,
        "candidate_metrics": metrics,
        "sensitivity": sensitivity,
        "selected_quality": selected_quality,
        "reason": (
            "Fuzzy evidence met predefined adequacy checks."
            if adequate
            else "Fuzzy evidence failed at least one predefined adequacy check."
        ),
    }
    (FUZZY_DIR / "fuzzy_fallback_status.json").write_text(
        json.dumps(
            {
                "triggered": True,
                "adequate": adequate,
                "selected_c": selected_c,
                "selected_quality": selected_quality,
                "median_sensitivity_ari": float(
                    sensitivity.ARI_vs_standard_m2.median()
                ),
                "reason": result["reason"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def descriptive_profile_name(values: np.ndarray) -> str:
    enabling = float(np.mean(values[:2]))
    administrative = float(np.mean(values[2:]))
    if np.all(values >= 0.15):
        return "Broad-Based Capacity Relative Profile"
    if np.all(values <= -0.15):
        return "Capacity-Constrained Relative Profile"
    if enabling >= 0.50 and administrative >= 0.50:
        return "Broad-Based Capacity"
    if enabling <= -0.50 and administrative <= -0.50:
        return "Capacity-Constrained"
    if enabling >= 0.50 and administrative < 0.50:
        return "Enabling-Strong / Administrative-Mixed"
    if administrative >= 0.50 and enabling < 0.50:
        return "Administrative-Strong / Enabling-Moderate"
    if enabling < -0.25 and administrative >= 0:
        return "Administrative-Leaning / Enabling-Limited"
    if administrative < -0.25 and enabling >= 0:
        return "Enabling-Leaning / Administrative-Mixed"
    return "Intermediate Mixed Capacity"


def capacity_outlier_diagnostics(
    ids: pd.DataFrame, scaled: dict, pca_result: dict
) -> pd.DataFrame:
    x = scaled["x_standard"]
    robust_covariance = MinCovDet(random_state=SEED).fit(x)
    distance = robust_covariance.mahalanobis(x)
    threshold = chi2.ppf(0.975, df=x.shape[1])
    score_z = StandardScaler().fit_transform(pca_result["scores"])
    diagnostics = ids.copy()
    diagnostics["robust_mahalanobis_squared"] = distance
    diagnostics["chi_square_0_975_threshold_df6"] = threshold
    diagnostics["robust_distance_flag"] = distance > threshold
    diagnostics["maximum_absolute_standardized_pc_score"] = np.max(
        np.abs(score_z), axis=1
    )
    diagnostics["pca_extreme_flag_abs_z_gt_2_5"] = (
        diagnostics.maximum_absolute_standardized_pc_score > 2.5
    )
    diagnostics["automatic_exclusion"] = False
    diagnostics.to_excel(
        DIAGNOSTIC_DIR / "capacity_outlier_diagnostics.xlsx", index=False
    )
    return diagnostics


def freeze_final_structure(
    ids: pd.DataFrame,
    x_capacity: pd.DataFrame,
    scaled: dict,
    pca_result: dict,
    hard_result: dict,
    fuzzy_result: dict,
) -> dict:
    if hard_result["quality"] in {"STRONG", "MODERATE"} and not fuzzy_result.get(
        "triggered", False
    ):
        branch = "A"
    elif fuzzy_result.get("adequate", False):
        branch = "B"
    else:
        branch = "C"

    if branch == "A":
        framing = "TYPOLOGY"
        recommendation = "A"
        title = "From Governance Capacity to Citizen Value: A Data-Driven Typology of Provincial Governance in Vietnam"
        labels = hard_result["labels"]
        z_profiles = (
            pd.DataFrame(scaled["x_standard"], columns=CAPACITY)
            .assign(group=labels)
            .groupby("group")[CAPACITY]
            .mean()
        )
        raw_mean = x_capacity.assign(group=labels).groupby("group")[CAPACITY].mean()
        raw_median = x_capacity.assign(group=labels).groupby("group")[CAPACITY].median()
        names = {
            group: descriptive_profile_name(z_profiles.loc[group].to_numpy())
            for group in z_profiles.index
        }
        membership = hard_result["assignment"].copy()
        membership["capacity_archetype_label"] = membership.ward_cluster.map(names)
        profiles = pd.concat(
            {
                "standardized_mean": z_profiles,
                "raw_mean": raw_mean,
                "raw_median": raw_median,
            },
            axis=1,
        )
        heatmap = z_profiles
    elif branch == "B":
        framing = "PROFILES"
        recommendation = "B"
        title = "From Governance Capacity to Citizen Value: Data-Driven Governance Profiles across Vietnamese Provinces"
        membership = fuzzy_result["membership_df"].copy()
        names = {
            i + 1: descriptive_profile_name(fuzzy_result["centers"][i])
            for i in range(fuzzy_result["selected_c"])
        }
        membership["dominant_profile_visualization_only"] = (
            np.argmax(fuzzy_result["membership"], axis=1) + 1
        )
        membership["profile_label"] = (
            membership.dominant_profile_visualization_only.map(names)
        )
        weighted_raw_rows = []
        for profile in range(fuzzy_result["selected_c"]):
            weights = fuzzy_result["membership"][:, profile]
            row = {
                variable: np.average(x_capacity[variable], weights=weights)
                for variable in CAPACITY
            }
            row["profile"] = profile + 1
            weighted_raw_rows.append(row)
        weighted_raw = pd.DataFrame(weighted_raw_rows).set_index("profile")
        standardized = pd.DataFrame(
            fuzzy_result["centers"],
            columns=CAPACITY,
            index=np.arange(1, fuzzy_result["selected_c"] + 1),
        )
        profiles = pd.concat(
            {
                "standardized_center": standardized,
                "membership_weighted_raw_mean": weighted_raw,
            },
            axis=1,
        )
        heatmap = standardized
    else:
        framing = "MULTIDIMENSIONAL STRUCTURE"
        recommendation = "C"
        title = "From Governance Capacity to Citizen Value: A Multidimensional Data-Driven Analysis of Provincial Governance in Vietnam"
        membership = pca_result["score_df"].copy()
        membership["structure"] = (
            "Continuous PCA dimensions; no discrete membership retained"
        )
        profiles = pca_result["loadings"].copy()
        heatmap = pca_result["loadings"].iloc[:, : pca_result["n_pc80"]].T

    with pd.ExcelWriter(
        TABLE_DIR / "table_08_final_province_membership.xlsx", engine="openpyxl"
    ) as writer:
        membership.to_excel(writer, sheet_name="final_structure", index=False)
    with pd.ExcelWriter(
        TABLE_DIR / "table_09_capacity_profile_centroids.xlsx", engine="openpyxl"
    ) as writer:
        profiles.to_excel(writer, sheet_name="capacity_characterization")

    decision = {
        "branch": branch,
        "framing": framing,
        "paper_recommendation": recommendation,
        "recommended_title": title,
        "hard_cluster_quality": hard_result["quality"],
        "selected_hard_k": hard_result["selected_k"],
        "fuzzy_triggered": bool(fuzzy_result.get("triggered", False)),
        "fuzzy_adequate": bool(fuzzy_result.get("adequate", False)),
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
        "sipas_used_in_structure_discovery": False,
    }
    decision_text = f"""# Final Governance Structure Decision

Frozen at: {decision['frozen_at_utc']}

- Final branch: {branch}
- Empirical framing: {framing}
- Hard-cluster quality: {hard_result['quality']}
- Selected hard candidate k: {hard_result['selected_k']}
- Fuzzy fallback triggered: {decision['fuzzy_triggered']}
- Fuzzy structure adequate: {decision['fuzzy_adequate']}
- SIPAS accessed before this decision: No
- Paper recommendation: {recommendation}
- Recommended title: **{title}**

This decision used only the six governance-capacity variables. SIPAS may be unlocked only after this file exists.
"""
    final_path = REPORT_DIR / "FINAL_STRUCTURE_DECISION.md"
    final_path.write_text(decision_text, encoding="utf-8")
    (REPORT_DIR / "final_structure_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8.5, max(3.7, len(heatmap) * 0.9)))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        linewidths=0.5,
        xticklabels=[CAPACITY_LABELS[c] for c in CAPACITY],
        ax=ax,
    )
    ax.set(
        title="Governance Capacity Structure",
        xlabel="Capacity dimension",
        ylabel="Archetype/profile/component",
    )
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    save_figure(fig, "figure_07_governance_profile_heatmap.png")

    scores = pca_result["scores"]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    if branch == "A":
        labels = hard_result["labels"]
        colors = sns.color_palette("Set2", len(np.unique(labels)))
        for group in np.unique(labels):
            mask = labels == group
            ax.scatter(
                scores[mask, 0],
                scores[mask, 1],
                s=55,
                color=colors[group - 1],
                label=f"C{group}",
            )
            ax.scatter(
                scores[mask, 0].mean(),
                scores[mask, 1].mean(),
                marker="X",
                s=150,
                color=colors[group - 1],
                edgecolor="black",
            )
    elif branch == "B":
        dominant = np.argmax(fuzzy_result["membership"], axis=1)
        confidence = fuzzy_result["membership"].max(axis=1)
        colors = sns.color_palette("Set2", fuzzy_result["selected_c"])
        for group in range(fuzzy_result["selected_c"]):
            mask = dominant == group
            ax.scatter(
                scores[mask, 0],
                scores[mask, 1],
                s=25 + confidence[mask] * 55,
                alpha=0.35 + confidence[mask] * 0.60,
                color=colors[group],
                label=f"P{group + 1}",
            )
    else:
        ax.scatter(
            scores[:, 0],
            scores[:, 1],
            s=45,
            color="#2A9D8F",
            alpha=0.8,
            label="Continuous structure",
        )
    for i, name in enumerate(ids.province_name_en):
        ax.annotate(
            name,
            (scores[i, 0], scores[i, 1]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6.2,
        )
    ax.set(
        xlabel=f"PC1 ({pca_result['pca'].explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca_result['pca'].explained_variance_ratio_[1]:.1%})",
        title=f"Final Capacity Structure in PCA Space: Branch {branch}",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "figure_08_final_structure_pca_map.png")
    if branch == "B":
        confidence_plot = membership.sort_values("maximum_membership")
        fig, ax = plt.subplots(figsize=(8.3, 7.8))
        colors = [
            "#E76F51" if value < 0.55 else "#E9C46A" if value < 0.70 else "#2A9D8F"
            for value in confidence_plot.maximum_membership
        ]
        ax.barh(
            confidence_plot.province_name_en,
            confidence_plot.maximum_membership,
            color=colors,
        )
        ax.axvline(0.55, color="#777777", linestyle="--", linewidth=1)
        ax.axvline(0.70, color="#777777", linestyle="--", linewidth=1)
        ax.set(
            xlim=(0.5, 1),
            xlabel="Maximum fuzzy membership degree",
            ylabel="",
            title="Fuzzy Governance-Profile Membership Confidence",
        )
        ax.tick_params(axis="y", labelsize=6.5)
        fig.tight_layout()
        save_figure(fig, "figure_10_assignment_stability.png")
    decision.update({"membership": membership, "profiles": profiles})
    return decision


def unlock_sipas(ids: pd.DataFrame) -> pd.Series:
    freeze_file = REPORT_DIR / "FINAL_STRUCTURE_DECISION.md"
    if not freeze_file.exists():
        raise PermissionError(
            "SIPAS cannot be loaded before FINAL_STRUCTURE_DECISION.md exists"
        )
    outcome = pd.read_excel(
        INPUT,
        sheet_name="analysis_master",
        usecols=["province_id", SIPAS],
        dtype={"province_id": str},
    )
    outcome["province_id"] = outcome["province_id"].str.zfill(2)
    aligned = ids[["province_id"]].merge(
        outcome, on="province_id", how="left", validate="one_to_one"
    )
    if aligned[SIPAS].isna().any() or len(aligned) != 34:
        raise ValueError("SIPAS unlock failed completeness/alignment check")
    y_sipas = aligned[SIPAS].copy()
    y_sipas.name = SIPAS
    return y_sipas


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    m = len(sorted_p)
    adjusted_sorted = np.minimum.accumulate((sorted_p * m / np.arange(1, m + 1))[::-1])[
        ::-1
    ]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    m = len(sorted_p)
    adjusted_sorted = np.maximum.accumulate(
        [(m - i) * p for i, p in enumerate(sorted_p)]
    )
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def dunn_holm(values: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    ranks = rankdata(values)
    n = len(values)
    _, ties = np.unique(values, return_counts=True)
    correction = 1 - np.sum(ties**3 - ties) / (n**3 - n)
    base_variance = n * (n + 1) / 12 * correction
    rows, p_values = [], []
    for group_a, group_b in combinations(np.unique(groups), 2):
        mask_a, mask_b = groups == group_a, groups == group_b
        mean_rank_difference = ranks[mask_a].mean() - ranks[mask_b].mean()
        standard_error = math.sqrt(
            base_variance * (1 / mask_a.sum() + 1 / mask_b.sum())
        )
        z = mean_rank_difference / standard_error
        p = 2 * norm.sf(abs(z))
        u = mannwhitneyu(
            values[mask_a], values[mask_b], alternative="two-sided"
        ).statistic
        rank_biserial = 2 * u / (mask_a.sum() * mask_b.sum()) - 1
        rows.append(
            {
                "group_a": int(group_a),
                "group_b": int(group_b),
                "z": z,
                "p_unadjusted": p,
                "rank_biserial_group_a_vs_b": rank_biserial,
            }
        )
        p_values.append(p)
    adjusted = holm_adjust(np.array(p_values))
    result = pd.DataFrame(rows)
    result["p_holm"] = adjusted
    result["significant_0_05"] = adjusted < 0.05
    return result


def bootstrap_group_descriptives(
    values: np.ndarray, groups: np.ndarray
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 500)
    rows = []
    for group in np.unique(groups):
        observed = values[groups == group]
        means, medians = np.empty(OUTCOME_BOOTSTRAPS), np.empty(OUTCOME_BOOTSTRAPS)
        for iteration in range(OUTCOME_BOOTSTRAPS):
            sample = rng.choice(observed, size=len(observed), replace=True)
            means[iteration] = sample.mean()
            medians[iteration] = np.median(sample)
        rows.append(
            {
                "group": int(group),
                "N": len(observed),
                "mean": observed.mean(),
                "median": np.median(observed),
                "standard_deviation": (
                    observed.std(ddof=1) if len(observed) > 1 else np.nan
                ),
                "Q1": np.quantile(observed, 0.25),
                "Q3": np.quantile(observed, 0.75),
                "IQR": np.quantile(observed, 0.75) - np.quantile(observed, 0.25),
                "mean_bootstrap_ci_lower_95": np.quantile(means, 0.025),
                "mean_bootstrap_ci_upper_95": np.quantile(means, 0.975),
                "median_bootstrap_ci_lower_95": np.quantile(medians, 0.025),
                "median_bootstrap_ci_upper_95": np.quantile(medians, 0.975),
            }
        )
    return pd.DataFrame(rows)


def permutation_kruskal(
    values: np.ndarray, groups: np.ndarray
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(SEED + 510)
    unique = np.unique(groups)
    observed = kruskal(*[values[groups == group] for group in unique])
    exceedances = 0
    for _ in range(PERMUTATION_REPETITIONS):
        permuted = rng.permutation(groups)
        statistic = kruskal(*[values[permuted == group] for group in unique]).statistic
        exceedances += statistic >= observed.statistic - 1e-12
    permutation_p = (exceedances + 1) / (PERMUTATION_REPETITIONS + 1)
    epsilon_squared = max(
        0.0, (observed.statistic - len(unique) + 1) / (len(values) - len(unique))
    )
    return (
        float(observed.statistic),
        float(observed.pvalue),
        float(permutation_p),
        float(epsilon_squared),
    )


def robust_ols(
    y: np.ndarray, predictors: pd.DataFrame
) -> tuple[object, pd.DataFrame, pd.DataFrame]:
    design = sm.add_constant(predictors)
    model = sm.OLS(y, design).fit(cov_type="HC3")
    confidence = model.conf_int(alpha=0.05)
    coefficients = pd.DataFrame(
        {
            "term": model.params.index,
            "coefficient": model.params.values,
            "HC3_standard_error": model.bse.values,
            "t_statistic": model.tvalues.values,
            "p_value": model.pvalues.values,
            "ci_lower_95": confidence.iloc[:, 0].values,
            "ci_upper_95": confidence.iloc[:, 1].values,
        }
    )
    influence = model.get_influence()
    diagnostics = pd.DataFrame(
        {
            "fitted": model.fittedvalues,
            "residual": model.resid,
            "studentized_residual": influence.resid_studentized_external,
            "leverage": influence.hat_matrix_diag,
            "cooks_distance": influence.cooks_distance[0],
        }
    )
    diagnostics["studentized_residual_flag_abs_gt_2"] = (
        diagnostics.studentized_residual.abs() > 2
    )
    diagnostics["leverage_flag_gt_2p_over_n"] = diagnostics.leverage > 2 * design.shape[
        1
    ] / len(design)
    diagnostics["cooks_distance_flag_gt_4_over_n"] = (
        diagnostics.cooks_distance > 4 / len(design)
    )
    return model, coefficients, diagnostics


def citizen_validation(
    ids: pd.DataFrame,
    x_capacity: pd.DataFrame,
    y_sipas: pd.Series,
    pca_result: dict,
    hard_result: dict,
    fuzzy_result: dict,
    final_structure: dict,
) -> dict:
    all_variables = x_capacity.copy()
    all_variables[SIPAS] = y_sipas.to_numpy()
    descriptive = pd.DataFrame(index=CAPACITY + [SIPAS])
    descriptive["N"] = all_variables.count()
    descriptive["mean"] = all_variables.mean()
    descriptive["median"] = all_variables.median()
    descriptive["standard_deviation"] = all_variables.std(ddof=1)
    descriptive["variance"] = all_variables.var(ddof=1)
    descriptive["minimum"] = all_variables.min()
    descriptive["maximum"] = all_variables.max()
    descriptive["Q1"] = all_variables.quantile(0.25)
    descriptive["Q3"] = all_variables.quantile(0.75)
    descriptive["IQR"] = descriptive.Q3 - descriptive.Q1
    descriptive["coefficient_of_variation"] = (
        descriptive.standard_deviation / descriptive["mean"]
    )
    descriptive["skewness"] = all_variables.skew()
    descriptive["kurtosis"] = all_variables.kurt()
    descriptive.index.name = "variable"
    descriptive.reset_index().to_excel(
        TABLE_DIR / "table_01_descriptive_statistics.xlsx", index=False
    )
    descriptive.reset_index().to_excel(
        TABLE_DIR / "descriptive_statistics.xlsx", index=False
    )

    branch = final_structure["branch"]
    sipas_descriptive = pd.DataFrame()
    test_summary = pd.DataFrame()
    posthoc = pd.DataFrame()
    fuzzy_associations = pd.DataFrame()
    two_group_bootstrap = pd.DataFrame()
    if branch == "A":
        groups = hard_result["labels"]
        sipas_descriptive = bootstrap_group_descriptives(y_sipas.to_numpy(), groups)
        if hard_result["selected_k"] == 2:
            group_values = np.unique(groups)
            first = y_sipas.to_numpy()[groups == group_values[0]]
            second = y_sipas.to_numpy()[groups == group_values[1]]
            test = mannwhitneyu(first, second, alternative="two-sided")
            rank_biserial = 2 * test.statistic / (len(first) * len(second)) - 1
            rng = np.random.default_rng(SEED + 520)
            differences = np.empty(OUTCOME_BOOTSTRAPS)
            for iteration in range(OUTCOME_BOOTSTRAPS):
                differences[iteration] = (
                    rng.choice(first, len(first), replace=True).mean()
                    - rng.choice(second, len(second), replace=True).mean()
                )
            test_summary = pd.DataFrame(
                [
                    {
                        "test": "Mann-Whitney U",
                        "statistic": test.statistic,
                        "p_value": test.pvalue,
                        "permutation_p_value": np.nan,
                        "effect_size_name": "rank_biserial_group1_vs_group2",
                        "effect_size": rank_biserial,
                        "mean_difference_group1_minus_group2": first.mean()
                        - second.mean(),
                        "difference_bootstrap_ci_lower_95": np.quantile(
                            differences, 0.025
                        ),
                        "difference_bootstrap_ci_upper_95": np.quantile(
                            differences, 0.975
                        ),
                    }
                ]
            )
            two_group_bootstrap = pd.DataFrame(
                {"bootstrap_mean_difference": differences}
            )
        else:
            h, p, p_perm, epsilon = permutation_kruskal(y_sipas.to_numpy(), groups)
            test_summary = pd.DataFrame(
                [
                    {
                        "test": "Kruskal-Wallis",
                        "statistic": h,
                        "p_value": p,
                        "permutation_p_value": p_perm,
                        "effect_size_name": "epsilon_squared",
                        "effect_size": epsilon,
                    }
                ]
            )
            if min(p, p_perm) < 0.05:
                posthoc = dunn_holm(y_sipas.to_numpy(), groups)

        plot_df = ids.copy()
        plot_df[SIPAS] = y_sipas.to_numpy()
        plot_df["group"] = [f"Cluster {group}" for group in groups]
        fig, ax = plt.subplots(figsize=(7.4, 5.3))
        sns.boxplot(
            data=plot_df, x="group", y=SIPAS, color="#A8DADC", width=0.55, ax=ax
        )
        sns.stripplot(
            data=plot_df,
            x="group",
            y=SIPAS,
            color="#1D3557",
            jitter=0.12,
            size=5,
            ax=ax,
        )
        ax.set(
            title="SIPAS External Validation by Capacity Archetype",
            xlabel="Capacity-derived archetype",
            ylabel="SIPAS overall (%)",
        )
        fig.tight_layout()
        save_figure(fig, "figure_09_sipas_external_validation.png")
    elif branch == "B":
        rows = []
        membership = fuzzy_result["membership"]
        for profile in range(membership.shape[1]):
            statistic, p_value = spearmanr(membership[:, profile], y_sipas)
            rows.append(
                {
                    "profile": profile + 1,
                    "spearman_rho_membership_vs_sipas": statistic,
                    "p_value": p_value,
                    "membership_weighted_sipas_mean": np.average(
                        y_sipas, weights=membership[:, profile]
                    ),
                }
            )
        fuzzy_associations = pd.DataFrame(rows)
        fuzzy_associations["p_fdr_bh"] = bh_fdr(fuzzy_associations.p_value.to_numpy())
        dominant = np.argmax(membership, axis=1) + 1
        sipas_descriptive = bootstrap_group_descriptives(y_sipas.to_numpy(), dominant)
        plot_df = pd.DataFrame(
            {"membership_profile_1": membership[:, 0], SIPAS: y_sipas}
        )
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        sns.regplot(
            data=plot_df,
            x="membership_profile_1",
            y=SIPAS,
            ci=None,
            scatter_kws={"s": 40, "alpha": 0.8},
            line_kws={"color": "#C44536"},
            ax=ax,
        )
        ax.set(
            title="SIPAS and Fuzzy Profile-1 Membership",
            xlabel="Profile-1 membership degree",
            ylabel="SIPAS overall (%)",
        )
        fig.tight_layout()
        save_figure(fig, "figure_09_sipas_external_validation.png")

    retained_components = [f"PC{i}" for i in range(1, pca_result["n_pc80"] + 1)]
    continuous_rows = []
    for component in retained_components:
        rho, p_value = spearmanr(pca_result["score_df"][component], y_sipas)
        continuous_rows.append(
            {"component": component, "spearman_rho": rho, "p_value": p_value}
        )
    continuous = pd.DataFrame(continuous_rows)
    continuous["p_fdr_bh_descriptive"] = bh_fdr(continuous.p_value.to_numpy())
    predictors = pca_result["score_df"][["PC1", "PC2"]]
    model, coefficients, regression_diagnostics = robust_ols(
        y_sipas.to_numpy(), predictors
    )
    regression_diagnostics = pd.concat(
        [ids.reset_index(drop=True), regression_diagnostics], axis=1
    )
    loo_rows = []
    for omitted in range(len(ids)):
        keep = np.arange(len(ids)) != omitted
        loo_model, _, _ = robust_ols(
            y_sipas.to_numpy()[keep], predictors.loc[keep].reset_index(drop=True)
        )
        loo_rows.append(
            {
                "omitted_province_id": ids.loc[omitted, "province_id"],
                "omitted_province": ids.loc[omitted, "province_name_en"],
                "PC1_coefficient": loo_model.params["PC1"],
                "PC2_coefficient": loo_model.params["PC2"],
                "adjusted_R_squared": loo_model.rsquared_adj,
            }
        )
    loo_regression = pd.DataFrame(loo_rows)
    model_summary = pd.DataFrame(
        [
            {
                "N": len(y_sipas),
                "R_squared": model.rsquared,
                "adjusted_R_squared": model.rsquared_adj,
                "F_statistic": model.fvalue,
                "F_p_value": model.f_pvalue,
                "covariance_estimator": "HC3",
                "jarque_bera_statistic": sm.stats.jarque_bera(model.resid)[0],
                "jarque_bera_p_value": sm.stats.jarque_bera(model.resid)[1],
            }
        ]
    )
    raw_rows = []
    for variable in CAPACITY:
        rho, p_value = spearmanr(x_capacity[variable], y_sipas)
        raw_rows.append(
            {"capacity_dimension": variable, "spearman_rho": rho, "p_raw": p_value}
        )
    raw_correlations = pd.DataFrame(raw_rows)
    raw_correlations["p_fdr_bh"] = bh_fdr(raw_correlations.p_raw.to_numpy())
    raw_correlations["significant_fdr_0_05"] = raw_correlations.p_fdr_bh < 0.05

    sipas_descriptive.to_excel(
        TABLE_DIR / "table_10_sipas_descriptive_by_profile.xlsx", index=False
    )
    with pd.ExcelWriter(
        TABLE_DIR / "table_11_external_citizen_validation_tests.xlsx", engine="openpyxl"
    ) as writer:
        test_summary.to_excel(writer, sheet_name="hard_structure_test", index=False)
        posthoc.to_excel(writer, sheet_name="dunn_holm", index=False)
        fuzzy_associations.to_excel(
            writer, sheet_name="fuzzy_membership_tests", index=False
        )
        two_group_bootstrap.to_excel(
            writer, sheet_name="two_group_bootstrap", index=False
        )
    with pd.ExcelWriter(
        TABLE_DIR / "table_12_continuous_pca_sipas_robustness.xlsx", engine="openpyxl"
    ) as writer:
        continuous.to_excel(writer, sheet_name="spearman_retained_pcs", index=False)
        coefficients.to_excel(writer, sheet_name="ols_hc3_coefficients", index=False)
        model_summary.to_excel(writer, sheet_name="model_summary", index=False)
        regression_diagnostics.to_excel(
            writer, sheet_name="influence_diagnostics", index=False
        )
        loo_regression.to_excel(
            writer, sheet_name="leave_one_out_regression", index=False
        )
    raw_correlations.to_excel(
        TABLE_DIR / "table_13_raw_capacity_sipas_correlations.xlsx", index=False
    )

    if branch == "C":
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
        for ax, component in zip(axes, ["PC1", "PC2"]):
            plot_df = pd.DataFrame(
                {component: pca_result["score_df"][component], SIPAS: y_sipas}
            )
            sns.regplot(
                data=plot_df,
                x=component,
                y=SIPAS,
                ci=None,
                scatter_kws={"s": 42, "alpha": 0.8},
                line_kws={"color": "#C44536"},
                ax=ax,
            )
            for i, name in enumerate(ids.province_name_en):
                ax.annotate(
                    name,
                    (plot_df.loc[i, component], plot_df.loc[i, SIPAS]),
                    xytext=(2, 2),
                    textcoords="offset points",
                    fontsize=5.5,
                )
            ax.set(title=f"SIPAS vs {component}", ylabel="SIPAS overall (%)")
        fig.tight_layout()
        save_figure(fig, "figure_09_sipas_external_validation.png")

    return {
        "descriptive": descriptive.reset_index(),
        "sipas_descriptive": sipas_descriptive,
        "test_summary": test_summary,
        "posthoc": posthoc,
        "fuzzy_associations": fuzzy_associations,
        "continuous": continuous,
        "coefficients": coefficients,
        "model_summary": model_summary,
        "regression_diagnostics": regression_diagnostics,
        "loo_regression": loo_regression,
        "raw_correlations": raw_correlations,
        "model": model,
    }


def workflow_figure() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    boxes = [
        (5, 11, "Six capacity variables\nPII enabling + PAR administrative"),
        (5, 9, "QA, StandardScaler, correlations\nHopkins and PCA diagnostics"),
        (5, 7, "Ward k=2..5\nInternal validation and stability"),
        (2, 4.7, "A: Hard archetypes\nModerate/strong"),
        (5, 4.7, "B: Fuzzy profiles\nWeak/overlapping hard structure"),
        (8, 4.7, "C: Continuous PCA\nNo defensible discrete structure"),
        (5, 2.3, "Freeze capacity structure\nthen unlock SIPAS"),
        (
            5,
            0.6,
            "Citizen validation + continuous benchmark\nAssociational interpretation only",
        ),
    ]
    for x, y, label in boxes:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=9,
            bbox={
                "boxstyle": "round,pad=0.5",
                "facecolor": "#F1FAEE",
                "edgecolor": "#457B9D",
                "linewidth": 1.2,
            },
        )
    arrows = [
        ((5, 10.5), (5, 9.5)),
        ((5, 8.5), (5, 7.5)),
        ((5, 6.5), (2, 5.2)),
        ((5, 6.5), (5, 5.2)),
        ((5, 6.5), (8, 5.2)),
        ((2, 4.2), (4.4, 2.8)),
        ((5, 4.2), (5, 2.8)),
        ((8, 4.2), (5.6, 2.8)),
        ((5, 1.8), (5, 1.1)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "color": "#1D3557", "linewidth": 1.2},
        )
    ax.set_title(
        "Capacity-Only Structure Discovery and Held-Out Citizen Validation",
        fontsize=13,
        pad=12,
    )
    fig.tight_layout()
    save_figure(fig, "figure_01_research_analytical_workflow.png")


def sensitivity_table(
    hard_result: dict, fuzzy_result: dict, citizen_result: dict
) -> pd.DataFrame:
    rows = []
    for row in hard_result["robustness"].itertuples(index=False):
        code = {
            "Ward StandardScaler vs Ward RobustScaler": "S1",
            f"Ward original six features vs Ward first {hard_result.get('n_pc80', '')} PCs": "S2",
            "Ward StandardScaler vs K-means StandardScaler": "S3",
            "Ward StandardScaler vs PAM StandardScaler": "S4",
        }.get(row.comparison, "S2" if "PCs" in row.comparison else "SENS")
        rows.append(
            {
                "sensitivity": code,
                "comparison": row.comparison,
                "metric": "ARI",
                "value": row.ARI,
                "NMI": row.NMI,
            }
        )
    selected_lopo = (
        hard_result["lopo_summary"]
        .loc[hard_result["lopo_summary"].k == hard_result["selected_k"]]
        .iloc[0]
    )
    rows.append(
        {
            "sensitivity": "S5",
            "comparison": "Leave-one-province-out Ward stability",
            "metric": "median ARI",
            "value": selected_lopo.lopo_ari_median,
            "NMI": selected_lopo.lopo_nmi_mean,
        }
    )
    pc1 = (
        citizen_result["continuous"]
        .loc[citizen_result["continuous"].component == "PC1"]
        .iloc[0]
    )
    rows.append(
        {
            "sensitivity": "S6",
            "comparison": "Continuous PC1-SIPAS benchmark",
            "metric": "Spearman rho",
            "value": pc1.spearman_rho,
            "NMI": np.nan,
        }
    )
    if fuzzy_result.get("triggered", False):
        for row in fuzzy_result["sensitivity"].itertuples(index=False):
            rows.append(
                {
                    "sensitivity": "S7",
                    "comparison": f"Fuzzy m={row.m:g}, {row.scaling}",
                    "metric": "ARI vs StandardScaler m=2",
                    "value": row.ARI_vs_standard_m2,
                    "NMI": np.nan,
                }
            )
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_excel(
        TABLE_DIR / "table_14_sensitivity_analysis_summary.xlsx", index=False
    )
    return sensitivity


def create_aliases() -> None:
    aliases = {
        "capacity_pearson_heatmap.png": "figure_02_capacity_correlation_heatmap.png",
        "figure_05_ward_dendrogram.png": "ward_dendrogram.png",
        "figure_07_governance_profile_heatmap.png": "governance_profile_heatmap.png",
    }
    for source, target in aliases.items():
        source_path = FIGURE_DIR / source
        if source_path.exists():
            shutil.copyfile(source_path, FIGURE_DIR / target)
    table_aliases = {
        "table_05_hard_clustering_validation_metrics.xlsx": "hard_clustering_metrics.xlsx",
        "table_06_cross_algorithm_scaling_stability.xlsx": "cross_algorithm_cluster_agreement.xlsx",
    }
    for source, target in table_aliases.items():
        source_path = TABLE_DIR / source
        if source_path.exists():
            shutil.copyfile(source_path, TABLE_DIR / target)


def format_workbooks() -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    for path in TABLE_DIR.glob("*.xlsx"):
        workbook = load_workbook(path)
        for sheet in workbook.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = PatternFill("solid", fgColor="34495E")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(
                    horizontal="center", vertical="center", wrap_text=True
                )
            for column_index, cells in enumerate(sheet.iter_cols(), start=1):
                values = [
                    "" if cell.value is None else str(cell.value)
                    for cell in cells[:200]
                ]
                width = min(
                    max(max((len(value) for value in values), default=0) + 2, 10), 45
                )
                sheet.column_dimensions[get_column_letter(column_index)].width = width
        workbook.save(path)


def generate_reports(
    qa: pd.DataFrame,
    eda: dict,
    pca_result: dict,
    hard_result: dict,
    fuzzy_result: dict,
    final_structure: dict,
    citizen_result: dict,
    sensitivity: pd.DataFrame,
) -> None:
    selected = hard_result["selected_metrics"]
    loadings = pca_result["loadings"]
    top_pc1 = loadings.PC1.abs().sort_values(ascending=False).head(3).index.tolist()
    top_pc2 = loadings.PC2.abs().sort_values(ascending=False).head(3).index.tolist()
    high_correlations = eda["flags"].query("high_correlation_abs_ge_0_70")
    continuous = citizen_result["continuous"].set_index("component")
    pc1_rho = continuous.loc["PC1", "spearman_rho"]
    pc2_rho = continuous.loc["PC2", "spearman_rho"]
    adjusted_r2 = citizen_result["model_summary"].iloc[0].adjusted_R_squared
    if citizen_result["test_summary"].empty and final_structure["branch"] == "B":
        strongest = citizen_result["fuzzy_associations"].iloc[
            citizen_result["fuzzy_associations"]
            .spearman_rho_membership_vs_sipas.abs()
            .argmax()
        ]
        validation_text = (
            "Hard-cluster omnibus testing was not used because fuzzy profiles were retained. "
            f"For Profile {int(strongest.profile)}, membership-SIPAS Spearman rho={strongest.spearman_rho_membership_vs_sipas:.4f}, "
            f"raw p={strongest.p_value:.4f}, BH-FDR p={strongest.p_fdr_bh:.4f}; "
            f"the membership-weighted SIPAS mean was {strongest.membership_weighted_sipas_mean:.2f}."
        )
        test_name = f"Spearman Profile {int(strongest.profile)} membership vs SIPAS"
        test_stat = strongest.spearman_rho_membership_vs_sipas
        test_p = strongest.p_value
        effect = strongest.spearman_rho_membership_vs_sipas
    elif citizen_result["test_summary"].empty:
        validation_text = f"No discrete-profile omnibus test was applicable; PC1-SIPAS Spearman rho={pc1_rho:.4f}."
        test_name, test_stat, test_p, effect = (
            "Spearman PC1 vs SIPAS",
            pc1_rho,
            continuous.loc["PC1", "p_value"],
            pc1_rho,
        )
    else:
        test_row = citizen_result["test_summary"].iloc[0]
        test_name, test_stat, test_p, effect = (
            test_row.test,
            test_row.statistic,
            test_row.p_value,
            test_row.effect_size,
        )
        validation_text = f"{test_name}: statistic={test_stat:.4f}, p={test_p:.4f}, effect size={effect:.4f}."
    if final_structure["branch"] == "B":
        membership = final_structure["membership"]
        profile_labels = (
            membership[["dominant_profile_visualization_only", "profile_label"]]
            .drop_duplicates()
            .sort_values("dominant_profile_visualization_only")
        )
        profile_description = "; ".join(
            f"Profile {int(row.dominant_profile_visualization_only)}: {row.profile_label}"
            for row in profile_labels.itertuples(index=False)
        )
        membership_counts = membership.membership_class.value_counts()
        confidence_description = (
            f"clear={int(membership_counts.get('CLEAR_MEMBERSHIP', 0))}, "
            f"boundary={int(membership_counts.get('BOUNDARY_PROFILE', 0))}, "
            f"mixed={int(membership_counts.get('MIXED_PROFILE', 0))}"
        )
    elif final_structure["branch"] == "A":
        profile_description = "; ".join(
            sorted(final_structure["membership"].capacity_archetype_label.unique())
        )
        confidence_description = "See Table 8 province stability classes"
    else:
        profile_description = "Continuous retained PCA dimensions; no discrete labels"
        confidence_description = "Not applicable"
    fuzzy_text = "Fuzzy fallback was not triggered."
    if fuzzy_result.get("triggered", False):
        q = fuzzy_result["selected_quality"]
        fuzzy_text = (
            f"Fuzzy C-Means was triggered; selected c={fuzzy_result['selected_c']}, "
            f"FPC={q['fuzzy_partition_coefficient']:.4f}, partition entropy={q['partition_entropy']:.4f}, "
            f"Xie-Beni={q['xie_beni_index']:.4f}, adequate={fuzzy_result['adequate']}."
        )

    interpretation = f"""# Result Interpretation

## Capacity Correlations

- Statistical result: {len(high_correlations)} Spearman pairs had |rho| >= 0.70; {int(eda['flags'].potential_redundancy_abs_ge_0_85.sum())} reached |rho| >= 0.85.
- Substantive interpretation: The six official dimensions share information but represent distinguishable enabling and administrative capacity facets.
- Can claim: Some capacity dimensions are strongly associated cross-sectionally.
- Cannot claim: Correlation proves redundancy, causality, or justifies deleting an official feature.

## PCA

- Statistical result: PC1 explained {pca_result['pca'].explained_variance_ratio_[0]:.2%}; PC2 explained {pca_result['pca'].explained_variance_ratio_[1]:.2%}; cumulative PC1-PC2={sum(pca_result['pca'].explained_variance_ratio_[:2]):.2%}. The 80% threshold required {pca_result['n_pc80']} PCs.
- Loading evidence: Largest absolute PC1 loadings were {', '.join(top_pc1)}; largest absolute PC2 loadings were {', '.join(top_pc2)}.
- Can claim: PCA summarizes major covariance directions and supports visualization/continuous analysis.
- Cannot claim: Components are causal mechanisms, policy rankings, or methodological innovations.

## Cluster Tendency and Hard Structure

- Statistical result: Mean Hopkins={pca_result['hopkins_summary']['mean']:.4f}, 95% empirical interval [{pca_result['hopkins_summary']['empirical_interval_95_lower']:.4f}, {pca_result['hopkins_summary']['empirical_interval_95_upper']:.4f}]. Selected Ward k={hard_result['selected_k']}; silhouette={selected.silhouette:.4f}; CH={selected.calinski_harabasz:.4f}; DB={selected.davies_bouldin:.4f}; gap={selected.gap_statistic:.4f}.
- Stability evidence: Ward/K-means ARI={selected.ward_kmeans_ari:.4f}; Ward/PAM ARI={selected.ward_pam_ari:.4f}; weakest-cluster bootstrap median Jaccard={selected.bootstrap_weakest_cluster_median:.4f}; LOPO median ARI={selected.lopo_ari_median:.4f}.
- Capacity-only classification: {hard_result['quality']}.
- Can claim: The selected structure has the documented degree of internal coherence and stability.
- Cannot claim: Cluster boundaries are natural kinds, immutable, or validated by SIPAS selection.

## Fuzzy Evidence

- Statistical result: {fuzzy_text}
- Can claim: Membership degrees describe overlap when fuzzy fallback is selected.
- Cannot claim: Dominant-profile visualization converts fuzzy structure into certain classification.

## SIPAS External Validation

- Statistical result: {validation_text}
- Can claim: SIPAS differs or aligns with the frozen capacity structure to the degree indicated by the estimate, uncertainty, and effect size.
- Cannot claim: Capacity causes SIPAS or that outcome evidence validates the prior choice of k.

## Continuous Robustness Benchmark

- Statistical result: PC1-SIPAS Spearman rho={pc1_rho:.4f}; PC2-SIPAS rho={pc2_rho:.4f}; HC3 model adjusted R-squared={adjusted_r2:.4f}.
- Can claim: These are cross-sectional associations independent of hard cluster boundaries.
- Cannot claim: Regression coefficients identify causal effects.

## Final Structure

- Selected branch: {final_structure['branch']} ({final_structure['framing']}).
- Paper recommendation: {final_structure['paper_recommendation']}.
- Recommended title: **{final_structure['recommended_title']}**
"""
    (REPORT_DIR / "RESULT_INTERPRETATION.md").write_text(
        interpretation, encoding="utf-8"
    )

    significant_raw = citizen_result["raw_correlations"].query("significant_fdr_0_05")
    outlier_count = int(
        citizen_result["regression_diagnostics"].cooks_distance_flag_gt_4_over_n.sum()
    )
    full_report = f"""# Full Empirical Report

## 1. Dataset and Sample

The V3 analytical dataset contains 34 post-2025 provincial-level units, six complete governance-capacity dimensions, and complete SIPAS overall scores. No values were imputed, no ranks were used, and Index 766 was excluded. All input QA checks passed ({int((qa.status == 'PASS').sum())}/{len(qa)}).

## 2. Measurement Architecture

Structure discovery used only two PII enabling-capacity dimensions and four PAR administrative-capacity dimensions. SIPAS was held in a separate object and could not be loaded until the final capacity structure decision file had been written.

## 3. Descriptive Statistics

Table 1 reports N, central tendency, dispersion, quartiles, coefficient of variation, skewness, and kurtosis for all seven variables. Official scores are unchanged from V3.

## 4. Capacity Correlation Structure

Pearson and Spearman matrices are reported in Table 2. {len(high_correlations)} Spearman pairs met |rho| >= 0.70 and {int(eda['flags'].potential_redundancy_abs_ge_0_85.sum())} met |rho| >= 0.85. No variable was removed automatically.

## 5. PCA Results

PC1 explained {pca_result['pca'].explained_variance_ratio_[0]:.2%}, PC2 explained {pca_result['pca'].explained_variance_ratio_[1]:.2%}, and together they explained {sum(pca_result['pca'].explained_variance_ratio_[:2]):.2%}. {pca_result['n_pc80']} components were required to reach at least 80%. Parallel analysis, Kaiser information, loadings, communalities, and all province scores are reported in Tables 3-4. Components were not automatically given substantive names.

## 6. Cluster Tendency

Repeated Hopkins analysis produced mean={pca_result['hopkins_summary']['mean']:.4f}, median={pca_result['hopkins_summary']['median']:.4f}, and a 95% empirical interval of [{pca_result['hopkins_summary']['empirical_interval_95_lower']:.4f}, {pca_result['hopkins_summary']['empirical_interval_95_upper']:.4f}]. This diagnostic was interpreted jointly with the PCA map, linkage distances, dendrogram, and stability evidence.

## 7. Hard Clustering

Ward clustering tested only k=2,3,4,5 on the six StandardScaler features. Capacity-only rank aggregation selected k={hard_result['selected_k']}. Its silhouette was {selected.silhouette:.4f}, Calinski-Harabasz {selected.calinski_harabasz:.4f}, Davies-Bouldin {selected.davies_bouldin:.4f}, gap statistic {selected.gap_statistic:.4f}, and smallest cluster {int(selected.smallest_cluster)}.

## 8. Cluster Stability

Ward/K-means ARI was {selected.ward_kmeans_ari:.4f}; Ward/PAM ARI was {selected.ward_pam_ari:.4f}. The weakest cluster's median bootstrap Jaccard was {selected.bootstrap_weakest_cluster_median:.4f}; median leave-one-province-out ARI was {selected.lopo_ari_median:.4f}. The joint hard-cluster classification was **{hard_result['quality']}**. No province was removed for instability or influence.

## 9. Fuzzy Fallback

{fuzzy_text}

## 10. Final Governance Structure

The frozen branch is **{final_structure['branch']}: {final_structure['framing']}**. This decision was recorded before SIPAS was loaded. Capacity-only characterization is: {profile_description}. Membership confidence counts are {confidence_description}. Labels are sample-relative descriptions of standardized centroids, not policy grades.

## 11. Citizen-Value Validation

{validation_text} Table 10 reports SIPAS descriptives and bootstrap intervals; Table 11 reports branch-appropriate external tests. SIPAS did not influence scaling, PCA, k, algorithms, stability, fuzzy profile number, or final structure selection.

## 12. Continuous Benchmark

The continuous benchmark found PC1-SIPAS rho={pc1_rho:.4f} and PC2-SIPAS rho={pc2_rho:.4f}. The parsimonious SIPAS ~ PC1 + PC2 model used HC3 standard errors and had adjusted R-squared={adjusted_r2:.4f}. Coefficients, confidence intervals, influence diagnostics, and 34 leave-one-out refits are in Table 12.

## 13. Sensitivity Analyses

Table 14 reports StandardScaler/RobustScaler, original-feature/PCA, Ward/K-means, Ward/PAM, leave-one-out, continuous benchmark, and fuzzy-m sensitivity when applicable. Regression diagnostics flagged {outlier_count} observations by Cook's-distance > 4/N; these were retained and examined through leave-one-out sensitivity.

## 14. Main Substantive Findings

The evidence supports the final framing **{final_structure['framing']}**. Capacity patterns are associated with SIPAS only as documented by the held-out and continuous analyses. {len(significant_raw)} raw capacity-SIPAS correlations remain significant after Benjamini-Hochberg FDR correction; these supplementary tests did not redefine the unsupervised structure.

## 15. Limitations

The sample is small (N=34), cross-sectional, and tied to the 2025 administrative geography. Internal indices depend on distance and scaling assumptions. Bootstrap and leave-one-out analyses quantify sensitivity but do not establish population-level temporal stability. SIPAS validation is associational; omitted variables, common contextual factors, and measurement error remain possible. No causal effect, impact, or temporal mechanism is identified.

## 16. Recommended Paper Framing

Recommendation **{final_structure['paper_recommendation']}**: **{final_structure['recommended_title']}**
"""
    (REPORT_DIR / "FULL_EMPIRICAL_REPORT.md").write_text(full_report, encoding="utf-8")

    summary = {
        "N": 34,
        "PC1_variance": float(pca_result["pca"].explained_variance_ratio_[0]),
        "PC2_variance": float(pca_result["pca"].explained_variance_ratio_[1]),
        "PC1_PC2_cumulative": float(
            sum(pca_result["pca"].explained_variance_ratio_[:2])
        ),
        "Hopkins_mean": float(pca_result["hopkins_summary"]["mean"]),
        "selected_k": hard_result["selected_k"],
        "silhouette": float(selected.silhouette),
        "calinski_harabasz": float(selected.calinski_harabasz),
        "davies_bouldin": float(selected.davies_bouldin),
        "gap": float(selected.gap_statistic),
        "ward_kmeans_ari": float(selected.ward_kmeans_ari),
        "ward_pam_ari": float(selected.ward_pam_ari),
        "bootstrap_weakest_cluster_median_jaccard": float(
            selected.bootstrap_weakest_cluster_median
        ),
        "lopo_median_ari": float(selected.lopo_ari_median),
        "final_branch": final_structure["branch"],
        "final_framing": final_structure["framing"],
        "sipas_test": test_name,
        "sipas_statistic": None if np.isnan(test_stat) else float(test_stat),
        "sipas_p": None if np.isnan(test_p) else float(test_p),
        "sipas_effect_size": None if np.isnan(effect) else float(effect),
        "PC1_SIPAS_rho": float(pc1_rho),
        "PC2_SIPAS_rho": float(pc2_rho),
        "regression_adjusted_R2": float(adjusted_r2),
        "paper_recommendation": final_structure["paper_recommendation"],
        "recommended_title": final_structure["recommended_title"],
    }
    (REPORT_DIR / "executive_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def run_full_experiment() -> dict:
    ensure_directories()
    write_environment()
    workflow_figure()
    ids, x_capacity, qa = validate_v3_and_load_capacity()
    eda = descriptive_and_correlations(ids, x_capacity)
    scaled = scale_capacity(ids, x_capacity)
    pca_result = pca_and_tendency(ids, scaled)
    hard_result = hard_clustering_and_stability(ids, x_capacity, scaled, pca_result)
    hard_result["n_pc80"] = pca_result["n_pc80"]
    capacity_outlier_diagnostics(ids, scaled, pca_result)
    fuzzy_result = fuzzy_fallback(ids, scaled, pca_result, hard_result)
    final_structure = freeze_final_structure(
        ids, x_capacity, scaled, pca_result, hard_result, fuzzy_result
    )
    y_sipas = unlock_sipas(ids)
    citizen_result = citizen_validation(
        ids, x_capacity, y_sipas, pca_result, hard_result, fuzzy_result, final_structure
    )
    sensitivity = sensitivity_table(hard_result, fuzzy_result, citizen_result)
    create_aliases()
    generate_reports(
        qa,
        eda,
        pca_result,
        hard_result,
        fuzzy_result,
        final_structure,
        citizen_result,
        sensitivity,
    )
    format_workbooks()

    selected = hard_result["selected_metrics"]
    continuous = citizen_result["continuous"].set_index("component")
    if citizen_result["test_summary"].empty and final_structure["branch"] == "B":
        strongest = citizen_result["fuzzy_associations"].iloc[
            citizen_result["fuzzy_associations"]
            .spearman_rho_membership_vs_sipas.abs()
            .argmax()
        ]
        test_name = f"Spearman Profile {int(strongest.profile)} membership vs SIPAS"
        statistic = strongest.spearman_rho_membership_vs_sipas
        p_value = strongest.p_value
        effect = strongest.spearman_rho_membership_vs_sipas
    elif citizen_result["test_summary"].empty:
        row = (
            citizen_result["continuous"]
            .loc[citizen_result["continuous"].component == "PC1"]
            .iloc[0]
        )
        test_name, statistic, p_value, effect = (
            "Spearman PC1 vs SIPAS",
            row.spearman_rho,
            row.p_value,
            row.spearman_rho,
        )
    else:
        row = citizen_result["test_summary"].iloc[0]
        test_name, statistic, p_value, effect = (
            row.test,
            row.statistic,
            row.p_value,
            row.effect_size,
        )
    print("DATA")
    print("N = 34")
    print("\nPCA")
    print(f"PC1 variance = {pca_result['pca'].explained_variance_ratio_[0]:.4f}")
    print(f"PC2 variance = {pca_result['pca'].explained_variance_ratio_[1]:.4f}")
    print(
        f"Cumulative PC1+PC2 = {sum(pca_result['pca'].explained_variance_ratio_[:2]):.4f}"
    )
    print("\nCLUSTER TENDENCY")
    print(f"Hopkins = {pca_result['hopkins_summary']['mean']:.4f}")
    print("\nBEST HARD CLUSTER")
    print(f"k = {hard_result['selected_k']}")
    print(f"Silhouette = {selected.silhouette:.4f}")
    print(f"CH = {selected.calinski_harabasz:.4f}")
    print(f"DB = {selected.davies_bouldin:.4f}")
    print(f"Gap = {selected.gap_statistic:.4f}")
    print("\nSTABILITY")
    print(f"Ward/KMeans ARI = {selected.ward_kmeans_ari:.4f}")
    print(f"Ward/KMedoids ARI = {selected.ward_pam_ari:.4f}")
    print(f"Bootstrap stability = {selected.bootstrap_weakest_cluster_median:.4f}")
    print(f"LOPO stability = {selected.lopo_ari_median:.4f}")
    print("\nFINAL STRUCTURE")
    print(final_structure["framing"])
    print("\nSIPAS VALIDATION")
    print(f"Test = {test_name}")
    print(
        f"Statistic = {statistic:.4f}" if np.isfinite(statistic) else "Statistic = N/A"
    )
    print(f"p = {p_value:.4f}" if np.isfinite(p_value) else "p = N/A")
    print(f"Effect size = {effect:.4f}" if np.isfinite(effect) else "Effect size = N/A")
    print("\nCONTINUOUS BENCHMARK")
    print(f"PC1-SIPAS rho = {continuous.loc['PC1', 'spearman_rho']:.4f}")
    print(f"PC2-SIPAS rho = {continuous.loc['PC2', 'spearman_rho']:.4f}")
    print(
        f"Regression adjusted R2 = {citizen_result['model_summary'].iloc[0].adjusted_R_squared:.4f}"
    )
    print("\nFINAL PAPER RECOMMENDATION")
    print(final_structure["paper_recommendation"])
    return {
        "qa": qa,
        "eda": eda,
        "pca": pca_result,
        "hard": hard_result,
        "fuzzy": fuzzy_result,
        "final_structure": final_structure,
        "citizen": citizen_result,
        "sensitivity": sensitivity,
    }


if __name__ == "__main__":
    run_full_experiment()
