from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from adjustText import adjust_text
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "manuscript_figures"
OUT.mkdir(parents=True, exist_ok=True)

CONSTRUCTS = ROOT / "outputs" / "experiment_b" / "data" / "theory_constructs.csv"
MEMBERSHIP = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B8_province_cluster_membership.xlsx"
)
CENTROIDS = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B9_cluster_construct_centroids.xlsx"
)
ALIGNMENT = (
    ROOT
    / "outputs"
    / "experiment_c"
    / "tables"
    / "table_C9_capacity_satisfaction_alignment.xlsx"
)
PROFILES = (
    ROOT
    / "outputs"
    / "experiment_b"
    / "tables"
    / "table_B10_cluster_profiles_six_indicators.xlsx"
)

CLUSTER_COLORS = {
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
    4: "#D55E00",
    5: "#CC79A7",
}

PROFILE_NAMES = {
    1: "Broad-based capacity-constrained",
    2: "Lower-capacity administrative-leaning",
    3: "Enabling-leaning / near-average capacity",
    4: "Higher-capacity administrative-leaning",
    5: "Broad-based higher capacity",
}

INDICATOR_LABELS = {
    "pii_hc_rd": "PII Human Capital\n& R&D",
    "pii_infrastructure": "PII\nInfrastructure",
    "par_institution": "PAR\nInstitution",
    "par_organization": "PAR\nOrganization",
    "par_civil_service": "PAR Civil\nService",
    "par_public_finance": "PAR Public\nFinance",
}


def style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def figure_2() -> None:
    constructs = pd.read_csv(CONSTRUCTS)
    membership = pd.read_excel(MEMBERSHIP)
    centroids = pd.read_excel(CENTROIDS)
    frame = constructs.merge(
        membership[["province_id", "cluster_id", "stability_class"]],
        on="province_id",
        how="inner",
        validate="one_to_one",
    )
    if len(frame) != 34 or frame["province_id"].nunique() != 34:
        raise ValueError("Figure 2 requires exactly 34 uniquely matched provinces")

    fig, ax = plt.subplots(figsize=(13.4, 9.2), constrained_layout=True)
    ax.axhspan(
        0, frame["administrative_capacity"].max() + 0.35, color="#F5F7F8", zorder=0
    )
    ax.axvspan(0, frame["enabling_capacity"].max() + 0.35, color="#FAFAFA", zorder=0)
    ax.axhline(0, color="#666666", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axvline(0, color="#666666", lw=0.9, ls=(0, (4, 3)), zorder=1)

    texts = []
    for cluster_id, group in frame.groupby("cluster_id", sort=True):
        ax.scatter(
            group["enabling_capacity"],
            group["administrative_capacity"],
            s=55,
            color=CLUSTER_COLORS[int(cluster_id)],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.95,
            zorder=3,
        )
        for row in group.itertuples():
            texts.append(
                ax.text(
                    row.enabling_capacity,
                    row.administrative_capacity,
                    row.province_name_en,
                    fontsize=7.7,
                    color="#262626",
                    zorder=5,
                )
            )

    for row in centroids.itertuples():
        cluster_id = int(row.cluster_id)
        ax.scatter(
            row.enabling_capacity_mean,
            row.administrative_capacity_mean,
            s=255,
            marker="X",
            color=CLUSTER_COLORS[cluster_id],
            edgecolor="#1A1A1A",
            linewidth=1.0,
            zorder=6,
        )
        ax.annotate(
            f"C{cluster_id}",
            (row.enabling_capacity_mean, row.administrative_capacity_mean),
            xytext=(0, -17),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            color="#1A1A1A",
            zorder=7,
        )

    adjust_text(
        texts,
        ax=ax,
        expand=(1.08, 1.16),
        force_text=(0.35, 0.55),
        force_points=(0.16, 0.24),
        arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.35},
        iter_lim=600,
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CLUSTER_COLORS[i],
            markeredgecolor="white",
            markersize=7.5,
            label=f"C{i}  {PROFILE_NAMES[i]}",
        )
        for i in range(1, 6)
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor="#777777",
            markeredgecolor="#1A1A1A",
            markersize=9,
            label="Cluster centroid",
        )
    )
    ax.legend(
        handles=handles, loc="upper left", frameon=True, framealpha=0.94, borderpad=0.8
    )
    ax.set_title(
        "Figure 2. Governance Capacity Configurations", pad=16, fontweight="bold"
    )
    ax.text(
        0.5,
        1.005,
        "Frozen Ward profiles in the theory-defined construct space (N = 34)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#555555",
    )
    ax.set_xlabel("Governance Enabling Conditions (standardized construct)")
    ax.set_ylabel("Administrative Capacity (standardized construct)")
    ax.grid(color="#D9D9D9", lw=0.6)
    ax.margins(x=0.08, y=0.10)
    save_all(fig, "Figure_2_governance_capacity_configurations")


def figure_3() -> None:
    frame = pd.read_excel(ALIGNMENT).sort_values("PC1").reset_index(drop=True)
    if len(frame) != 34 or frame["province_id"].nunique() != 34:
        raise ValueError("Figure 3 requires exactly 34 uniquely matched provinces")

    x = frame["PC1"].to_numpy(float)
    y = frame["observed_sipas"].to_numpy(float)
    model = sm.OLS(y, sm.add_constant(x)).fit()
    grid = np.linspace(x.min(), x.max(), 300)
    prediction = model.get_prediction(sm.add_constant(grid)).summary_frame(alpha=0.05)

    fig, ax = plt.subplots(figsize=(13.4, 9.0), constrained_layout=True)
    ax.fill_between(
        grid,
        prediction["mean_ci_lower"].to_numpy(float),
        prediction["mean_ci_upper"].to_numpy(float),
        color="#7F8C8D",
        alpha=0.16,
        label="95% mean confidence band",
        zorder=1,
    )
    ax.plot(
        grid,
        prediction["mean"],
        color="#202020",
        lw=2.0,
        label="OLS expected SIPAS",
        zorder=2,
    )

    texts = []
    for row in frame.itertuples():
        large = abs(row.standardized_residual) >= 1.5
        point_color = (
            "#18815F"
            if row.alignment_residual > 0 and large
            else "#C44747" if large else "#4878A8"
        )
        ax.plot(
            [row.PC1, row.PC1],
            [row.expected_sipas, row.observed_sipas],
            color=point_color if large else "#A7ADB2",
            lw=1.35 if large else 0.55,
            alpha=0.9 if large else 0.55,
            zorder=2,
        )
        ax.scatter(
            row.PC1,
            row.observed_sipas,
            s=75 if large else 42,
            color=point_color,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        texts.append(
            ax.text(
                row.PC1,
                row.observed_sipas,
                row.province_name_en,
                fontsize=7.6,
                color="#222222",
                fontweight="bold" if large else "normal",
                zorder=5,
            )
        )

    adjust_text(
        texts,
        ax=ax,
        expand=(1.10, 1.20),
        force_text=(0.40, 0.65),
        force_points=(0.18, 0.28),
        arrowprops={"arrowstyle": "-", "color": "#9A9A9A", "lw": 0.35},
        iter_lim=800,
    )

    legend_handles = [
        Line2D([0], [0], color="#202020", lw=2, label="OLS expected SIPAS"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#18815F",
            markersize=7,
            label="Large positive alignment",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#C44747",
            markersize=7,
            label="Large negative gap",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.95)
    ax.set_title(
        "Figure 3. Governance Capacity and Citizen Satisfaction Alignment",
        pad=16,
        fontweight="bold",
    )
    ax.text(
        0.5,
        1.005,
        "Vertical segments show observed minus expected SIPAS; emphasis threshold: |standardized residual| ≥ 1.5",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.3,
        color="#555555",
    )
    ax.set_xlabel("General Governance Capacity (PC1 score)")
    ax.set_ylabel("Citizen Satisfaction (SIPAS overall, %) ")
    ax.grid(color="#D9D9D9", lw=0.6)
    ax.margins(x=0.06, y=0.08)
    save_all(fig, "Figure_3_capacity_satisfaction_alignment")


def figure_4() -> None:
    profiles = pd.read_excel(PROFILES)
    indicators = list(INDICATOR_LABELS)
    matrix = (
        profiles.pivot(
            index="cluster_id", columns="indicator", values="standardized_mean"
        )
        .reindex(index=[1, 2, 3, 4, 5], columns=indicators)
        .astype(float)
    )
    cluster_n = profiles.groupby("cluster_id")["N"].first().reindex(matrix.index)
    row_labels = [
        f"C{i}  {PROFILE_NAMES[i]}  (n={int(cluster_n.loc[i])})" for i in matrix.index
    ]

    fig, ax = plt.subplots(figsize=(13.4, 7.2), constrained_layout=True)
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=sns.diverging_palette(250, 15, s=72, l=48, as_cmap=True),
        center=0,
        vmin=-1.8,
        vmax=1.8,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 10},
        linewidths=1.2,
        linecolor="white",
        cbar_kws={"label": "Mean standardized score", "shrink": 0.84, "pad": 0.025},
        xticklabels=[INDICATOR_LABELS[x] for x in indicators],
        yticklabels=row_labels,
    )
    ax.set_title(
        "Figure 4. Capacity Profiles Across the Six Original Indicators",
        pad=16,
        fontweight="bold",
    )
    ax.text(
        0.5,
        1.01,
        "Frozen Experiment B clusters; positive values are above the 34-province mean",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.3,
        color="#555555",
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0, pad=8)
    ax.tick_params(axis="y", rotation=0, pad=8)
    save_all(fig, "Figure_4_six_indicator_capacity_profiles")


def main() -> None:
    style()
    figure_2()
    figure_3()
    figure_4()
    print("CREATED")
    for path in sorted(OUT.glob("Figure_[234]_*.png")):
        print(path)


if __name__ == "__main__":
    main()
