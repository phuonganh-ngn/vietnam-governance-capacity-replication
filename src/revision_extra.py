import sys, json
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import PCA
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    """Extra revision analyses: C3 convergent validity with Index 766 (execution data from the
    National Public Service Portal, independent of MOHA), influence of single provinces on B,
    and the matched-pairs figure. Usage: python revision_analyses_extra.py <package folder> <out folder>
    """

    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ENA = ["pii_hc_rd", "pii_infrastructure"]
    ADM = [
        "par_institution",
        "par_organization",
        "par_civil_service",
        "par_public_finance",
    ]
    IDX = {
        "idx766_transparency": 18,
        "idx766_processing": 20,
        "idx766_digitalization": 22,
        "idx766_online_services": 22,
    }
    df = pd.read_csv(
        root / "data/final/vietnam_provincial_governance_dataset_v2.csv",
        dtype={"province_id": str},
    )
    assert len(df) == 34
    Z = (df[ENA + ADM] - df[ENA + ADM].mean()) / df[ENA + ADM].std(ddof=0)
    E, A = Z[ENA].mean(1).to_numpy(), Z[ADM].mean(1).to_numpy()
    B = E - A
    p = PCA().fit(Z)
    PC1 = p.transform(Z)[:, 0] * (1 if p.components_[0].sum() > 0 else -1)
    y = df["sipas_overall"].to_numpy()
    pct = pd.DataFrame({k: df[k] / m * 100 for k, m in IDX.items()})
    X766 = pct.mean(
        1
    ).to_numpy()  # mean percent-of-maximum over the four execution dimensions
    res = {}
    rows = []
    for name, v in list(pct.items()) + [("idx766_mean4", pd.Series(X766))]:
        r = {"execution_measure": name}
        for lab, c in [("PC1", PC1), ("E", E), ("A", A), ("B", B), ("SIPAS", y)]:
            rho, pv = stats.spearmanr(c, v)
            r[f"rho_{lab}"] = rho
            r[f"p_{lab}"] = pv
        rows.append(r)
    C3 = pd.DataFrame(rows)
    C3.round(3).to_csv(out / "C3_index766_correlations.csv", index=False)

    def fit(yv, cols):
        return sm.OLS(yv, sm.add_constant(np.column_stack(cols))).fit(
            cov_type="HC3", use_t=True
        )

    z766 = (X766 - X766.mean()) / X766.std()
    m = fit(y, [PC1, z766])
    m0 = fit(y, [PC1])
    mb = fit(y, [PC1, B, z766])
    me = fit(z766, [PC1, B])
    mo = fit(y, [z766])
    res["C3"] = {
        "SIPAS~PC1+idx766": {
            "PC1": [m.params[1], *m.conf_int()[1]],
            "idx766_z": [m.params[2], *m.conf_int()[2]],
            "adjR2": m.rsquared_adj,
            "adjR2_PC1_only": m0.rsquared_adj,
        },
        "SIPAS~idx766_only": {
            "idx766_z": [mo.params[1], *mo.conf_int()[1]],
            "adjR2": mo.rsquared_adj,
        },
        "SIPAS~PC1+B+idx766": {"B": [mb.params[2], *mb.conf_int()[2]]},
        "idx766~PC1+B": {
            "PC1": [me.params[1], *me.conf_int()[1]],
            "B": [me.params[2], *me.conf_int()[2]],
            "adjR2": me.rsquared_adj,
        },
    }
    # influence of single provinces on B in SIPAS ~ PC1 + B
    loo = []
    for i in range(34):
        k = np.arange(34) != i
        r = fit(y[k], [PC1[k], B[k]])
        loo.append((df.province_name_en[i], r.params[2], r.pvalues[2], r.params[1]))
    L = pd.DataFrame(loo, columns=["dropped", "B_coef", "B_p", "PC1_coef"]).sort_values(
        "B_coef"
    )
    L.round(3).to_csv(out / "A5_leave_one_province_out_B.csv", index=False)
    res["A5"] = {
        "B_range": [L.B_coef.min(), L.B_coef.max()],
        "most_influential_low": L.iloc[0].dropped,
        "most_influential_high": L.iloc[-1].dropped,
        "n_p_below_0.05": int((L.B_p < 0.05).sum()),
        "PC1_range": [L.PC1_coef.min(), L.PC1_coef.max()],
    }
    # figure: PC1 x balance, coloured by PC1-adjusted SIPAS, matched pairs connected
    resid = m0.resid
    pairs = (
        pd.read_csv(out / "A3_matched_pairs.csv")
        if (out / "A3_matched_pairs.csv").exists()
        else None
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if pairs is not None:
        ix = {n: i for i, n in enumerate(df.province_name_en)}
        for _, r in pairs.iterrows():
            a, b = ix[r.enabling_leaning], ix[r.admin_leaning]
            ax.plot([PC1[a], PC1[b]], [B[a], B[b]], color="0.6", lw=0.8, zorder=1)
    v = np.abs(resid).max()
    sc = ax.scatter(
        PC1,
        B,
        c=resid,
        cmap="RdBu",
        vmin=-v,
        vmax=v,
        s=60,
        edgecolor="k",
        lw=0.5,
        zorder=2,
    )
    for i, n in enumerate(df.province_name_en):
        ax.annotate(
            n, (PC1[i], B[i]), fontsize=6.5, xytext=(3, 3), textcoords="offset points"
        )
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("General capacity gradient (PC1)")
    ax.set_ylabel("Balance B = E − A  (>0 enabling-leaning; <0 administrative-leaning)")
    fig.colorbar(sc, label="SIPAS residual after PC1 (points)")
    ax.set_title("Matched provinces with similar PC1 and opposite balance", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "Figure_matched_pairs_PC1_balance.png", dpi=200)
    json.dump(res, open(out / "summary_extra.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))
    print(C3.round(3).to_string())
    print(L.round(3).head(4).to_string())
    print(L.round(3).tail(3).to_string())


if __name__ == "__main__":
    main()
