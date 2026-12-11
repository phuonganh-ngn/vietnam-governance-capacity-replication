import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)
from statsmodels.stats.multitest import multipletests


def main():
    """Revision analyses for JAPP manuscript (reviewer responses R1.2-R1.4, R2.2-R2.3).

    Reads the authors' locked V3 dataset (34 units) and SIPAS components / GRDP.
    Reproduces E_i, A_i, PC1 and the Ward k=5 construct profiles, then runs:
     A1 nested OLS (HC3) SIPAS ~ PC1 [+ B | + profile dummies | + lnGRDP], bootstrap CI for B
     A2 permutation test of profile differences in PC1-adjusted SIPAS
     A3 matched province pairs (similar PC1, opposite balance)
     A4 SIPAS components ~ PC1 + B (BH-adjusted)
     B1 construct-space metrics for k = 2..8
     B2 bootstrap stability of the *selected k* (simplified rule) vs fixed-k ARI
     B3 nesting of k=2 within k=5
     B4 sensitivity of k=5 to scaling, algorithm, six-indicator space
     B5 null-reference test: silhouette under a unimodal bivariate normal
     C1 leave-one-indicator-out; C2 alternative / random weights
     D1 merged vs unchanged units
    Usage: python revision_analyses.py <package folder> <output folder>
    """

    SEED = 2026
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    ENA = ["pii_hc_rd", "pii_infrastructure"]
    ADM = [
        "par_institution",
        "par_organization",
        "par_civil_service",
        "par_public_finance",
    ]
    CAP = ENA + ADM
    df = pd.read_csv(
        root / "data/final/vietnam_governance_capacity_citizen_value_v3.csv",
        dtype={"province_id": str},
    )
    comp = pd.read_csv(
        root / "data/context/sipas_components_2025.csv", dtype={"province_id": str}
    )
    grdp = pd.read_csv(
        root / "data/context/grdp_per_capita_official.csv", dtype={"province_id": str}
    )[["province_id", "grdp_per_capita"]]
    df = df.merge(grdp, on="province_id", validate="one_to_one")
    assert len(df) == 34
    y = df["sipas_overall"].to_numpy()
    lngrdp = np.log(df["grdp_per_capita"].to_numpy())

    def zscore(m):  # population SD, as sklearn StandardScaler
        m = np.asarray(m, float)
        return (m - m.mean(0)) / m.std(0)

    def build(raw, ena=ENA, adm=ADM, w_e=None, w_a=None, scaler="z"):
        if scaler == "z":
            Z = pd.DataFrame(zscore(raw[CAP]), columns=CAP)
        elif scaler == "minmax":
            r = raw[CAP]
            Z = (r - r.min()) / (r.max() - r.min())
            Z = pd.DataFrame(
                zscore(Z), columns=CAP
            )  # rescale after min-max so blocks are comparable
        elif scaler == "rank":
            Z = pd.DataFrame(zscore(raw[CAP].rank()), columns=CAP)
        elif scaler == "robust":
            r = raw[CAP]
            q = r.quantile([0.25, 0.5, 0.75])
            Z = (r - q.loc[0.5]) / (q.loc[0.75] - q.loc[0.25])
        w_e = (
            np.ones(len(ena)) / len(ena)
            if w_e is None
            else np.asarray(w_e) / np.sum(w_e)
        )
        w_a = (
            np.ones(len(adm)) / len(adm)
            if w_a is None
            else np.asarray(w_a) / np.sum(w_a)
        )
        E = Z[ena].to_numpy() @ w_e
        A = Z[adm].to_numpy() @ w_a
        return Z, E, A

    def pc1_of(Z):
        p = PCA().fit(Z)
        s = p.transform(Z)[:, 0]
        if p.components_[0].sum() < 0:
            s = -s
        return s, p

    def canon(labels, X):
        # order clusters by mean of construct sum so labels are comparable
        order = pd.Series(X.sum(1)).groupby(labels).mean().sort_values().index
        m = {old: new for new, old in enumerate(order)}
        return np.array([m[l] for l in labels])

    def ward(X, k):
        return canon(
            AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X), X
        )

    def ols(yv, cols, names):
        X = sm.add_constant(np.column_stack(cols))
        r = sm.OLS(yv, X).fit(cov_type="HC3", use_t=True)
        return r, dict(zip(["const"] + names, r.params))

    res = {}
    Z, E, A = build(df)
    B = E - A
    PC1, pca = pc1_of(Z)
    CA = np.column_stack([E, A])
    prof = ward(CA, 5)
    sizes = np.bincount(prof)
    res["reproduction"] = {
        "pc1_var": float(pca.explained_variance_ratio_[0]),
        "profile_sizes": sizes.tolist(),
        "silhouette_k5": float(silhouette_score(CA, prof)),
    }
    # profile labels from author's rule
    gen = Z.mean(1).to_numpy()
    cent = pd.DataFrame({"E": E, "A": A, "G": gen, "prof": prof}).groupby("prof").mean()

    def pname(e, a, g):
        b = e - a
        if e >= 0.75 and a >= 0.75:
            return "Broad-based higher"
        if e <= -0.75 and a <= -0.75:
            return "Broad-based constrained"
        if b >= 0.35:
            return "Enabling-leaning"
        if b <= -0.35:
            return (
                "Higher-cap admin-leaning"
                if g >= 0.25
                else (
                    "Lower-cap admin-leaning" if g <= -0.25 else "Admin-leaning (avg)"
                )
            )
        return "Balanced"

    names = {i: pname(*cent.loc[i, ["E", "A", "G"]]) for i in cent.index}
    df["E"], df["A"], df["B"], df["PC1"], df["profile"] = (
        E,
        A,
        B,
        PC1,
        [names[p] for p in prof],
    )
    cent["name"] = [names[i] for i in cent.index]
    cent["n"] = sizes
    cent.round(3).to_csv(out / "T0_profile_centroids.csv")

    # ---------- A1 nested models ----------
    rows = []

    def add(label, r, k_extra):
        rows.append(
            {
                "model": label,
                "R2": r.rsquared,
                "adjR2": r.rsquared_adj,
                "AIC": r.aic,
                "BIC": r.bic,
                "PC1_coef": r.params[1],
                "PC1_lo": r.conf_int()[1][0],
                "PC1_hi": r.conf_int()[1][1],
                "extra_terms": k_extra,
            }
        )

    m0, _ = ols(y, [PC1], ["PC1"])
    add("M0 PC1", m0, "")
    m1, _ = ols(y, [PC1, B], ["PC1", "B"])
    add(
        "M1 PC1 + B",
        m1,
        f"B={m1.params[2]:.3f} [{m1.conf_int()[2][0]:.3f},{m1.conf_int()[2][1]:.3f}] p={m1.pvalues[2]:.3f}",
    )
    D = (
        pd.get_dummies(df["profile"])
        .drop(columns="Broad-based constrained")
        .astype(float)
    )
    m2, _ = ols(y, [PC1] + [D[c] for c in D], ["PC1"] + list(D))
    f_test = sm.OLS(
        y, sm.add_constant(np.column_stack([PC1] + [D[c] for c in D]))
    ).fit()
    f_restr = sm.OLS(y, sm.add_constant(PC1)).fit()
    F = ((f_restr.ssr - f_test.ssr) / D.shape[1]) / (f_test.ssr / f_test.df_resid)
    pF = 1 - stats.f.cdf(F, D.shape[1], f_test.df_resid)
    add(
        "M2 PC1 + profile dummies",
        m2,
        f"joint F({D.shape[1]},{int(f_test.df_resid)})={F:.2f} p={pF:.3f}",
    )
    m3, _ = ols(y, [PC1, B, lngrdp], ["PC1", "B", "lnGRDP"])
    add(
        "M3 PC1 + B + lnGRDP",
        m3,
        f"B={m3.params[2]:.3f} [{m3.conf_int()[2][0]:.3f},{m3.conf_int()[2][1]:.3f}]",
    )
    mEA, _ = ols(y, [E, A], ["E", "A"])
    add(
        "M4 E + A (no PC1)",
        mEA,
        f"E={mEA.params[1]:.3f} [{mEA.conf_int()[1][0]:.3f},{mEA.conf_int()[1][1]:.3f}]; A={mEA.params[2]:.3f} [{mEA.conf_int()[2][0]:.3f},{mEA.conf_int()[2][1]:.3f}]",
    )
    # bootstrap CI for B and delta adjR2
    bb, dd = [], []
    for _ in range(5000):
        i = rng.integers(0, 34, 34)
        r0 = sm.OLS(y[i], sm.add_constant(PC1[i])).fit()
        r1 = sm.OLS(y[i], sm.add_constant(np.column_stack([PC1[i], B[i]]))).fit()
        bb.append(r1.params[2])
        dd.append(r1.rsquared_adj - r0.rsquared_adj)
    A1 = pd.DataFrame(rows)
    A1.round(4).to_csv(out / "A1_nested_models.csv", index=False)
    # Wald test of E = A in M4 (i.e., composition matters given a level)
    wald = mEA.t_test("x1 - x2 = 0")
    res["A1"] = {
        "B_boot_CI": np.percentile(bb, [2.5, 97.5]).round(3).tolist(),
        "dAdjR2_M1_minus_M0": float(m1.rsquared_adj - m0.rsquared_adj),
        "dAdjR2_boot_CI": np.percentile(dd, [2.5, 97.5]).round(3).tolist(),
        "profiles_joint_F": float(F),
        "profiles_joint_p": float(pF),
        "E_minus_A_in_M4": float(wald.effect[0]),
        "E_minus_A_p": float(wald.pvalue),
    }

    # ---------- A2 permutation on PC1-adjusted SIPAS ----------
    resid = m0.resid

    def eta2(v, g):
        gm = pd.Series(v).groupby(g).mean()
        n = pd.Series(v).groupby(g).size()
        return float((n * (gm - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())

    obs = eta2(resid, prof)
    perm = np.array([eta2(resid, rng.permutation(prof)) for _ in range(10000)])
    kw = stats.kruskal(*[resid[prof == g] for g in range(5)])
    raw_eta = eta2(y, prof)
    A2 = pd.DataFrame(
        {
            "profile": [names[g] for g in range(5)],
            "n": sizes,
            "mean_SIPAS": [y[prof == g].mean() for g in range(5)],
            "mean_PC1": [PC1[prof == g].mean() for g in range(5)],
            "mean_resid_after_PC1": [resid[prof == g].mean() for g in range(5)],
        }
    )
    A2.round(3).to_csv(out / "A2_profile_residuals.csv", index=False)
    res["A2"] = {
        "eta2_raw_SIPAS": raw_eta,
        "eta2_resid": obs,
        "perm_p": float((perm >= obs).mean()),
        "KW_H_resid": float(kw.statistic),
        "KW_p_resid": float(kw.pvalue),
    }

    # ---------- A3 matched pairs ----------
    sdp = PC1.std()
    cands = []
    for i in range(34):
        for j in range(i + 1, 34):
            if abs(PC1[i] - PC1[j]) < 0.25 * sdp and np.sign(B[i]) != np.sign(B[j]):
                cands.append((abs(B[i] - B[j]), i, j))
    cands.sort(reverse=True)
    used, pairs = set(), []
    for d, i, j in cands:
        if i in used or j in used:
            continue
        used |= {i, j}
        e, a = (i, j) if B[i] > B[j] else (j, i)  # e = enabling-leaning member
        pairs.append(
            {
                "enabling_leaning": df.province_name_en[e],
                "admin_leaning": df.province_name_en[a],
                "PC1_e": PC1[e],
                "PC1_a": PC1[a],
                "B_e": B[e],
                "B_a": B[a],
                "SIPAS_e": y[e],
                "SIPAS_a": y[a],
                "SIPAS_diff_e_minus_a": y[e] - y[a],
                "resid_diff_e_minus_a": resid[e] - resid[a],
            }
        )
    P = pd.DataFrame(pairs)
    P.round(3).to_csv(out / "A3_matched_pairs.csv", index=False)
    wil = stats.wilcoxon(P["resid_diff_e_minus_a"]) if len(P) >= 5 else None
    res["A3"] = {
        "n_pairs": len(P),
        "caliper_PC1": float(0.25 * sdp),
        "mean_SIPAS_diff_e_minus_a": float(P["SIPAS_diff_e_minus_a"].mean()),
        "n_admin_higher": int((P["SIPAS_diff_e_minus_a"] < 0).sum()),
        "wilcoxon_p_resid": None if wil is None else float(wil.pvalue),
    }

    # ---------- A4 components ----------
    cc = [c for c in comp.columns if c.startswith("sipas_") and c != "sipas_overall"]
    cm = df[["province_id"]].merge(comp, on="province_id")
    rows = []
    for c in cc:
        r, _ = ols(cm[c].to_numpy(), [PC1, B], ["PC1", "B"])
        rows.append(
            {
                "component": c,
                "PC1": r.params[1],
                "B": r.params[2],
                "B_lo": r.conf_int()[2][0],
                "B_hi": r.conf_int()[2][1],
                "B_p": r.pvalues[2],
            }
        )
    A4 = pd.DataFrame(rows)
    A4["B_p_BH"] = multipletests(A4["B_p"], method="fdr_bh")[1]
    A4.round(4).to_csv(out / "A4_components_PC1_B.csv", index=False)
    res["A4"] = {
        "min_BH_p": float(A4["B_p_BH"].min()),
        "n_neg_B": int((A4["B"] < 0).sum()),
    }

    # ---------- B1 k = 2..8 ----------
    def metrics(X, k):
        l = ward(X, k)
        km = KMeans(k, n_init=50, random_state=SEED + k).fit_predict(X)
        return {
            "k": k,
            "sil": silhouette_score(X, l),
            "CH": calinski_harabasz_score(X, l),
            "DB": davies_bouldin_score(X, l),
            "ARI_kmeans": adjusted_rand_score(l, km),
            "min_size": int(np.bincount(l).min()),
            "ratio": np.bincount(l).max() / np.bincount(l).min(),
        }

    B1 = pd.DataFrame([metrics(CA, k) for k in range(2, 9)])

    def select_k(Bt, kmax, minsize=3):
        t = Bt[(Bt.k <= kmax) & (Bt.min_size >= minsize)].copy()
        if t.empty:
            return np.nan
        t["rs"] = (
            t.sil.rank(ascending=False)
            + t.CH.rank(ascending=False)
            + t.DB.rank()
            + t.ARI_kmeans.rank(ascending=False)
            + t.ratio.rank()
        )
        return int(t.sort_values(["rs", "k"]).iloc[0].k)

    res["B1"] = {
        "selected_k_2to5_min3": select_k(B1, 5),
        "selected_k_2to8_min3": select_k(B1, 8),
        "selected_k_2to5_min5": select_k(B1, 5, 5),
        "selected_k_2to8_min5": select_k(B1, 8, 5),
    }
    B1.round(4).to_csv(out / "B1_k2to8_construct_space.csv", index=False)

    # ---------- B2 stability of selected k vs fixed k ----------
    selk, fixari = [], []
    for _ in range(500):
        i = rng.integers(0, 34, 34)
        Zi, Ei, Ai = build(df.iloc[i].reset_index(drop=True))
        X = np.column_stack([Ei, Ai])
        try:
            Bt = pd.DataFrame([metrics(X, k) for k in range(2, 9)])
            selk.append(select_k(Bt, 5))
        except Exception:
            selk.append(np.nan)
        li = ward(X, 5)
        u, first = np.unique(i, return_index=True)
        fixari.append(adjusted_rand_score(prof[u], li[first]))
    sk = pd.Series(selk).value_counts(normalize=True).sort_index()
    res["B2"] = {
        "selected_k_freq_rule2to5": {int(k): round(float(v), 3) for k, v in sk.items()},
        "fixed_k5_ARI_median": float(np.median(fixari)),
        "fixed_k5_ARI_IQR": np.percentile(fixari, [25, 75]).round(3).tolist(),
    }

    # ---------- B3 nesting ----------
    k2 = ward(CA, 2)
    res["B3_crosstab_k2_x_k5"] = pd.crosstab(
        pd.Series(k2, name="k2"), pd.Series([names[p] for p in prof], name="k5")
    ).to_dict()

    # ---------- B4 sensitivity ----------
    sens = []
    for sc in ["minmax", "rank", "robust"]:
        _, Es, As = build(df, scaler=sc)
        sens.append(
            {
                "variant": f"scaler={sc}",
                "ARI_vs_main": adjusted_rand_score(
                    prof, ward(np.column_stack([Es, As]), 5)
                ),
            }
        )
    sens.append(
        {
            "variant": "k-means k=5",
            "ARI_vs_main": adjusted_rand_score(
                prof, KMeans(5, n_init=100, random_state=SEED).fit_predict(CA)
            ),
        }
    )
    gm = GaussianMixture(5, n_init=20, random_state=SEED).fit(CA)
    sens.append(
        {
            "variant": "Gaussian mixture k=5",
            "ARI_vs_main": adjusted_rand_score(prof, gm.predict(CA)),
        }
    )
    sens.append(
        {
            "variant": "Ward on 6 indicators k=5",
            "ARI_vs_main": adjusted_rand_score(prof, ward(Z.to_numpy(), 5)),
        }
    )
    bic = [
        GaussianMixture(k, n_init=20, random_state=SEED).fit(CA).bic(CA)
        for k in range(1, 7)
    ]
    res["B4_GMM_BIC_best_k"] = int(np.argmin(bic) + 1)
    res["B4_GMM_BIC"] = [round(b, 2) for b in bic]
    pd.DataFrame(sens).round(3).to_csv(out / "B4_sensitivity.csv", index=False)

    # ---------- B5 null reference ----------
    cov = np.cov(CA.T)
    nsil, nsel = [], []
    for _ in range(1000):
        X = rng.multivariate_normal([0, 0], cov, 34)
        nsil.append(silhouette_score(X, ward(X, 5)))
    nsil = np.array(nsil)
    obs_sil = silhouette_score(CA, prof)
    res["B5"] = {
        "obs_sil_k5": float(obs_sil),
        "null_mean": float(nsil.mean()),
        "null_95pct": float(np.percentile(nsil, 95)),
        "p": float((nsil >= obs_sil).mean()),
    }
    # same for six-indicator space
    cov6 = np.cov(Z.to_numpy().T)
    obs6 = silhouette_score(Z.to_numpy(), ward(Z.to_numpy(), 2))
    n6 = np.array(
        [
            silhouette_score(X, ward(X, 2))
            for X in (
                rng.multivariate_normal(np.zeros(6), cov6, 34) for _ in range(1000)
            )
        ]
    )
    res["B5_six_k2"] = {
        "obs": float(obs6),
        "null_95pct": float(np.percentile(n6, 95)),
        "p": float((n6 >= obs6).mean()),
    }

    # ---------- C1 leave-one-indicator-out / C2 weights ----------
    rows = []
    for drop in CAP:
        ena = [c for c in ENA if c != drop]
        adm = [c for c in ADM if c != drop]
        Zd, Ed, Ad = build(df, ena, adm)
        P1, _ = pc1_of(Zd[ena + adm])
        r, _ = ols(y, [P1, Ed - Ad], ["PC1", "B"])
        rows.append(
            {
                "dropped": drop,
                "PC1_SIPAS_rho": stats.spearmanr(P1, y)[0],
                "PC1_coef": r.params[1],
                "B_coef": r.params[2],
                "B_p": r.pvalues[2],
                "ARI_profiles": adjusted_rand_score(
                    prof, ward(np.column_stack([Ed, Ad]), 5)
                ),
            }
        )
    load = np.abs(pca.components_[0])
    Ze, Ee, Ae = build(df, w_e=load[:2], w_a=load[2:])
    r, _ = ols(y, [PC1, Ee - Ae], ["PC1", "B"])
    rows.append(
        {
            "dropped": "(PCA-loading weights)",
            "PC1_SIPAS_rho": stats.spearmanr(PC1, y)[0],
            "PC1_coef": r.params[1],
            "B_coef": r.params[2],
            "B_p": r.pvalues[2],
            "ARI_profiles": adjusted_rand_score(
                prof, ward(np.column_stack([Ee, Ae]), 5)
            ),
        }
    )
    C1 = pd.DataFrame(rows)
    C1.round(4).to_csv(out / "C1_leave_one_indicator_out.csv", index=False)
    bw, aw = [], []
    for _ in range(1000):
        _, Er, Ar = build(
            df, w_e=rng.dirichlet(np.ones(2)), w_a=rng.dirichlet(np.ones(4))
        )
        r, _ = ols(y, [PC1, Er - Ar], ["PC1", "B"])
        bw.append(r.params[2])
        aw.append(adjusted_rand_score(prof, ward(np.column_stack([Er, Ar]), 5)))
    res["C2_random_weights"] = {
        "B_coef_2.5_50_97.5": np.percentile(bw, [2.5, 50, 97.5]).round(3).tolist(),
        "share_B_negative": float((np.array(bw) < 0).mean()),
        "ARI_median_IQR": np.percentile(aw, [50, 25, 75]).round(3).tolist(),
    }

    # ---------- D1 merged vs unchanged ----------
    UNCHANGED = {
        "Ha Noi",
        "Hue",
        "Cao Bang",
        "Dien Bien",
        "Ha Tinh",
        "Lai Chau",
        "Lang Son",
        "Nghe An",
        "Quang Ninh",
        "Thanh Hoa",
        "Son La",
    }  # Resolution 202/2025/QH15 (verify)
    merged = (~df.province_name_en.isin(UNCHANGED)).astype(float).to_numpy()
    assert merged.sum() == 23
    r, _ = ols(y, [PC1, merged], ["PC1", "merged"])
    r2, _ = ols(y, [PC1, B, merged], ["PC1", "B", "merged"])
    ct = pd.crosstab(df["profile"], merged.astype(int))
    res["D1"] = {
        "merged_coef": float(r.params[2]),
        "merged_CI": r.conf_int()[2].round(3).tolist(),
        "PC1_coef_with_merged": float(r.params[1]),
        "B_coef_with_merged": float(r2.params[2]),
        "B_p_with_merged": float(r2.pvalues[2]),
        "profile_by_merged": ct.to_dict(),
        "chi2_p": float(stats.chi2_contingency(ct)[1]),
    }

    # ---------- B6 re-standardized construct space (E*, A*) ----------
    CAs = zscore(CA)
    res["B6_restandardized"] = {
        "ARI_k5_vs_main": float(adjusted_rand_score(prof, ward(CAs, 5))),
        "k2_sizes_main": np.bincount(ward(CA, 2)).tolist(),
        "k2_sizes_restandardized": np.bincount(ward(CAs, 2)).tolist(),
        "sil_k5_restandardized": float(silhouette_score(CAs, ward(CAs, 5))),
    }
    res["A0_descriptives"] = {
        "rho_B_PC1": list(stats.spearmanr(B, PC1)),
        "rho_E_SIPAS": float(stats.spearmanr(E, y)[0]),
        "rho_A_SIPAS": float(stats.spearmanr(A, y)[0]),
        "rho_B_SIPAS": list(stats.spearmanr(B, y)),
        "partial_R2_B": float(
            1
            - sm.OLS(y, sm.add_constant(np.column_stack([PC1, B]))).fit().ssr
            / sm.OLS(y, sm.add_constant(PC1)).fit().ssr
        ),
    }
    mg, _ = ols(y, [PC1, lngrdp], ["PC1", "lnGRDP"])
    res["A0_grdp_model"] = {
        "PC1": [float(mg.params[1]), *map(float, mg.conf_int()[1])],
        "adjR2": float(mg.rsquared_adj),
    }
    df[
        [
            "province_id",
            "province_name_en",
            "E",
            "A",
            "B",
            "PC1",
            "profile",
            "sipas_overall",
        ]
    ].round(4).to_csv(out / "T0_membership.csv", index=False)
    json.dump(res, open(out / "summary.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))
    print(A1.round(3).to_string())
    print(A2.round(3).to_string())
    print(P.round(2).to_string())
    print(A4.round(3).to_string())
    print(B1.round(3).to_string())
    print(pd.DataFrame(sens).round(3).to_string())
    print(C1.round(3).to_string())
    print(cent.round(3).to_string())


if __name__ == "__main__":
    main()
