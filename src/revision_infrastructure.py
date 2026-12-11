import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score


def main():
    """C4: Infrastructure pillar without its two PAPI-sourced indicators (3.1.2 E-governance, 3.2.3
    Environmental governance; PII 2025 report, Table 19). Component scores typed from Table 19
    (parsed from the official PDF text and matched to the dataset by the pillar score).
    Usage: python revision_analyses_c4.py <package folder> <out folder> <pii_table19.csv>
    """
    root, out, t19 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    ENA = ["pii_hc_rd", "pii_infrastructure"]
    ADM = [
        "par_institution",
        "par_organization",
        "par_civil_service",
        "par_public_finance",
    ]
    df = pd.read_csv(
        root / "data/final/vietnam_governance_capacity_citizen_value_v3.csv",
        dtype={"province_id": str},
    )
    T = pd.read_csv(t19)
    df = df.merge(
        T, left_on="pii_infrastructure", right_on="pillar3", validate="one_to_one"
    )
    assert len(df) == 34
    # check the published aggregation: pillar = mean(group 3.1, group 3.2), groups = mean of their indicators
    recon = ((df.i311 + df.i312) / 2 + (df.i321 + df.i322 + df.i323) / 3) / 2
    print(
        "max abs reconstruction error of pillar 3:",
        float((recon - df.pillar3).abs().max()),
    )
    df["infra_no_papi"] = (df.i311 + (df.i321 + df.i322) / 2) / 2
    df["infra_papi_part"] = (df.i312 + df.i323) / 2
    y = df.sipas_overall.to_numpy()

    def z(m):
        m = np.asarray(m, float)
        return (m - m.mean(0)) / m.std(0)

    def run(infra_col):
        cols = ["pii_hc_rd", infra_col] + ADM
        Z = z(df[cols])
        E, A = Z[:, :2].mean(1), Z[:, 2:].mean(1)
        B = E - A
        p = PCA().fit(Z)
        pc = p.transform(Z)[:, 0] * (1 if p.components_[0].sum() > 0 else -1)
        m0 = sm.OLS(y, sm.add_constant(pc)).fit(cov_type="HC3", use_t=True)
        m1 = sm.OLS(y, sm.add_constant(np.column_stack([pc, B]))).fit(
            cov_type="HC3", use_t=True
        )
        lab = AgglomerativeClustering(5, linkage="ward").fit_predict(
            np.column_stack([E, A])
        )
        return (
            dict(
                pc1_var=p.explained_variance_ratio_[0],
                rho=stats.spearmanr(pc, y)[0],
                PC1=[m0.params[1], *m0.conf_int()[1]],
                adjR2=m0.rsquared_adj,
                B=[m1.params[2], *m1.conf_int()[2]],
                dAdjR2=m1.rsquared_adj - m0.rsquared_adj,
                r_EA=np.corrcoef(E, A)[0, 1],
                r_enabling_items=np.corrcoef(Z[:, 0], Z[:, 1])[0, 1],
            ),
            lab,
            pc,
        )

    a, la, pca_ = run("pii_infrastructure")
    b, lb, pcb = run("infra_no_papi")
    res = {
        "main": a,
        "infra_without_PAPI_indicators": b,
        "ARI_profiles": adjusted_rand_score(la, lb),
        "corr_PC1_main_vs_alt": float(np.corrcoef(pca_, pcb)[0, 1]),
        "rho_SIPAS_with_PAPI_part": list(stats.spearmanr(df.infra_papi_part, y)),
        "rho_SIPAS_with_nonPAPI_part": list(stats.spearmanr(df.infra_no_papi, y)),
        "rho_SIPAS_i312_egov": list(stats.spearmanr(df.i312, y)),
        "rho_SIPAS_i323_env": list(stats.spearmanr(df.i323, y)),
    }
    json.dump(res, open(out / "summary_c4.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
