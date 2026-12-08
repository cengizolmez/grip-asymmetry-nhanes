"""Handgrip strength asymmetry, measurement error and mortality in older adults (NHANES 2011-2014).

Usage:  python code/run_analysis.py --data data --out results
Reproduces every number, table and the spline curves reported in the article.
"""
import argparse
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats

from build_dataset import build, design_matrix, H1, H2
from svycox import svycox, design_df, rcs, icc21, wavg, wquantile, evalue_rare, evalue_common

THRESHOLDS = [1.10, 1.15, 1.20, 1.25, 1.30]
OUTCOMES = {"dead": "all-cause", "cvdeath": "cardiovascular"}
SEED = 20261207
NREP = 50


def fmt(r):
    return f"{r[0]:.2f} ({r[1]:.2f}-{r[2]:.2f})"


class Models:
    def __init__(self, design):
        self.design = design
        self.df = design_df(design)
        self.t = stats.t.ppf(0.975, self.df)

    def fit(self, data, expo, event, extra=("weakness",), show=None):
        X = design_matrix(data, extra=extra)
        E = expo if isinstance(expo, pd.DataFrame) else data[[expo]]
        X = pd.concat([E, X], axis=1)
        X = X.loc[:, X.std() > 0]
        d = pd.concat([data[["SEQN", "W", "time", event]], X], axis=1)
        beta, cov = svycox(d, list(X.columns), self.design, event=event)
        cols = list(X.columns)
        out = {}
        for c in (show or list(E.columns)):
            i = cols.index(c)
            se = np.sqrt(cov[i, i])
            out[c] = (np.exp(beta[i]), np.exp(beta[i] - self.t * se), np.exp(beta[i] + self.t * se),
                      2 * stats.t.sf(abs(beta[i] / se), self.df))
        return out, beta, cov, cols


def table1(cc):
    cat = pd.cut(cc.ratio, [0, 1.10, 1.20, 1.30, np.inf], labels=["<=1.10", "1.10-1.20", "1.20-1.30", ">1.30"])
    rows = {}
    for lab, s in [("All", cc)] + [(c, cc[cat == c]) for c in cat.cat.categories]:
        w = s.W
        rows[lab] = {
            "n": len(s), "weighted_share_pct": 100 * w.sum() / cc.W.sum(), "age": wavg(s.RIDAGEYR, w),
            "women_pct": 100 * wavg(s.female, w), "nh_white_pct": 100 * wavg(s.race == "nhw", w),
            "less_than_hs_pct": 100 * wavg(s.edu == "lt", w), "pir_below_1.3_pct": 100 * wavg(s.pir == "low", w),
            "bmi": wavg(s.BMXBMI, w), "current_smoker_pct": 100 * wavg(s.smk == "current", w),
            "leisure_activity_pct": 100 * wavg(s.pa, w), "diabetes_pct": 100 * wavg(s.dm, w),
            "cvd_pct": 100 * wavg(s.cvd_hx, w), "cancer_pct": 100 * wavg(s.cancer, w),
            "max_grip_kg": wavg(s.gmax, w), "weakness_pct": 100 * wavg(s.weakness, w),
            "ratio_mean": wavg(s.ratio, w), "deaths": int(s.dead.sum()), "cvd_deaths": int(s.cvdeath.sum())}
    return pd.DataFrame(rows)


def measurement_error(c6):
    startR = (c6.MGATHAND == 1).to_numpy()
    R = np.column_stack([np.where(startR, c6[f"MGXH1T{t}"], c6[f"MGXH2T{t}"]) for t in [1, 2, 3]])
    L = np.column_stack([np.where(startR, c6[f"MGXH2T{t}"], c6[f"MGXH1T{t}"]) for t in [1, 2, 3]])
    w = c6.W.to_numpy()
    res = {}
    for lab, Y in [("right_kg", R), ("left_kg", L)]:
        icc, sem, *_ = icc21(Y)
        res[f"icc_{lab}"], res[f"sem_{lab}"] = icc, sem
    lr, ll = np.log(R), np.log(L)
    for lab, Y in [("right", lr), ("left", ll)]:
        res[f"within_error_pct_{lab}"] = 100 * (np.exp(icc21(Y)[1]) - 1)
    sig = icc21(np.vstack([lr, ll]))[1]                     # per-hand within-person SD (log), person-hand rows
    S = lr - ll
    icc_s, sem_s, MSR, MSE, MSC = icc21(S)
    res["icc_signed_log_ratio"] = icc_s
    res["icc_mean_of_3"] = (MSR - MSE) / (MSR + (MSC - MSE) / len(S))
    F = np.maximum(R, L) / np.minimum(R, L)
    res["icc_trial_ratio"], res["sem_trial_ratio"] = icc21(F)[:2]
    res["mean_grip_by_trial"] = [wavg((R[:, t] + L[:, t]) / 2, w) for t in range(3)]
    res["mean_ratio_by_trial"] = [wavg(F[:, t], w) for t in range(3)]
    for th in [1.10, 1.20]:
        cls = F > th
        res[f"pct_classified_differently_{th:.2f}"] = 100 * wavg(~(cls.all(1) | (~cls).all(1)), w)
    sig_u = sem_s / np.sqrt(2)
    sig_c = np.sqrt(max(sig ** 2 - sig_u ** 2, 0))
    res["sigma_hand"], res["sigma_independent"], res["sigma_shared"] = sig, sig_u, sig_c
    res["error_correlation_between_hands"] = sig_c ** 2 / sig ** 2
    return res, lr, ll, w, sig, sem_s, sig_u, sig_c


def simulations(cc, lr, ll, w, sig, sem_s, sig_u, sig_c):
    n = len(w)
    a = (lr.sum(1) + ll.sum(1)) / 6
    m = (lr - ll).mean(1)
    observed = {th: 100 * wavg(cc.ratio > th, cc.W) for th in THRESHOLDS}
    out = []

    def draw_errors(rng, corr):
        if corr:
            c = rng.normal(0, sig_c, (n, 3))
            return c + rng.normal(0, sig_u, (n, 3)), c + rng.normal(0, sig_u, (n, 3))
        return rng.normal(0, sig, (n, 3)), rng.normal(0, sig, (n, 3))

    # 1. no true asymmetry
    for corr in [False, True]:
        rng = np.random.default_rng(SEED + int(corr))
        ratios = []
        for _ in range(NREP):
            eR, eL = draw_errors(rng, corr)
            ratios.append(np.exp(np.abs((a[:, None] + eR).max(1) - (a[:, None] + eL).max(1))))
        allr, ww = np.concatenate(ratios), np.tile(w, NREP)
        for th in THRESHOLDS:
            out.append({"model": "no true asymmetry", "correlated_errors": corr, "threshold": th,
                        "simulated_prevalence_pct": 100 * wavg(allr > th, ww), "observed_prevalence_pct": observed[th]})
        out.append({"model": "no true asymmetry", "correlated_errors": corr, "threshold": "p95/p99",
                    "simulated_prevalence_pct": f"{wquantile(allr, .95, ww):.3f}/{wquantile(allr, .99, ww):.3f}"})

    # 2. true asymmetry drawn from a normal model of the signed difference
    mu_c = wavg(m, w)
    vm_c = wavg((m - mu_c) ** 2, w)
    med = wquantile(m, .5, w)
    mad = wquantile(np.abs(m - med), .5, w) * 1.4826
    for spread, mu, vm in [("robust (MAD)", med, mad ** 2), ("classical (SD)", mu_c, vm_c)]:
        tau2 = vm - sem_s ** 2 / 3
        lam = tau2 / vm
        rng = np.random.default_rng(SEED + 10 + (spread[0] == "c"))
        acc = {th: [] for th in THRESHOLDS}
        for _ in range(NREP):
            d = rng.normal(mu + lam * (m - mu), np.sqrt(lam * sem_s ** 2 / 3))
            eR, eL = draw_errors(rng, True)
            ratio = np.exp(np.abs((a[:, None] + d[:, None] / 2 + eR).max(1) - (a[:, None] - d[:, None] / 2 + eL).max(1)))
            for th in THRESHOLDS:
                pos, true = ratio > th, np.exp(np.abs(d)) > th
                acc[th].append([wavg(pos, w), wavg(true, w), wavg(pos[true], w[true]),
                                wavg(~pos[~true], w[~true]), wavg(true[pos], w[pos])])
        for th in THRESHOLDS:
            v = 100 * np.mean(acc[th], axis=0)
            out.append({"model": f"true asymmetry, {spread}", "correlated_errors": True, "threshold": th,
                        "simulated_prevalence_pct": v[0], "observed_prevalence_pct": observed[th],
                        "true_prevalence_pct": v[1], "sensitivity_pct": v[2], "specificity_pct": v[3], "ppv_pct": v[4]})
    return pd.DataFrame(out)


def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    design, cc, c6, flow = build(data_dir)
    M = Models(design)
    summary = {"flow": flow, "degrees_of_freedom": M.df}
    q99 = float(cc.ratio.quantile(.99))
    cc["r10"] = (cc.ratio - 1) / 0.10
    cc["rw"] = (cc.ratio.clip(upper=q99) - 1) / 0.10
    c6["rw"] = (c6.ratio.clip(upper=q99) - 1) / 0.10
    summary["ratio_p99"], summary["ratio_max"] = q99, float(cc.ratio.max())
    summary["deaths"], summary["cvd_deaths"] = int(cc.dead.sum()), int(cc.cvdeath.sum())
    summary["median_followup_months"] = float(cc.time.median())
    summary["followup_iqr"] = [float(cc.time.quantile(.25)), float(cc.time.quantile(.75))]
    summary["person_years"] = float(cc.time.sum() / 12)
    summary["pct_seated"] = 100 * wavg(cc.seated, cc.W)

    table1(cc).to_csv(os.path.join(out_dir, "table1_characteristics.csv"))

    me, lr, ll, w, sig, sem_s, sig_u, sig_c = measurement_error(c6)
    summary["measurement_error"] = me
    simulations(cc, lr, ll, w, sig, sem_s, sig_u, sig_c).to_csv(os.path.join(out_dir, "simulations.csv"), index=False)

    rows = []
    asym = (cc.ratio > 1.10).astype(int)
    E4 = pd.DataFrame({"asymmetry_only": ((asym == 1) & (cc.weakness == 0)).astype(int),
                       "weakness_only": ((asym == 0) & (cc.weakness == 1)).astype(int),
                       "both": ((asym == 1) & (cc.weakness == 1)).astype(int)}, index=cc.index)
    cats = pd.DataFrame({"1.10-1.20": ((cc.ratio > 1.10) & (cc.ratio <= 1.20)).astype(int),
                         "1.20-1.30": ((cc.ratio > 1.20) & (cc.ratio <= 1.30)).astype(int),
                         ">1.30": (cc.ratio > 1.30).astype(int)}, index=cc.index)
    for ev, name in OUTCOMES.items():
        for k, v in M.fit(cc, E4, ev, extra=())[0].items():
            rows.append(["four-group", k, name, *v])
        rows.append(["continuous", "per 0.10, full range", name, *M.fit(cc, "r10", ev)[0]["r10"]])
        rows.append(["continuous", "per 0.10, limited at p99", name, *M.fit(cc, "rw", ev)[0]["rw"]])
        for th in THRESHOLDS:
            d = cc.copy(); d["a"] = (d.ratio > th).astype(int)
            rows.append(["threshold", f">{th:.2f}", name, *M.fit(d, "a", ev)[0]["a"]])
        for k, v in M.fit(cc, cats, ev)[0].items():
            rows.append(["category", k, name, *v])
    t2 = pd.DataFrame(rows, columns=["analysis", "exposure", "outcome", "hr", "lo", "hi", "p"])
    t2.to_csv(os.path.join(out_dir, "table2_hazard_ratios.csv"), index=False)

    # splines
    knots = np.quantile(cc.ratio, [.05, .35, .65, .95])
    grid = np.round(np.arange(1.00, 1.501, 0.01), 2)
    curves, spl = [], {"knots": knots.tolist(), "reference_ratio": 1.05}
    for ev, name in OUTCOMES.items():
        B = rcs(cc.ratio.to_numpy(), knots)
        E = pd.DataFrame(B, columns=[f"s{i}" for i in range(B.shape[1])], index=cc.index)
        _, beta, cov, cols = M.fit(cc, E, ev)
        ix = [cols.index(c) for c in E.columns]
        bb, V = beta[ix], cov[np.ix_(ix, ix)]
        k = len(bb)
        spl[f"p_overall_{name}"] = float(stats.f.sf(bb @ np.linalg.solve(V, bb) / k, k, M.df))
        spl[f"p_nonlinear_{name}"] = float(stats.f.sf(bb[1:] @ np.linalg.solve(V[1:, 1:], bb[1:]) / (k - 1), k - 1, M.df))
        G = rcs(grid, knots) - rcs(np.array([1.05]), knots)
        lp = G @ bb
        se = np.sqrt(np.einsum("ij,jk,ik->i", G, V, G))
        curves.append(pd.DataFrame({"outcome": name, "ratio": grid, "hr": np.exp(lp),
                                    "lo": np.exp(lp - M.t * se), "hi": np.exp(lp + M.t * se)}))
    pd.concat(curves).to_csv(os.path.join(out_dir, "figure1_spline_curves.csv"), index=False)
    summary["spline"] = spl

    # consistency across trials
    for t in [1, 2, 3]:
        c6[f"tr{t}"] = np.maximum(c6[f"MGXH1T{t}"], c6[f"MGXH2T{t}"]) / np.minimum(c6[f"MGXH1T{t}"], c6[f"MGXH2T{t}"])
    rows = []
    for th in [1.10, 1.20]:
        n_as = sum((c6[f"tr{t}"] > th).astype(int) for t in [1, 2, 3])
        E = pd.DataFrame({"inconsistent": n_as.isin([1, 2]).astype(int), "consistent": (n_as == 3).astype(int)}, index=c6.index)
        grp = np.select([n_as == 0, n_as.isin([1, 2]), n_as == 3], ["none", "inconsistent", "consistent"], "x")
        for ev, name in OUTCOMES.items():
            o1 = M.fit(c6, E, ev)[0]
            o2 = M.fit(c6, pd.concat([E, c6[["rw"]]], axis=1), ev, show=["inconsistent", "consistent"])[0]
            for g in ["none", "inconsistent", "consistent"]:
                mk = grp == g
                rows.append({"threshold": th, "group": g, "outcome": name, "n": int(mk.sum()),
                             "weighted_pct": 100 * c6.W[mk].sum() / c6.W.sum(), "mean_ratio": wavg(c6.ratio[mk], c6.W[mk]),
                             "hr": fmt(o1[g]) if g != "none" else "reference",
                             "hr_adjusted_for_ratio": fmt(o2[g]) if g != "none" else "reference"})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "table3_consistency.csv"), index=False)

    # sensitivity analyses
    def battery(d, label, extra=("weakness",)):
        row = {"analysis": label, "n": len(d), "deaths": int(d.dead.sum()), "cvd_deaths": int(d.cvdeath.sum())}
        for ev, name in OUTCOMES.items():
            for th in [1.10, 1.20]:
                d2 = d.copy(); d2["a"] = (d2.ratio > th).astype(int)
                row[f"{name} >{th:.2f}"] = fmt(M.fit(d2, "a", ev, extra=extra)[0]["a"])
            row[f"{name} per 0.10"] = fmt(M.fit(d, "rw", ev, extra=extra)[0]["rw"])
        return row
    gz = cc.copy()
    for s in [0, 1]:
        mk = gz.female == s
        mu = wavg(gz.gmax[mk], gz.W[mk]); sd = np.sqrt(wavg((gz.gmax[mk] - mu) ** 2, gz.W[mk]))
        gz.loc[mk, "gz"] = (gz.gmax[mk] - mu) / sd
    sens = [battery(cc, "Main analysis"),
            battery(cc[cc.qeffort == 0], "Excluding questionable effort"),
            battery(cc[cc.seated == 0], "Excluding seated testing"),
            battery(cc[(cc.handpain == 0) & (cc.handsurg == 0)], "Excluding hand pain or hand surgery"),
            battery(cc[cc.stroke != 1], "Excluding previous stroke"),
            battery(cc[cc.arth.notna()], "Additionally adjusted for arthritis", extra=("weakness", "arth")),
            battery(cc[(cc.qeffort == 0) & (cc.seated == 0) & (cc.handpain == 0) & (cc.handsurg == 0) & (cc.stroke != 1)],
                    "All exclusions combined"),
            battery(cc[~((cc.dead == 1) & (cc.time < 24))], "Excluding deaths in the first 24 months"),
            battery(gz, "Grip strength z-score instead of weakness", extra=("gz",))]
    pd.DataFrame(sens).to_csv(os.path.join(out_dir, "table4_sensitivity.csv"), index=False)

    # direction of asymmetry (dominant vs non-dominant hand stronger)
    g = cc[cc.MGD130.isin([1, 2])].copy()
    dom = {"n_handedness_known": len(g)}
    for th in [1.10, 1.20]:
        asy = g.ratio > th
        domstr = g.domg >= g.ndomg
        E = pd.DataFrame({"dominant_stronger": (asy & domstr).astype(int), "nondominant_stronger": (asy & ~domstr).astype(int)}, index=g.index)
        dom[f"{th:.2f}_n"] = E.sum().astype(int).to_dict()
        dom[f"{th:.2f}_pct_nondominant_among_asymmetric"] = 100 * wavg(E.nondominant_stronger[asy], g.W[asy])
        for ev, name in OUTCOMES.items():
            dom[f"{th:.2f}_{name}"] = {k: fmt(v) for k, v in M.fit(g, E, ev)[0].items()}
    summary["dominance"] = dom

    cat = t2[(t2.analysis == "category") & (t2.exposure == ">1.30")].set_index("outcome")
    summary["e_values_ratio_above_1.30"] = {
        "all-cause": [evalue_common(cat.loc["all-cause", "hr"]), evalue_common(cat.loc["all-cause", "lo"])],
        "cardiovascular": [evalue_rare(cat.loc["cardiovascular", "hr"]), evalue_rare(cat.loc["cardiovascular", "lo"])]}

    # file for the R validation script (full design, domain indicator)
    X = design_matrix(cc, extra=("weakness",))
    rfile = pd.concat([cc[["SEQN", "time", "dead", "cvdeath", "ratio"]], X], axis=1)
    rfile["a110"] = (cc.ratio > 1.10).astype(int)
    rfile["a120"] = (cc.ratio > 1.20).astype(int)
    rfile["r10"] = cc.r10
    rfile["rw"] = cc.rw
    fr = design.merge(rfile, on="SEQN", how="left")
    fr["dom"] = fr.time.notna().astype(int)
    fr.to_csv(os.path.join(out_dir, "analysis_data_for_R.csv"), index=False)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
