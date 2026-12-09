"""Handgrip strength asymmetry, overall grip strength and mortality in older adults (NHANES 2011-2014).

Usage:  python code/run_analysis.py --data data --out results
Reproduces every number, table and the spline curves reported in the article.

Primary exposure: absolute log ratio of right- to left-hand maximal strength, |log(R/L)|,
per 0.1 log units (equal to the log of the stronger/weaker ratio). Overall strength:
mean of the two hands' log maximal strength.
"""
import argparse
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from build_dataset import build, load_all, design_matrix
from svycox import svycox, design_df, rcs, icc21, wavg, wquantile

THRESHOLDS = [1.10, 1.20, 1.30]
OUTCOMES = {"dead": "all-cause", "cvdeath": "cardiovascular"}
SEED = 20261207
NREP = 50
NBOOT = 1000


def fmt(r):
    return f"{r[0]:.2f} ({r[1]:.2f}-{r[2]:.2f})"


class Models:
    def __init__(self, design):
        self.design = design
        self.df = design_df(design)
        self.t = stats.t.ppf(0.975, self.df)

    def fit(self, data, expo, event, extra=("weakness",), show=None, covariates=None):
        X = design_matrix(data, extra=extra)
        if covariates is not None:
            X = X[[c for c in X.columns if c in covariates or c in extra]]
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

    def wald(self, beta, cov, cols, names, skip_first=False):
        ix = [cols.index(c) for c in names][1 if skip_first else 0:]
        b, V = beta[ix], cov[np.ix_(ix, ix)]
        return float(stats.f.sf(b @ np.linalg.solve(V, b) / len(b), len(b), self.df))


def add_exposures(d):
    d = d.copy()
    d["la10"] = np.abs(np.log(d.right) - np.log(d.left)) / 0.1          # |log(R/L)| per 0.1
    lmean = (np.log(d.right) + np.log(d.left)) / 2
    d["lm10"] = (lmean - lmean.mean()) / 0.1                              # mean log strength per 0.1
    d["lw10"] = (np.log(d.weak) - np.log(d.weak).mean()) / 0.1            # weaker hand
    d["ls10"] = (np.log(d.strong) - np.log(d.strong).mean()) / 0.1        # stronger hand
    return d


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
            "stronger_hand_kg": wavg(s.strong, w), "weaker_hand_kg": wavg(s.weak, w),
            "weakness_pct": 100 * wavg(s.weakness, w), "ratio_mean": wavg(s.ratio, w),
            "deaths": int(s.dead.sum()), "cvd_deaths": int(s.cvdeath.sum())}
    return pd.DataFrame(rows)


def trial_arrays(c6):
    startR = (c6.MGATHAND == 1).to_numpy()
    R = np.column_stack([np.where(startR, c6[f"MGXH1T{t}"], c6[f"MGXH2T{t}"]) for t in [1, 2, 3]])
    L = np.column_stack([np.where(startR, c6[f"MGXH2T{t}"], c6[f"MGXH1T{t}"]) for t in [1, 2, 3]])
    return R, L, c6.W.to_numpy()


def reliability(R, L, w):
    lr, ll = np.log(R), np.log(L)
    S = lr - ll
    F = np.maximum(R, L) / np.minimum(R, L)

    def once(idx):
        o = {}
        o["icc_right_kg"], o["sem_right_kg"] = icc21(R[idx])[:2]
        o["icc_left_kg"], o["sem_left_kg"] = icc21(L[idx])[:2]
        o["icc_trial_ratio"], o["sem_trial_ratio"] = icc21(F[idx])[:2]
        i, s, MSR, MSE, MSC = icc21(S[idx])
        o["icc_signed_log_ratio"], o["sem_signed_log_ratio"] = i, s
        o["icc_mean_of_3_signed_log_ratio"] = (MSR - MSE) / (MSR + (MSC - MSE) / len(idx))
        sig = icc21(np.vstack([lr[idx], ll[idx]]))[1]
        o["sigma_hand_log"] = sig
        o["error_correlation_between_hands"] = max(sig ** 2 - (s / np.sqrt(2)) ** 2, 0) / sig ** 2
        return o

    n = len(w)
    est = once(np.arange(n))
    rng = np.random.default_rng(SEED)
    boots = pd.DataFrame([once(rng.integers(0, n, n)) for _ in range(NBOOT)])
    res = {k: [float(v), float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))] for k, v in est.items()}
    # the raw ratio is heavy-tailed: ICC without the participants in the top 1% of their largest trial ratio
    keep = F.max(1) <= np.quantile(F.max(1), 0.99)
    Fk, nk = F[keep], int(keep.sum())
    bk = [icc21(Fk[rng.integers(0, nk, nk)])[0] for _ in range(NBOOT)]
    res["icc_trial_ratio_without_top1pct"] = [float(icc21(Fk)[0]), float(np.percentile(bk, 2.5)), float(np.percentile(bk, 97.5))]
    res["n_removed_top1pct_trial_ratio"] = int((~keep).sum())
    for side, Y in [("right", lr), ("left", ll)]:
        res[f"within_error_pct_{side}"] = float(100 * (np.exp(icc21(Y)[1]) - 1))
    res["mean_grip_by_trial"] = [wavg((R[:, t] + L[:, t]) / 2, w) for t in range(3)]
    res["mean_ratio_by_trial"] = [wavg(F[:, t], w) for t in range(3)]
    for th in [1.10, 1.20]:
        cls = F > th
        # share of participants not classified the same way in all three trials
        res[f"pct_discordant_across_trials_{th:.2f}"] = 100 * wavg(~(cls.all(1) | (~cls).all(1)), w)
    return res, est


def simulations(cc, R, L, w, est):
    lr, ll = np.log(R), np.log(L)
    a = (lr.sum(1) + ll.sum(1)) / 6
    sig = est["sigma_hand_log"]
    sig_u = est["sem_signed_log_ratio"] / np.sqrt(2)
    sig_c = np.sqrt(max(sig ** 2 - sig_u ** 2, 0))
    mu = wquantile((lr - ll).mean(1), .5, w)
    observed = {th: wavg(cc.ratio > th, cc.W) for th in THRESHOLDS}
    n = len(w)
    out = []

    def errors(rng, mult, corr):
        if corr:
            c = rng.normal(0, sig_c * mult, (n, 3))
            return c + rng.normal(0, sig_u * mult, (n, 3)), c + rng.normal(0, sig_u * mult, (n, 3))
        return rng.normal(0, sig * mult, (n, 3)), rng.normal(0, sig * mult, (n, 3))

    # 1. no latent difference between hands
    for corr in [False, True]:
        rng = np.random.default_rng(SEED + int(corr))
        ratios = [np.exp(np.abs((a[:, None] + eR).max(1) - (a[:, None] + eL).max(1)))
                  for eR, eL in (errors(rng, 1.0, corr) for _ in range(NREP))]
        allr, ww = np.concatenate(ratios), np.tile(w, NREP)
        row = {"model": "no latent difference", "latent": "none", "error": "correlated" if corr else "independent"}
        for th in THRESHOLDS:
            row[f"sim_prev_{th:.2f}"] = 100 * wavg(allr > th, ww)
            row[f"obs_prev_{th:.2f}"] = 100 * observed[th]
        row["p95_ratio"], row["p99_ratio"] = wquantile(allr, .95, ww), wquantile(allr, .99, ww)
        out.append(row)

    # 2. latent differences: scale calibrated so that simulated prevalence at 1.10 equals the observed one
    def latent(rng, fam, scale):
        z = {"normal": lambda: rng.standard_normal(n),
             "t (4 df)": lambda: rng.standard_t(4, n) / np.sqrt(2),
             "Laplace": lambda: rng.laplace(0, 1 / np.sqrt(2), n)}[fam]()
        return mu + scale * z

    def run(fam, scale, mult, corr, reps, seed):
        rng = np.random.default_rng(seed)
        acc = {th: [] for th in THRESHOLDS}
        for _ in range(reps):
            dl = latent(rng, fam, scale)
            eR, eL = errors(rng, mult, corr)
            ratio = np.exp(np.abs((dl[:, None] / 2 + eR).max(1) - (-dl[:, None] / 2 + eL).max(1)))
            for th in THRESHOLDS:
                pos, tru = ratio > th, np.exp(np.abs(dl)) > th
                sw = lambda x, m: wavg(x, w[m]) if w[m].sum() > 0 else np.nan
                acc[th].append([wavg(pos, w), wavg(tru, w), sw(pos[tru], tru), sw(~pos[~tru], ~tru), sw(tru[pos], pos)])
        return {th: np.array(v) for th, v in acc.items()}

    k = 0
    for fam in ["Laplace", "t (4 df)", "normal"]:
        for mult, corr, lab in [(1.0, True, "observed, correlated"), (1.0, False, "observed, independent"),
                                (0.8, True, "observed x0.8, correlated"), (1.2, True, "observed x1.2, correlated")]:
            k += 1
            lo, hi = 0.01, 0.30
            for _ in range(25):
                mid = (lo + hi) / 2
                p = np.nanmean(run(fam, mid, mult, corr, 5, SEED + 100 + k)[1.10][:, 0])
                lo, hi = (mid, hi) if p < observed[1.10] else (lo, mid)
            scale = (lo + hi) / 2
            r = run(fam, scale, mult, corr, NREP, SEED + 200 + k)
            row = {"model": "latent difference", "latent": fam, "error": lab, "latent_scale": scale}
            for th in THRESHOLDS:
                m_ = np.nanmean(r[th], 0)
                mcse = np.nanstd(r[th], 0, ddof=1) / np.sqrt(NREP)
                row.update({f"sim_prev_{th:.2f}": 100 * m_[0], f"obs_prev_{th:.2f}": 100 * observed[th],
                            f"latent_prev_{th:.2f}": 100 * m_[1], f"sensitivity_{th:.2f}": 100 * m_[2],
                            f"specificity_{th:.2f}": 100 * m_[3], f"ppv_{th:.2f}": 100 * m_[4],
                            f"ppv_mcse_{th:.2f}": 100 * mcse[4]})
            out.append(row)
    return pd.DataFrame(out)


def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    design, cc, c6, flow = build(data_dir)
    cc, c6 = add_exposures(cc), add_exposures(c6)
    M = Models(design)
    S = {"flow": flow, "degrees_of_freedom": M.df}
    S["deaths"], S["cvd_deaths"] = int(cc.dead.sum()), int(cc.cvdeath.sum())
    S["median_followup_months"] = float(cc.time.median())
    S["followup_iqr"] = [float(cc.time.quantile(.25)), float(cc.time.quantile(.75))]
    S["person_years"] = float(cc.time.sum() / 12)
    S["pct_seated"] = 100 * wavg(cc.seated, cc.W)
    S["n_income_missing_category"] = int((cc.pir == "miss").sum())
    S["ratio_max"] = float(cc.ratio.max())
    S["ratio_p99"], S["ratio_p995"] = float(cc.ratio.quantile(.99)), float(cc.ratio.quantile(.995))

    table1(cc).to_csv(os.path.join(out_dir, "table1_characteristics.csv"))

    R, L, w = trial_arrays(c6)
    rel, est = reliability(R, L, w)
    S["reliability"] = rel
    simulations(cc, R, L, w, est).to_csv(os.path.join(out_dir, "simulations.csv"), index=False)

    # ---- Table 2: main models
    rows = []
    asym = (cc.ratio > 1.10).astype(int)
    E4 = pd.DataFrame({"asymmetry_only": ((asym == 1) & (cc.weakness == 0)).astype(int),
                       "weakness_only": ((asym == 0) & (cc.weakness == 1)).astype(int),
                       "both": ((asym == 1) & (cc.weakness == 1)).astype(int)}, index=cc.index)
    cats = pd.DataFrame({"1.10-1.20": ((cc.ratio > 1.10) & (cc.ratio <= 1.20)).astype(int),
                         "1.20-1.30": ((cc.ratio > 1.20) & (cc.ratio <= 1.30)).astype(int),
                         ">1.30": (cc.ratio > 1.30).astype(int)}, index=cc.index)
    cc["r10"] = (cc.ratio - 1) / 0.10
    for ev, name in OUTCOMES.items():
        for k, v in M.fit(cc, E4, ev, extra=())[0].items():
            rows.append(["four-group (Kong and Wang)", k, name, "covariates", *v])
        for adj, extra, ex in [("covariates + weakness", ("weakness",), ["la10"]),
                               ("covariates + mean log strength", (), ["la10", "lm10"]),
                               ("covariates + mean log strength + weakness", ("weakness",), ["la10", "lm10"]),
                               ("covariates + weaker-hand log strength", (), ["la10", "lw10"]),
                               ("covariates + stronger-hand log strength", (), ["la10", "ls10"])]:
            o = M.fit(cc, cc[ex], ev, extra=extra)[0]
            for c in ex:
                rows.append(["|log(R/L)| per 0.1", c, name, adj, *o[c]])
        rows.append(["raw ratio per 0.10 (comparison)", "r10", name, "covariates + weakness", *M.fit(cc, "r10", ev)[0]["r10"]])
        for th in THRESHOLDS:
            a = (cc.ratio > th).astype(int).rename("a").to_frame()
            rows.append(["threshold", f">{th:.2f}", name, "covariates + weakness", *M.fit(cc, a, ev)[0]["a"]])
            rows.append(["threshold", f">{th:.2f}", name, "covariates + mean log strength",
                         *M.fit(cc, pd.concat([a, cc[["lm10"]]], axis=1), ev, extra=(), show=["a"])[0]["a"]])
        o1 = M.fit(cc, cats, ev)[0]
        o2 = M.fit(cc, pd.concat([cats, cc[["lm10"]]], axis=1), ev, extra=(), show=list(cats.columns))[0]
        for k in cats:
            rows.append(["category", k, name, "covariates + weakness", *o1[k]])
            rows.append(["category", k, name, "covariates + mean log strength", *o2[k]])
    pd.DataFrame(rows, columns=["analysis", "term", "outcome", "adjustment", "hr", "lo", "hi", "p"]).to_csv(
        os.path.join(out_dir, "table2_hazard_ratios.csv"), index=False)

    # ---- splines of |log(R/L)| (Figure 1)
    knots = np.quantile(cc.la10 * 0.1, [.05, .35, .65, .95])
    grid_ratio = np.round(np.arange(1.00, 1.601, 0.01), 2)
    gl = np.log(grid_ratio)
    curves, spl = [], {"knots_log": knots.tolist(), "knots_ratio": np.exp(knots).tolist(), "reference_ratio": 1.05}
    B = rcs(cc.la10.to_numpy() * 0.1, knots)
    E = pd.DataFrame(B, columns=[f"s{i}" for i in range(B.shape[1])], index=cc.index)
    for ev, name in OUTCOMES.items():
        for lab, X, extra in [("weakness", E, ("weakness",)), ("mean strength", pd.concat([E, cc[["lm10"]]], axis=1), ())]:
            _, beta, cov, cols = M.fit(cc, X, ev, extra=extra, show=list(E.columns))
            spl[f"p_overall_{name}_{lab}"] = M.wald(beta, cov, cols, list(E.columns))
            spl[f"p_nonlinear_{name}_{lab}"] = M.wald(beta, cov, cols, list(E.columns), skip_first=True)
            ix = [cols.index(c) for c in E.columns]
            G = rcs(gl, knots) - rcs(np.array([np.log(1.05)]), knots)
            lp = G @ beta[ix]
            se = np.sqrt(np.einsum("ij,jk,ik->i", G, cov[np.ix_(ix, ix)], G))
            curves.append(pd.DataFrame({"outcome": name, "adjustment": lab, "ratio": grid_ratio, "hr": np.exp(lp),
                                        "lo": np.exp(lp - M.t * se), "hi": np.exp(lp + M.t * se)}))
    pd.concat(curves).to_csv(os.path.join(out_dir, "figure1_spline_curves.csv"), index=False)
    cc[["ratio", "W"]].to_csv(os.path.join(out_dir, "figure1_ratio_distribution.csv"), index=False)
    S["spline"] = spl

    # ---- Table 3: consistency across trials
    for t in [1, 2, 3]:
        c6[f"tr{t}"] = np.maximum(c6[f"MGXH1T{t}"], c6[f"MGXH2T{t}"]) / np.minimum(c6[f"MGXH1T{t}"], c6[f"MGXH2T{t}"])
    rows = []
    for th in [1.10, 1.20]:
        n_as = sum((c6[f"tr{t}"] > th).astype(int) for t in [1, 2, 3])
        E = pd.DataFrame({"inconsistent": n_as.isin([1, 2]).astype(int), "consistent": (n_as == 3).astype(int)}, index=c6.index)
        grp = np.select([n_as == 0, n_as.isin([1, 2]), n_as == 3], ["none", "inconsistent", "consistent"], "x")
        for ev, name in OUTCOMES.items():
            o1 = M.fit(c6, E, ev)[0]
            o2 = M.fit(c6, pd.concat([E, c6[["la10"]]], axis=1), ev, show=["inconsistent", "consistent"])[0]
            for g in ["none", "inconsistent", "consistent"]:
                mk = grp == g
                rows.append({"threshold": th, "group": g, "outcome": name, "n": int(mk.sum()),
                             "weighted_pct": 100 * c6.W[mk].sum() / c6.W.sum(), "mean_ratio": wavg(c6.ratio[mk], c6.W[mk]),
                             "hr": fmt(o1[g]) if g != "none" else "reference",
                             "hr_adjusted_for_log_ratio": fmt(o2[g]) if g != "none" else "reference"})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "table3_consistency.csv"), index=False)

    # ---- Table 4: sensitivity analyses for |log(R/L)|
    p99, p995 = S["ratio_p99"], S["ratio_p995"]
    gz = cc.copy()
    full = load_all(data_dir)
    e = full[(full.RIDAGEYR >= 60) & (full.ELIGSTAT == 1) & (full.W > 0)].copy()
    e["inc"] = e.SEQN.isin(cc.SEQN).astype(int)
    r, ed, p = e.RIDRETH1, e.DMDEDUC2, e.INDFMPIR
    X = pd.DataFrame({"c": 1, "age": (e.RIDAGEYR - 70) / 10, "age2": ((e.RIDAGEYR - 70) / 10) ** 2,
                      "female": (e.RIAGENDR == 2).astype(int), "nhb": (r == 4).astype(int), "hisp": r.isin([1, 2]).astype(int),
                      "oth": (r == 5).astype(int), "lt": ed.isin([1, 2]).astype(int), "gt": ed.isin([4, 5]).astype(int),
                      "edmiss": (~ed.isin([1, 2, 3, 4, 5])).astype(int), "plow": (p < 1.3).astype(int),
                      "phigh": (p > 3.5).astype(int), "pmiss": p.isna().astype(int)}, index=e.index).to_numpy(float)
    y, ww = e.inc.to_numpy(), (e.W / e.W.mean()).to_numpy()
    bh = minimize(lambda b: -np.sum(ww * (y * (X @ b) - np.log1p(np.exp(X @ b)))), np.zeros(X.shape[1]), method="BFGS").x
    e["pinc"] = 1 / (1 + np.exp(-(X @ bh)))
    dead_e = (e.MORTSTAT == 1).astype(int)
    S["selection"] = {"eligible_examined": len(e), "excluded": int((e.inc == 0).sum()),
                      "weighted_age_included": wavg(e.RIDAGEYR[e.inc == 1], e.W[e.inc == 1]),
                      "weighted_age_excluded": wavg(e.RIDAGEYR[e.inc == 0], e.W[e.inc == 0]),
                      "weighted_mortality_included_pct": 100 * wavg(dead_e[e.inc == 1], e.W[e.inc == 1]),
                      "weighted_mortality_excluded_pct": 100 * wavg(dead_e[e.inc == 0], e.W[e.inc == 0])}
    ipw = cc.merge(e[["SEQN", "pinc"]], on="SEQN", how="left")
    ipw.index = cc.index
    ipw["W"] = cc.W / ipw.pinc
    minimal = ["age", "female", "r_nhb", "r_hisp", "r_oth", "e_lt", "e_gt", "p_low", "p_high", "p_miss", "s_former", "s_current"]

    def battery(data, label, covariates=None):
        row = {"analysis": label, "n": len(data), "deaths": int(data.dead.sum()), "cvd_deaths": int(data.cvdeath.sum())}
        for ev, name in OUTCOMES.items():
            row[f"{name}: + weakness"] = fmt(M.fit(data, "la10", ev, covariates=covariates)[0]["la10"])
            row[f"{name}: + mean strength"] = fmt(M.fit(data, data[["la10", "lm10"]], ev, extra=(), show=["la10"],
                                                       covariates=covariates)[0]["la10"])
        return row
    ext = cc[cc.ratio > 2]
    S["ratio_above_2"] = {"n": len(ext), "weaker_hand_median_kg": float(ext.weak.median()),
                          "others_weaker_hand_median_kg": float(cc[cc.ratio <= 2].weak.median()),
                          "hand_pain_n": int(ext.handpain.sum()), "stroke_n": int((ext.stroke == 1).sum()),
                          "deaths": int(ext.dead.sum()), "cvd_deaths": int(ext.cvdeath.sum())}
    sens = [battery(cc, "Main analysis"),
            battery(cc[cc.ratio <= 2], "Excluding ratio >2"),
            battery(cc[cc.ratio <= p99], "Excluding top 1% of ratios"),
            battery(cc[cc.ratio <= p995], "Excluding top 0.5% of ratios"),
            battery(cc[cc.qeffort == 0], "Excluding questionable effort"),
            battery(cc[cc.seated == 0], "Excluding seated testing"),
            battery(cc[(cc.handpain == 0) & (cc.handsurg == 0)], "Excluding hand pain or hand surgery"),
            battery(cc[cc.stroke != 1], "Excluding previous stroke"),
            battery(cc[~((cc.dead == 1) & (cc.time < 24))], "Excluding deaths in the first 24 months"),
            battery(cc, "Minimal adjustment set", covariates=minimal),
            battery(ipw, "Inverse probability of inclusion weights")]
    pd.DataFrame(sens).to_csv(os.path.join(out_dir, "table4_sensitivity.csv"), index=False)

    # file for the R validation script
    X = design_matrix(cc, extra=("weakness",))
    rfile = pd.concat([cc[["SEQN", "time", "dead", "cvdeath", "la10", "lm10"]], X], axis=1)
    fr = design.merge(rfile, on="SEQN", how="left")
    fr["dom"] = fr.time.notna().astype(int)
    fr.to_csv(os.path.join(out_dir, "analysis_data_for_R.csv"), index=False)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(S, f, indent=2, default=float)
    print(json.dumps(S, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
