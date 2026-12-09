"""Does grip strength of the weaker hand improve discrimination beyond maximal grip strength?

Usage:  python code/discrimination.py --data data --out results [--nboot 200]

Survey-weighted Harrell's C (pair weights w_i * w_j) for Cox models with the covariates and
  A  covariates only
  B  + binary weakness (maximal grip < 27 kg men, < 16 kg women)
  C  + log strength of the stronger hand (maximal grip strength, continuous)
  D  + log strength of the stronger and of the weaker hand
  D2 + log strength of the stronger hand and |log(R/L)| (a reparameterisation of D, since
       log weaker = log stronger - |log(R/L)|; it tests the asymmetry term directly)
  E  + mean log strength of both hands
Cardiovascular mortality: cause-specific (other deaths censored).
Uncertainty and optimism: bootstrap of primary sampling units within strata. For each replicate,
models are refitted on the bootstrap sample; C is computed on that sample (for percentile CIs of
the differences) and on the original sample (Harrell's optimism correction).
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from build_dataset import build, design_matrix
from svycox import cox_fit
from run_analysis import add_exposures

SEED = 20261209
OUTCOMES = {"dead": "all-cause", "cvdeath": "cardiovascular"}
MODELS = {"A covariates": [], "B + weakness": ["weakness"], "C + stronger hand": ["ls10"],
          "D + stronger and weaker hand": ["ls10", "lw10"], "D2 + stronger hand and |log(R/L)|": ["ls10", "la10"],
          "E + mean of both hands": ["lm10"]}
CONTRASTS = [("D2 + stronger hand and |log(R/L)|", "C + stronger hand"),
             ("D + stronger and weaker hand", "C + stronger hand"),
             ("C + stronger hand", "B + weakness"),
             ("C + stronger hand", "A covariates"),
             ("E + mean of both hands", "C + stronger hand")]


def cindex(T, D, risk, w):
    """Weighted Harrell's C: pairs (i, j) with D_i = 1 and T_i < T_j, weighted w_i * w_j."""
    ev = np.flatnonzero(D == 1)
    num = den = 0.0
    for s in range(0, len(ev), 400):
        i = ev[s:s + 400]
        comp = T[None, :] > T[i][:, None]
        ww = w[i][:, None] * w[None, :] * comp
        diff = risk[i][:, None] - risk[None, :]
        num += (ww * ((diff > 0) + 0.5 * (diff == 0))).sum()
        den += ww.sum()
    return num / den


def fit_predict(fit_df, eval_dfs, X0cols, extra, event):
    X = fit_df[X0cols + extra].to_numpy(float)
    beta = cox_fit(fit_df.time.to_numpy(float), fit_df[event].to_numpy(float), X, fit_df.W.to_numpy(float))[0]
    return [d[X0cols + extra].to_numpy(float) @ beta for d in eval_dfs]


def all_c(fit_df, eval_dfs, X0cols):
    out = {}
    for ev in OUTCOMES:
        for m, extra in MODELS.items():
            preds = fit_predict(fit_df, eval_dfs, X0cols, extra, ev)
            out[(ev, m)] = [cindex(d.time.to_numpy(float), d[ev].to_numpy(), p, d.W.to_numpy(float))
                            for d, p in zip(eval_dfs, preds)]
    return out


def main(data_dir, out_dir, nboot):
    os.makedirs(out_dir, exist_ok=True)
    design, cc, _, _ = build(data_dir)
    cc = add_exposures(cc)
    X0 = design_matrix(cc)
    X0cols = list(X0.columns)
    df = pd.concat([X0, cc[["time", "dead", "cvdeath", "W", "weakness", "ls10", "lw10", "lm10", "la10", "SEQN"]]], axis=1)
    df = df.merge(design[["SEQN", "SDMVSTRA", "SDMVPSU"]], on="SEQN", how="left").reset_index(drop=True)

    app = {k: v[0] for k, v in all_c(df, [df], X0cols).items()}

    rng = np.random.default_rng(SEED)
    psus = df.groupby("SDMVSTRA").SDMVPSU.unique()
    boot_app, boot_test = [], []
    for b in range(nboot):
        parts = []
        for h, ps in psus.items():
            for p in rng.choice(ps, len(ps), replace=True):
                parts.append(df[(df.SDMVSTRA == h) & (df.SDMVPSU == p)])
        bd = pd.concat(parts, ignore_index=True)
        r = all_c(bd, [bd, df], X0cols)
        boot_app.append({k: v[0] for k, v in r.items()})
        boot_test.append({k: v[1] for k, v in r.items()})
    BA, BT = pd.DataFrame(boot_app), pd.DataFrame(boot_test)
    opt = (BA - BT).mean()

    rows = []
    for ev, name in OUTCOMES.items():
        for m in MODELS:
            k = (ev, m)
            rows.append({"outcome": name, "model": m, "C_apparent": app[k], "C_optimism_corrected": app[k] - opt[k],
                         "C_lo": np.percentile(BA[k], 2.5), "C_hi": np.percentile(BA[k], 97.5)})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "discrimination_c_index.csv"), index=False)

    rows = []
    for ev, name in OUTCOMES.items():
        for m1, m0 in CONTRASTS:
            d_app = app[(ev, m1)] - app[(ev, m0)]
            d_boot = BA[(ev, m1)] - BA[(ev, m0)]
            d_opt = opt[(ev, m1)] - opt[(ev, m0)]
            rows.append({"outcome": name, "comparison": f"{m1} vs {m0}", "delta_C_apparent": d_app,
                         "delta_C_optimism_corrected": d_app - d_opt,
                         "lo": np.percentile(d_boot, 2.5), "hi": np.percentile(d_boot, 97.5),
                         "share_boot_above_0": float((d_boot > 0).mean())})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "discrimination_delta_c.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    main(a.data, a.out, a.nboot)
