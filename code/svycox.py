"""Survey-weighted Cox regression and helper functions.

Cox proportional hazards models with sampling weights, Breslow handling of
ties and a Taylor-linearised (design-based) variance computed from the
weighted score residuals (Binder 1992; Lin and Wei 1989). Variance is summed
over all strata and primary sampling units of the full NHANES design, so that
subpopulation (domain) analyses keep the full design.
"""
import numpy as np
import pandas as pd
from scipy import stats


def cox_fit(T, D, X, w, maxit=50, tol=1e-9):
    """Weighted Cox model, Breslow ties. Returns beta, information, score residuals."""
    o = np.argsort(T, kind="stable")
    T, D, X, w = T[o], D[o], X[o], w[o]
    n, p = X.shape
    beta = np.zeros(p)
    ut = np.unique(T[D == 1])
    first = np.searchsorted(T, ut, side="left")          # first index with T >= t
    Dk = np.array([w[(T == t) & (D == 1)].sum() for t in ut])
    Xd = np.array([(w[(T == t) & (D == 1)][:, None] * X[(T == t) & (D == 1)]).sum(0) for t in ut])

    def sums(beta):
        eta = X @ beta
        rexp = np.exp(eta - eta.max())
        rr = w * rexp
        S0 = np.cumsum(rr[::-1])[::-1]
        S1 = np.cumsum((rr[:, None] * X)[::-1], axis=0)[::-1]
        S2 = np.cumsum((rr[:, None, None] * X[:, :, None] * X[:, None, :])[::-1], axis=0)[::-1]
        s0 = S0[first]
        xb = S1[first] / s0[:, None]
        info = (Dk[:, None, None] * (S2[first] / s0[:, None, None] - xb[:, :, None] * xb[:, None, :])).sum(0)
        return rexp, s0, xb, info

    for _ in range(maxit):
        rexp, s0, xb, info = sums(beta)
        grad = Xd.sum(0) - (Dk[:, None] * xb).sum(0)
        step = np.linalg.solve(info, grad)
        if np.max(np.abs(step)) > 1:
            step = step / np.max(np.abs(step))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break

    rexp, s0, xb, info = sums(beta)
    inc = Dk / s0
    A = np.cumsum(inc)
    B = np.cumsum(inc[:, None] * xb, axis=0)
    idx = np.searchsorted(ut, T, side="right") - 1        # last event time <= T_i
    Ai = np.where(idx >= 0, A[np.clip(idx, 0, None)], 0.0)
    Bi = np.where(idx[:, None] >= 0, B[np.clip(idx, 0, None)], 0.0)
    own = np.clip(np.searchsorted(ut, T), 0, len(ut) - 1)
    U = D[:, None] * (X - xb[own]) - rexp[:, None] * (X * Ai[:, None] - Bi)
    inv = np.empty_like(o)
    inv[o] = np.arange(len(o))
    return beta, info, U[inv]


def svycox(df, xcols, design, event, time="time", weight="W"):
    """Survey-weighted Cox model. `design` holds SEQN, SDMVSTRA, SDMVPSU for the full sample."""
    T = df[time].to_numpy(float)
    D = df[event].to_numpy(int)
    X = df[xcols].to_numpy(float)
    w = df[weight].to_numpy(float)
    w = w / w.mean()
    beta, info, U = cox_fit(T, D, X, w)
    z = pd.DataFrame(w[:, None] * U, columns=xcols)
    z["SEQN"] = df["SEQN"].to_numpy()
    dz = design[["SEQN", "SDMVSTRA", "SDMVPSU"]].merge(z, on="SEQN", how="left").fillna(0.0)
    tot = dz.groupby(["SDMVSTRA", "SDMVPSU"])[xcols].sum()
    V = np.zeros((len(xcols), len(xcols)))
    for _, g in tot.groupby(level=0):
        m = len(g)
        c = g.to_numpy() - g.to_numpy().mean(0)
        V += m / (m - 1) * c.T @ c
    Iinv = np.linalg.inv(info)
    return beta, Iinv @ V @ Iinv


def design_df(design):
    """Degrees of freedom = number of PSUs minus number of strata."""
    n_str = design["SDMVSTRA"].nunique()
    n_psu = design.groupby("SDMVSTRA")["SDMVPSU"].nunique().sum()
    return int(n_psu - n_str)


def rcs(x, knots):
    """Restricted cubic spline basis (Harrell parameterisation)."""
    k = np.asarray(knots, float)
    K = len(k)
    p3 = lambda u: np.where(u > 0, u, 0.0) ** 3
    cols = [np.asarray(x, float)]
    for j in range(K - 2):
        cols.append((p3(x - k[j])
                     - p3(x - k[K - 2]) * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
                     + p3(x - k[K - 1]) * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2])) / (k[K - 1] - k[0]) ** 2)
    return np.column_stack(cols)


def icc21(Y):
    """ICC(2,1), two-way random effects, absolute agreement, single measures.
    Returns icc, SEM (sqrt of error mean square), MSR, MSE, MSC."""
    Y = np.asarray(Y, float)
    n, k = Y.shape
    gm = Y.mean()
    SSR = k * ((Y.mean(1) - gm) ** 2).sum()
    SSC = n * ((Y.mean(0) - gm) ** 2).sum()
    SSE = ((Y - gm) ** 2).sum() - SSR - SSC
    MSR, MSC, MSE = SSR / (n - 1), SSC / (k - 1), SSE / ((n - 1) * (k - 1))
    icc = (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)
    return icc, np.sqrt(MSE), MSR, MSE, MSC


def wavg(x, w):
    return float(np.average(np.asarray(x, float), weights=np.asarray(w, float)))


def wquantile(x, p, w):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, p)])


def evalue_rare(hr):
    """E-value for a rare outcome (HR approximates RR)."""
    return hr + np.sqrt(hr * (hr - 1)) if hr > 1 else 1.0


def evalue_common(hr):
    """E-value for a common outcome (VanderWeele and Ding 2017 HR conversion)."""
    rr = (1 - 0.5 ** np.sqrt(hr)) / (1 - 0.5 ** np.sqrt(1 / hr))
    return rr + np.sqrt(rr * (rr - 1)) if rr > 1 else 1.0
