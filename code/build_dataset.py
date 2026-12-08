"""Build the analysis dataset from NHANES 2011-2014 public files and the 2019 linked mortality files.

Expected files in the data folder (see README):
  DEMO_G/H, MGX_G/H, BMX_G/H, SMQ_G/H, MCQ_G/H, DIQ_G/H, PAQ_G/H (.xpt)
  NHANES_2011_2012_MORT_2019_PUBLIC.dat, NHANES_2013_2014_MORT_2019_PUBLIC.dat
"""
import os
import numpy as np
import pandas as pd

CYCLES = [("G", "2011_2012"), ("H", "2013_2014")]
H1 = ["MGXH1T1", "MGXH1T2", "MGXH1T3"]   # hand 1 = hand tested first (MGATHAND: 1 right, 2 left)
H2 = ["MGXH2T1", "MGXH2T2", "MGXH2T3"]
EFFORT = [c + "E" for c in H1 + H2]       # 1 maximal, 2 questionable


def read_mortality(path):
    """Public-use linked mortality file (fixed width, NCHS layout)."""
    m = pd.read_fwf(path, colspecs=[(0, 14), (14, 15), (15, 16), (16, 19), (42, 45), (45, 48)],
                    names=["SEQN", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_INT", "PERMTH_EXM"], dtype=str)
    for v in ["SEQN", "ELIGSTAT", "MORTSTAT", "PERMTH_INT", "PERMTH_EXM"]:
        m[v] = pd.to_numeric(m[v].str.strip(), errors="coerce")
    m["UCOD_LEADING"] = m["UCOD_LEADING"].str.strip()
    return m


def load_all(data_dir):
    rx = lambda n: pd.read_sas(os.path.join(data_dir, n), format="xport")
    parts = []
    for c, yr in CYCLES:
        d = rx(f"DEMO_{c}.xpt")
        for f, cols in [("MGX", None), ("BMX", ["SEQN", "BMXBMI"]), ("SMQ", ["SEQN", "SMQ020", "SMQ040"]),
                        ("MCQ", ["SEQN", "MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ220"]),
                        ("DIQ", ["SEQN", "DIQ010"]), ("PAQ", ["SEQN", "PAQ650", "PAQ665"])]:
            x = rx(f"{f}_{c}.xpt")
            d = d.merge(x if cols is None else x[cols], on="SEQN", how="left")
        d = d.merge(read_mortality(os.path.join(data_dir, f"NHANES_{yr}_MORT_2019_PUBLIC.dat")), on="SEQN", how="left")
        d["cycle"] = c
        parts.append(d)
    full = pd.concat(parts, ignore_index=True)
    full["W"] = full["WTMEC2YR"] / 2          # four-year examination weight
    return full


def yn(s):
    return np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))


def build(data_dir):
    full = load_all(data_dir)
    flow = {"all_records": len(full)}
    a = full[full.RIDAGEYR >= 60].copy(); flow["aged_60_plus"] = len(a)
    a = a[a.ELIGSTAT == 1]; flow["eligible_for_linkage"] = len(a)
    flow["grip_test_done_both_or_one_hand"] = int(a.MGDEXSTS.isin([1, 2]).sum())
    flow["one_hand_only_excluded"] = int((a.MGDEXSTS == 2).sum())
    b = a[a.MGDEXSTS == 1].copy(); flow["both_hands"] = len(b)

    b["m1"] = b[H1].max(axis=1)
    b["m2"] = b[H2].max(axis=1)
    b["strong"] = np.maximum(b.m1, b.m2)
    b["weak"] = np.minimum(b.m1, b.m2)
    b["ratio"] = b.strong / b.weak
    b["gmax"] = b.strong
    b["female"] = (b.RIAGENDR == 2).astype(int)
    b["weakness"] = np.where(b.female == 1, b.gmax < 16, b.gmax < 27).astype(int)   # EWGSOP2
    r = b.RIDRETH1
    b["race"] = np.select([r == 3, r == 4, r.isin([1, 2])], ["nhw", "nhb", "hisp"], "oth")
    e = b.DMDEDUC2
    b["edu"] = np.select([e.isin([1, 2]), e == 3, e.isin([4, 5])], ["lt", "hs", "gt"], "miss")
    p = b.INDFMPIR
    b["pir"] = np.select([p < 1.3, (p >= 1.3) & (p <= 3.5), p > 3.5], ["low", "mid", "high"], "miss")
    b["smk"] = np.select([b.SMQ020 == 2, (b.SMQ020 == 1) & b.SMQ040.isin([1, 2]), (b.SMQ020 == 1) & (b.SMQ040 == 3)],
                         ["never", "current", "former"], "miss")
    b["pa"] = np.where((b.PAQ650 == 1) | (b.PAQ665 == 1), 1.0,
                       np.where((b.PAQ650 == 2) & (b.PAQ665 == 2), 0.0, np.nan))
    b["dm"] = np.where(b.DIQ010 == 1, 1.0, np.where(b.DIQ010.isin([2, 3]), 0.0, np.nan))
    cvm = np.column_stack([yn(b[v]) for v in ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]])
    b["cvd_hx"] = np.where((cvm == 1).any(axis=1), 1.0, np.where((cvm == 0).all(axis=1), 0.0, np.nan))
    b["stroke"] = yn(b.MCQ160F)
    b["arth"] = yn(b.MCQ160A)
    b["cancer"] = yn(b.MCQ220)
    b["dead"] = (b.MORTSTAT == 1).astype(int)
    b["cvdeath"] = (b.dead.eq(1) & b.UCOD_LEADING.isin(["001", "005"])).astype(int)   # heart, cerebrovascular
    b["time"] = b.PERMTH_EXM

    # test conditions and hand questions (MGX)
    b["qeffort"] = (b[EFFORT] == 2).any(axis=1).astype(int)
    b["seated"] = (b.MGDSEAT == 2).astype(int)
    b["handpain"] = ((b.MGQ070 == 1) | (b.MGQ100 == 1)).astype(int)
    b["handsurg"] = (b.MGD050 == 1).astype(int)
    b["right"] = np.where(b.MGATHAND == 1, b.m1, b.m2)
    b["left"] = np.where(b.MGATHAND == 1, b.m2, b.m1)
    b["domg"] = np.where(b.MGD130 == 1, b.right, np.where(b.MGD130 == 2, b.left, np.nan))
    b["ndomg"] = np.where(b.MGD130 == 1, b.left, np.where(b.MGD130 == 2, b.right, np.nan))

    need = ["BMXBMI", "pa", "dm", "cvd_hx", "cancer", "time"]
    cc = b[(b.edu != "miss") & (b.smk != "miss") & b[need].notna().all(axis=1)].copy()
    flow["missing_covariates_excluded"] = len(b) - len(cc)
    flow["analysed"] = len(cc)
    c6 = cc[cc[H1 + H2].notna().all(axis=1)].copy()
    flow["all_six_trials"] = len(c6)
    design = full[["SEQN", "SDMVSTRA", "SDMVPSU", "W"]].copy()
    return design, cc, c6, flow


def design_matrix(df, extra=()):
    X = pd.DataFrame(index=df.index)
    X["age"] = df.RIDAGEYR - 70
    X["female"] = df.female
    for k in ["nhb", "hisp", "oth"]:
        X["r_" + k] = (df.race == k).astype(int)
    for k in ["lt", "gt"]:
        X["e_" + k] = (df.edu == k).astype(int)
    for k in ["low", "high", "miss"]:
        X["p_" + k] = (df.pir == k).astype(int)
    X["bmi"] = df.BMXBMI - 29
    for k in ["former", "current"]:
        X["s_" + k] = (df.smk == k).astype(int)
    for c in ["pa", "dm", "cvd_hx", "cancer"]:
        X[c] = df[c]
    for c in extra:
        X[c] = df[c]
    return X
