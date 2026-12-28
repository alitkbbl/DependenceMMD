"""
calibration_methods.py -- Stage 2B calibration engine bank (reusable by Stages 3-4)
===================================================================================
For one kernel matrix K and one dataset it returns continuous p-values for
  perm                          exact permutation (B=499)
  dwb_f{b}, rcbb_f{b}           fixed-b DWB (l=b) / RCBB, b in {2,5,10,20,40}      (dwb_f20 == "DWB-20")
  {dwb,rcbb,rsb}_{sel}_{cap}    adaptive engines; sel in {raw,b1,st}, cap in {pw,ti}
                                DWB uses l = b_SB, RCBB uses b_CB, RSB uses b_SB (per-sample block lengths)
  ssn_{sel}_e{20,35,50}         common-grid one-sided self-normalised split test (gap >= b_CB of the selector, PW cap)
  lrsat, lrtr                   zero-resampling LR tests on the LOCKED floored, demeaned Parzen operator
                                (lrsat: c = tr(V)/nu_LR, nu_LR = tr(V)^2/tr(V^2)_U ; lrtr: same trace, nu = nu0)
and, for every resampling key, the bootstrap-null mean / sd of T* (mT_*, sT_*) and a demeaning-corrected p-value pdm_*
(T* multiplied by kappa = 1/(1 - W/n), W = mass of the engine's window; NO extra resampling).
Each unique (engine, b_x, b_y) is resampled once per dataset and reused (deterministic order => bit-identical resume).
"""
import math
import numpy as np
from scipy.special import gammaincc
import core_mmd_energy as C
import block_selection as BS

BOOT_B = 499
FIXED_B = (2, 5, 10, 20, 40)
FIXED_ENGS = ("dwb", "rcbb")
ETAS = (0.20, 0.35, 0.50)
SELS = ("raw", "b1", "st")
CAPS = ("pw", "ti")
ENGS = ("dwb", "rcbb", "rsb")


def window_mass(eng, b, n):
    """W = (1/n) sum_{t,s} w_ts of the engine's implied lag window (mean-centring bias of V_hat is (1 - W/n))."""
    b = max(float(b), 1.0)
    if eng == "dwb":
        a = math.exp(-1.0 / b); h = np.arange(1, n)
        return 1.0 + 2.0 * float(np.sum((1.0 - h / n) * a ** h))
    if eng == "rcbb":
        return b
    return 2.0 * b - 1.0                      # stationary bootstrap: sum_h (1-1/b)^|h|


def dm_kappa(eng, b, n):
    return 1.0 / max(1.0 - window_mass(eng, b, n) / n, 0.5)


def _tstar(K, nx, ny, eng, bx, by, rng, B):
    if eng == "dwb":
        W = C.dwb_weights(rng, nx, ny, B, bx, by)
    elif eng == "rcbb":
        W = C.block_weights(rng, nx, ny, B, bx, by, "cb")
    else:
        W = C.block_weights(rng, nx, ny, B, bx, by, "sb")
    return C.quad_rows(W, K)


def make_bmap(rk, co, n):
    """rk = BS.rkhs_selectors output, co = BS.coord_selectors output -> {(sel,cap): {'cb':(bx,by),'sb':(bx,by)}} (ints)."""
    out = {}
    for sel in SELS:
        for cap in CAPS:
            rule = "pw" if cap == "pw" else "tight"
            real = {}
            for kind in ("cb", "sb"):
                if sel == "st":
                    rx, ry = co[f"st_b{kind}_max_x"], co[f"st_b{kind}_max_y"]
                else:
                    rx, ry = rk[f"{sel}_b{kind}_x"], rk[f"{sel}_b{kind}_y"]
                real[kind] = (int(BS.apply_cap(rx, n, rule)), int(BS.apply_cap(ry, n, rule)))
            out[(sel, cap)] = real
    return out


def lr_pvalues(T_obs, nx, ny, dg):
    """LR-Sat / LR-tr on the locked operator (gate1b_diagnostics 's2d'): c*nu = lambda * tr0."""
    n = nx + ny
    Tsc = (nx * ny / n) * T_obs
    t1 = dg["lambda_s2d"] * dg["tr0"]
    nu, nu0 = dg["nu_s2d"], dg["nu0_U"]
    return float(gammaincc(nu / 2.0, Tsc / (2.0 * t1 / nu))), float(gammaincc(nu0 / 2.0, Tsc / (2.0 * t1 / nu0)))


def calibrate_2b(K, nx, ny, rngs, dg, bmap, sn_sorted, B=BOOT_B, mode="full"):
    """Returns (flat dict of columns, n_unique_resampling_calls, n_names)."""
    T_obs = C.mmd2_biased(K, nx)
    out = {"stat": T_obs}
    # ---- permutation
    Wp = C.perm_matrix(rngs["perm"], nx, ny, B)
    Tp = C.quad_rows(Wp, K)
    out["p_perm"] = C.pvalue(T_obs, Tp); out["mT_perm"] = float(Tp.mean()); out["sT_perm"] = float(Tp.std())
    # ---- LR tests
    out["p_lrsat"], out["p_lrtr"] = lr_pvalues(T_obs, nx, ny, dg)
    # ---- SN (cheap)
    for sel in SELS:
        bx, by = bmap[(sel, "pw")]["cb"]
        for eta in ETAS:
            U = C.sn_stat(K, nx, ny, bx, by, eta)
            out[f"p_ssn_{sel}_e{int(round(eta*100))}"] = C.sn_pvalue(U, sn_sorted)
    if mode == "sn_power":
        return out, 0, 0
    # ---- bootstrap engines with de-duplication
    cache, names = {}, {}

    def get(eng, bx, by):
        key = (eng, int(bx), int(by))
        if key not in cache:
            Tb = _tstar(K, nx, ny, eng, bx, by, rngs[eng], B)
            kap = 0.5 * (dm_kappa(eng, bx, nx) + dm_kappa(eng, by, ny))
            cache[key] = (C.pvalue(T_obs, Tb), C.pvalue(T_obs, kap * Tb), float(Tb.mean()), float(Tb.std()))
        return cache[key]

    for eng in FIXED_ENGS:
        for b in FIXED_B:
            names[f"{eng}_f{b}"] = get(eng, b, b)
    for sel in SELS:
        for cap in CAPS:
            for eng in ENGS:
                kind = "cb" if eng == "rcbb" else "sb"
                bx, by = bmap[(sel, cap)][kind]
                names[f"{eng}_{sel}_{cap}"] = get(eng, bx, by)
    for nm, (p, pdm, m, s) in names.items():
        out[f"p_{nm}"], out[f"pdm_{nm}"], out[f"mT_{nm}"], out[f"sT_{nm}"] = p, pdm, m, s
    return out, len(cache), len(names)


# ----------------------------------------------------------------------------------------------
# Gate 2b arm bank: size-oriented block length  b = c * b_hat  (only when dependence is detected)
# ----------------------------------------------------------------------------------------------
G2B_CS = (1.0, 1.5, 2.0, 3.0)
G2B_SELS = ("b1", "st")
G2B_ENGS = ("dwb", "rcbb")
G2B_FIXED = ((("dwb", 20), ("dwb", 40), ("rcbb", 20), ("rcbb", 40)))


def cname(c):
    return f"c{int(round(c * 10)):02d}"


def inflate_b(b, c, n):
    """b_hat = 1 means 'no dependence detected' -> stays 1 for every c; otherwise ceil(c*b_hat) capped at the PW cap."""
    b = int(b)
    if b <= 1:
        return 1
    return int(min(math.ceil(c * b - 1e-9), BS.cap_pw(n)))


def calibrate_g2b(K, nx, ny, rngs, dg, bmap, sn_sorted, B=BOOT_B, cs=G2B_CS):
    """Gate 2b: perm, LR-Sat/LR-tr, SN(eta=.35; gap = b_CB of the selector), fixed-b {20,40} refs and the 2 x 2 x 4 arm bank.
    p_<name> (kappa off) and pdm_<name> (kappa on, same resamples) for every resampling key."""
    T_obs = C.mmd2_biased(K, nx)
    out = {"stat": T_obs}
    Wp = C.perm_matrix(rngs["perm"], nx, ny, B); Tp = C.quad_rows(Wp, K)
    out["p_perm"] = C.pvalue(T_obs, Tp); out["mT_perm"] = float(Tp.mean()); out["sT_perm"] = float(Tp.std())
    out["p_lrsat"], out["p_lrtr"] = lr_pvalues(T_obs, nx, ny, dg)
    for sel in G2B_SELS:
        bx, by = bmap[(sel, "pw")]["cb"]
        out[f"p_ssn_{sel}_e35"] = C.sn_pvalue(C.sn_stat(K, nx, ny, bx, by, 0.35), sn_sorted)
    cache, names = {}, {}

    def get(eng, bx, by):
        key = (eng, int(bx), int(by))
        if key not in cache:
            Tb = _tstar(K, nx, ny, eng, bx, by, rngs[eng], B)
            kap = 0.5 * (dm_kappa(eng, bx, nx) + dm_kappa(eng, by, ny))
            cache[key] = (C.pvalue(T_obs, Tb), C.pvalue(T_obs, kap * Tb), float(Tb.mean()), float(Tb.std()))
        return cache[key]

    for eng, b in G2B_FIXED:
        names[f"{eng}_f{b}"] = get(eng, b, b)
    for sel in G2B_SELS:
        for eng in G2B_ENGS:
            kind = "cb" if eng == "rcbb" else "sb"
            bx0, by0 = bmap[(sel, "pw")][kind]
            for c in cs:
                names[f"{eng}_{sel}_{cname(c)}"] = get(eng, inflate_b(bx0, c, nx), inflate_b(by0, c, ny))
    for nm, (p, pdm, m, s) in names.items():
        out[f"p_{nm}"], out[f"pdm_{nm}"], out[f"mT_{nm}"], out[f"sT_{nm}"] = p, pdm, m, s
    return out, len(cache), len(names)
