"""
block_selection.py -- block-length selectors for dependent two-sample tests (Stage 2A)
=======================================================================================
All selectors return REAL-valued (uncapped) block lengths b_real; caps are applied downstream so both cap rules can be
evaluated on the same outputs.  Constants follow Patton, Politis & White (2009, correction to PW 2004):

    G = sum_{k=-M}^{M} lam(k/M) |k| R(k),      g(0) = sum_{k=-M}^{M} lam(k/M) R(k),      lam = flat-top trapezoid (c = 1/2)
    D_CB = (4/3) g(0)^2,   D_SB = 2 g(0)^2,    b_opt = (2 G^2 / D)^(1/3) n^(1/3)

Selectors
  rkhs_pw_raw     Politis-White lag-by-lag rule on kernel trace-ACF rho_k(h); M = 2 m_hat                       (no adjustment)
  rkhs_planB1     kernel-standardised, data-driven Ljung-Box (portmanteau) rule for m_hat; M = 2 m_hat           (demeaning-adjusted)
  rkhs_planB2     M-floor  M_f = max(2 m_hat_PW, ceil(n^(1/3)))                                                (demeaning-adjusted)
  ppw_coord_raw   coordinate-wise PPW on raw X (max and median over coordinates)
  ppw_steelman    coordinate-wise PPW on X and X^2 (per coordinate max over the two levels; then max / median over coordinates)

Demeaning adjustment (same first-order identity as the locked Parzen operator):  with sample-mean centring
    E R_hat(h) = R(h) - g/n      =>   g_adj = g_hat / (1 - W/n),   G_adj = G_hat + (sum_k lam|k| / n) * g_adj,   W = sum_k lam(k/M).
"""
import math
import numpy as np
from scipy.stats import chi2
import core_mmd_energy as C

G_EPS = 0.1          # g(0) >= G_EPS * R(0)  (flag when active)
B1_ALPHA = 0.05      # nominal level of the scan gate
B1_PENALTY = 2.0     # AIC-type penalty per lag (pi(p) = B1_PENALTY * p)
B1_TAU = 4.16        # 95% null quantile of max_{p<=H}(Q_p - 2p) with z_h^2 iid chi2_1 (simulated, 4e5 draws; H-independent: 4.16 @H=21, 4.15 @H=28)


# ------------------------------------------------------------------ caps and horizons
def cap_tight(n):
    return max(1, int(math.floor(math.sqrt(n))))


def cap_pw(n):
    return max(1, int(math.ceil(min(3.0 * math.sqrt(n), n / 3.0))))


def horizon(n):
    """PW horizon H = ceil(sqrt n) + K_n (largest lag examined by the stopping rules)."""
    Kn, _, mc = C.pw_constants(n)
    return mc + Kn


def lags_needed(n):
    return min(2 * horizon(n) + 1, n - 1)


def apply_cap(b_real, n, rule):
    cap = cap_tight(n) if rule == "tight" else cap_pw(n)
    return np.clip(np.ceil(np.asarray(b_real, dtype=float) - 1e-12), 1, cap)


# ------------------------------------------------------------------ PPW algebra on an autocovariance sequence
def flattop_gG(R, M, n, adjust=False, g_eps=G_EPS):
    """Real-valued PPW quantities from autocovariances R[0..] and truncation M (flat-top)."""
    R = np.asarray(R, dtype=float)
    M = int(min(max(M, 0), len(R) - 1))
    R0 = float(R[0])
    if M == 0:
        g_raw, G_raw, W, GW = R0, 0.0, 1.0, 0.0
    else:
        h = np.arange(1, M + 1)
        lam = C.w_flattop(h / M)
        g_raw = R0 + 2.0 * float(np.sum(lam * R[1:M + 1]))
        G_raw = 2.0 * float(np.sum(lam * h * R[1:M + 1]))
        W, GW = 1.0 + 2.0 * float(lam.sum()), 2.0 * float(np.sum(lam * h))
    if adjust:
        g = g_raw / max(1.0 - W / n, 0.5)
        G = G_raw + (GW / n) * g
    else:
        g, G = g_raw, G_raw
    floored = g < g_eps * R0
    g = max(g, g_eps * R0)
    b_cb = ((2.0 * G * G) / (4.0 / 3.0 * g * g)) ** (1 / 3) * n ** (1 / 3)
    b_sb = ((2.0 * G * G) / (2.0 * g * g)) ** (1 / 3) * n ** (1 / 3)
    return dict(g=g, G=G, lam=g / R0, b_cb=b_cb, b_sb=b_sb, g_floored=bool(floored), M=M)


# ------------------------------------------------------------------ kernel-feature null calibration
def kernel_nu0(Kblk):
    """U-corrected effective dimension nu0 = tr(S)^2 / tr(S^2) of the per-sample kernel covariance operator.
    Under iid, Var(rho_k(h)) = tr(S^2)/(n tr(S)^2) = 1/(n nu0)  (NOT 1/n as for a scalar series)."""
    n = Kblk.shape[0]
    d = np.diag(Kblk)
    tr1 = d.sum() / n
    tr2 = (np.sum(Kblk * Kblk) - np.sum(d * d)) / n ** 2
    return float(np.clip(tr1 ** 2 / max(tr2, 1e-300), 1.0, max(n - 2, 2))), float(tr1)


def b1_portmanteau_mhat(R, n, nu0, H=None, tau=B1_TAU, penalty=B1_PENALTY, gate="scan", alpha=B1_ALPHA):
    """Plan B1 (kernel-standardised, data-driven Ljung-Box / scan rule).
    z_h^2 = n (n+2) nu0 rho_k(h)^2 / (n-h)  ~ chi2_1 under iid  (nu0 = U-corrected effective dimension, so Var rho_k(h) = 1/(n nu0));
    Q(p) = sum_{h<=p} z_h^2  ~ chi2_p  (Ljung-Box);   p_tilde = argmax_{0<=p<=H} { Q(p) - penalty*p }  (Escanciano-Lobato 2009 style, AIC penalty);
    detection gate (scan statistic):  Q(p_tilde) - penalty*p_tilde > tau  (tau = 95% null quantile);   m_hat = p_tilde if detected else 0.
    gate='chi2' (Q(p_tilde) > chi2_{p_tilde,1-alpha}) is kept only as a diagnostic: it ignores selection of p_tilde and over-detects at iid."""
    H = H or horizon(n)
    H = int(min(H, len(R) - 1))
    h = np.arange(1, H + 1)
    rho = R[1:H + 1] / R[0]
    z2 = n * (n + 2.0) * nu0 * rho ** 2 / (n - h)
    Q = np.concatenate([[0.0], np.cumsum(z2)])
    crit = Q - penalty * np.arange(H + 1)
    p = int(np.argmax(crit))                    # ties -> smallest p
    if p > 0:
        ok = (crit[p] > tau) if gate == "scan" else (Q[p] > chi2.ppf(1.0 - alpha, p))
        if not ok:
            p = 0
    return p, Q, z2


# ------------------------------------------------------------------ RKHS selectors on one sample's block-centred Gram
def rkhs_selectors_one(Kblk, n):
    """Returns flat dict of outputs for one sample (suffix added by the caller)."""
    R = C.lag_traces(Kblk, lags_needed(n))
    nu0, tr1 = kernel_nu0(Kblk)
    m_pw, nofind = C.pw_mhat(R, n)
    out = dict(R0=float(R[0]), nu0=nu0, pw_nofind=int(nofind))
    # raw PW
    e = flattop_gG(R, 2 * m_pw, n, adjust=False)
    out.update(raw_m=m_pw, raw_M=e["M"], raw_bcb=e["b_cb"], raw_bsb=e["b_sb"], raw_lam=e["lam"], raw_gfl=int(e["g_floored"]))
    # Plan B1
    p, Q, z2 = b1_portmanteau_mhat(R, n, nu0)
    for tag, adj in (("b1", True), ("b1na", False)):
        e = flattop_gG(R, 2 * p, n, adjust=adj)
        out.update({f"{tag}_m": p, f"{tag}_M": e["M"], f"{tag}_bcb": e["b_cb"], f"{tag}_bsb": e["b_sb"], f"{tag}_lam": e["lam"], f"{tag}_gfl": int(e["g_floored"])})
    out["b1_Q"] = float(Q[min(horizon(n), len(Q) - 1)])
    out["b1_z2mean"] = float(np.mean(z2))
    # Plan B2
    Mf = max(2 * m_pw, int(math.ceil(n ** (1 / 3))))
    for tag, adj in (("b2", True), ("b2na", False)):
        e = flattop_gG(R, Mf, n, adjust=adj)
        out.update({f"{tag}_m": m_pw, f"{tag}_M": e["M"], f"{tag}_bcb": e["b_cb"], f"{tag}_bsb": e["b_sb"], f"{tag}_lam": e["lam"], f"{tag}_gfl": int(e["g_floored"])})
    return out


def rkhs_selectors(Kc, nx, ny):
    ox = rkhs_selectors_one(Kc[:nx, :nx], nx)
    oy = rkhs_selectors_one(Kc[nx:, nx:], ny)
    out = {f"{k}_x": v for k, v in ox.items()}
    out.update({f"{k}_y": v for k, v in oy.items()})
    return out


# ------------------------------------------------------------------ coordinate-wise PPW (kernel-free)
def _autocov(Z, L):
    Zc = Z - Z.mean(axis=0, keepdims=True)
    n = Zc.shape[0]
    L = min(L, n - 1)
    return np.array([np.sum(Zc[:n - h] * Zc[h:], axis=0) / n for h in range(L + 1)])      # (L+1, d)


def ppw_coord(X, level="raw"):
    """Coordinate-wise PPW on raw coordinates (level='raw') or on (X, X^2) with per-coordinate max (level='x_x2').
    Returns dict(bcb_max, bcb_med, bsb_max, bsb_med)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    L = lags_needed(n)
    Rs = [_autocov(X, L)]
    if level == "x_x2":
        Rs.append(_autocov(X ** 2, L))
    bcb, bsb = np.zeros((len(Rs), d)), np.zeros((len(Rs), d))
    for a, Ra in enumerate(Rs):
        for j in range(d):
            m, _ = C.pw_mhat(Ra[:, j], n)
            e = flattop_gG(Ra[:, j], 2 * m, n, adjust=False)
            bcb[a, j], bsb[a, j] = e["b_cb"], e["b_sb"]
    cb, sb = bcb.max(axis=0), bsb.max(axis=0)                 # per coordinate: max over levels
    return dict(bcb_max=float(cb.max()), bcb_med=float(np.median(cb)), bsb_max=float(sb.max()), bsb_med=float(np.median(sb)))


def coord_selectors(X, Y):
    out = {}
    for lvl, tag in (("raw", "ppw"), ("x_x2", "st")):
        for s, Z in (("x", X), ("y", Y)):
            r = ppw_coord(Z, lvl)
            for k, v in r.items():
                out[f"{tag}_{k}_{s}"] = v
    return out


SELECTORS_RKHS = ("raw", "b1", "b2")
SELECTORS_ALL = ("raw", "b1", "b2", "ppw", "st")           # 'ppw' / 'st' = max over coordinates (headline)
SELECTORS_SENS = ("b1na", "b2na", "ppwm", "stm")           # no-demeaning variants; median-over-coordinates variants
SEL_NAME = {"raw": "rkhs_pw_raw", "b1": "rkhs_planB1_portmanteau", "b2": "rkhs_planB2_mfloor", "ppw": "ppw_coord_raw(max)",
            "st": "ppw_steelman_x_x2(max)", "b1na": "planB1 (no demean)", "b2na": "planB2 (no demean)", "ppwm": "ppw_coord_raw(median)",
            "stm": "ppw_steelman(median)"}
_REG = {"raw": ("raw", None), "b1": ("b1", None), "b2": ("b2", None), "b1na": ("b1na", None), "b2na": ("b2na", None),
        "ppw": ("ppw", "max"), "ppwm": ("ppw", "med"), "st": ("st", "max"), "stm": ("st", "med")}


def get_b(df, sel, kind="cb"):
    """Pooled (x and y) REAL-valued b for selector `sel` from a result frame."""
    pre, stat = _REG[sel]
    if stat is None:
        cols = [f"{pre}_b{kind}_x", f"{pre}_b{kind}_y"]
    else:
        cols = [f"{pre}_b{kind}_{stat}_x", f"{pre}_b{kind}_{stat}_y"]
    return np.concatenate([df[cols[0]].to_numpy(), df[cols[1]].to_numpy()])
