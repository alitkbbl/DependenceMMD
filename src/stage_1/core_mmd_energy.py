"""
core_mmd_energy.py  --  Stage 1 core engine (reused by Stages 2-4)
=================================================================
Dependence-aware two-sample testing with kernel MMD / energy distance.

Frozen conventions (identical across Stages 1-4)
  * Bandwidth: median of POOLED pairwise L2 distances of (X,Y); computed once per replicate, frozen.
  * Kernels  : gaussian  exp(-d^2/(2 s^2));  laplacian exp(-d/s) (L2 norm);  energy_q  -0.5 d^q.
  * Statistic: biased V-statistic MMD_b^2 = w' K w,  w = (1/nx on X, -1/ny on Y).
  * p-value  : (1 + #{T*_b >= T_obs}) / (B + 1), fresh weights per replicate.
  * float64 everywhere for kernel / Gram algebra.

Pooled operator algebra (all derived from the block-centred pooled Gram matrix Kt)
  Kt = [[Hx Kxx Hx, Hx Kxy Hy],[Hy Kyx Hx, Hy Kyy Hy]] = Phi Phi'   (Phi = stacked centred features)
  V_pool = rho_y V_X + rho_x V_Y = Phi' D Phi,   D = blockdiag(rho_y Wx/nx , rho_x Wy/ny)
  tr(V_pool)   = tr(D Kt)
  tr(V_pool^2) = tr(D Kt D Kt)      (contains the cross term 2 rho_x rho_y tr(V_X V_Y))
  short run:  D0 = blockdiag(rho_y I/nx, rho_x I/ny)
"""
import math
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import toeplitz, cholesky, eigh, eigvalsh
from scipy.signal import lfilter
from scipy.special import gammaincc, gammainccinv

KERNELS = ("gaussian", "laplacian", "energy_q0.5", "energy_q1.0", "energy_q1.5")
ALPHAS = (0.01, 0.05, 0.10)
ASUF = {0.01: "01", 0.05: "05", 0.10: "10"}
STREAMS = {"data": 0, "perm": 1, "dwb": 2, "rcbb": 3, "rsb": 4, "split": 5, "spec": 6}

# flag bits (safeguard_flag)
FLAG_FT_TRACE = 1      # flat-top tr(V) floored
FLAG_FT_NU = 2         # flat-top nu clipped
FLAG_PSD_TRACE = 4     # PSD tr(V) floored
FLAG_PSD_NU = 8        # PSD U-corrected tr(V^2) clipped to [tr^2/(n-2), tr^2]
FLAG_NEGEIG = 16       # negative-eigenvalue mass > 1e-6 of total in PSD operator
FLAG_PW_NOFIND = 32    # Politis-White rule found no m_hat (set to upper candidate)
FLAG_G_FLOOR = 64      # g(0) floor active in block-length formula
TRACE_FLOOR = 0.05     # tr(V) >= TRACE_FLOOR * tr(Sigma0)  (rho=-0.5 gives Lambda ~ 1/3, so floor must be low)


# --------------------------------------------------------------------------------------
# seeding
# --------------------------------------------------------------------------------------
def make_rng(master_seed, stage_id, config_id, rep_id, stream):
    ss = np.random.SeedSequence(int(master_seed),
                                spawn_key=(int(stage_id), int(config_id), int(rep_id), STREAMS[stream]))
    return np.random.Generator(np.random.PCG64(ss))


# --------------------------------------------------------------------------------------
# distances, kernels, statistics
# --------------------------------------------------------------------------------------
_TRIU = {}


def _triu(n):
    if n not in _TRIU:
        _TRIU[n] = np.triu_indices(n, 1)
    return _TRIU[n]


def pairwise_dist(X, Y):
    Z = np.ascontiguousarray(np.vstack([X, Y]), dtype=np.float64)
    return cdist(Z, Z)


def median_bandwidth(D):
    return float(np.median(D[_triu(D.shape[0])]))


def kernel_matrix(D, kernel, sigma):
    if kernel == "gaussian":
        return np.exp(-(D * D) / (2.0 * sigma * sigma))
    if kernel == "laplacian":
        return np.exp(-D / sigma)
    if kernel.startswith("energy_q"):
        q = float(kernel[len("energy_q"):])
        return -0.5 * np.power(D, q)
    raise ValueError(kernel)


def obs_weights(nx, ny):
    return np.concatenate([np.full(nx, 1.0 / nx), np.full(ny, -1.0 / ny)])


def mmd2_biased(K, nx):
    w = obs_weights(nx, K.shape[0] - nx)
    return float(w @ K @ w)


def mmd2_unbiased(K, nx):
    n = K.shape[0]; ny = n - nx
    K0 = K - np.diag(np.diag(K))
    return float(K0[:nx, :nx].sum() / (nx * (nx - 1)) + K0[nx:, nx:].sum() / (ny * (ny - 1))
                 - 2.0 * K[:nx, nx:].sum() / (nx * ny))


def quad_rows(W, K):
    return np.einsum("ij,ij->i", W @ K, W)


def perm_matrix(rng, nx, ny, B):
    n = nx + ny
    idx = np.argsort(rng.random((B, n)), axis=1)
    W = np.full((B, n), -1.0 / ny)
    W[np.arange(B)[:, None], idx[:, :nx]] = 1.0 / nx
    return W


def pvalue(T_obs, Tb):
    return (1.0 + float(np.sum(Tb >= T_obs))) / (len(Tb) + 1.0)


def perm_pvalue_V(K, nx, rng, B=499):
    ny = K.shape[0] - nx
    W = perm_matrix(rng, nx, ny, B)
    return pvalue(mmd2_biased(K, nx), quad_rows(W, K))


def perm_pvalue_U(K, nx, rng, B=499):
    """Unbiased U-statistic permutation p-value (same permutation stream as perm_pvalue_V)."""
    n = K.shape[0]; ny = n - nx
    W = perm_matrix(rng, nx, ny, B)
    IX = (W > 0).astype(np.float64)
    K0 = K - np.diag(np.diag(K))
    q = K0.sum(1); s = q.sum()

    def tu(ix):
        a = ix @ K0
        xx = np.einsum("ij,ij->i", a, ix)
        xy = ix @ q - xx
        yy = s - xx - 2.0 * xy
        return xx / (nx * (nx - 1)) + yy / (ny * (ny - 1)) - 2.0 * xy / (nx * ny)

    ix0 = np.concatenate([np.ones(nx), np.zeros(ny)])[None, :]
    return pvalue(float(tu(ix0)[0]), tu(IX))


# --------------------------------------------------------------------------------------
# block centring, kernel trace-ACF, Politis-White rule, windows, block lengths
# --------------------------------------------------------------------------------------
def block_center(K, nx):
    n = K.shape[0]
    def hc(B):
        return B - B.mean(1, keepdims=True) - B.mean(0, keepdims=True) + B.mean()
    Kc = np.empty_like(K)
    Kc[:nx, :nx] = hc(K[:nx, :nx])
    Kc[nx:, nx:] = hc(K[nx:, nx:])
    Kxy = hc(K[:nx, nx:])
    Kc[:nx, nx:] = Kxy
    Kc[nx:, :nx] = Kxy.T
    return Kc


def pw_constants(n, c=2.0):
    Kn = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    thr = c * math.sqrt(math.log10(n) / n)
    mcand = int(math.ceil(math.sqrt(n)))          # largest candidate m_hat
    return Kn, thr, mcand


def n_lags(n):
    Kn, _, mcand = pw_constants(n)
    return min(2 * mcand + 1, n - 1)


def lag_traces(Kblk, H):
    m = Kblk.shape[0]
    H = min(H, m - 1)
    return np.array([np.trace(Kblk, offset=h) for h in range(H + 1)]) / m


def pw_mhat(R, n, c=2.0):
    """Smallest m with |rho(m+j)| < thr for j=1..K_n (Politis 2001; PW 2004 fn c). Returns (m_hat, nofind)."""
    Kn, thr, mcand = pw_constants(n, c)
    rho = np.abs(R / R[0])
    for m in range(0, mcand + 1):
        seg = rho[m + 1:m + 1 + Kn]
        if len(seg) == Kn and np.all(seg < thr):
            return m, False
    return mcand, True


def w_flattop(x):
    x = np.abs(x)
    return np.where(x <= 0.5, 1.0, np.where(x < 1.0, 2.0 * (1.0 - x), 0.0))


def w_parzen(x):
    x = np.abs(x)
    return np.where(x <= 0.5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x < 1.0, 2.0 * (1.0 - x) ** 3, 0.0))


def w_bartlett(x):
    return np.clip(1.0 - np.abs(x), 0.0, None)


_WIN = {"flattop": w_flattop, "parzen": w_parzen, "bartlett": w_bartlett}


def window_vector(nobs, M, kind):
    h = np.arange(nobs, dtype=np.float64)
    w = np.zeros(nobs)
    if M <= 0:
        w[0] = 1.0
        return w
    w = _WIN[kind](h / M)
    w[0] = 1.0
    return w


def lag_window_matrix(nobs, M, kind):
    return toeplitz(window_vector(nobs, M, kind))


def rkhs_block_length(R, M, n, eps=0.1):
    """Flat-top (Politis-White / Patton et al. 2009) block lengths from kernel trace-autocovariances.
    Returns dict(b_cb, b_sb, G, g, floored)."""
    M = int(min(M, len(R) - 1))
    if M > 0:
        h = np.arange(1, M + 1)
        lam = w_flattop(h / M)
        g = R[0] + 2.0 * np.sum(lam * R[1:M + 1])
        G = 2.0 * np.sum(lam * h * R[1:M + 1])
    else:
        g, G = R[0], 0.0
    floored = g < eps * R[0]
    g = max(g, eps * R[0])
    cap = max(1, int(math.floor(math.sqrt(n))))
    b_cb = int(np.clip(math.ceil(((2.0 * G * G) / (4.0 / 3.0 * g * g)) ** (1 / 3) * n ** (1 / 3) - 1e-12), 1, cap))
    b_sb = int(np.clip(math.ceil(((2.0 * G * G) / (2.0 * g * g)) ** (1 / 3) * n ** (1 / 3) - 1e-12), 1, cap))
    return dict(b_cb=b_cb, b_sb=b_sb, G=G, g=g, floored=bool(floored))


# --------------------------------------------------------------------------------------
# pooled operator algebra
# --------------------------------------------------------------------------------------
def op_pieces(Kc, nx, ny, Wx, Wy):
    """tr(V), tr(V^2) (plain), and the coincident-index noise floor N so that tr(V^2)_U = tr(V^2) - N.
    V = Phi' D Phi, D = blockdiag(cx Wx, cy Wy)."""
    n = nx + ny
    rx, ry = nx / n, ny / n
    cx, cy = ry / nx, rx / ny
    P = np.empty((n, n))
    P[:nx] = cx * (Wx @ Kc[:nx])
    P[nx:] = cy * (Wy @ Kc[nx:])
    tr1 = float(np.trace(P))
    tr2 = float(np.sum(P * P.T))
    d = np.diag(Kc)
    noise = 0.0
    for sl, W, c in ((slice(0, nx), Wx, cx), (slice(nx, n), Wy, cy)):
        A2 = (c * W) ** 2
        dd = d[sl]
        Kb = Kc[sl, sl]
        noise += float(np.sum(A2 * (np.outer(dd, dd) + Kb * Kb)) - np.sum(np.diag(A2) * dd * dd))
    return tr1, tr2, noise


def shortrun_pieces(Kc, nx, ny):
    n = nx + ny
    rx, ry = nx / n, ny / n
    a = np.concatenate([np.full(nx, ry / nx), np.full(ny, rx / ny)])
    d = np.diag(Kc)
    tr1 = float(a @ d)
    tr2 = float(a @ ((Kc * Kc) @ a))
    noise = float(np.sum(a * a * d * d))
    return tr1, tr2, noise, a


def _psd_factor(W):
    try:
        return cholesky(W + 1e-10 * np.eye(W.shape[0]), lower=True)
    except Exception:
        ev, U = eigh(W)
        return U * np.sqrt(np.clip(ev, 0.0, None))


def eig_longrun(Kc, nx, ny, Wx, Wy):
    """Eigenvalues of V = Phi' D Phi for PSD windows (through L' Kt L, D = L L')."""
    n = nx + ny
    rx, ry = nx / n, ny / n
    Lx = math.sqrt(ry / nx) * _psd_factor(Wx)
    Ly = math.sqrt(rx / ny) * _psd_factor(Wy)
    Q = np.empty((n, n))
    Q[:nx] = Lx.T @ Kc[:nx]
    Q[nx:] = Ly.T @ Kc[nx:]
    Mm = np.empty((n, n))
    Mm[:, :nx] = Q[:, :nx] @ Lx
    Mm[:, nx:] = Q[:, nx:] @ Ly
    Mm = 0.5 * (Mm + Mm.T)
    return eigvalsh(Mm)


def eig_shortrun(Kc, a):
    s = np.sqrt(a)
    return eigvalsh(s[:, None] * Kc * s[None, :])


def sat_size(tr1, tr2, tr10, tr20, n, alphas=ALPHAS, scale_lambda=None):
    """Welch-Satterthwaite predicted permutation size P(c chi2_nu > q_{1-a}(c0 chi2_nu0)).
    scale_lambda given => scale-only arm (c = Lambda c0, nu = nu0). Returns (sizes, nu, nu0, nu_clipped)."""
    nmax = max(n - 2, 2)
    tr10 = max(tr10, 1e-300)
    nu0 = float(np.clip(tr10 ** 2 / max(tr20, 1e-300), 1.0, nmax))
    c0 = tr10 / nu0
    a = np.asarray(alphas)
    q = 2.0 * c0 * gammainccinv(nu0 / 2.0, a)
    if scale_lambda is not None:
        return gammaincc(nu0 / 2.0, q / (2.0 * scale_lambda * c0)), nu0, nu0, False
    raw_nu = tr1 ** 2 / max(tr2, 1e-300)
    nu = float(np.clip(raw_nu, 1.0, nmax))
    c = tr1 / nu
    return gammaincc(nu / 2.0, q / (2.0 * c)), nu, nu0, bool(nu != raw_nu)


def spec_size(lam_lr, lam_0, Z2, rng_gamma, alphas=ALPHAS):
    """Weighted-chi2 tail P(sum lam_LR Z^2 > q_{1-a}(sum lam_0 Z^2)) by MC on clipped eigenvalues;
    eigenvalues beyond Z2.shape[1] are replaced by a moment-matched gamma remainder."""
    M, Rk = Z2.shape

    def draw(lam):
        lam = np.sort(np.clip(lam, 0.0, None))[::-1]
        head, tail = lam[:Rk], lam[Rk:]
        S = Z2[:, :len(head)] @ head
        t1 = float(tail.sum())
        if t1 > 1e-14 * max(float(lam.sum()), 1e-300):
            t2 = float((tail ** 2).sum())
            nu_r = t1 * t1 / t2
            S = S + rng_gamma.gamma(shape=nu_r / 2.0, scale=2.0 * t2 / t1, size=M)
        return S

    S_lr = draw(lam_lr)
    S_0 = draw(lam_0)
    q = np.quantile(S_0, 1.0 - np.asarray(alphas))
    return np.array([float(np.mean(S_lr > qq)) for qq in q])


# --------------------------------------------------------------------------------------
# the diagnostics bundle (all 4 arms + block lengths + LR-Sat ingredients)
# --------------------------------------------------------------------------------------
def kernel_diagnostics(K, nx, ny, alphas=ALPHAS, Z2=None, rng_gamma=None, psd_stretch=1.0,
                       want_spec=True, g_eps=0.1):
    n = nx + ny
    flags = 0
    Kc = block_center(K, nx)
    Rx = lag_traces(Kc[:nx, :nx], n_lags(nx))
    Ry = lag_traces(Kc[nx:, nx:], n_lags(ny))
    mx, nfx = pw_mhat(Rx, nx)
    my, nfy = pw_mhat(Ry, ny)
    if nfx or nfy:
        flags |= FLAG_PW_NOFIND
    Mx, My = 2 * mx, 2 * my
    bx = rkhs_block_length(Rx, Mx, nx, g_eps)
    by = rkhs_block_length(Ry, My, ny, g_eps)
    if bx["floored"] or by["floored"]:
        flags |= FLAG_G_FLOOR

    tr0, tr02, noise0, a0 = shortrun_pieces(Kc, nx, ny)
    tr02_U = tr02 - noise0
    out = dict(m_hat_x=mx, m_hat_y=my, M_x=Mx, M_y=My, b_cb_x=bx["b_cb"], b_cb_y=by["b_cb"],
               b_sb_x=bx["b_sb"], b_sb_y=by["b_sb"], R0x=float(Rx[0]), R0y=float(Ry[0]),
               tr0=tr0, tr02=tr02, tr02_U=tr02_U, pw_nofind=int(nfx or nfy))
    nmax = max(n - 2, 2)

    # ---- arm 1 + arm 2: flat-top window ------------------------------------------------
    Wx_ft = lag_window_matrix(nx, Mx, "flattop")
    Wy_ft = lag_window_matrix(ny, My, "flattop")
    t1f, t2f, nzf = op_pieces(Kc, nx, ny, Wx_ft, Wy_ft)
    t1f_raw = t1f
    if t1f < TRACE_FLOOR * tr0:
        t1f = TRACE_FLOOR * tr0
        flags |= FLAG_FT_TRACE
    lam_tr = t1f / tr0
    s_tr, _, nu0_plain, _ = sat_size(None, None, tr0, tr02, n, alphas, scale_lambda=lam_tr)
    s_ft, nu_ft, _, clip_ft_nu = sat_size(t1f, t2f, tr0, tr02, n, alphas)
    if clip_ft_nu:
        flags |= FLAG_FT_NU
    out.update(lambda_tr=lam_tr, lambda_tr_raw=t1f_raw / tr0, nu0=nu0_plain, nu_ft=nu_ft,
               trV_ft=t1f, trV2_ft=t2f)

    # ---- arm 3: PSD (Parzen) window + U-corrected HS norm -------------------------------
    Mpx = int(math.ceil(psd_stretch * Mx)) if Mx > 0 else 0
    Mpy = int(math.ceil(psd_stretch * My)) if My > 0 else 0
    Wx_ps = lag_window_matrix(nx, Mpx, "parzen")
    Wy_ps = lag_window_matrix(ny, Mpy, "parzen")
    t1p, t2p, nzp = op_pieces(Kc, nx, ny, Wx_ps, Wy_ps)
    t1p_raw = t1p
    if t1p < TRACE_FLOOR * tr0:
        t1p = TRACE_FLOOR * tr0
        flags |= FLAG_PSD_TRACE
    t2p_U = t2p - nzp
    lo, hi = t1p ** 2 / nmax, t1p ** 2
    t2p_Uc = float(np.clip(t2p_U, lo, hi))
    if t2p_Uc != t2p_U:
        flags |= FLAG_PSD_NU
    tr02_Uc = float(np.clip(tr02_U, tr0 ** 2 / nmax, tr0 ** 2))
    s_ps, nu_ps, nu0_U, _ = sat_size(t1p, t2p_Uc, tr0, tr02_Uc, n, alphas)
    out.update(lambda_tr_psd=t1p / tr0, nu_psd=nu_ps, nu0_U=nu0_U, trV_psd=t1p, trV2_psd=t2p,
               trV2_psd_U=t2p_Uc, noise_frac_psd=nzp / max(t2p, 1e-300), noise_frac_0=noise0 / max(tr02, 1e-300),
               c_lr=t1p / nu_ps, nu_lr=nu_ps)

    # ---- supplementary (NOT gated): arm 3 with Plan-B2 truncation floor  M >= ceil(n^(1/3)) -------------
    Mfx, Mfy = max(Mx, int(math.ceil(nx ** (1 / 3)))), max(My, int(math.ceil(ny ** (1 / 3))))
    Wx_f = lag_window_matrix(nx, int(math.ceil(psd_stretch * Mfx)), "parzen")
    Wy_f = lag_window_matrix(ny, int(math.ceil(psd_stretch * Mfy)), "parzen")
    t1q, t2q, nzq = op_pieces(Kc, nx, ny, Wx_f, Wy_f)
    t1q = max(t1q, TRACE_FLOOR * tr0)
    t2q_c = float(np.clip(t2q - nzq, t1q ** 2 / nmax, t1q ** 2))
    s_fl, _, _, _ = sat_size(t1q, t2q_c, tr0, tr02_Uc, n, alphas)
    out.update(lambda_tr_psdfl=t1q / tr0)
    for k, al in enumerate(alphas):
        out["pred_satpsdfl_" + ASUF[al]] = float(s_fl[k])

    # ---- arm 4: exact weighted-chi2 tail from clipped eigenvalues (same PSD operator) ----
    if want_spec:
        lam_lr = eig_longrun(Kc, nx, ny, Wx_ps, Wy_ps)
        lam_0 = eig_shortrun(Kc, a0)
        negmass = float(np.sum(np.clip(-lam_lr, 0, None)) / max(np.sum(np.abs(lam_lr)), 1e-300))
        if negmass > 1e-6:
            flags |= FLAG_NEGEIG
        s_sp = spec_size(lam_lr, lam_0, Z2, rng_gamma, alphas)
        out.update(neg_eig_mass=negmass, eig_trace_resid=float(abs(lam_lr.sum() - t1p_raw) / max(abs(t1p_raw), 1e-300)))
    else:
        s_sp = np.full(len(alphas), np.nan)
        out.update(neg_eig_mass=np.nan, eig_trace_resid=np.nan)

    for k, al in enumerate(alphas):
        sfx = ASUF[al]
        out["pred_tr_" + sfx] = float(s_tr[k])
        out["pred_satft_" + sfx] = float(s_ft[k])
        out["pred_satpsd_" + sfx] = float(s_ps[k])
        out["pred_spec_" + sfx] = float(s_sp[k])
    out["safeguard_flag"] = int(flags)
    out["clip_ft"] = int(bool(flags & (FLAG_FT_TRACE | FLAG_FT_NU)))
    out["clip_psd"] = int(bool(flags & (FLAG_PSD_TRACE | FLAG_PSD_NU)))
    out["clip_negeig"] = int(bool(flags & FLAG_NEGEIG))
    out["_Kc"] = Kc
    return out


# --------------------------------------------------------------------------------------
# resampling engines (weights are returned as B x n matrices w with sum_X w = sum_Y w = 0)
# --------------------------------------------------------------------------------------
def _row_bincount(idx, m):
    B = idx.shape[0]
    flat = (idx + (np.arange(B) * m)[:, None]).ravel()
    return np.bincount(flat, minlength=B * m).reshape(B, m).astype(np.float64)


def dwb_multipliers(rng, m, l, B, center=True):
    """Stationary AR(1) multipliers with corr exp(-h/l) (Chwialkowski et al. 2014), optionally empirically centred."""
    a = math.exp(-1.0 / max(float(l), 1e-9))
    eps = rng.standard_normal((B, m))
    u = math.sqrt(max(1.0 - a * a, 0.0)) * eps
    u[:, 0] = eps[:, 0]
    W = lfilter([1.0], [1.0, -a], u, axis=1)
    if center:
        W = W - W.mean(axis=1, keepdims=True)
    return W


def dwb_weights(rng, nx, ny, B, lx, ly):
    Wx = dwb_multipliers(rng, nx, lx, B) / nx
    Wy = dwb_multipliers(rng, ny, ly, B) / ny
    return np.hstack([Wx, -Wy])


def cb_counts(rng, m, b, B):
    b = int(max(1, min(b, m)))
    nb = int(math.ceil(m / b))
    starts = rng.integers(0, m, size=(B, nb))
    idx = ((starts[:, :, None] + np.arange(b)[None, None, :]) % m).reshape(B, nb * b)[:, :m]
    return _row_bincount(idx, m)


def sb_counts(rng, m, b, B):
    b = max(1.0, float(b))
    p = 1.0 / b
    idx = np.empty((B, m), dtype=np.int64)
    idx[:, 0] = rng.integers(0, m, B)
    newb = rng.random((B, m)) < p
    unif = rng.integers(0, m, (B, m))
    for t in range(1, m):
        idx[:, t] = np.where(newb[:, t], unif[:, t], (idx[:, t - 1] + 1) % m)
    return _row_bincount(idx, m)


def block_weights(rng, nx, ny, B, bx, by, kind="cb"):
    f = cb_counts if kind == "cb" else sb_counts
    cx = f(rng, nx, bx, B)
    cy = f(rng, ny, by, B)
    return np.hstack([cx / nx - 1.0 / nx, -(cy / ny - 1.0 / ny)])


# --------------------------------------------------------------------------------------
# 2S-SS-SN : common-grid, one-sided, pivotal self-normalised sample-splitting test
# --------------------------------------------------------------------------------------
def sn_stat(K, nx, ny, bx, by, eta):
    """Train witness d = mu_{X1} - mu_{Y1} on the first eta-fraction (with gap >= b), project held-out X2, Y2,
    form the common-grid difference process Delta(r) = S_x(r)/m_x - S_y(r)/m_y on r in [0,1]
    (partial sums of the projected series on a common grid of N = max(m_x,m_y) points) and return
    U = Delta(1) / ( (1/N) sum_j (Delta(r_j) - r_j Delta(1))^2 )^{1/2}.  (nan if a held-out part is < 8)"""
    n1x, n1y = int(math.floor(eta * nx)), int(math.floor(eta * ny))
    gx, gy = max(int(bx), 1), max(int(by), 1)
    ix1 = np.arange(0, n1x); ix2 = np.arange(n1x + gx, nx)
    iy1 = nx + np.arange(0, n1y); iy2 = nx + np.arange(n1y + gy, ny)
    mx, my = len(ix2), len(iy2)
    if mx < 8 or my < 8 or n1x < 2 or n1y < 2:
        return float("nan")
    Zx = K[np.ix_(ix2, ix1)].mean(1) - K[np.ix_(ix2, iy1)].mean(1)
    Zy = K[np.ix_(iy2, ix1)].mean(1) - K[np.ix_(iy2, iy1)].mean(1)
    N = max(mx, my)
    r = np.arange(1, N + 1) / N
    cx = np.concatenate([[0.0], np.cumsum(Zx)])
    cy = np.concatenate([[0.0], np.cumsum(Zy)])
    jx = np.minimum(np.floor(r * mx + 1e-9).astype(int), mx)
    jy = np.minimum(np.floor(r * my + 1e-9).astype(int), my)
    Delta = cx[jx] / mx - cy[jy] / my
    D1 = Delta[-1]
    v = np.mean((Delta - r * D1) ** 2)
    if v <= 0:
        return float("nan")
    return float(D1 / math.sqrt(v))


def sn_pvalue(U, sn_sorted):
    if not np.isfinite(U):
        return float("nan")
    cnt = len(sn_sorted) - int(np.searchsorted(sn_sorted, U, side="left"))
    return (1.0 + cnt) / (len(sn_sorted) + 1.0)


def sn_pivot_table(n_paths=10 ** 6, grid=1000, seed=12345, chunk=5000):
    """Simulate U = B(1)/sqrt(int (B(r)-rB(1))^2 dr) on a `grid`-point Brownian approximation. Returns sorted array."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_paths)
    r = np.arange(1, grid + 1) / grid
    done = 0
    while done < n_paths:
        c = min(chunk, n_paths - done)
        B = np.cumsum(rng.standard_normal((c, grid)), axis=1) / math.sqrt(grid)
        b1 = B[:, -1]
        v = np.mean((B - r[None, :] * b1[:, None]) ** 2, axis=1)
        out[done:done + c] = b1 / np.sqrt(v)
        done += c
    out.sort()
    return out


# --------------------------------------------------------------------------------------
# all calibration methods on one kernel matrix
# --------------------------------------------------------------------------------------
ALL_METHODS = ("perm", "dwb20", "dwb_ad", "rcbb", "rsb", "ssn", "lrsat")


def calibrate_all(K, nx, ny, rngs, diag, B=499, methods=ALL_METHODS, eta=0.35, sn_sorted=None,
                  dwb_fixed_l=20, return_T=False):
    """p-values of all requested methods for one kernel matrix. `diag` = kernel_diagnostics output."""
    n = nx + ny
    T_obs = mmd2_biased(K, nx)
    out = {"stat": T_obs}
    if "perm" in methods:
        W = perm_matrix(rngs["perm"], nx, ny, B)
        out["p_perm"] = pvalue(T_obs, quad_rows(W, K))
    if "dwb20" in methods:
        W = dwb_weights(rngs["dwb"], nx, ny, B, dwb_fixed_l, dwb_fixed_l)
        out["p_dwb20"] = pvalue(T_obs, quad_rows(W, K))
    if "dwb_ad" in methods:
        W = dwb_weights(rngs["dwb"], nx, ny, B, diag["b_sb_x"], diag["b_sb_y"])
        out["p_dwb_ad"] = pvalue(T_obs, quad_rows(W, K))
    if "rcbb" in methods:
        W = block_weights(rngs["rcbb"], nx, ny, B, diag["b_cb_x"], diag["b_cb_y"], "cb")
        out["p_rcbb"] = pvalue(T_obs, quad_rows(W, K))
    if "rsb" in methods:
        W = block_weights(rngs["rsb"], nx, ny, B, diag["b_sb_x"], diag["b_sb_y"], "sb")
        out["p_rsb"] = pvalue(T_obs, quad_rows(W, K))
    if "ssn" in methods:
        U = sn_stat(K, nx, ny, diag["b_cb_x"], diag["b_cb_y"], eta)
        out["p_ssn"] = sn_pvalue(U, sn_sorted)
    if "lrsat" in methods:
        Tsc = (nx * ny / n) * T_obs
        out["p_lrsat"] = float(gammaincc(diag["nu_lr"] / 2.0, Tsc / (2.0 * diag["c_lr"])))
    return out


# --------------------------------------------------------------------------------------
# Gate 1b: floored PSD operator with optional finite-sample demeaning adjustment
# --------------------------------------------------------------------------------------
def parzen_matrix(nobs, L, demean=False):
    """Parzen Toeplitz window of truncation L. With demean=True the window is multiplied by kappa = 1/(1 - W/n),
    W = sum_{h=-L}^{L} w(h/L): to first order E[Phi~' W Phi~/n] = V (1 - W/n) because
    E<phi~_t, phi~_s> = R(t-s) - Lambda R(0)/n  (sample-mean centring), so this undoes the multiplicative bias of the
    truncated long-run operator (and cancels the -2*sum(w)/n drift of Lambda_hat at i.i.d.)."""
    w = window_vector(nobs, L, "parzen")
    Wm = toeplitz(w)
    kappa = 1.0
    if demean:
        Wsum = 1.0 + 2.0 * float(w[1:].sum())
        kappa = 1.0 / max(1.0 - Wsum / nobs, 0.5)
        Wm = Wm * kappa
    return Wm, kappa


def psd_variant(Kc, nx, ny, mx, my, tr0, tr02_Uc, alphas, stretch, floor, demean):
    """Predicted sizes from the PSD (Parzen) long-run operator.
    floor: M_s = max(2 m_hat_s, ceil(n_s^(1/3)))  (Plan B2); Parzen truncation L_s = ceil(stretch * M_s).
    Returns dict(sat=..., tr=..., lam=..., nu=..., clip=int)."""
    n = nx + ny
    nmax = max(n - 2, 2)
    Mx, My = 2 * mx, 2 * my
    if floor:
        Mx, My = max(Mx, int(math.ceil(nx ** (1 / 3)))), max(My, int(math.ceil(ny ** (1 / 3))))
    Lx = int(math.ceil(stretch * Mx)) if Mx > 0 else 0
    Ly = int(math.ceil(stretch * My)) if My > 0 else 0
    Wx, kx = parzen_matrix(nx, Lx, demean)
    Wy, ky = parzen_matrix(ny, Ly, demean)
    t1, t2, nz = op_pieces(Kc, nx, ny, Wx, Wy)
    clip = 0
    if t1 < TRACE_FLOOR * tr0:
        t1 = TRACE_FLOOR * tr0; clip |= 1
    t2U = t2 - nz
    t2c = float(np.clip(t2U, t1 ** 2 / nmax, t1 ** 2))
    if t2c != t2U:
        clip |= 2
    sat, nu, _, _ = sat_size(t1, t2c, tr0, tr02_Uc, n, alphas)
    lam = t1 / tr0
    # scale-only arm on the SAME operator and the SAME (c0, nu0): only nu differs (nu = nu0 vs nu_LR)
    trs, _, _, _ = sat_size(None, None, tr0, tr02_Uc, n, alphas, scale_lambda=lam)
    return dict(sat=sat, tr=trs, lam=lam, nu=nu, clip=clip, L=(Lx, Ly), kappa=(kx, ky))


def gate1b_diagnostics(K, nx, ny, variants, alphas=ALPHAS, g_eps=0.1, Kc=None):
    """Lean diagnostics for Gate 1b.  `variants`: dict name -> dict(stretch=, floor=, demean=).
    Always returns: baseline unfloored lambda_tr_implied (exactly the audited Stage-1 arm 1: flat-top, M=2 m_hat,
    plain nu0) and, for each variant, the scale-only ('tr') and Satterthwaite ('sat') predicted sizes."""
    n = nx + ny
    if Kc is None:
        Kc = block_center(K, nx)
    Rx = lag_traces(Kc[:nx, :nx], n_lags(nx))
    Ry = lag_traces(Kc[nx:, nx:], n_lags(ny))
    mx, nfx = pw_mhat(Rx, nx)
    my, nfy = pw_mhat(Ry, ny)
    tr0, tr02, noise0, _ = shortrun_pieces(Kc, nx, ny)
    nmax = max(n - 2, 2)
    tr02_Uc = float(np.clip(tr02 - noise0, tr0 ** 2 / nmax, tr0 ** 2))
    # baseline (audited arm 1): flat-top trace via lag sums (identical to tr(D Kt) -- verified in S1)
    cx, cy = (ny / n) / nx, (nx / n) / ny
    def lr(R, M):
        if M <= 0:
            return R[0]
        h = np.arange(1, M + 1)
        return R[0] + 2.0 * np.sum(w_flattop(h / M) * R[1:M + 1])
    t1f = (ny / n) * lr(Rx, 2 * mx) + (nx / n) * lr(Ry, 2 * my)
    t1f = max(t1f, TRACE_FLOOR * tr0)
    lam_ft = t1f / tr0
    base, _, _, _ = sat_size(None, None, tr0, tr02, n, alphas, scale_lambda=lam_ft)
    bx = rkhs_block_length(Rx, 2 * mx, nx, g_eps)
    by = rkhs_block_length(Ry, 2 * my, ny, g_eps)
    out = dict(m_hat_x=mx, m_hat_y=my, lambda_tr_base=lam_ft, tr0=tr0, nu0_U=float(np.clip(tr0 ** 2 / tr02_Uc, 1, nmax)),
               b_cb_x=bx["b_cb"], b_cb_y=by["b_cb"], pw_nofind=int(nfx or nfy))
    for k, al in enumerate(alphas):
        out["pred_base_tr_" + ASUF[al]] = float(base[k])
    for name, v in variants.items():
        r = psd_variant(Kc, nx, ny, mx, my, tr0, tr02_Uc, alphas, v["stretch"], v["floor"], v["demean"])
        out[f"lambda_{name}"] = r["lam"]; out[f"nu_{name}"] = r["nu"]; out[f"clip_{name}"] = r["clip"]
        for k, al in enumerate(alphas):
            out[f"pred_{name}_tr_{ASUF[al]}"] = float(r["tr"][k])
            out[f"pred_{name}_sat_{ASUF[al]}"] = float(r["sat"][k])
    return out
