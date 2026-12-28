"""
dgps.py -- standardized DGP generators (all marginals have unit variance per coordinate).
Stationary initialisation + burn-in >= 500.
  DGP1 var1_path       : (V)AR(1), optional equicorrelated innovations (cross-correlated VAR(1))
  DGP2 two_series      : equal marginal N(0,I_d), unequal dependence (rho_x != rho_y)
  DGP3 garch_path      : GARCH(1,1), omega = 1-alpha-beta, independent or common volatility across coordinates
  DGP4 heavy_ar1_path  : AR(1) driven by standardized Student-t_nu innovations (Var = nu/(nu-2) removed)
  DGP5 eeg_path        : synthetic multichannel EEG: damped 8-12 Hz alpha oscillators + 1/f-like noise,
                         spatially mixed, fs = 160 Hz, d in {8, 19}
"""
import math
from functools import lru_cache
import numpy as np
from scipy.signal import lfilter

BURN = 500


def _chol_equicorr(d, c):
    S = (1.0 - c) * np.eye(d) + c * np.ones((d, d))
    return np.linalg.cholesky(S)


def std_t(rng, nu, size):
    """Student-t_nu scaled to unit variance (requires nu > 2)."""
    return rng.standard_t(nu, size=size) / math.sqrt(nu / (nu - 2.0))


def var1_path(n, d, rho, rng, cross=0.0, burn=BURN, innov="gaussian", nu=None):
    T = n + burn
    if innov == "gaussian":
        e = rng.standard_normal((T, d))
    else:
        e = std_t(rng, nu, (T, d))
    if cross != 0.0:
        e = e @ _chol_equicorr(d, cross).T
    s = math.sqrt(1.0 - rho * rho)
    u = s * e
    x0 = rng.standard_normal(d)                 # stationary start for Gaussian; burn-in removes any heavy-tail mismatch
    if cross != 0.0:
        x0 = _chol_equicorr(d, cross) @ x0
    u[0] = x0
    x = lfilter([1.0], [1.0, -rho], u, axis=0)
    return x[burn:]


def heavy_ar1_path(n, d, rho, nu, rng, cross=0.0, burn=BURN):
    return var1_path(n, d, rho, rng, cross=cross, burn=burn, innov="t", nu=nu)


def two_series(nx, ny, d, rho_x, rho_y, rng, **kw):
    return var1_path(nx, d, rho_x, rng, **kw), var1_path(ny, d, rho_y, rng, **kw)


def garch_path(n, d, alpha, beta, rng, vol="independent", burn=BURN):
    T = n + burn
    omega = 1.0 - alpha - beta
    eps = rng.standard_normal((T, d))
    x = np.empty((T, d))
    if vol == "common":
        s2 = 1.0
        for t in range(T):
            x[t] = math.sqrt(s2) * eps[t]
            s2 = omega + alpha * float(np.mean(x[t] ** 2)) + beta * s2
    else:
        s2 = np.ones(d)
        for t in range(T):
            x[t] = np.sqrt(s2) * eps[t]
            s2 = omega + alpha * x[t] ** 2 + beta * s2
    return x[burn:]


@lru_cache(maxsize=None)
def _eeg_design(d, fs):
    rg = np.random.default_rng(20240607 + d)
    S = d
    f0 = rg.uniform(8.0, 12.0, size=S)
    r = 0.97
    th = 2 * np.pi * f0 / fs
    ar2 = [(-2 * r * np.cos(t), r * r) for t in th]
    # unit-variance normalisation of each AR(2) from the impulse response
    imp = np.zeros(4000); imp[0] = 1.0
    osc_scale = np.array([1.0 / math.sqrt(np.sum(lfilter([1.0], [1.0, a1, a2], imp) ** 2)) for a1, a2 in ar2])
    pos = np.linspace(0, 1, d)
    A = np.exp(-((pos[:, None] - pos[None, :]) ** 2) / (2 * 0.15 ** 2)) + 0.05 * rg.standard_normal((d, S))
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    return dict(ar2=ar2, osc_scale=osc_scale, A=A)


_PINK_A = (0.3, 0.7, 0.9, 0.97, 0.99)
_PINK_W = np.sqrt(np.array([0.10, 0.15, 0.25, 0.25, 0.25]))
_PINK_SCALE = [math.sqrt(1.0 - a * a) for a in _PINK_A]


def eeg_path(n, d, rng, fs=160, burn=BURN, noise_ratio=0.8, white=0.3):
    dz = _eeg_design(d, fs)
    T = n + burn
    S = d
    osc = np.empty((T, S))
    for j, (a1, a2) in enumerate(dz["ar2"]):
        osc[:, j] = dz["osc_scale"][j] * lfilter([1.0], [1.0, a1, a2], rng.standard_normal(T))
    pink = np.zeros((T, S))
    for a, sc, w in zip(_PINK_A, _PINK_SCALE, _PINK_W):
        pink += w * lfilter([sc], [1.0, -a], rng.standard_normal((T, S)), axis=0)
    src = osc + noise_ratio * pink
    X = src @ dz["A"].T + white * rng.standard_normal((T, d))
    var_c = (1.0 + noise_ratio ** 2) * np.sum(dz["A"] ** 2, axis=1) + white ** 2
    return (X / np.sqrt(var_c))[burn:]


def generate_pair(cfg, rng):
    """cfg: dict(dgp, d, nx, ny, rho_x, rho_y, ...) -> (X, Y), independent realisations."""
    dgp, d, nx, ny = cfg["dgp"], cfg["d"], cfg["nx"], cfg["ny"]
    if dgp in ("dgp1", "dgp2"):
        cr = cfg.get("cross", 0.0)
        return (var1_path(nx, d, cfg["rho_x"], rng, cross=cr), var1_path(ny, d, cfg["rho_y"], rng, cross=cr))
    if dgp == "dgp3":
        v = cfg.get("vol", "independent")
        return (garch_path(nx, d, cfg["alpha"], cfg["beta"], rng, vol=v),
                garch_path(ny, d, cfg["alpha"], cfg["beta"], rng, vol=v))
    if dgp == "dgp4":
        return (heavy_ar1_path(nx, d, cfg["rho_x"], cfg["nu"], rng),
                heavy_ar1_path(ny, d, cfg["rho_y"], cfg["nu"], rng))
    if dgp == "dgp5":
        return eeg_path(nx, d, rng, fs=cfg.get("fs", 160)), eeg_path(ny, d, rng, fs=cfg.get("fs", 160))
    raise ValueError(dgp)


def generate_long_path(cfg, N, rng):
    """A single long stationary path from the DGP of `cfg` (used for kernel-ACF oracles)."""
    c = dict(cfg); c["nx"] = N; c["ny"] = 8
    X, _ = generate_pair(c, rng)
    return X
