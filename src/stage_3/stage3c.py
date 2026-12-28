"""
stage3c.py -- Stage 3C (stage_id = 32): uncontended single-process CPU timing, scaling exponents, and the
size / power / runtime figure.  Run in a FRESH process so the 1-thread BLAS setting takes effect:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python stage3c.py
Every timing is end to end, from the raw (X, Y) arrays to the p-value (or diagnostic value); data generation is not timed.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import gc, sys, json, math, time, subprocess
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

import core_mmd_energy as C
import calibration_methods as CM
import stage1_pipeline as S1
import stage3a as A

STAGE_ID, SEED, B = 32, A.MASTER_SEED, 499
KERNELS = A.CORE_K
METHODS = ("perm", "dwb20", "dwb_ad", "rcbb_ad", "ssn", "lrsat", "trfloor", "ssn_full", "trfloor_asrun")
LAB = dict(A.MLAB, trfloor="tr_floor (lean)", ssn_full="2S-SS-SN (full K)", trfloor_asrun="tr_floor (as run)")
LAB["ssn"] = "2S-SS-SN"


def paths():
    r = S1.ROOT
    d = dict(ckpt=f"{r}/checkpoints/stage_3c", figs=f"{r}/figures/stage_3c", reports=f"{r}/reports/stage_3",
             oracles=f"{r}/oracles", a=f"{r}/checkpoints/stage_3a/summary_stage3a_cells.csv",
             b=f"{r}/checkpoints/stage_3b/summary_stage3b_power.csv")
    for k in ("ckpt", "figs", "reports"):
        os.makedirs(d[k], exist_ok=True)
    return d


# ======================================================================================
# 1. end-to-end methods (frozen functions)
# ======================================================================================
def _kernel(X, Y, kern, big):
    med = float(np.median(pdist(np.vstack([X, Y])), overwrite_input=True)) if big else None
    D = C.pairwise_dist(X, Y)
    sigma = med if big else C.median_bandwidth(D)          # same value; pdist avoids a 512 MB index cache at n >= 2000
    return C.kernel_matrix(D, kern, sigma)


def _resample(X, Y, kern, rng, big, method):
    n = len(X)
    K = _kernel(X, Y, kern, big)
    T = C.mmd2_biased(K, n)
    kap = 1.0
    if method == "perm":
        W = C.perm_matrix(rng("perm"), n, n, B)
    elif method == "dwb20":
        W = C.dwb_weights(rng("dwb"), n, n, B, 20, 20)
    else:
        st = A.steelman_lengths(X, Y)
        eng = "dwb" if method == "dwb_ad" else "rcbb"
        bx, by = (CM.inflate_b(b, A.C_INFL, n) for b in st["sb" if eng == "dwb" else "cb"])
        W = (C.dwb_weights(rng(eng), n, n, B, bx, by) if eng == "dwb" else C.block_weights(rng(eng), n, n, B, bx, by, "cb"))
        kap = CM.dm_kappa(eng, bx, n) * 0.5 + CM.dm_kappa(eng, by, n) * 0.5
    return C.pvalue(T, kap * C.quad_rows(W, K))


def sn_block(X, Y, kern, sn):
    """2S-SS-SN evaluating only the (held-out x training) kernel entries; the median still uses all pairs."""
    n = len(X)
    med = float(np.median(pdist(np.vstack([X, Y])), overwrite_input=True))
    gx, gy = (max(b, 1) for b in A.steelman_lengths(X, Y)["cb"])
    n1 = int(math.floor(A.ETA * n))
    k = lambda a, b: C.kernel_matrix(cdist(a, b), kern, med)
    Zx = k(X[n1 + gx:], X[:n1]).mean(1) - k(X[n1 + gx:], Y[:n1]).mean(1)
    Zy = k(Y[n1 + gy:], X[:n1]).mean(1) - k(Y[n1 + gy:], Y[:n1]).mean(1)
    mx, my = len(Zx), len(Zy)
    if mx < 8 or my < 8:
        return float("nan"), float("nan")
    N = max(mx, my)
    r = np.arange(1, N + 1) / N
    cx, cy = np.r_[0.0, np.cumsum(Zx)], np.r_[0.0, np.cumsum(Zy)]
    Delta = cx[np.minimum(np.floor(r * mx + 1e-9).astype(int), mx)] / mx - cy[np.minimum(np.floor(r * my + 1e-9).astype(int), my)] / my
    U = float(Delta[-1] / math.sqrt(np.mean((Delta - r * Delta[-1]) ** 2)))
    return C.sn_pvalue(U, sn), U


def sn_full(X, Y, kern, sn, big):
    n = len(X)
    K = _kernel(X, Y, kern, big)
    gx, gy = A.steelman_lengths(X, Y)["cb"]
    U = C.sn_stat(K, n, n, gx, gy, A.ETA)
    return C.sn_pvalue(U, sn), U


def tr_floor_lean(K, nx, ny):
    """Same quantity as gate1b_diagnostics(...)['pred_s2d_tr_05'] without tr(V^2): tr(V) is a Hadamard sum, O(n^2)."""
    n = nx + ny
    Kc = C.block_center(K, nx)
    mx, _ = C.pw_mhat(C.lag_traces(Kc[:nx, :nx], C.n_lags(nx)), nx)
    my, _ = C.pw_mhat(C.lag_traces(Kc[nx:, nx:], C.n_lags(ny)), ny)
    tr0, tr02, noise0, _ = C.shortrun_pieces(Kc, nx, ny)
    nmax = max(n - 2, 2)
    tr02_Uc = float(np.clip(tr02 - noise0, tr0 ** 2 / nmax, tr0 ** 2))
    cfg = A.LOCKED["s2d"]
    t1 = 0.0
    for m, size, other, sl in ((mx, nx, ny, slice(0, nx)), (my, ny, nx, slice(nx, n))):
        M = max(2 * m, int(math.ceil(size ** (1 / 3))))
        W, _ = C.parzen_matrix(size, int(math.ceil(cfg["stretch"] * M)), cfg["demean"])
        t1 += (other / n) / size * float(np.sum(W * Kc[sl, sl]))
    lam = max(t1, C.TRACE_FLOOR * tr0) / tr0
    pred = C.sat_size(None, None, tr0, tr02_Uc, n, C.ALPHAS, scale_lambda=lam)[0]
    return float(pred[list(C.ALPHAS).index(0.05)]), float(lam)


def run_method(method, X, Y, kern, rng, sn):
    n, big = len(X), len(X) >= 2000
    if method in ("perm", "dwb20", "dwb_ad", "rcbb_ad"):
        return _resample(X, Y, kern, rng, big, method)
    if method == "ssn":
        return sn_block(X, Y, kern, sn)[0]
    if method == "ssn_full":
        return sn_full(X, Y, kern, sn, big)[0]
    K = _kernel(X, Y, kern, big)
    if method == "trfloor":
        return tr_floor_lean(K, n, n)[0]
    dg = C.gate1b_diagnostics(K, n, n, A.LOCKED, Kc=C.block_center(K, n))
    if method == "trfloor_asrun":
        return dg["pred_s2d_tr_05"]
    return CM.lr_pvalues(C.mmd2_biased(K, n), n, n, dg)[0]


# ======================================================================================
# 2. benchmark plan and runner
# ======================================================================================
def plan():
    """(n, d, {method: timed repeats})"""
    main = {m: 30 for m in METHODS}
    blocks = [(n, 5, main) for n in (100, 250, 500, 1000)]
    blocks += [(250, d, main) for d in (1, 20)]
    blocks += [(1000, d, {m: 10 for m in METHODS if m not in ("ssn_full", "trfloor_asrun")}) for d in (1, 20)]
    blocks.append((2000, 5, dict(ssn=10, ssn_full=5, trfloor=10, trfloor_asrun=3, lrsat=3, dwb_ad=3)))
    blocks.append((4000, 5, dict(ssn=5, ssn_full=3, trfloor=3, trfloor_asrun=2, lrsat=2, dwb_ad=2)))
    return blocks


def data(n, d, rep):
    rng = C.make_rng(SEED, STAGE_ID, 1000 * d + n, rep, "data")
    cfg = dict(dgp="dgp1", d=d, nx=n, ny=n, rho_x=0.6, rho_y=0.6)
    return A.gen_pair(cfg, rng)


def environment():
    from threadpoolctl import threadpool_info
    env = S1.platform_info()
    env["blas"] = [{k: p.get(k) for k in ("internal_api", "version", "num_threads", "threading_layer", "architecture")}
                   for p in threadpool_info()]
    env["load_average_at_start"] = [round(x, 2) for x in os.getloadavg()]
    try:
        keep = ("Thread(s) per core", "Core(s) per socket", "Socket(s)", "L1d cache", "L2 cache", "L3 cache", "Hypervisor vendor")
        env["lscpu"] = {l.split(":")[0].strip(): l.split(":", 1)[1].strip()
                        for l in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines()
                        if l.split(":")[0].strip() in keep}
    except Exception:
        pass
    env["mem_total_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    return env


def _identity(env):
    return [env.get("cpu_model"), env.get("numpy"), env.get("scipy"), [b["num_threads"] for b in env["blas"]]]


def benchmark(blocks=None, verbose=True):
    p = paths(); sn = S1.get_sn_sorted(f"{p['oracles']}/sn_pivot_cdf.npz")
    env = environment()
    if any(b["num_threads"] != 1 for b in env["blas"]):
        raise RuntimeError(f"BLAS is not single-threaded: {env['blas']}. Run stage3c.py as a fresh process (see header).")
    blocks = plan() if blocks is None else blocks
    tf, ef = f"{p['ckpt']}/timings_stage3c.csv", f"{p['ckpt']}/environment_stage3c.json"
    old = pd.DataFrame()
    if os.path.exists(tf) and os.path.exists(ef):
        if _identity(json.load(open(ef))) == _identity(env):
            old = pd.read_csv(tf)
        else:
            S1.log("different hardware or library versions: discarding earlier timings (they are not comparable)")
    S1.jdump(env, ef)
    done = set(zip(old.n, old.d)) if len(old) else set()
    t_start = time.time()
    for n, d, reps in blocks:
        if (n, d) in done:
            S1.log(f"n={n} d={d}: already timed"); continue
        rows = []
        for kern in KERNELS:
            X, Y = data(n, d, 10_000)
            for m in reps:                                              # warm-up, untimed
                for _ in range(1 if n >= 2000 else 2):
                    run_method(m, X, Y, kern, lambda s: C.make_rng(SEED, STAGE_ID, 1000 * d + n, 10_000, s), sn)
            order_rng = np.random.default_rng([SEED, STAGE_ID, n, d])
            for rep in range(max(reps.values())):
                X, Y = data(n, d, rep)
                rng = lambda s: C.make_rng(SEED, STAGE_ID, 1000 * d + n, rep, s)
                todo = [m for m in reps if rep < reps[m]]
                for m in (todo[i] for i in order_rng.permutation(len(todo))):
                    gc.collect(); gc.disable()
                    t0 = time.perf_counter()
                    out = run_method(m, X, Y, kern, rng, sn)
                    sec = time.perf_counter() - t0
                    gc.enable()
                    rows.append(dict(n=n, d=d, kernel=kern, method=m, rep=rep, seconds=sec, value=float(out)))
            S1.log(f"n={n} d={d} {kern} done ({(time.time() - t_start) / 60:.1f} min elapsed)")
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        old.to_csv(tf, index=False)
        S1.jdump(dict(created=S1.now(), file="timings_stage3c.csv", sha256=S1.sha256_file(tf), rows=len(old)),
                 f"{p['ckpt']}/manifest_stage3c.json")
    return old


# ======================================================================================
# 3. checks
# ======================================================================================
def unit_checks():
    out = []

    def chk(name, ok, detail=""):
        out.append(dict(test=name, passed=bool(ok), detail=str(detail)))
        S1.log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    p = paths(); sn = S1.get_sn_sorted(f"{p['oracles']}/sn_pivot_cdf.npz")
    cfg = dict(config_id=9003, dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.6, rho_y=0.6)
    X, Y = A.null_data(cfg, 0)
    rng = lambda s: C.make_rng(SEED, A.STAGE_ID, 9003, 0, s)
    ref = A.replicate(cfg, 0, "core", sn)
    ok, ok_sn, ok_tr = True, True, True
    for r, kern in zip(ref, KERNELS):
        ok &= all(run_method(m, X, Y, kern, rng, sn) == r[f"p_{m}"] for m in ("perm", "dwb20", "dwb_ad", "rcbb_ad", "lrsat"))
        ok &= run_method("ssn_full", X, Y, kern, rng, sn) == r["p_ssn"]
        K = _kernel(X, Y, kern, False)
        ok_sn &= math.isclose(sn_block(X, Y, kern, sn)[1], sn_full(X, Y, kern, sn, False)[1], rel_tol=1e-9, abs_tol=1e-12)
        pred, lam = tr_floor_lean(K, 250, 250)
        ok_tr &= math.isclose(pred, r["pred_tr_floor_05"], rel_tol=1e-9) and math.isclose(lam, r["lambda_tr"], rel_tol=1e-9)
    chk("W1 timed methods return the Stage 3A p-values", ok)
    chk("W2 sub-block 2S-SS-SN statistic equals the full-kernel one", ok_sn)
    chk("W3 lean tr_floor equals the Stage 3A diagnostic (prediction and Lambda)", ok_tr)
    S1.jdump(dict(written=S1.now(), checks=out), f"{p['reports']}/stage3c_unit_checks.json")
    if not all(o["passed"] for o in out):
        raise AssertionError("unit checks failed")


# ======================================================================================
# 4. summaries
# ======================================================================================
def timing_table(t):
    g = t.groupby(["n", "d", "kernel", "method"]).seconds
    return g.agg(reps="size", median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75),
                 min="min", max="max").reset_index()


def scaling(tab):
    rows = []
    for (m, k), g in tab[tab.d == 5].groupby(["method", "kernel"]):
        g = g.sort_values("n")
        s = g[g.n <= 1000]
        fit = np.polyfit(np.log(s.n), np.log(s["median"]), 1)[0] if len(s) >= 3 else np.nan
        top = g.tail(2)
        loc = np.diff(np.log(top["median"]))[0] / np.diff(np.log(top.n))[0] if len(top) == 2 else np.nan
        rows.append(dict(method=m, kernel=k, alpha_100_1000=fit, alpha_top=loc,
                         top_range=f"{int(top.n.iloc[0])}-{int(top.n.iloc[-1])}"))
    return pd.DataFrame(rows)


def size_power(p):
    """Size from Stage 3A core cells; adjusted power from Stage 3B cells where DWB-ad, RCBB-ad and SN are all in band."""
    if not (os.path.exists(p["a"]) and os.path.exists(p["b"])):
        return None, None
    a = pd.read_csv(p["a"]); a = a[a.kernel.isin(KERNELS)]              # 246 core units
    size = []
    for label, sub in (("n=250", a[(a.nx == 250) & (a.ny == 250)]), ("n=500", a[(a.nx == 500) & (a.ny == 500)]), ("all core", a)):
        for m in A.PRIMARY:
            x = sub[m].dropna()
            size.append(dict(cells=label, method=m, n_units=len(x), rmse=math.sqrt(np.mean((x - .05) ** 2)),
                             in_band=float(x.between(*A.BAND).mean())))
    b = pd.read_csv(p["b"])
    b = b[(b.variant == "base") & b.kernel.isin(KERNELS)]
    ns = {c["config_id"]: c["nx"] for c in A._base_configs()}
    b = b[b.base.map(ns) == 250]                                        # one sample size for the power axis
    nulls = b.pivot_table(index=["cell", "kernel"], columns="method", values="null_size")
    ok = nulls[["dwb_ad", "rcbb_ad", "ssn"]].apply(lambda c: c.between(*A.BAND)).all(axis=1)
    common = b.set_index(["cell", "kernel"]).loc[ok[ok].index].reset_index()
    power = []
    for m in A.PRIMARY:
        g = common[common.method == m]
        power.append(dict(method=m, cells=len(g), adj=g.adj.mean(), adj_base_balanced=g.groupby("base").adj.mean().mean(),
                          share_cells_size_in_band=float(g.null_size.between(*A.BAND).mean())))
    return pd.DataFrame(size), pd.DataFrame(power)


def pareto(points, tol_t=1.10, tol_p=0.01, tol_r=0.005):
    """A dominates B if it is no worse on runtime, power and size RMSE (within tolerance) and better on at least one."""
    out = {}
    for b, (tb, pb, rb) in points.items():
        by = [a for a, (ta, pa, ra) in points.items() if a != b
              and ta <= tb * tol_t and pa >= pb - tol_p and ra <= rb + tol_r
              and (ta * tol_t < tb or pa > pb + tol_p or ra < rb - tol_r)]
        out[b] = by
    return out


def figures(tab, size, power, p):
    plt = A._plt()
    d5 = tab[tab.d == 5].groupby(["method", "n"])["median"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in METHODS:
        g = d5[d5.method == m]
        if len(g):
            col, ls, mk = dict(trfloor=("#1f77b4", "--", "o"), trfloor_asrun=("#17becf", ":", "x"), ssn_full=("#000000", "--", "o")).get(
                m, (A.MCOL.get(m), "-", "o"))
            ax.loglog(g.n, g["median"], marker=mk, ms=7 if mk == "x" else 4, label=LAB[m], c=col, ls=ls, lw=2.4 if ls == ":" else 1.5)
    ax.set_xlabel("n per sample"); ax.set_ylabel("median wall-clock seconds, 1 thread"); ax.legend(fontsize=8)
    ax.set_title("Runtime scaling (d = 5, mean of the two core kernels)")
    A._save(plt, fig, p, "fig1_runtime_scaling")
    if size is None or not power.cells.iloc[0]:
        S1.log("fig2 skipped: Stage 3A/3B summaries missing or no common power units"); return
    from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex="col")
    off = [dict(perm=(7, 3), lrsat=(-10, 10), rcbb_ad=(-118, -4), dwb20=(-112, -17), dwb_ad=(8, -11), ssn=(5, 8)),
           dict(perm=(7, 3), dwb20=(5, 9), lrsat=(7, -3), rcbb_ad=(5, 4), dwb_ad=(6, -10), ssn=(5, 8))]
    pw = power.set_index("method")
    for col, (n, cells) in enumerate(((250, "n=250"), (1000, "n=500"))):
        sz = size[size.cells == cells].set_index("method")
        for row, (ax, yv, yl) in enumerate(((axs[0, col], pw.adj, "size-adjusted power (common n=250 cells)"),
                                            (axs[1, col], sz.rmse, f"size RMSE (Stage 3A {cells} cells)"))):
            for m in A.PRIMARY:
                t = d5[(d5.method == m) & (d5.n == n)]["median"]
                if not len(t):
                    continue
                filled = sz.in_band[m] >= 0.5
                ax.scatter(t.iloc[0], yv[m], s=90, color=A.MCOL[m], facecolors=A.MCOL[m] if filled else "none", linewidths=2)
                ax.annotate(f"{A.MLAB[m]} ({sz.in_band[m]:.0%} in band)", (t.iloc[0], yv[m]), fontsize=7,
                            xytext=off[row].get(m, (5, 4)), textcoords="offset points")
            tf = d5[(d5.method == "ssn_full") & (d5.n == n)]["median"]
            ts = d5[(d5.method == "ssn") & (d5.n == n)]["median"]
            if len(tf) and len(ts):
                ax.plot([ts.iloc[0], tf.iloc[0]], [yv["ssn"]] * 2, "k:", lw=1)
                ax.scatter(tf.iloc[0], yv["ssn"], marker="x", c="k")
            ax.set_xscale("log"); ax.set_ylabel(yl); ax.margins(x=.22, y=.08)
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5))); ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(NullFormatter())
            if row == 1:
                ax.set_yscale("log"); ax.set_xlabel(f"seconds per test at n={n}")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5))); ax.yaxis.set_major_formatter(plain); ax.yaxis.set_minor_formatter(NullFormatter())
        axs[0, col].set_title(f"runtime at n={n}")
    fig.suptitle("Size, power and runtime. Filled: at least half of that column's size cells in band; hollow: below half\n"
                 "x = 2S-SS-SN with full kernel matrix. Power was simulated at n=250 only; no power or size at n=1000",
                 fontsize=10)
    fig.tight_layout(); A._save(plt, fig, p, "fig2_size_power_runtime")


# ======================================================================================
# 5. report
# ======================================================================================
def finalize():
    p = paths()
    t = pd.read_csv(f"{p['ckpt']}/timings_stage3c.csv")
    env = json.load(open(f"{p['ckpt']}/environment_stage3c.json"))
    tab = timing_table(t)
    tab.to_csv(f"{p['ckpt']}/summary_stage3c_timings.csv", index=False)
    sc = scaling(tab)
    sc.to_csv(f"{p['ckpt']}/summary_stage3c_scaling.csv", index=False)
    size, power = size_power(p)
    figures(tab, size, power, p)

    L = []; a = L.append
    ms = lambda s: f"{1000 * s:.3g}"
    a("# Stage 3C report (send_to_claude_3c.md)\n")
    a(f"Generated {S1.now()} | stage_id={STAGE_ID} | B={B} | single process, 1 BLAS thread | end-to-end seconds from raw data")
    a("\n## 1. Environment")
    a("```\n" + json.dumps(env, indent=1) + "\n```")
    uc = f"{p['reports']}/stage3c_unit_checks.json"
    if os.path.exists(uc):
        a("Unit checks: " + "; ".join(f"{c['test'].split()[0]}={'PASS' if c['passed'] else 'FAIL'}" for c in json.load(open(uc))["checks"]))
    expected = sum(len(KERNELS) * sum(r.values()) for _, _, r in plan())
    a(f"Timed calls {len(t):,}/{expected:,}" + (" **(PARTIAL)**" if len(t) < expected else ""))

    present = [m for m in METHODS if m in set(tab.method)]
    a("\n## 2. Median milliseconds [IQR], d=5 (mean of the two core kernels)")
    g = tab[tab.d == 5].groupby(["method", "n"])[["median", "q25", "q75", "min", "max", "reps"]].mean()
    ns = sorted(tab[tab.d == 5].n.unique())
    a(A._md([[LAB[m]] + [f"{ms(g.loc[(m, n), 'median'])} [{ms(g.loc[(m, n), 'q25'])}-{ms(g.loc[(m, n), 'q75'])}]"
                          if (m, n) in g.index else "-" for n in ns] for m in present], ["method"] + [f"n={n}" for n in ns]))
    a("Repeats: 30 (10 at n=1000 for d=1 and d=20; 2 to 10 above n=1000). Min and max per cell are in summary_stage3c_timings.csv.")
    a("\n## 3. Scaling exponent alpha in time ~ n^alpha (d=5)")
    s2 = sc.groupby("method")[["alpha_100_1000", "alpha_top"]].mean()
    rng_ = sc.groupby("method").top_range.first()
    a(A._md([[LAB[m], f"{s2.alpha_100_1000[m]:.2f}" if np.isfinite(s2.alpha_100_1000[m]) else "-",
              f"{s2.alpha_top[m]:.2f} ({rng_[m]})"] for m in present if m in s2.index], ["method", "fit n=100-1000", "local, two largest n"]))
    a("\n## 4. Kernel and dimension (median ms)")
    g = tab[tab.n.isin([250, 1000])].groupby(["method", "n", "d", "kernel"])["median"].mean()
    rows = []
    for m in present:
        for n in (250, 1000):
            vals = [ms(g[(m, n, d, k)]) if (m, n, d, k) in g.index else "-" for k in KERNELS for d in (1, 5, 20)]
            if any(v != "-" for v in vals):
                rows.append([LAB[m], n] + vals)
    a(A._md(rows, ["method", "n", "G d=1", "G d=5", "G d=20", "E d=1", "E d=5", "E d=20"]))
    a("\n## 5. 25 s of EEG: 160 Hz (n=4000) against 40 Hz (n=1000), d=5")
    g = tab[tab.d == 5].groupby(["method", "n"])["median"].mean()
    a(A._md([[LAB[m], ms(g[(m, 1000)]), ms(g[(m, 4000)]), f"{g[(m, 4000)] / g[(m, 1000)]:.1f}x"]
             for m in present if (m, 1000) in g.index and (m, 4000) in g.index], ["method", "n=1000 ms", "n=4000 ms", "speed-up at 40 Hz"]))

    if size is not None and power.cells.iloc[0]:
        a("\n## 6. Size, power, runtime")
        a("Size: Stage 3A core cells. Power: Stage 3B n=250 cell-kernel units where DWB-ad, RCBB-ad and SN are all in band "
          "(no unit has all six methods in band). Adjusted power of a method that is out of band is not attainable in practice.")
        sz = size.set_index(["cells", "method"])
        pw = power.set_index("method")
        d5 = tab[tab.d == 5].groupby(["method", "n"])["median"].mean()
        a(A._md([[A.MLAB[m], f"{sz.rmse[('all core', m)]:.3f}", f"{sz.in_band[('all core', m)]:.0%}", f"{sz.rmse[('n=250', m)]:.3f}",
                  f"{sz.in_band[('n=250', m)]:.0%}", f"{sz.rmse[('n=500', m)]:.3f}", f"{pw.adj[m]:.3f}", f"{pw.adj_base_balanced[m]:.3f}",
                  f"{pw.share_cells_size_in_band[m]:.0%}", ms(d5.get((m, 250), np.nan)), ms(d5.get((m, 1000), np.nan))] for m in A.PRIMARY],
                ["method", "RMSE all", "in band all", "RMSE n=250", "in band n=250", "RMSE n=500", "adj power", "base-balanced",
                 "power cells in band", "ms n=250", "ms n=1000"]))
        a(f"\nPower units in the common set: {int(power.cells.iloc[0])}.")
        for n, cells in ((250, "n=250"), (1000, "n=500")):
            pts = {m: (d5[(m, n)], pw.adj[m], sz.rmse[(cells, m)]) for m in A.PRIMARY if (m, n) in d5.index}
            dom = pareto(pts)
            valid = pareto({m: v for m, v in pts.items() if sz.in_band[(cells, m)] >= 0.5})
            a(f"- Pareto front at n={n} (size from {cells} cells; tolerances: runtime 10%, power 0.01, RMSE 0.005): "
              + ", ".join(A.MLAB[m] for m, by in dom.items() if not by) + ". Dominated: "
              + ("; ".join(f"{A.MLAB[m]} by {', '.join(A.MLAB[x] for x in by)}" for m, by in dom.items() if by) or "none"))
            a(f"  - Restricted to methods in band in at least half of those size cells (the usable tests): front = "
              + (", ".join(A.MLAB[m] for m, by in valid.items() if not by) or "none") + ". Dominated: "
              + ("; ".join(f"{A.MLAB[m]} by {', '.join(A.MLAB[x] for x in by)}" for m, by in valid.items() if by) or "none"))
    else:
        a("\n## 6. Size, power, runtime\n_Stage 3A/3B summary CSVs not found on Drive, or no common power units._")
    a("\n## 7. Files\n- checkpoints/stage_3c/timings_stage3c.csv (every repeat), summary_stage3c_timings.csv, "
      "summary_stage3c_scaling.csv, environment_stage3c.json, manifest_stage3c.json\n- figures/stage_3c/fig1, fig2 (.png 300 DPI + .pdf)")
    out = f"{p['reports']}/send_to_claude_3c.md"
    open(out, "w").write("\n".join(L))
    S1.log(f"report: {out}")
    return out


if __name__ == "__main__":
    unit_checks()
    benchmark()
    finalize()
