"""
stage3a.py -- Stage 3A: full ADEMP null / size grid (stage_id = 30).
Built on the frozen Stage 1-2 modules (core_mmd_energy, dgps, block_selection, calibration_methods, stage1_pipeline).

Seeding: SeedSequence(20261220, spawn_key=(30, config_id, rep_id, stream_id)) through C.make_rng.  Every weight matrix
is a pure function of (config_id, rep_id, engine, b_x, b_y): a fresh generator is built for each one, so results do not
depend on run order, phase or resume point.  Weights are reused only across kernels/arms WITHIN one replicate (common
random numbers), never across replicates.
"""
import os, sys, json, time, math, glob, hashlib, traceback, shutil
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov

import core_mmd_energy as C
import dgps as G
import block_selection as BS
import calibration_methods as CM
import stage1_pipeline as S1

STAGE_ID, MASTER_SEED = 30, S1.MASTER_SEED
B, R_DEFAULT, ETA, C_INFL = 499, 1000, 0.35, 3.0
CORE_K = ("gaussian", "energy_q1.0")
EXTRA_K = ("laplacian", "energy_q0.5", "energy_q1.5")
ALL_K = ("gaussian", "laplacian", "energy_q0.5", "energy_q1.0", "energy_q1.5")
LOCKED = {"s2d": dict(stretch=2, floor=True, demean=True)}
PRIMARY = ("perm", "dwb20", "dwb_ad", "rcbb_ad", "ssn", "lrsat")
MLAB = {"perm": "Perm", "dwb20": "DWB-20", "dwb_ad": "DWB-ad", "rcbb_ad": "RCBB-ad", "ssn": "2S-SS-SN", "lrsat": "LR-Sat"}
MCOL = {"perm": "#d62728", "dwb20": "#8c564b", "dwb_ad": "#1b9e77", "rcbb_ad": "#7570b3", "ssn": "#000000", "lrsat": "#e6850e"}
BAND, SEVERE = (0.025, 0.075), 0.10
INF = float("inf")


# ======================================================================================
# 0. paths, grid
# ======================================================================================
def paths():
    r = S1.ROOT
    d = dict(root=r, oracles=f"{r}/oracles", ckpt=f"{r}/checkpoints/stage_3a", figs=f"{r}/figures/stage_3a",
             reports=f"{r}/reports/stage_3", local=f"{S1.LOCAL_TMP}/stage3a")
    for k, v in d.items():
        if k != "root":
            os.makedirs(v, exist_ok=True)
    return d


def _base_configs():
    c = []

    def add(block, label, **kw):
        kw.setdefault("ny", kw["nx"])
        c.append(dict(config_id=len(c), block=block, label=label, **kw))

    def ar(block, rx, ry, d, nx, ny=None, dgp="dgp1", label=None, **kw):
        ny = nx if ny is None else ny
        add(block, label or f"AR({rx:+.2f},{ry:+.2f}) d={d} n=({nx},{ny})", dgp=dgp, d=d, nx=nx, ny=ny, rho_x=rx, rho_y=ry, **kw)

    pairs = ((0.0, 0.7), (0.2, 0.85), (-0.5, 0.7))
    for rho in (0.0, 0.3, 0.6, 0.85, -0.5):
        for d in (1, 5, 20):
            for n in (100, 250, 500):
                ar("DGP1 AR", rho, rho, d, n, label=f"AR rho={rho:+.2f} d={d} n={n}")
    for n in (250, 500):
        add("VAR full", f"VAR(1) non-diagonal d=5 n={n}", dgp="var_full", d=5, nx=n, a_diag=0.5, a_off=0.15)
    for rx, ry in pairs:
        for d in (1, 5):
            for n in (100, 250, 500):
                ar("DGP2 unequal-dep", rx, ry, d, n, dgp="dgp2", label=f"DGP2 ({rx:+.2f},{ry:+.2f}) d={d} n={n}")
    for a, b, d, vol in ((0.15, 0.80, 1, "independent"), (0.20, 0.75, 1, "independent"), (0.15, 0.80, 5, "independent"),
                         (0.15, 0.80, 5, "common")):
        for n in (100, 250, 500):
            add("DGP3 GARCH", f"GARCH({a:.2f},{b:.2f}) d={d} {'indep' if vol == 'independent' else 'common'}-vol n={n}", dgp="dgp3", d=d, nx=n, alpha=a, beta=b, vol=vol)
    for n in (250, 500):
        for nu in (2.5, 3.0, 5.0):
            if n == 500 and nu > 3:
                continue
            for rho in (0.5, 0.8):
                for d in (1, 5):
                    ar("DGP4 heavy", rho, rho, d, n, dgp="dgp4", nu=nu, label=f"t{nu:g} rho={rho} d={d} n={n}")
    for rho in (0.5, 0.8):
        for d in (1, 5):
            ar("DGP4 anchor", rho, rho, d, 250, nu=INF, label=f"Gauss(nu=inf) rho={rho} d={d} n=250")
    for d in (8, 19):
        for n in (250, 500):
            add("DGP5 EEG", f"EEG d={d} n={n}", dgp="dgp5", d=d, nx=n, fs=160)
    for nx, ny in ((200, 500), (500, 200)):
        for rho in (0.0, 0.6, 0.85):
            for d in (1, 5):
                ar("Unequal-n", rho, rho, d, nx, ny, label=f"uneq AR rho={rho} d={d} n=({nx},{ny})")
        for rx, ry in pairs:
            ar("Unequal-n", rx, ry, 5, nx, ny, dgp="dgp2", label=f"uneq DGP2 ({rx:+.2f},{ry:+.2f}) d=5 n=({nx},{ny})")
    return c


# (block, dgp, d, nx, rho_x, rho_y, extra) -- the 18-config extra-kernel / ablation slice
def _slice_match(c):
    k = (c["block"], c["d"], c["nx"])
    r = (c.get("rho_x"), c.get("rho_y"))
    if c["block"] == "DGP1 AR":
        return (k[1], k[2], r[0]) in {(5, 250, 0.0), (5, 250, 0.6), (5, 250, 0.85), (1, 250, 0.6)}
    if c["block"] == "DGP2 unequal-dep":
        return (k[1], k[2], r) in {(1, 250, (0.0, 0.7)), (5, 250, (0.2, 0.85)), (5, 500, (-0.5, 0.7))}
    if c["block"] == "DGP3 GARCH":
        return (c["alpha"], c["d"], c["vol"], c["nx"]) in {(0.15, 1, "independent", 250), (0.15, 1, "independent", 500),
                                                          (0.15, 5, "common", 500)}
    if c["block"] == "DGP4 heavy":
        return (c["nu"], r[0], c["d"], c["nx"]) in {(2.5, .5, 1, 250), (3.0, .5, 1, 250), (5.0, .5, 1, 250),
                                                    (2.5, .8, 1, 250), (2.5, .5, 1, 500)}
    if c["block"] == "DGP4 anchor":
        return (r[0], c["d"]) == (0.5, 1)
    if c["block"] == "DGP5 EEG":
        return (c["d"], c["nx"]) in {(8, 250), (19, 500)}
    return False


def _key(c):
    """Identity of a data-generating cell (used for the seen-in-Stage-1/2 tags)."""
    f = lambda x: None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 4)
    dgp = c["dgp"]
    return (dgp, c["d"], c["nx"], c["ny"], f(c.get("rho_x")), f(c.get("rho_y")), f(c.get("alpha")), f(c.get("beta")),
            c.get("vol", "independent") if dgp == "dgp3" else None, f(c.get("nu")) if dgp == "dgp4" else None,
            f(c.get("cross", 0.0)))


def configs():
    cfgs = _base_configs()
    import stage2a, stage2b, gate2b
    s2 = stage2a.s2a_configs() + [c for c in stage2b.s2b_configs() + gate2b.g2b_configs() if c.get("family") != "power"]
    s1 = S1.pilot_configs() + S1.gate1b_configs()
    k2, k1 = {_key(c) for c in s2}, {_key(c) for c in s1}
    for c in cfgs:
        c["in_slice"] = bool(_slice_match(c))
        c["seen_in_stage2"] = "seen_in_stage2" if _key(c) in k2 else "unseen_in_stage2"
        c["seen_in_stage1"] = "seen_in_stage1" if _key(c) in k1 else "unseen_in_stage1"
    return cfgs


def theory_tag(c, kernel):
    if not kernel.startswith("energy"):
        return "bounded_kernel"
    nu, q = c.get("nu", INF), float(kernel.split("q")[1])
    if c["block"] != "DGP4 heavy":
        return "inside"
    if 2 * q >= nu:
        return "outside_theory"
    if q == 1.0 and nu == 2.5:
        return "borderline_infinite_kurtosis"
    return "inside"


# ======================================================================================
# 1. data
# ======================================================================================
def var_full_path(n, d, a_diag, a_off, rng, burn=G.BURN):
    """VAR(1) with tridiagonal (non-diagonal) coefficient matrix, N(0,I) innovations, unit marginal variances."""
    A = a_diag * np.eye(d) + a_off * (np.eye(d, k=1) + np.eye(d, k=-1))
    S = solve_discrete_lyapunov(A, np.eye(d))
    e = rng.standard_normal((n + burn, d))
    x = np.empty_like(e)
    x[0] = np.linalg.cholesky(S) @ e[0]
    for t in range(1, n + burn):
        x[t] = A @ x[t - 1] + e[t]
    return x[burn:] / np.sqrt(np.diag(S))


def gen_pair(cfg, rng):
    if cfg["dgp"] == "var_full":
        return tuple(var_full_path(n, cfg["d"], cfg["a_diag"], cfg["a_off"], rng) for n in (cfg["nx"], cfg["ny"]))
    return G.generate_pair(cfg, rng)


def null_data(cfg, rep):
    """Exact null draw of (config, rep). Stage 3B reuses this as the common base draw."""
    return gen_pair(cfg, C.make_rng(MASTER_SEED, STAGE_ID, cfg["config_id"], rep, "data"))


# ======================================================================================
# 2. one replicate
# ======================================================================================
def _cap_pair(rx, ry, nx, ny):
    """PW cap applied per sample (CM.make_bmap takes one n, so it cannot be used when nx != ny)."""
    return int(BS.apply_cap(rx, nx, "pw")), int(BS.apply_cap(ry, ny, "pw"))


def steelman_lengths(X, Y):
    sx, sy = BS.ppw_coord(X, "x_x2"), BS.ppw_coord(Y, "x_x2")
    return {k: _cap_pair(sx[f"b{k}_max"], sy[f"b{k}_max"], len(X), len(Y)) for k in ("cb", "sb")}


def b1_lengths(Kc, nx, ny):
    rk = BS.rkhs_selectors(Kc, nx, ny)
    return {k: _cap_pair(rk[f"b1_b{k}_x"], rk[f"b1_b{k}_y"], nx, ny) for k in ("cb", "sb")}


def replicate(cfg, rep, phase, sn, B_=B):
    """phase 'core': 6 primary methods on the 2 core kernels.
    phase 'extra': 6 primary + ablations on the 3 extra kernels, ablations only on the 2 core kernels."""
    cid, nx, ny = cfg["config_id"], cfg["nx"], cfg["ny"]
    X, Y = null_data(cfg, rep)
    D = C.pairwise_dist(X, Y)
    sigma = C.median_bandwidth(D)
    st = steelman_lengths(X, Y)
    cache = {}

    def weights(eng, bx, by):
        key = (eng, bx, by)
        if key not in cache:
            rng = C.make_rng(MASTER_SEED, STAGE_ID, cid, rep, eng)
            if eng == "perm":
                cache[key] = C.perm_matrix(rng, nx, ny, B_)
            elif eng == "dwb":
                cache[key] = C.dwb_weights(rng, nx, ny, B_, bx, by)
            else:
                cache[key] = C.block_weights(rng, nx, ny, B_, bx, by, "cb")
        return cache[key]

    def infl(pair):
        return CM.inflate_b(pair[0], C_INFL, nx), CM.inflate_b(pair[1], C_INFL, ny)

    rows = []
    for kernel in (CORE_K if phase == "core" else EXTRA_K + CORE_K):
        primary = phase == "core" or kernel in EXTRA_K
        ablate = phase == "extra"
        K = C.kernel_matrix(D, kernel, sigma)
        T_obs = C.mmd2_biased(K, nx)
        Kc = C.block_center(K, nx)
        row = dict(config_id=cid, rep_id=rep, kernel=kernel)
        arms = {}
        if primary:
            arms.update(perm=("perm", 0, 0), dwb20=("dwb", 20, 20),
                        dwb_ad=("dwb",) + infl(st["sb"]), rcbb_ad=("rcbb",) + infl(st["cb"]))
        if ablate:
            b1 = b1_lengths(Kc, nx, ny)
            arms.update(abl_dwb_c1=("dwb",) + st["sb"], abl_rcbb_c1=("rcbb",) + st["cb"],
                        abl_dwb_b1=("dwb",) + infl(b1["sb"]), abl_rcbb_b1=("rcbb",) + infl(b1["cb"]))
            row.update(b1sb_x=b1["sb"][0], b1sb_y=b1["sb"][1], b1cb_x=b1["cb"][0], b1cb_y=b1["cb"][1])
        uniq = list(dict.fromkeys(arms.values()))
        T = C.quad_rows(np.vstack([weights(*k) for k in uniq]), K).reshape(len(uniq), B_)
        Tb = dict(zip(uniq, T))
        for name, key in arms.items():
            eng, bx, by = key
            p = C.pvalue(T_obs, Tb[key])
            if eng == "perm" or name == "dwb20":
                row[f"p_{name}"] = p
                continue
            kap = 0.5 * (CM.dm_kappa(eng, bx, nx) + CM.dm_kappa(eng, by, ny))
            pk = C.pvalue(T_obs, kap * Tb[key])
            if name in ("dwb_ad", "rcbb_ad"):
                row[f"p_{name}"], row[f"p_{name}_nok"] = pk, p          # amended = c=3 + kappa on
            elif name.endswith("_c1"):
                row[f"p_{name}"], row[f"p_{name}_k"] = p, pk            # plain = c=1, kappa off
            else:
                row[f"p_{name}"] = pk                                   # B1: c=3, kappa on
        if primary:
            dg = C.gate1b_diagnostics(K, nx, ny, LOCKED, Kc=Kc)
            row["p_lrsat"] = CM.lr_pvalues(T_obs, nx, ny, dg)[0]
            row["p_ssn"] = C.sn_pvalue(C.sn_stat(K, nx, ny, st["cb"][0], st["cb"][1], ETA), sn)
            row.update(stat=T_obs, sigma=sigma, lambda_tr=dg["lambda_s2d"], pred_tr_floor_05=dg["pred_s2d_tr_05"],
                       bsb_x=st["sb"][0], bsb_y=st["sb"][1], bcb_x=st["cb"][0], bcb_y=st["cb"][1])
        rows.append(row)
    return rows


def shard(task):
    sn = S1.get_sn_sorted(task["sn_path"])
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        rows += replicate(task["cfg"], rep, task["phase"], sn, task["B"])
    return pd.DataFrame(rows)


# ======================================================================================
# 3. tasks, benchmark, runner
# ======================================================================================
def make_tasks(cfgs, R=R_DEFAULT, B_=B, core_shard=100, extra_shard=50):
    sn = f"{paths()['oracles']}/sn_pivot_cdf.npz"
    tasks = []
    for phase, size in (("core", core_shard), ("extra", extra_shard)):
        sel = [c for c in cfgs if phase == "core" or c["in_slice"]]
        for c in sorted(sel, key=lambda c: (c["nx"] + c["ny"], c["config_id"])):      # cheap cells first
            for sid, lo in enumerate(range(0, R, size)):
                tasks.append(dict(name=f"s3a_{phase}_c{c['config_id']:04d}_s{sid:03d}", cfg=c, config_id=c["config_id"],
                                  phase=phase, rep_lo=lo, rep_hi=min(R, lo + size), B=B_, sn_path=sn))
    return tasks


def _bench_task(args):
    cfg, phase, reps, sn_path = args
    sn = S1.get_sn_sorted(sn_path)
    replicate(cfg, 10_000, phase, sn)                       # warm-up
    t = time.perf_counter()
    for r in range(reps):
        replicate(cfg, 10_001 + r, phase, sn)
    return (time.perf_counter() - t) / reps


def _pool(n_workers):
    S1.limit_threads()
    return mp.get_context("spawn").Pool(n_workers, initializer=S1._init_worker)


def benchmark(n_workers=2, R=R_DEFAULT, reps={200: 8, 500: 4, 700: 3, 1000: 3}):
    """Time real replicates with all workers busy at once, then extrapolate over the whole grid."""
    cfgs = configs()
    sn = f"{paths()['oracles']}/sn_pivot_cdf.npz"
    proto = dict(config_id=9999, dgp="dgp1", d=5, rho_x=0.6, rho_y=0.6)
    cost = {}
    pool = _pool(n_workers)
    try:
        for phase, sizes in (("core", (200, 500, 700, 1000)), ("extra", (500, 1000))):
            for N in sizes:
                nx, ny = (200, 500) if N == 700 else (N // 2, N // 2)
                args = [(dict(proto, nx=nx, ny=ny), phase, reps[N], sn)] * n_workers
                cost[(phase, N)] = float(np.mean(pool.map(_bench_task, args, chunksize=1)))
                S1.log(f"bench {phase:5s} n=({nx},{ny}): {1000 * cost[(phase, N)]:.0f} ms per replicate per worker")
    finally:
        pool.terminate(); pool.join()
    tot = {"core": 0.0, "extra": 0.0}
    for t in make_tasks(cfgs, R):
        tot[t["phase"]] += (t["rep_hi"] - t["rep_lo"]) * cost[(t["phase"], t["cfg"]["nx"] + t["cfg"]["ny"])]
    h = {k: v / n_workers / 3600 for k, v in tot.items()}
    total = h["core"] + h["extra"]
    S1.log(f"REVISED ETA ({n_workers} workers, R={R}): core {h['core']:.1f} h + extra {h['extra']:.1f} h = {total:.1f} h "
           f"(plan for {0.9 * total:.1f}-{1.25 * total:.1f} h)")
    S1.jdump(dict(cost={f"{p}_{N}": v for (p, N), v in cost.items()}, hours=h, workers=n_workers),
             f"{paths()['ckpt']}/benchmark_stage3a.json")
    return cost


def _write_manifest(store, tasks, p):
    man = []
    for t in tasks:
        if os.path.exists(store.ds(t["name"])):
            m = json.load(open(store.ds(t["name"])))
            man.append(dict(name=t["name"], sha256=m["sha256"], rows=m["rows"]))
    S1.jdump(dict(created=S1.now(), n_shards=len(man), n_expected=len(tasks), rows_total=int(sum(m["rows"] for m in man)),
                  shards=man), f"{p['ckpt']}/manifest_stage3a.json")


def src_hashes():
    d = os.path.dirname(os.path.abspath(C.__file__))
    return {os.path.basename(f): S1.sha256_file(f)[:16] for f in sorted(glob.glob(f"{d}/*.py"))}


def preregister(p, cfgs, R, B_):
    grid = hashlib.sha256(json.dumps([cfgs, R, B_], sort_keys=True, default=str).encode()).hexdigest()
    f = f"{p['reports']}/stage3a_preregistration.json"
    if os.path.exists(f):
        old = json.load(open(f))
        if old["grid_sha256"] != grid:
            raise RuntimeError("Grid / R / B differ from the pre-registration already on Drive; shards must not be mixed.")
        changed = {k for k, v in src_hashes().items() if old["src"].get(k) != v}
        if changed:
            S1.log(f"WARNING: source files changed since pre-registration: {sorted(changed)}")
        return
    S1.jdump(dict(written=S1.now(), stage_id=STAGE_ID, master_seed=MASTER_SEED, R=R, B=B_, grid_sha256=grid, src=src_hashes(),
                  status="DWB-ad/RCBB-ad (c=3, kappa on) are POST-HOC amendments: Gate 2b failed its pre-registered rule.",
                  band=BAND, severe_above=SEVERE, primary=PRIMARY, core_kernels=CORE_K, extra_kernels=EXTRA_K), f)


def run(n_workers=2, R=R_DEFAULT, B_=B, cost=None, max_hours=None):
    """Resumable. Core (246 units) first, then extra/ablation. Interrupting the cell is safe."""
    p = paths(); cfgs = configs()
    preregister(p, cfgs, R, B_)
    tasks = make_tasks(cfgs, R, B_)
    store = S1.ShardStore(p["ckpt"], p["local"])
    if cost is None and os.path.exists(f"{p['ckpt']}/benchmark_stage3a.json"):
        j = json.load(open(f"{p['ckpt']}/benchmark_stage3a.json"))["cost"]
        cost = {(k.split("_")[0], int(k.split("_")[1])): v for k, v in j.items()}
    w = lambda t: (t["rep_hi"] - t["rep_lo"]) * (cost[(t["phase"], t["cfg"]["nx"] + t["cfg"]["ny"])] if cost else 1.0)
    S1.log(f"checking {len(tasks)} shards on Drive ...")
    pending = []
    for t in tasks:
        if store.verify_drive(t["name"]):
            continue
        if store.verify_local(t["name"]):
            store.commit(t["name"]); continue
        pending.append(t)
    S1.log(f"{len(tasks) - len(pending)} verified, {len(pending)} to compute")
    by_name = {t["name"]: t for t in pending}
    total, done, t0, last, k = sum(w(t) for t in pending), 0.0, time.time(), 0.0, 0
    if not pending:
        _write_manifest(store, tasks, p); return True
    pool = _pool(n_workers)
    try:
        args = [("stage3a:shard", t, store.local_dir, store.drive_dir) for t in pending]
        for meta in pool.imap_unordered(S1._call_worker, args):
            store.commit(meta["name"])
            done += w(by_name[meta["name"]]); k += 1
            el = time.time() - t0
            if el - last > 120 or k == len(pending) or k <= n_workers:
                last = el
                S1.log(f"{k}/{len(pending)} shards | {100 * done / total:.1f}% of work | elapsed {el / 3600:.2f} h | "
                       f"ETA {el * (total - done) / done / 3600:.2f} h | now: {by_name[meta['name']]['phase']}")
                _write_manifest(store, tasks, p)
            if max_hours and el > max_hours * 3600:
                S1.log("max_hours reached: stopping cleanly; rerun this cell to resume")
                break
        complete = k == len(pending)
    except KeyboardInterrupt:
        S1.log("interrupted: committed shards are safe on Drive; run finalize() for a partial report")
        complete = False
    finally:
        pool.terminate(); pool.join()
        _write_manifest(store, tasks, p)
    return complete


# ======================================================================================
# 4. checks
# ======================================================================================
def unit_checks():
    out = []

    def chk(name, ok, detail=""):
        out.append(dict(test=name, passed=bool(ok), detail=str(detail)))
        S1.log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    cfgs = configs(); sl = [c for c in cfgs if c["in_slice"]]
    units = len(cfgs) * len(CORE_K) + len(sl) * len(EXTRA_K)
    chk("U1 grid: 123 configs, 18 slice, 300 units", (len(cfgs), len(sl), units) == (123, 18, 300), (len(cfgs), len(sl), units))
    sn = S1.get_sn_sorted(f"{paths()['oracles']}/sn_pivot_cdf.npz")
    cfg = dict(config_id=9001, dgp="dgp1", d=3, nx=250, ny=250, rho_x=0.6, rho_y=0.6)
    X, Y = null_data(cfg, 0)
    D = C.pairwise_dist(X, Y); sig = C.median_bandwidth(D)
    K = C.kernel_matrix(D, "gaussian", sig); Kc = C.block_center(K, 250)
    bm = CM.make_bmap(BS.rkhs_selectors(Kc, 250, 250), BS.coord_selectors(X, Y), 250)
    st, b1 = steelman_lengths(X, Y), b1_lengths(Kc, 250, 250)
    chk("U2 per-sample block lengths equal CM.make_bmap when nx == ny", st == bm[("st", "pw")] and b1 == bm[("b1", "pw")], st)
    rows = replicate(cfg, 0, "core", sn)
    dg = C.gate1b_diagnostics(K, 250, 250, LOCKED, Kc=Kc)
    rng = {s: C.make_rng(MASTER_SEED, STAGE_ID, 9001, 0, s) for s in ("perm", "dwb", "rcbb", "rsb")}
    ref = CM.calibrate_g2b(K, 250, 250, rng, dg, bm, sn)[0]
    r0 = rows[0]
    chk("U3 p_ssn / p_lrsat / p_perm identical to the Gate 2b engine",
        r0["p_ssn"] == ref["p_ssn_st_e35"] and r0["p_lrsat"] == ref["p_lrsat"] and r0["p_perm"] == ref["p_perm"],
        (r0["p_ssn"], r0["p_lrsat"], r0["p_perm"]))
    lx, ly = [CM.inflate_b(b, C_INFL, 250) for b in st["sb"]]
    W = C.dwb_weights(C.make_rng(MASTER_SEED, STAGE_ID, 9001, 0, "dwb"), 250, 250, B, lx, ly)
    kap = 0.5 * (CM.dm_kappa("dwb", lx, 250) + CM.dm_kappa("dwb", ly, 250))
    alone = C.pvalue(C.mmd2_biased(K, 250), kap * C.quad_rows(W, K))
    chk("U4 stacked resampling equals one-arm-at-a-time DWB-ad", r0["p_dwb_ad"] == alone, (r0["p_dwb_ad"], alone))
    chk("U5 replicate is deterministic", replicate(cfg, 0, "core", sn) == rows)
    u = dict(config_id=9002, dgp="dgp1", d=2, nx=200, ny=500, rho_x=0.6, rho_y=0.6)
    ex = replicate(u, 0, "extra", sn)
    pv = [v for r in ex for k, v in r.items() if k.startswith("p_")]
    chk("U6 unequal-n extra phase: all p-values finite in (0,1]", all(0 < v <= 1 for v in pv), f"{len(pv)} p-values")
    V = var_full_path(100000, 5, 0.5, 0.15, np.random.default_rng(1))
    chk("U7 non-diagonal VAR(1) has unit marginal variance", np.all(np.abs(V.var(0) - 1) < 0.05), np.round(V.var(0), 3))
    S1.jdump(dict(written=S1.now(), checks=out), f"{paths()['reports']}/stage3a_unit_checks.json")
    if not all(o["passed"] for o in out):
        raise AssertionError("unit checks failed -- do not launch")
    return out


# ======================================================================================
# 5. aggregation
# ======================================================================================
def load():
    p = paths(); cfgs = configs()
    pre = f"{p['reports']}/stage3a_preregistration.json"
    R = json.load(open(pre))["R"] if os.path.exists(pre) else R_DEFAULT
    tasks = make_tasks(cfgs, R)
    store = S1.ShardStore(p["ckpt"], p["local"])
    core, extra, bad = [], [], 0
    for t in tasks:
        if store.verify_drive(t["name"]):
            (core if t["phase"] == "core" else extra).append(store.read(t["name"]))
        elif os.path.exists(store.dp(t["name"])):
            bad += 1
    n_ver = len(core) + len(extra)
    core = pd.concat(core, ignore_index=True) if core else pd.DataFrame()
    extra = pd.concat(extra, ignore_index=True) if extra else pd.DataFrame()
    keys = ["config_id", "rep_id", "kernel"]
    if len(extra):
        abl_cols = [c for c in extra.columns if c.startswith("p_abl") or c.startswith("b1")]
        prim = extra[extra.kernel.isin(EXTRA_K)].drop(columns=abl_cols)
        df = pd.concat([core, prim], ignore_index=True)
        df = df.merge(extra[keys + abl_cols], on=keys, how="left")
    else:
        df = core
    if not len(df):
        raise RuntimeError("no verified shards yet")
    info = dict(n_tasks=len(tasks), verified=n_ver, R=R, corrupt=bad, rows=len(df),
                dup=int(df.duplicated(keys).sum()))
    return df, cfgs, info


def band_class(x):
    return 0 if x < BAND[0] else 1 if x <= BAND[1] else 2 if x <= SEVERE else 3


def summarise(df, cfgs, min_R=100):
    cmap = {c["config_id"]: c for c in cfgs}
    rows = []
    pcols = [c for c in df.columns if c.startswith("p_")]
    for (cid, kern), g in df.groupby(["config_id", "kernel"]):
        if len(g) < min_R:
            continue
        c = cmap[cid]
        nh = 2 * c["nx"] * c["ny"] / (c["nx"] + c["ny"])
        lam = float(g.lambda_tr.median())
        base = dict(config_id=cid, kernel=kern, block=c["block"], label=c["label"], d=c["d"], nx=c["nx"], ny=c["ny"],
                    rho_x=c.get("rho_x"), rho_y=c.get("rho_y"), nu=c.get("nu"), R=len(g), in_slice=c["in_slice"],
                    seen_in_stage2=c["seen_in_stage2"], seen_in_stage1=c["seen_in_stage1"], theory=theory_tag(c, kern),
                    lambda_tr=lam, n_eff=nh / lam, pred_tr_floor=float(g.pred_tr_floor_05.mean()),
                    b_sb_med=float(np.median(np.r_[g.bsb_x, g.bsb_y])), frac_b_gt1=float(np.mean(np.r_[g.bsb_x, g.bsb_y] > 1)))
        for col in pcols:
            v = g[col].dropna()
            if not len(v):
                continue
            m = col[2:]
            base[m] = float(np.mean(v <= 0.05))
            base[m + "_01"], base[m + "_10"] = float(np.mean(v <= 0.01)), float(np.mean(v <= 0.10))
        rows.append(base)
    return pd.DataFrame(rows).sort_values(["config_id", "kernel"]).reset_index(drop=True)


# ======================================================================================
# 6. figures
# ======================================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(plt, fig, p, name):
    fig.savefig(f"{p['figs']}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{p['figs']}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


BLOCK_MARK = {"DGP1 AR": "o", "VAR full": "P", "DGP2 unequal-dep": "s", "DGP3 GARCH": "^", "DGP4 heavy": "D",
              "DGP4 anchor": "d", "DGP5 EEG": "*", "Unequal-n": "v"}


def _sqrt_axis(ax, ticks=(0, .025, .05, .075, .1, .2, .4, .6, .8, 1)):
    ax.set_yscale("function", functions=(lambda y: np.sqrt(np.clip(y, 0, None)), lambda s: np.square(s)))
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])


def fig1_collapse(sz, p):
    plt = _plt()
    from matplotlib.ticker import NullFormatter
    s = sz[sz.kernel.isin(CORE_K)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    for ax, m in zip(axs.ravel(), PRIMARY):
        ax.axhspan(*BAND, color="green", alpha=.12); ax.axhline(.05, c="k", lw=.6, ls=":")
        for blk, mk in BLOCK_MARK.items():
            for kern, fill in zip(CORE_K, (True, False)):
                g = s[(s.block == blk) & (s.kernel == kern)]
                if len(g):
                    col = plt.cm.tab10(list(BLOCK_MARK).index(blk))
                    ax.scatter(g.n_eff, g[m], marker=mk, s=28, edgecolors=col, facecolors=col if fill else "none",
                               linewidths=.9, label=blk if fill else None)
        ax.set_xscale("log"); ax.set_ylim(0, 1); _sqrt_axis(ax); ax.set_title(MLAB[m])
        ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000) if .8 * s.n_eff.min() <= t <= 1.25 * s.n_eff.max()]
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.xaxis.set_minor_formatter(NullFormatter())
    for ax in axs[1]:
        ax.set_xlabel(r"$n_{\rm eff}=n/\widehat\Lambda_{\rm tr}$ (median per cell)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"empirical size at $\alpha=0.05$ (sqrt scale)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Size vs effective sample size. Filled: Gaussian; open: energy q=1. Green: Bradley band")
    fig.tight_layout(); _save(plt, fig, p, "fig1_collapse_plot_neff")


def fig2_atlas(sz, cfgs, p):
    plt = _plt()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle, Patch
    cols = ["#9ecae1", "#a1d99b", "#fdae6b", "#de2d26"]
    ids = [c["config_id"] for c in cfgs]
    lab = [f"{c['label']}{'' if c['seen_in_stage2'] == 'seen_in_stage2' else ' †'}" for c in cfgs]
    fig, axs = plt.subplots(1, 2, figsize=(15, 24), sharey=True)
    for ax, kern in zip(axs, CORE_K):
        g = sz[sz.kernel == kern].set_index("config_id").reindex(ids)
        M = g[list(PRIMARY)].to_numpy(float)
        cat = np.full(M.shape, np.nan)
        ok = np.isfinite(M)
        cat[ok] = [band_class(v) for v in M[ok]]
        ax.imshow(np.ma.masked_invalid(cat), cmap=ListedColormap(cols), vmin=0, vmax=3, aspect="auto", interpolation="none")
        R = g.R.to_numpy(float)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not ok[i, j]:
                    continue
                half = 1.96 * math.sqrt(max(M[i, j] * (1 - M[i, j]), 1e-12) / R[i])
                if any(abs(M[i, j] - e) < half for e in (*BAND, SEVERE)):
                    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="////", lw=0, edgecolor="#444"))
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=4.2)
        ax.set_xticks(range(len(PRIMARY))); ax.set_xticklabels([MLAB[m] for m in PRIMARY], rotation=45, fontsize=8)
        ax.set_yticks(range(len(ids))); ax.set_yticklabels(lab, fontsize=4.8)
        ax.set_title(kern)
    axs[1].legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, ("conservative <.025", "in band", ".075-.10", "severe >.10"))]
                  + [Patch(fill=False, hatch="////", label="95% MC interval crosses a class edge")],
                  loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle("Failure atlas: size at alpha=0.05 († = config not used in Stage 2)", y=.89)
    _save(plt, fig, p, "fig2_failure_atlas_heatmap")


def fig3_ecdf(df, cfgs, p):
    plt = _plt()
    want = [("iid d=5 n=250", "AR rho=+0.00 d=5 n=250"), ("AR 0.6 d=5 n=250", "AR rho=+0.60 d=5 n=250"),
            ("DGP2 (.2,.85) d=5 n=250", "DGP2 (+0.20,+0.85) d=5 n=250"), ("GARCH d=1 n=500", "GARCH(0.15,0.80) d=1 indep-vol n=500"),
            ("EEG d=19 n=500", "EEG d=19 n=500")]
    lab = {c["label"]: c["config_id"] for c in cfgs}
    fig, axs = plt.subplots(4, 5, figsize=(19, 15))
    for row, (kern, lim) in enumerate(((CORE_K[0], 1.0), (CORE_K[1], 1.0), (CORE_K[0], 0.2), (CORE_K[1], 0.2))):
        for j, (title, key) in enumerate(want):
            ax = axs[row, j]
            g = df[(df.config_id == lab[key]) & (df.kernel == kern)]
            x = np.linspace(0, lim, 401)
            if len(g):
                band = 1.358 / math.sqrt(len(g))
                ax.fill_between(x, np.clip(x - band, 0, 1), np.clip(x + band, 0, 1), color="grey", alpha=.25)
                for m in PRIMARY:
                    v = np.sort(g[f"p_{m}"].dropna().to_numpy())
                    ax.plot(x, np.searchsorted(v, x, side="right") / max(len(v), 1), c=MCOL[m], lw=1.1, label=MLAB[m])
            ax.plot(x, x, "k:", lw=.7); ax.set_xlim(0, lim); ax.set_ylim(0, lim if lim == 1 else 0.4)
            ax.axvline(.05, c="grey", lw=.5); ax.set_title(f"{title} | {kern}" + (" (zoom)" if lim < 1 else ""), fontsize=9)
    axs[0, 0].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("p")
    for ax in axs[:, 0]:
        ax.set_ylabel("ECDF of null p-values")
    fig.suptitle("Null p-value uniformity (grey: 95% Kolmogorov band)")
    fig.tight_layout(); _save(plt, fig, p, "fig3_pvalue_ecdf_qq")


def fig4_heavy(sz, p):
    plt = _plt()
    s = sz[sz.block.isin(["DGP4 heavy", "DGP4 anchor"]) & (sz.nx == 250)]
    nus = [2.5, 3.0, 5.0, INF]
    style = {"gaussian": ("-", "#1f77b4"), "laplacian": ("-", "#2ca02c"), "energy_q0.5": ("--", "#ff7f0e"),
             "energy_q1.0": ("--", "#d62728"), "energy_q1.5": ("--", "#9467bd")}
    combos = [(0.5, 1), (0.8, 1), (0.5, 5), (0.8, 5)]
    fig, axs = plt.subplots(4, 6, figsize=(20, 12), sharey=True)
    for i, (rho, d) in enumerate(combos):
        for j, m in enumerate(PRIMARY):
            ax = axs[i, j]
            ax.axhspan(*BAND, color="green", alpha=.12)
            ax.axvline(1, c="#9467bd", lw=1, ls=":")          # position of nu = 3 = 2q for q = 1.5
            for kern, (ls, col) in style.items():
                g = s[(s.kernel == kern) & (s.rho_x == rho) & (s.d == d)]
                y = [g[g.nu == nu][m].iloc[0] if (g.nu == nu).any() else np.nan for nu in nus]
                ax.plot(range(4), y, ls, c=col, marker="o", ms=3.5, label=kern)
                for k, nu in enumerate(nus):
                    if kern == "energy_q1.5" and nu <= 3 and np.isfinite(y[k]):
                        ax.plot(k, y[k], "kx", ms=9)
            ax.set_xticks(range(4)); ax.set_xticklabels(["2.5", "3", "5", "∞"]); ax.set_ylim(0, 1)
            _sqrt_axis(ax, (0, .025, .075, .2, .4, .7, 1))
            if i == 0:
                ax.set_title(MLAB[m])
            if j == 0:
                ax.set_ylabel(f"rho={rho}, d={d}\nsize")
            if i == 3:
                ax.set_xlabel(r"$\nu$")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Heavy tails, n=250. Black x: energy q=1.5 with 2q ≥ ν (outside theory); dotted line: ν = 3 = 2q")
    fig.tight_layout(); _save(plt, fig, p, "fig4_heavy_tail_breakdown")


# ======================================================================================
# 7. report
# ======================================================================================
def _md(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def _f(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.3f}" if BAND[0] <= x <= BAND[1] else f"**{x:.3f}**"


def _score(s):
    out = []
    for m in PRIMARY:
        x = s[m].dropna().to_numpy()
        if len(x):
            out.append([MLAB[m], f"{int(((x >= BAND[0]) & (x <= BAND[1])).sum())}/{len(x)}", int((x < BAND[0]).sum()),
                        int((x > SEVERE).sum()), f"{math.sqrt(np.mean((x - .05) ** 2)):.4f}", f"{x.max():.3f}"])
    return _md(out, ["method", "in band", "conservative", ">.10", "RMSE", "max"])


def build_report(df, cfgs, sz, info, p):
    from scipy.stats import spearmanr, binomtest
    L = []; A = L.append
    A("# Stage 3A report (send_to_claude_3a.md)\n")
    A(f"Generated {S1.now()} | seed {MASTER_SEED} | stage_id={STAGE_ID} | B={B} | band [0.025, 0.075] (bold = outside) | MCSE at .05, R=1000: 0.0069")
    A("DWB-ad / RCBB-ad are **post-hoc amendments** (Gate 2b failed its pre-registered rule); Stage 3A uses fresh seeds.\n")
    pf = S1.platform_info()
    A("## 1. Run and integrity")
    A(f"- Python {pf['python']} | numpy {pf['numpy']} | scipy {pf['scipy']} | {pf['cpu_model']} x{pf['cpu_count']}")
    n_full = int((sz.R >= info["R"]).sum())
    A(f"- Shards verified {info['verified']}/{info['n_tasks']} (corrupt {info['corrupt']}); rows {info['rows']:,}; duplicate keys {info['dup']}")
    A(f"- Units complete at R={info['R']}: {n_full}/300" + ("" if n_full == 300 else "  **(PARTIAL REPORT)**"))
    prim = [f"p_{m}" for m in PRIMARY]
    A(f"- NaN in the 6 primary p-value columns: {int(df[prim].isna().sum().sum())} ({ {c: int(df[c].isna().sum()) for c in prim if df[c].isna().any()} })")
    uc = f"{p['reports']}/stage3a_unit_checks.json"
    if os.path.exists(uc):
        A("- Unit checks: " + "; ".join(f"{c['test'].split()[0]}={'PASS' if c['passed'] else 'FAIL'}" for c in json.load(open(uc))["checks"]))

    core = sz[sz.kernel.isin(CORE_K)]
    A("\n## 2. Scorecard, core units (2 kernels)\n### All core units\n" + _score(core))
    for blk in BLOCK_MARK:
        g = core[core.block == blk]
        if len(g):
            A(f"\n### {blk} ({len(g)} units)\n" + _score(g))
    A("\n## 3. Out-of-sample separation (core units)")
    for col in ("seen_in_stage2", "seen_in_stage1"):
        for val, g in core.groupby(col):
            A(f"\n### {val} ({len(g)} units; block mix {g.block.value_counts().to_dict()})\n" + _score(g))
    A("\nSeen/unseen groups differ in difficulty (block mix above), so compare methods within a group, not groups with each other.")

    A("\n## 4. GARCH: n = 100 / 250 / 500 (mean over core GARCH units)")
    g = core[core.block == "DGP3 GARCH"]
    A(_md([[MLAB[m]] + [_f(g[g.nx == n][m].mean()) for n in (100, 250, 500)] for m in PRIMARY], ["method", "100", "250", "500"]))

    A("\n## 5. Unequal n")
    u = core[core.block == "Unequal-n"]
    sym, asym = [], []
    a = u[u.nx == 200]
    for _, r in a.iterrows():
        o = u[(u.nx == 500) & (u.kernel == r.kernel) & (u.rho_x == r.rho_x) & (u.rho_y == r.rho_y) & (u.d == r.d)]
        if not len(o):
            continue
        o = o.iloc[0]
        for m in PRIMARY:
            if r.rho_x == r.rho_y:
                pb = (r[m] + o[m]) / 2
                se = math.sqrt(max(pb * (1 - pb), 1e-12) * (1 / r.R + 1 / o.R))
                sym.append((m, (r[m] - o[m]) / se))
        if r.rho_x != r.rho_y:
            asym.append([f"({r.rho_x},{r.rho_y}) {r.kernel}"] + [f"{_f(r[m])} / {_f(o[m])}" for m in PRIMARY])
    if sym:
        A("DGP1 (both orderings have the same law, so this is a Monte Carlo sanity check):")
        A(_md([[MLAB[m], f"{max(abs(z) for k, z in sym if k == m):.2f}", sum(abs(z) > 1.96 for k, z in sym if k == m), sum(k == m for k, z in sym)]
               for m in PRIMARY], ["method", "max |z|", "# |z|>1.96", "pairs"]))
    if asym:
        A("\nDGP2: size at (200,500) / (500,200). Orderings differ by design (which dependence gets the small sample).")
        A(_md(asym, ["(rho_x,rho_y) kernel"] + [MLAB[m] for m in PRIMARY]))

    A("\n## 6. Ablation on the 18-config slice (mean size, in-band count, RMSE over slice units)")
    s = sz[sz.in_slice & sz.get("abl_dwb_c1", pd.Series(np.nan, index=sz.index)).notna()]
    if len(s):
        rows = []
        for eng, E in (("dwb", "DWB"), ("rcbb", "RCBB")):
            for col, nm in ((f"abl_{eng}_c1", "plain: steelman c=1, kappa off"), (f"abl_{eng}_c1_k", "steelman c=1, kappa on"),
                            (f"{eng}_ad_nok", "steelman c=3, kappa off"), (f"{eng}_ad", "AMENDED: steelman c=3, kappa on"),
                            (f"abl_{eng}_b1", "B1 c=3, kappa on")):
                for sub, g in (("non-GARCH", s[s.block != "DGP3 GARCH"]), ("GARCH", s[s.block == "DGP3 GARCH"])):
                    x = g[col].dropna().to_numpy()
                    if len(x):
                        rows.append([E, nm, sub, _f(x.mean()), f"{int(((x >= BAND[0]) & (x <= BAND[1])).sum())}/{len(x)}",
                                     f"{math.sqrt(np.mean((x - .05) ** 2)):.4f}"])
        A(_md(rows, ["engine", "arm", "subset", "mean size", "in band", "RMSE"]))
        A("\nH2 paired check (same data): steelman minus B1, both c=3 kappa on; count of units where each is closer to .05.")
        A(_md([[E, int((abs(s[f"{e}_ad"] - .05) < abs(s[f"abl_{e}_b1"] - .05)).sum()), int((abs(s[f"{e}_ad"] - .05) > abs(s[f"abl_{e}_b1"] - .05)).sum()),
                f"{(s[f'{e}_ad'] - s[f'abl_{e}_b1']).mean():+.4f}"] for e, E in (("dwb", "DWB"), ("rcbb", "RCBB"))],
              ["engine", "steelman closer", "B1 closer", "mean size difference"]))
    else:
        A("_extra phase not run yet_")

    A("\n## 7. Heavy tails (n=250, rho=0.5, d=1)")
    h = sz[sz.block.isin(["DGP4 heavy", "DGP4 anchor"]) & (sz.nx == 250)]
    s1 = h[(h.rho_x == 0.5) & (h.d == 1)]
    A("Balanced comparison across all 5 kernels at rho=0.5, d=1 (slice cells). † outside theory (2q >= nu); ~ borderline, infinite kurtosis.")
    rows = []
    for kern in ALL_K:
        for nu in (2.5, 3.0, 5.0, INF):
            g = s1[(s1.kernel == kern) & (s1.nu == nu)]
            if len(g):
                tag = {"outside_theory": " †", "borderline_infinite_kurtosis": " ~"}.get(g.theory.iloc[0], "")
                rows.append([kern, f"{nu:g}{tag}"] + [_f(g[m].iloc[0]) for m in PRIMARY])
    A(_md(rows, ["kernel", "nu"] + [MLAB[m] for m in PRIMARY]))

    A("\n## 8. Collapse diagnostics (core units)")
    A(_md([[MLAB[m], f"{spearmanr(np.log(core.n_eff), core[m]).correlation:.3f}" if len(core) > 3 else "-",
            f"{spearmanr(core.lambda_tr, core[m]).correlation:.3f}" if len(core) > 3 else "-"] for m in PRIMARY],
          ["method", "Spearman(size, log n_eff)", "Spearman(size, Lambda)"]))
    d = (core.pred_tr_floor - core.perm)
    A(f"- tr_floor predicted vs observed permutation size: RMSE {math.sqrt(np.mean(d ** 2)):.4f}, Spearman "
      f"{spearmanr(core.pred_tr_floor, core.perm).correlation:.3f}, false-safe (pred <=.06, observed >.10): "
      f"{int(((core.pred_tr_floor <= .06) & (core.perm > .10)).sum())}")

    A("\n## 9. Automatic anomaly list")
    an = []
    for _, r in sz.iterrows():
        where = f"c{int(r.config_id)} {r.label} [{r.kernel}]"
        iid = r.rho_x == 0 and r.rho_y == 0 and r.block in ("DGP1 AR", "Unequal-n")
        for m in PRIMARY:
            x = r[m]
            if iid and abs(x - .05) > 3 * math.sqrt(.05 * .95 / r.R):
                an.append((abs(x - .05) + 1, f"{where}: {MLAB[m]} = {x:.3f} at iid (>3 MCSE from .05)"))
            elif m == "ssn" and r.block != "DGP3 GARCH" and x > SEVERE:
                an.append((x + .5, f"{where}: 2S-SS-SN = {x:.3f} outside GARCH"))
            elif m in ("dwb_ad", "rcbb_ad") and r.block != "DGP3 GARCH" and x > .15:
                an.append((x, f"{where}: {MLAB[m]} = {x:.3f} (Lambda {r.lambda_tr:.1f})"))
            elif m != "perm" and x < .01:
                an.append((.05 - x, f"{where}: {MLAB[m]} = {x:.3f} strongly conservative"))
    for _, t in sorted(an, reverse=True)[:40]:
        A(f"- {t}")
    A(f"- ({len(an)} flags in total; top {min(len(an), 40)} shown)")

    A("\n## 10. Files (full precision)\n- `checkpoints/stage_3a/summary_stage3a_cells.csv` (sizes at .01/.05/.10, all arms, tags)\n"
      "- `checkpoints/stage_3a/replicates_stage3a.parquet` (per-replicate p-values; keys config_id, rep_id, kernel)\n"
      "- `checkpoints/stage_3a/configs_stage3a.csv`, `manifest_stage3a.json`\n- `figures/stage_3a/fig1..fig4` (.png 300 DPI + .pdf)")

    A("\n## 11. Size table (order: Perm, DWB-20, DWB-ad, RCBB-ad, SN, LR-Sat; u = unseen in Stage 2; Lam = median)")
    body = "\n".join(L)
    head = "| c | kern | Lam | " + " | ".join(MLAB[m] for m in PRIMARY) + " |\n|---|---|---|" + "---|" * 6 + "\n"
    KS = {"gaussian": "G", "laplacian": "L", "energy_q0.5": "E.5", "energy_q1.0": "E1", "energy_q1.5": "E1.5"}
    body += "\n" + head
    names = {int(r.config_id): r.label for _, r in sz.iterrows()}
    budget, shown = 54_000 - len(body.encode()), 0
    lines = []
    for _, r in sz.sort_values(["config_id", "kernel"]).iterrows():
        ln = (f"| {int(r.config_id)}{'u' if r.seen_in_stage2.startswith('unseen') else ''} | {KS[r.kernel]} | {r.lambda_tr:.1f} | "
              + " | ".join(_f(r[m]) for m in PRIMARY) + " |\n")
        key = "" if lines and lines[-1][0] == r.config_id else f"c{int(r.config_id)}={names[int(r.config_id)]}; "
        if budget - len(ln) - len(key.encode()) < 0:
            break
        budget -= len(ln) + len(key.encode()); lines.append((r.config_id, ln, key)); shown += 1
    body += "".join(x[1] for x in lines) + "\nConfig key: " + "".join(x[2] for x in lines)
    if shown < len(sz):
        body += f"\n\n_{len(sz) - shown} of {len(sz)} rows omitted for size; see summary_stage3a_cells.csv._"
    return body


def finalize(min_R=100):
    """Safe to run at any point: uses every verified shard."""
    p = paths()
    df, cfgs, info = load()
    df.to_parquet(f"{p['ckpt']}/replicates_stage3a.parquet", index=False)
    pd.DataFrame(cfgs).to_csv(f"{p['ckpt']}/configs_stage3a.csv", index=False)
    sz = summarise(df, cfgs, min_R)
    sz.to_csv(f"{p['ckpt']}/summary_stage3a_cells.csv", index=False)
    for fn, args in ((fig1_collapse, (sz, p)), (fig2_atlas, (sz, cfgs, p)), (fig3_ecdf, (df, cfgs, p)), (fig4_heavy, (sz, p))):
        try:
            fn(*args); S1.log(f"{fn.__name__} saved")
        except Exception:
            S1.log(f"{fn.__name__} FAILED:\n{traceback.format_exc()}")
    txt = build_report(df, cfgs, sz, info, p)
    out = f"{p['reports']}/send_to_claude_3a.md"
    open(out, "w").write(txt)
    S1.log(f"report: {out} ({len(txt.encode()) / 1024:.1f} KB)")
    return out
