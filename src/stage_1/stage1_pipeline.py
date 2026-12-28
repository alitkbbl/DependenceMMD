"""
stage1_pipeline.py -- Stage 1 driver: infrastructure, Part 1A (oracles, unit tests, micro-benchmark),
Part 1B (Gate-1 pilot + engine sanity sweep), Part 1C (figures), Part 1D (send_to_claude.md).
All heavy work is shard-based, local-first, resumable and deterministic (SeedSequence spawn keys).
"""
import os, sys, json, time, math, hashlib, shutil, platform, datetime, itertools, traceback, gc
import multiprocessing as mp
import numpy as np
import pandas as pd

import core_mmd_energy as C
import dgps as G

ROOT = os.environ.get("MMD_ROOT", "/content/drive/MyDrive/MMD_Energy_Research")
LOCAL_TMP = os.environ.get("MMD_LOCAL_TMP", "/content/tmp_shards")
MASTER_SEED = 20261220
STAGE_ID = 1
PSD_STRETCH = 4.0           # Parzen truncation = PSD_STRETCH * M,  M = 2 m_hat (Politis-White)
SPEC_M, SPEC_R = 8000, 80   # MC draws / retained eigenvalues for the spectral arm
ARMS = ("tr", "satft", "satpsd", "spec")
ARM_NAME = {"tr": "lambda_tr_implied", "satft": "lambda_sat_flattop", "satpsd": "lambda_sat_psd", "spec": "lambda_spec",
            "satpsdfl": "SUPP lambda_sat_psd + M-floor (not gated)"}
ARMS_ALL = ARMS + ("satpsdfl",)
BRADLEY = (0.025, 0.075)


def P(root=None):
    r = root or ROOT
    d = dict(root=r, src=f"{r}/src", oracles=f"{r}/oracles", ckpt=f"{r}/checkpoints/stage_1",
             figs=f"{r}/figures/stage_1", reports=f"{r}/reports/stage_1")
    for k, v in d.items():
        if k != "root":
            os.makedirs(v, exist_ok=True)
    return d


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def limit_threads():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except Exception:
        return None


def _init_worker():
    limit_threads()


# ======================================================================================
# 1. configs
# ======================================================================================
def pilot_configs(nx=250, ny=250):
    cfgs, cid = [], 0
    for d in (1, 5, 20):
        for rho in (0.0, 0.3, 0.6, 0.85, -0.5):
            cfgs.append(dict(config_id=cid, dgp="dgp1", d=d, nx=nx, ny=ny, rho_x=rho, rho_y=rho,
                             label=f"DGP1 rho={rho:+.2f} d={d}"))
            cid += 1
    for d in (1, 5):
        for rx, ry in ((0.0, 0.7), (0.2, 0.85), (-0.5, 0.7)):
            cfgs.append(dict(config_id=cid, dgp="dgp2", d=d, nx=nx, ny=ny, rho_x=rx, rho_y=ry,
                             label=f"DGP2 ({rx:+.1f},{ry:+.2f}) d={d}"))
            cid += 1
    return cfgs


# ======================================================================================
# 2. shard store + sharded runner (local-first, sha256 sidecars, resume, simulated kill)
# ======================================================================================
class SimulatedKill(Exception):
    pass


class ShardStore:
    def __init__(self, drive_dir, local_dir):
        self.drive_dir, self.local_dir = drive_dir, local_dir
        os.makedirs(drive_dir, exist_ok=True)
        os.makedirs(local_dir, exist_ok=True)

    def lp(self, name): return os.path.join(self.local_dir, name + ".parquet")
    def ls(self, name): return os.path.join(self.local_dir, name + ".json")
    def dp(self, name): return os.path.join(self.drive_dir, name + ".parquet")
    def ds(self, name): return os.path.join(self.drive_dir, name + ".json")

    def verify_drive(self, name):
        if not (os.path.exists(self.dp(name)) and os.path.exists(self.ds(name))):
            return False
        try:
            meta = json.load(open(self.ds(name)))
            return sha256_file(self.dp(name)) == meta["sha256"]
        except Exception:
            return False

    def verify_local(self, name):
        if not (os.path.exists(self.lp(name)) and os.path.exists(self.ls(name))):
            return False
        try:
            meta = json.load(open(self.ls(name)))
            return sha256_file(self.lp(name)) == meta["sha256"]
        except Exception:
            return False

    def commit(self, name):
        """local -> Drive: copy to .tmp, verify sha256, rename, write sidecar LAST (sidecar == shard complete)."""
        meta = json.load(open(self.ls(name)))
        tmp = self.dp(name) + ".tmp"
        shutil.copyfile(self.lp(name), tmp)
        if sha256_file(tmp) != meta["sha256"]:
            os.remove(tmp)
            raise IOError(f"Drive copy sha mismatch for {name}")
        os.replace(tmp, self.dp(name))
        jdump(meta, self.ds(name))
        return meta

    def read(self, name):
        return pd.read_parquet(self.dp(name))


def write_shard_local(store, name, df, extra=None):
    tmp = store.lp(name) + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, store.lp(name))
    meta = dict(name=name, sha256=sha256_file(store.lp(name)), rows=int(len(df)), created=now())
    if extra:
        meta.update(extra)
    jdump(meta, store.ls(name))
    return meta


def _call_worker(args):
    fn_name, task, local_dir, drive_dir = args
    if ":" in fn_name:                      # "module:function" -> worker lives in another module (e.g. stage2a:s2a_shard)
        import importlib
        mod, fn_ = fn_name.split(":")
        fn = getattr(importlib.import_module(mod), fn_)
    else:
        fn = globals()[fn_name]
    t0 = time.perf_counter()
    df = fn(task)
    store = ShardStore(drive_dir, local_dir)
    meta = write_shard_local(store, task["name"], df, dict(runtime_s=time.perf_counter() - t0,
                                                            config_id=task.get("config_id")))
    return meta


def run_sharded(store, tasks, fn_name, n_workers=2, stop_after=None, tag=""):
    """Run every task whose shard is not yet verified on Drive. Returns stats dict."""
    t_start = time.time()
    stats = dict(total=len(tasks), skipped_ok=0, synced_local=0, corrupt_recompute=0, computed=0)
    pending = []
    for t in tasks:
        nm = t["name"]
        if store.verify_drive(nm):
            stats["skipped_ok"] += 1
        elif store.verify_local(nm):
            store.commit(nm); stats["synced_local"] += 1
        else:
            if os.path.exists(store.dp(nm)):
                stats["corrupt_recompute"] += 1
            pending.append(t)
    log(f"[{tag}] {stats['total']} shards: {stats['skipped_ok']} verified on Drive, {stats['synced_local']} synced from local, "
        f"{len(pending)} to compute ({stats['corrupt_recompute']} were corrupt).")
    if not pending:
        return stats
    done_new, cum = 0, 0.0
    args = [(fn_name, t, store.local_dir, store.drive_dir) for t in pending]

    def handle(meta):
        nonlocal done_new, cum
        store.commit(meta["name"])
        done_new += 1; stats["computed"] += 1; cum += meta.get("runtime_s", 0.0)
        el = time.time() - t_start
        rate = done_new / el
        eta = (len(pending) - done_new) / rate if rate > 0 else float("nan")
        if done_new % max(1, len(pending) // 40) == 0 or done_new == len(pending):
            log(f"[{tag}] {done_new}/{len(pending)} shards | elapsed {el/60:.1f} min | ETA {eta/60:.1f} min "
                f"| worker-time/shard {cum/done_new:.1f}s")
        if stop_after is not None and done_new >= stop_after:
            raise SimulatedKill(f"simulated interruption after {done_new} shards")

    if n_workers <= 1:
        lim = limit_threads()
        for a in args:
            handle(_call_worker(a))
    else:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(n_workers, initializer=_init_worker)
        try:
            for meta in pool.imap_unordered(_call_worker, args):
                handle(meta)
            pool.close(); pool.join()
        except BaseException:
            pool.terminate(); pool.join()
            raise
    stats["wall_s"] = time.time() - t_start
    return stats


def make_tasks(cfgs, R, shard_size, name_prefix, **extra):
    tasks = []
    for cfg in cfgs:
        for sid, lo in enumerate(range(0, R, shard_size)):
            hi = min(R, lo + shard_size)
            tasks.append(dict(name=f"{name_prefix}_c{cfg['config_id']:04d}_s{sid:03d}", cfg=cfg, config_id=cfg["config_id"],
                              shard_id=sid, rep_lo=lo, rep_hi=hi, **extra))
    return tasks


def load_all(store, tasks):
    dfs = [store.read(t["name"]) for t in tasks if store.verify_drive(t["name"])]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ======================================================================================
# 3. workers
# ======================================================================================
_SN = {}


def get_sn_sorted(path=None):
    if "arr" not in _SN:
        path = path or os.path.join(P()["oracles"], "sn_pivot_cdf.npz")
        _SN["arr"] = np.load(path)["U_sorted"]
    return _SN["arr"]


def _row_from_diag(dg):
    return {k: v for k, v in dg.items() if not k.startswith("_")}


def pilot_shard(task):
    """Gate-1 pilot: per replicate, ONE dataset shared by all kernels; per kernel: permutation p-value + 4 diagnostic arms."""
    cfg, kernels, B = task["cfg"], task["kernels"], task["B"]
    seed, sid_stage = task.get("master_seed", MASTER_SEED), task.get("stage_id", STAGE_ID)
    cid = cfg["config_id"]
    nx, ny = cfg["nx"], cfg["ny"]
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        X, Y = G.generate_pair(cfg, C.make_rng(seed, sid_stage, cid, rep, "data"))
        t_rep = time.perf_counter()
        D = C.pairwise_dist(X, Y)
        sigma = C.median_bandwidth(D)
        W = C.perm_matrix(C.make_rng(seed, sid_stage, cid, rep, "perm"), nx, ny, B)
        rng_spec = C.make_rng(seed, sid_stage, cid, rep, "spec")
        Z2 = rng_spec.standard_normal((SPEC_M, SPEC_R)) ** 2
        t_shared = (time.perf_counter() - t_rep) * 1000.0
        for kernel in kernels:
            t0 = time.perf_counter()
            K = C.kernel_matrix(D, kernel, sigma)
            dg = C.kernel_diagnostics(K, nx, ny, Z2=Z2, rng_gamma=rng_spec, psd_stretch=PSD_STRETCH)
            T_obs = C.mmd2_biased(K, nx)
            Tb = C.quad_rows(W, K)
            p = C.pvalue(T_obs, Tb)
            row = dict(config_id=cid, rep_id=rep, kernel=kernel, dgp=cfg["dgp"], d=cfg["d"], rho_x=cfg["rho_x"],
                       rho_y=cfg["rho_y"], nx=nx, ny=ny, p_value=p, stat=T_obs, sigma=sigma)
            row.update(_row_from_diag(dg))
            row["b_hat_x"], row["b_hat_y"] = row.pop("b_cb_x"), row.pop("b_cb_y")
            row["bsb_hat_x"], row["bsb_hat_y"] = row.pop("b_sb_x"), row.pop("b_sb_y")
            row["lambda_sat"] = row["pred_satpsd_05"]
            row["lambda_spec"] = row["pred_spec_05"]
            row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0 + t_shared / len(kernels)
            rows.append(row)
    return pd.DataFrame(rows)


ENGINE_METHODS = ("perm", "dwb20", "dwb_ad", "rcbb", "rsb", "ssn", "lrsat")


def engine_shard(task):
    """Engine sanity sweep: all calibration engines on one config; kernels in task['kernels']."""
    cfg, kernels, B = task["cfg"], task["kernels"], task["B"]
    seed, sid_stage = task.get("master_seed", MASTER_SEED), task.get("stage_id", STAGE_ID)
    cid, nx, ny = cfg["config_id"], cfg["nx"], cfg["ny"]
    sn = get_sn_sorted(task.get("sn_path"))
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        X, Y = G.generate_pair(cfg, C.make_rng(seed, sid_stage, cid, rep, "data"))
        D = C.pairwise_dist(X, Y)
        sigma = C.median_bandwidth(D)
        rngs = {s: C.make_rng(seed, sid_stage, cid, rep, s) for s in ("perm", "dwb", "rcbb", "rsb", "split")}
        for kernel in kernels:
            t0 = time.perf_counter()
            K = C.kernel_matrix(D, kernel, sigma)
            dg = C.kernel_diagnostics(K, nx, ny, psd_stretch=PSD_STRETCH, want_spec=False)
            res = C.calibrate_all(K, nx, ny, rngs, dg, B=B, methods=ENGINE_METHODS, eta=task.get("eta", 0.35), sn_sorted=sn)
            row = dict(config_id=cid, rep_id=rep, kernel=kernel, dgp=cfg["dgp"], d=cfg["d"], rho_x=cfg["rho_x"],
                       rho_y=cfg["rho_y"], sigma=sigma, b_hat_x=dg["b_cb_x"], b_hat_y=dg["b_cb_y"],
                       bsb_hat_x=dg["b_sb_x"], bsb_hat_y=dg["b_sb_y"], m_hat_x=dg["m_hat_x"], m_hat_y=dg["m_hat_y"],
                       lambda_tr=dg["lambda_tr"], safeguard_flag=dg["safeguard_flag"], runtime_ms=(time.perf_counter() - t0) * 1000.0)
            row.update(res)
            rows.append(row)
    return pd.DataFrame(rows)


def kr_shard(task):
    """Kill/resume test worker: light version of the pilot (2 kernels, small n) that exercises the full code path."""
    return pilot_shard(task)


# ======================================================================================
# 4. PART 1A -- oracles
# ======================================================================================
def gaussian_var1_Rk(h, rho, d, sigma):
    """Closed form R_k(h) = (1+2(1-rho^h)/s^2)^(-d/2) - (1+2/s^2)^(-d/2)  (Gaussian kernel, Gaussian VAR(1), N(0,I_d) marginal)."""
    h = np.asarray(h, dtype=float)
    return (1 + 2 * (1 - rho ** h) / sigma ** 2) ** (-d / 2) - (1 + 2 / sigma ** 2) ** (-d / 2)


def oracle_for_path(path, rng, H=300, n_pairs=400000, kernels=C.KERNELS):
    """Long-path oracle: R_k(h) = mean_t k(X_t, X_{t+h}) - E_indep k(X,X'),  sigma = pooled-median of independent pairs."""
    N, d = path.shape
    i = rng.integers(0, N, n_pairs)
    j = (i + rng.integers(2000, N - 2000, n_pairs)) % N
    dist = np.linalg.norm(path[i] - path[j], axis=1)
    sigma = float(np.median(dist))
    kap = {k: float(C.kernel_matrix(dist, k, sigma).mean()) for k in kernels}
    R = {k: np.empty(H + 1) for k in kernels}
    for h in range(H + 1):
        dh = np.linalg.norm(path[h:] - path[:N - h], axis=1)
        for k in kernels:
            R[k][h] = C.kernel_matrix(dh, k, sigma).mean() - kap[k]
    return sigma, R


def oracle_lambda(R, N):
    m, _ = C.pw_mhat(R, N)
    M = int(min(2 * m, len(R) - 1))
    if M <= 0:
        return 1.0, m, M
    h = np.arange(1, M + 1)
    return float(1 + 2 * np.sum(C.w_flattop(h / M) * R[1:M + 1] / R[0])), m, M


def oracle_specs(cfgs):
    """(key, cfg) list: every (rho,d) pair needed by the pilot grid + representative configs of DGP3/4/5."""
    specs, seen = [], set()
    for c in cfgs:
        for rho in (c["rho_x"], c["rho_y"]):
            key = f"var1_d{c['d']}_rho{rho:+.2f}"
            if key not in seen:
                seen.add(key)
                specs.append((key, dict(dgp="dgp1", d=c["d"], rho_x=rho, rho_y=rho)))
    extra = [("garch_a0.15_b0.80_d1", dict(dgp="dgp3", d=1, alpha=0.15, beta=0.80)),
             ("garch_a0.20_b0.75_d1", dict(dgp="dgp3", d=1, alpha=0.20, beta=0.75)),
             ("garch_a0.15_b0.80_d5_common", dict(dgp="dgp3", d=5, alpha=0.15, beta=0.80, vol="common")),
             ("heavy_nu5_rho0.50_d1", dict(dgp="dgp4", d=1, rho_x=0.5, rho_y=0.5, nu=5)),
             ("heavy_nu5_rho0.80_d5", dict(dgp="dgp4", d=5, rho_x=0.8, rho_y=0.8, nu=5)),
             ("eeg_d8_fs160", dict(dgp="dgp5", d=8, fs=160))]
    return specs + extra


def build_oracles(paths, cfgs, N=50000, H=300, quick=False):
    out_npz, out_csv = f"{paths['oracles']}/kernel_acf_oracles.npz", f"{paths['oracles']}/oracle_lambda_tr.csv"
    if os.path.exists(out_npz) and os.path.exists(out_csv) and not quick:
        log("oracles: found existing files, skipping rebuild")
        return pd.read_csv(out_csv)
    specs = oracle_specs(cfgs)
    rows, arrays = [], {}
    t0 = time.time()
    for idx, (key, cfg) in enumerate(specs):
        rng = C.make_rng(MASTER_SEED, 91, idx, 0, "data")
        path = G.generate_long_path(cfg, N, rng)
        sigma, R = oracle_for_path(path, C.make_rng(MASTER_SEED, 91, idx, 1, "data"), H=H)
        for k in C.KERNELS:
            lam, m, M = oracle_lambda(R[k], N)
            rows.append(dict(key=key, dgp=cfg["dgp"], d=cfg["d"], kernel=k, sigma=sigma, R0=R[k][0], lambda_tr_oracle=lam,
                             m_hat_oracle=m, M_oracle=M))
            arrays[f"{key}|{k}"] = (R[k][:61] / R[k][0])
        if (idx + 1) % 5 == 0:
            log(f"oracles: {idx+1}/{len(specs)} paths ({time.time()-t0:.0f}s)")
    np.savez_compressed(out_npz, **arrays)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def oracle_lookup(odf, cfg, kernel):
    """Pooled oracle Lambda_tr for a pilot cell (equal-n: average of the two samples' Lambda; equal marginals => equal R0)."""
    vals = []
    for rho in (cfg["rho_x"], cfg["rho_y"]):
        r = odf[(odf.key == f"var1_d{cfg['d']}_rho{rho:+.2f}") & (odf.kernel == kernel)]
        vals.append(float(r.lambda_tr_oracle.iloc[0]) if len(r) else np.nan)
    return 0.5 * (vals[0] + vals[1])


def build_sn_table(paths, n_paths=10 ** 6, grid=1000, force=False):
    f = f"{paths['oracles']}/sn_pivot_cdf.npz"
    if os.path.exists(f) and not force and np.load(f)["U_sorted"].shape[0] >= n_paths:
        log("SN pivot table: found existing file")
        return np.load(f)["U_sorted"]
    t0 = time.time()
    U = C.sn_pivot_table(n_paths, grid)
    np.savez_compressed(f, U_sorted=U, grid=grid)
    log(f"SN pivot table: {n_paths:,} paths x {grid} grid in {time.time()-t0:.0f}s")
    return U


# ======================================================================================
# 5. PART 1A -- unit tests (each returns dict(name, pass, residuals..., detail))
# ======================================================================================
def _mk(name, ok, thr, **kw):
    d = dict(test=name, passed=bool(ok), threshold=thr)
    d.update(kw)
    return d


def test_energy_equivalence():
    from scipy.stats import energy_distance
    rng = np.random.default_rng(7)
    worst_K, worst_T = 0.0, 0.0
    for d in (1, 3, 8):
        X, Y = rng.standard_normal((60, d)), rng.standard_normal((80, d)) + 0.2
        Z = np.vstack([X, Y]); D = C.pairwise_dist(X, Y)
        for q in (0.5, 1.0, 1.5):
            Ka = C.kernel_matrix(D, f"energy_q{q}", 1.0)
            a = np.linalg.norm(Z, axis=1) ** q
            Kb = 0.5 * (a[:, None] + a[None, :] - D ** q)
            Ca, Cb = C.block_center(Ka, 60), C.block_center(Kb, 60)
            worst_K = max(worst_K, np.linalg.norm(Ca - Cb) / np.linalg.norm(Ca))
            Ta, Tb = C.mmd2_biased(Ka, 60), C.mmd2_biased(Kb, 60)
            worst_T = max(worst_T, abs(Ta - Tb) / abs(Ta))
    x, y = rng.standard_normal(200), rng.standard_t(5, 300)
    D1 = C.pairwise_dist(x[:, None], y[:, None])
    T1 = C.mmd2_biased(C.kernel_matrix(D1, "energy_q1.0", 1.0), 200)
    sc = energy_distance(x, y) ** 2
    rel_sp = abs(sc - 2 * T1) / sc
    ok = max(worst_K, worst_T, rel_sp) < 1e-10
    return _mk("T1 MMD-Energy equivalence + scipy.energy_distance", ok, "< 1e-10", centered_gram_rel_err=worst_K,
               statistic_rel_err=worst_T, scipy_1d_rel_err=rel_sp,
               detail=f"scipy^2={sc:.10f}  2*MMD_b^2={2*T1:.10f}")


def test_v_vs_u(n_data=200, n=40, B=499):
    mism, maxdiff = 0, 0.0
    for kern in ("gaussian", "energy_q1.0"):
        for s in range(n_data):
            rng = np.random.default_rng(1000 + s)
            X, Y = rng.standard_normal((n, 3)), rng.standard_normal((n, 3))
            D = C.pairwise_dist(X, Y)
            K = C.kernel_matrix(D, kern, C.median_bandwidth(D))
            pv = C.perm_pvalue_V(K, n, np.random.default_rng(s), B)
            pu = C.perm_pvalue_U(K, n, np.random.default_rng(s), B)
            mism += int(pv != pu); maxdiff = max(maxdiff, abs(pv - pu))
    return _mk("T2 V- vs U-statistic permutation p-value (nx=ny)", mism == 0, "0 mismatches",
               n_datasets=2 * n_data, n_mismatch=mism, max_abs_pdiff=maxdiff)


def test_iid_uniformity(R=2000, n=100, B=499):
    from scipy.stats import kstest
    out, ok = {}, True
    for kern in ("gaussian", "energy_q1.0"):
        ps = np.empty(R)
        for r in range(R):
            rng = C.make_rng(MASTER_SEED, 92, 0, r, "data")
            X, Y = rng.standard_normal((n, 5)), rng.standard_normal((n, 5))
            D = C.pairwise_dist(X, Y)
            K = C.kernel_matrix(D, kern, C.median_bandwidth(D))
            ps[r] = C.perm_pvalue_V(K, n, C.make_rng(MASTER_SEED, 92, 0, r, "perm"), B)
        ks = kstest(ps, "uniform")
        out[f"ks_p_{kern}"] = float(ks.pvalue); out[f"ks_D_{kern}"] = float(ks.statistic)
        out[f"size05_{kern}"] = float(np.mean(ps <= 0.05))
        ok &= ks.pvalue > 0.01
    return _mk("T3 iid permutation uniformity (KS, R=%d)" % R, ok, "p_KS > 0.01", **out)


def _analytic_ET(Kc, nx, ny, Wx, Wy):
    n = nx + ny
    cx, cy = (ny / n) / nx, (nx / n) / ny
    return cx * np.sum(Wx * Kc[:nx, :nx]) + cy * np.sum(Wy * Kc[nx:, nx:])


def test_engine_sanity(B_mc=20000):
    """sum w = 0; DWB multiplier ACF; n rx ry E*[T*] vs analytic window trace and vs flat-top tr(V_pool)."""
    nx = ny = 250; n = nx + ny
    res, ok = {}, True
    # (a) weight sums + (b) multiplier ACF
    rng = np.random.default_rng(3)
    Wd = C.dwb_weights(rng, nx, ny, 2000, 10, 10)
    Wc = C.block_weights(rng, nx, ny, 2000, 8, 8, "cb")
    Ws = C.block_weights(rng, nx, ny, 2000, 8, 8, "sb")
    Wp = C.perm_matrix(rng, nx, ny, 2000)
    ssum = {"dwb": max(np.abs(Wd[:, :nx].sum(1)).max(), np.abs(Wd[:, nx:].sum(1)).max()),
            "rcbb": max(np.abs(Wc[:, :nx].sum(1)).max(), np.abs(Wc[:, nx:].sum(1)).max()),
            "rsb": max(np.abs(Ws[:, :nx].sum(1)).max(), np.abs(Ws[:, nx:].sum(1)).max()),
            "perm_total": np.abs(Wp.sum(1)).max()}
    res["max_abs_weight_sum"] = {k: float(v) for k, v in ssum.items()}
    ok &= max(ssum.values()) < 1e-12
    l = 10
    Wm = C.dwb_multipliers(np.random.default_rng(4), 250, l, 20000, center=False)
    acf = np.array([np.mean(Wm[:, :-h] * Wm[:, h:]) / np.mean(Wm ** 2) for h in range(1, 31)])
    acf_err = float(np.max(np.abs(acf - np.exp(-np.arange(1, 31) / l))))
    res["dwb_acf_max_abs_err_vs_exp(-h/l)"] = acf_err
    ok &= acf_err < 0.02
    # (c) moment identity, rho=0 and rho=0.6
    for rho in (0.0, 0.6):
        for kern in ("gaussian", "energy_q1.0"):
            X, Y = G.two_series(nx, ny, 5, rho, rho, np.random.default_rng(11 + int(10 * rho)))
            D = C.pairwise_dist(X, Y); K = C.kernel_matrix(D, kern, C.median_bandwidth(D))
            dg = C.kernel_diagnostics(K, nx, ny, psd_stretch=PSD_STRETCH, want_spec=False)
            Kc = dg["_Kc"]
            bx, by, bsx, bsy = dg["b_cb_x"], dg["b_cb_y"], dg["b_sb_x"], dg["b_sb_y"]
            rg = np.random.default_rng(5)
            scale = (nx * ny / n)          # n rho_x rho_y
            # DWB (exact exponential window)
            WdA = C.dwb_weights(rg, nx, ny, B_mc, bsx, bsy)
            a_x, a_y = math.exp(-1 / bsx), math.exp(-1 / bsy)
            from scipy.linalg import toeplitz
            Wx_e, Wy_e = toeplitz(a_x ** np.arange(nx)), toeplitz(a_y ** np.arange(ny))
            an_dwb = _analytic_ET(Kc, nx, ny, Wx_e, Wy_e)
            mc_dwb = scale * C.quad_rows(WdA, K).mean()
            # RCBB (Bartlett window b)
            WcA = C.block_weights(rg, nx, ny, B_mc, bx, by, "cb")
            an_cb = _analytic_ET(Kc, nx, ny, C.lag_window_matrix(nx, bx, "bartlett"), C.lag_window_matrix(ny, by, "bartlett"))
            mc_cb = scale * C.quad_rows(WcA, K).mean()
            # RSB (exp window with decay 1-1/b)
            WsA = C.block_weights(rg, nx, ny, B_mc, bsx, bsy, "sb")
            px, py = (1 - 1 / max(bsx, 1)), (1 - 1 / max(bsy, 1))
            an_sb = _analytic_ET(Kc, nx, ny, toeplitz(px ** np.arange(nx)), toeplitz(py ** np.arange(ny)))
            mc_sb = scale * C.quad_rows(WsA, K).mean()
            e = dict(dwb=abs(mc_dwb / an_dwb - 1), rcbb=abs(mc_cb / an_cb - 1), rsb=abs(mc_sb / an_sb - 1),
                     vs_trV_ft_dwb=mc_dwb / dg["trV_ft"], vs_trV_ft_rcbb=mc_cb / dg["trV_ft"], vs_trV_ft_rsb=mc_sb / dg["trV_ft"],
                     b_cb=bx, b_sb=bsx)
            res[f"rho{rho}_{kern}"] = {k: float(v) for k, v in e.items()}
            ok &= (e["dwb"] < 0.02) and (e["rcbb"] < 0.08) and (e["rsb"] < 0.08)
    return _mk("T4 engine sanity (sum w=0, DWB ACF, n rx ry E*[T*] ~ tr(V_pool))", ok,
               "sums<1e-12; ACF err<0.02; E* rel err DWB<2%, RCBB/RSB<8%", **res)


def test_kill_resume(paths, tmpdir):
    """Interrupt a sharded run mid-way (also truncating one committed Drive shard), resume, and compare with an
    uninterrupted single-worker run: content hash of all rows (runtime columns excluded) must be identical."""
    cfgs = [dict(config_id=0, dgp="dgp1", d=3, nx=100, ny=100, rho_x=0.0, rho_y=0.0, label="kr0"),
            dict(config_id=1, dgp="dgp1", d=3, nx=100, ny=100, rho_x=0.6, rho_y=0.6, label="kr1")]
    ex = dict(kernels=("gaussian", "energy_q1.0"), B=99, master_seed=MASTER_SEED, stage_id=93)
    tasks = make_tasks(cfgs, 40, 10, "kr", **ex)
    shutil.rmtree(tmpdir, ignore_errors=True)
    A = ShardStore(f"{tmpdir}/A_drive", f"{tmpdir}/A_local")
    Bs = ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    run_sharded(A, tasks, "kr_shard", n_workers=1, tag="kr-ref")
    killed = False
    try:
        run_sharded(Bs, tasks, "kr_shard", n_workers=2, stop_after=3, tag="kr-int")
    except SimulatedKill:
        killed = True
    done_before = [t["name"] for t in tasks if Bs.verify_drive(t["name"])]
    # corrupt one committed shard (truncate) and drop the local copies to emulate a Colab restart
    if done_before:
        with open(Bs.dp(done_before[0]), "r+b") as f:
            f.truncate(50)
    shutil.rmtree(f"{tmpdir}/B_local", ignore_errors=True); os.makedirs(f"{tmpdir}/B_local")
    Bs = ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    st = run_sharded(Bs, tasks, "kr_shard", n_workers=2, tag="kr-resume")

    def digest(store):
        df = load_all(store, tasks)
        df = df.drop(columns=[c for c in df.columns if "runtime" in c]).sort_values(["config_id", "rep_id", "kernel"]).reset_index(drop=True)
        h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
        return h, len(df)

    hA, nA = digest(A); hB, nB = digest(Bs)
    ok = killed and hA == hB and nA == nB and st["corrupt_recompute"] >= 1
    return _mk("T5 kill/resume bit-identity (1 worker vs killed+resumed 2 workers)", ok, "hashes identical",
               interrupted=killed, shards_total=len(tasks), shards_done_before_kill=len(done_before),
               resume_skipped_ok=st["skipped_ok"], resume_recomputed=st["computed"],
               corrupt_detected=st["corrupt_recompute"], rows_ref=nA, rows_resumed=nB, sha_ref=hA[:16], sha_resumed=hB[:16])


def supplementary_checks(sn_sorted, odf):
    out = []
    # S1/S2 operator identities on one replicate
    nx = ny = 250
    rng = np.random.default_rng(21)
    X, Y = G.two_series(nx, ny, 5, 0.6, 0.6, rng)
    D = C.pairwise_dist(X, Y); K = C.kernel_matrix(D, "gaussian", C.median_bandwidth(D))
    Z2 = rng.standard_normal((SPEC_M, SPEC_R)) ** 2
    dg = C.kernel_diagnostics(K, nx, ny, Z2=Z2, rng_gamma=rng, psd_stretch=PSD_STRETCH)
    Kc = dg["_Kc"]
    def lr(R, M):
        h = np.arange(1, M + 1)
        return R[0] + 2 * np.sum(C.w_flattop(h / M) * R[1:M + 1]) if M > 0 else R[0]
    Rx, Ry = C.lag_traces(Kc[:nx, :nx], 42), C.lag_traces(Kc[nx:, nx:], 42)
    lag_form = 0.5 * lr(Rx, dg["M_x"]) + 0.5 * lr(Ry, dg["M_y"])
    out.append(dict(check="S1 tr(V_pool)=tr(D Kt) equals lag-sum formula", residual=abs(dg["trV_ft"] - lag_form) / lag_form, threshold=1e-10))
    out.append(dict(check="S2 sum of spectral eigenvalues = tr(V_psd)", residual=dg["eig_trace_resid"], threshold=1e-8))
    # S3 SN quantiles vs literature (Lobato 2001 / Shao 2010: 5.357 (95%), 6.747 (97.5%))
    q = np.quantile(sn_sorted, [0.95, 0.975, 0.99])
    out.append(dict(check="S3 SN pivot q95/q97.5 vs literature 5.357/6.747", residual=max(abs(q[0] / 5.357 - 1), abs(q[1] / 6.747 - 1)),
                    threshold=0.02, detail=f"q95={q[0]:.3f} q97.5={q[1]:.3f} q99={q[2]:.3f}"))
    # S4 oracle (long-path) vs closed form (Gaussian kernel, VAR(1) rho=0.6, d=5)
    r = odf[(odf.key == "var1_d5_rho+0.60") & (odf.kernel == "gaussian")].iloc[0]
    npz = np.load(f"{ROOT}/oracles/kernel_acf_oracles.npz") if os.path.exists(f"{ROOT}/oracles/kernel_acf_oracles.npz") else None
    if npz is not None:
        emp = npz["var1_d5_rho+0.60|gaussian"][:11]
        cf = gaussian_var1_Rk(np.arange(11), 0.6, 5, r.sigma); cf = cf / cf[0]
        out.append(dict(check="S4 long-path oracle rho_k(h) vs closed form (h<=10, max abs)", residual=float(np.max(np.abs(emp - cf))), threshold=0.02))
        hh = np.arange(1, 400)
        Rcf = gaussian_var1_Rk(np.arange(0, 400), 0.6, 5, r.sigma)
        lam_cf = float(1 + 2 * Rcf[1:].sum() / Rcf[0])
        out.append(dict(check="S4b oracle Lambda_tr (PW flat-top, N=50k) vs closed-form untruncated", residual=abs(r.lambda_tr_oracle / lam_cf - 1),
                        threshold=0.05, detail=f"oracle {r.lambda_tr_oracle:.3f} vs closed {lam_cf:.3f}"))
    for o in out:
        o["passed"] = bool(o["residual"] < o["threshold"])
    return out


# ======================================================================================
# 6. PART 1A -- micro-benchmark and Stage-3 extrapolation
# ======================================================================================
BENCH_METHODS = ("perm", "dwb20", "dwb_ad", "rcbb", "ssn", "lrsat")   # locked Stage-3 roster


def microbench(sn_sorted, reps=12, specs=((100, 5), (250, 5), (500, 5), (250, 20)), kernels=("gaussian", "energy_q1.0"), B=499):
    rows = []
    for nn, d in specs:
        nx = ny = nn
        for kernel in kernels:
            tm = dict(data=[], dist_kernel=[], diag=[], resample=[], total=[])
            for r in range(reps):
                rng = C.make_rng(MASTER_SEED, 94, nn * 100 + d, r, "data")
                t0 = time.perf_counter()
                X, Y = G.generate_pair(dict(dgp="dgp1", d=d, nx=nx, ny=ny, rho_x=0.6, rho_y=0.6), rng)
                t1 = time.perf_counter()
                D = C.pairwise_dist(X, Y); s = C.median_bandwidth(D); K = C.kernel_matrix(D, kernel, s)
                t2 = time.perf_counter()
                dg = C.kernel_diagnostics(K, nx, ny, psd_stretch=PSD_STRETCH, want_spec=False)
                t3 = time.perf_counter()
                rngs = {k: C.make_rng(MASTER_SEED, 94, nn * 100 + d, r, k) for k in ("perm", "dwb", "rcbb", "rsb")}
                C.calibrate_all(K, nx, ny, rngs, dg, B=B, methods=BENCH_METHODS, sn_sorted=sn_sorted)
                t4 = time.perf_counter()
                if r > 0:   # first rep = warm-up
                    tm["data"].append(t1 - t0); tm["dist_kernel"].append(t2 - t1); tm["diag"].append(t3 - t2)
                    tm["resample"].append(t4 - t3); tm["total"].append(t4 - t0)
            rows.append(dict(n_per_sample=nn, d=d, kernel=kernel, **{f"ms_{k}": 1000 * float(np.median(v)) for k, v in tm.items()}))
    return pd.DataFrame(rows)


def extrapolate_stage3(bench, pilot_ms_per_rep_kernel=None):
    """Workload model (documented assumptions): 3A = (113x2 + 18x3) cfg-kernels x 1000 reps; 3B = 100 cfgs x 2 kernels x 500 reps.
    n-mix (per-sample n): 25% n=100, 45% n=250, 20% n=500, 10% unequal (200,500) priced at pooled-size interpolation."""
    b = bench.groupby("n_per_sample").ms_total.mean()
    ns = np.array(sorted(b.index), dtype=float); ms = b.loc[sorted(b.index)].values
    p, loga = np.polyfit(np.log(2 * ns), np.log(ms), 1)
    f = lambda npool: float(np.exp(loga) * npool ** p)
    unequal_ms = f(700.0)
    mix = {100: 0.25, 250: 0.45, 500: 0.20}
    mean_ms = sum(w * float(b.loc[k]) for k, w in mix.items()) + 0.10 * unequal_ms
    reps3a = (113 * 2 + 18 * 3) * 1000
    reps3b = 100 * 2 * 500
    hours_3a, hours_3b = reps3a * mean_ms / 3.6e6, reps3b * mean_ms / 3.6e6
    return dict(power_law_exponent=float(p), ms_unequal_200_500=unequal_ms, mean_ms_per_rep_kernel=mean_ms,
                reps_3A=reps3a, reps_3B=reps3b, cpu_hours_3A=hours_3a, cpu_hours_3B=hours_3b,
                cpu_hours_3AB=hours_3a + hours_3b, cpu_hours_3AB_plus_3C_1h=hours_3a + hours_3b + 1.0,
                within_15h=bool(hours_3a + hours_3b + 1.0 <= 15.0))


def gpu_bench(nn=250, d=5, B=499, reps=10):
    """Optional: time the batched resampling quadratic forms (Perm+DWB20+DWBad+RCBB = 4B x n @ n x n) on GPU (fp64) vs CPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return dict(available=False, reason="no CUDA device")
    except Exception as e:
        return dict(available=False, reason=f"torch import failed: {e}")
    import torch
    n = 2 * nn
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((nn, d)), rng.standard_normal((nn, d))
    D = C.pairwise_dist(X, Y); K = C.kernel_matrix(D, "gaussian", C.median_bandwidth(D))
    W = np.vstack([C.perm_matrix(rng, nn, nn, B) for _ in range(4)])
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); C.quad_rows(W, K); t.append(time.perf_counter() - t0)
    cpu_ms = 1000 * float(np.median(t[1:]))
    dev = torch.device("cuda")
    tg = []
    for _ in range(reps + 2):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        Kt = torch.as_tensor(K, device=dev); Wt = torch.as_tensor(W, device=dev)
        out = ((Wt @ Kt) * Wt).sum(1).cpu().numpy()
        torch.cuda.synchronize(); tg.append(time.perf_counter() - t0)
    gpu_ms = 1000 * float(np.median(tg[2:]))
    return dict(available=True, device=torch.cuda.get_device_name(0), n_pooled=n, cpu_ms_quadforms=cpu_ms,
                gpu_ms_quadforms_incl_transfer=gpu_ms, speedup=cpu_ms / gpu_ms, dtype="float64")


# ======================================================================================
# 7. PART 1A driver
# ======================================================================================
def run_part1a(root=None, quick=False):
    global ROOT
    if root:
        ROOT = root
    paths = P(ROOT)
    limit_threads()
    t0 = time.time()
    log(f"PART 1A start (quick={quick})  root={ROOT}")
    res = dict(started=now(), quick=quick)
    cfgs = pilot_configs()
    odf = build_oracles(paths, cfgs, N=(8000 if quick else 50000), H=(100 if quick else 300), quick=quick) if quick else build_oracles(paths, cfgs)
    log(f"oracles done ({time.time()-t0:.0f}s)")
    sn = build_sn_table(paths, n_paths=(10 ** 5 if quick else 10 ** 6), grid=1000, force=quick)
    log(f"SN table ready ({time.time()-t0:.0f}s)")
    tests = []
    for name, fn in [("T1", test_energy_equivalence), ("T2", lambda: test_v_vs_u(40 if quick else 200)),
                     ("T3", lambda: test_iid_uniformity(300 if quick else 2000)), ("T4", test_engine_sanity),
                     ("T5", lambda: test_kill_resume(paths, f"{LOCAL_TMP}/_killresume"))]:
        t1 = time.time()
        try:
            r = fn()
        except Exception as e:
            r = _mk(name + " (crashed)", False, "", error=repr(e), trace=traceback.format_exc()[-800:])
        r["seconds"] = time.time() - t1
        tests.append(r)
        log(f"  {r['test']}: {'PASS' if r['passed'] else 'FAIL'}  ({r['seconds']:.0f}s)")
    res["supplementary"] = supplementary_checks(sn, odf)
    for s in res["supplementary"]:
        log(f"  {s['check']}: {'PASS' if s['passed'] else 'FAIL'} (residual {s['residual']:.3g})")
    t1 = time.time()
    bench = microbench(sn, reps=(5 if quick else 12))
    res["microbench_rows"] = bench.to_dict("records")
    res["extrapolation"] = extrapolate_stage3(bench)
    res["gpu_bench"] = gpu_bench()
    tests.append(_mk("T6 micro-benchmark / Stage-3 extrapolation <= 15 CPU-h", res["extrapolation"]["within_15h"], "<= 15 CPU-h incl. 1h for 3C",
                     cpu_hours_3AB=res["extrapolation"]["cpu_hours_3AB"], mean_ms_per_rep_kernel=res["extrapolation"]["mean_ms_per_rep_kernel"],
                     seconds=time.time() - t1))
    log(f"  T6 extrapolated Stage 3 (3A+3B) = {res['extrapolation']['cpu_hours_3AB']:.1f} CPU-h -> "
        f"{'PASS' if tests[-1]['passed'] else 'FAIL'}")
    res["tests"] = tests
    res["finished"] = now(); res["wall_min"] = (time.time() - t0) / 60
    res["platform"] = platform_info()
    jdump(res, f"{paths['reports']}/part1a_results.json")
    log(f"PART 1A finished in {res['wall_min']:.1f} min; all six tests passed: {all(t['passed'] for t in tests)}")
    return res


def platform_info():
    import scipy, matplotlib
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                matplotlib=matplotlib.__version__, platform=platform.platform(), cpu_count=os.cpu_count(),
                dtype="float64", master_seed=MASTER_SEED,
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    try:
        info["cpu_model"] = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        info["cpu_model"] = "n/a"
    try:
        import pyarrow; info["pyarrow"] = pyarrow.__version__
    except Exception:
        pass
    try:
        import subprocess
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=10).stdout.strip() or "none"
    except Exception:
        info["gpu"] = "none"
    return info


# ======================================================================================
# 8. SCORING (Gate 1)
# ======================================================================================
def lg(p, lo=1e-4):
    p = np.clip(np.asarray(p, dtype=float), lo, 1 - lo)
    return np.log(p / (1 - p))


def cell_summary(df, cfgs, odf):
    """One row per (config, kernel) = 105 cells."""
    cmap = {c["config_id"]: c for c in cfgs}
    rows = []
    for (cid, kern), g in df.groupby(["config_id", "kernel"]):
        c = cmap[cid]; R = len(g)
        r = dict(config_id=cid, label=c["label"], dgp=c["dgp"], d=c["d"], rho_x=c["rho_x"], rho_y=c["rho_y"], kernel=kern, R=R)
        for al, sfx in ((0.01, "01"), (0.05, "05"), (0.10, "10")):
            r[f"size{sfx}"] = float(np.mean(g.p_value <= al))
            r[f"mcse{sfx}"] = float(math.sqrt(al * (1 - al) / R))
        r["sigma_mean"] = float(g.sigma.mean()); r["sigma_cv"] = float(g.sigma.std() / g.sigma.mean())
        for a in ARMS_ALL:
            for sfx in ("01", "05", "10"):
                col = f"pred_{a}_{sfx}"
                r[col] = float(g[col].mean())
            r[f"pred_{a}_05_sd"] = float(g[f"pred_{a}_05"].std())
        r["lambda_tr_mean"] = float(g.lambda_tr.mean()); r["lambda_tr_sd"] = float(g.lambda_tr.std())
        r["lambda_tr_psd_mean"] = float(g.lambda_tr_psd.mean())
        r["lambda_oracle"] = oracle_lookup(odf, c, kern)
        r["clip_ft_pct"] = 100 * float(g.clip_ft.mean()); r["clip_psd_pct"] = 100 * float(g.clip_psd.mean())
        r["clip_negeig_pct"] = 100 * float(g.clip_negeig.mean()); r["pw_nofind_pct"] = 100 * float(g.pw_nofind.mean())
        r["m_hat_med"] = float(np.median(np.r_[g.m_hat_x, g.m_hat_y]))
        r["m_hat_q1"], r["m_hat_q3"] = [float(v) for v in np.quantile(np.r_[g.m_hat_x, g.m_hat_y], [0.25, 0.75])]
        r["b_hat_med"] = float(np.median(np.r_[g.b_hat_x, g.b_hat_y]))
        r["nu0_mean"] = float(g.nu0.mean()); r["noise_frac_psd"] = float(g.noise_frac_psd.mean())
        r["n_nan"] = int(g[["p_value", "stat", "lambda_tr"] + [f"pred_{a}_05" for a in ARMS]].isna().sum().sum())
        rows.append(r)
    out = pd.DataFrame(rows).sort_values(["kernel", "config_id"]).reset_index(drop=True)
    return out


def arm_scorecard(cs, alpha="05", n_boot=2000, seed=7, safe_thr=0.075, bad_thr=0.10):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    R = cs.R.iloc[0]
    obs = cs[f"size{alpha}"].values
    lo = 0.5 / R
    lobs = lg(np.clip(obs, lo, 1 - lo), 1e-9)
    clusters = cs.config_id.values
    uc = np.unique(clusters)
    out, sse = {}, {}
    for a in ARMS_ALL:
        pr = cs[f"pred_{a}_{alpha}"].values
        lpr = lg(pr)
        A = np.vstack([lpr, np.ones_like(lpr)]).T
        beta, *_ = np.linalg.lstsq(A, lobs, rcond=None)
        resid_reg = lobs - A @ beta
        r2 = 1 - resid_reg.var() / lobs.var() if lobs.var() > 0 else np.nan
        e = lobs - lpr
        fam = {k: float(spearmanr(g[f"size{alpha}"], g[f"pred_{a}_{alpha}"]).statistic) for k, g in cs.groupby("kernel")}
        safe = pr <= safe_thr
        false_safe = safe & (obs > bad_thr)
        out[a] = dict(arm=ARM_NAME[a], slope=float(beta[0]), intercept=float(beta[1]), r2=float(r2),
                      rmse_logit=float(np.sqrt(np.mean(e ** 2))), rmse_prob=float(np.sqrt(np.mean((obs - pr) ** 2))),
                      bias_logit=float(np.mean(e)), spearman_mean=float(np.nanmean(list(fam.values()))),
                      spearman_min=float(np.nanmin(list(fam.values()))), spearman_by_family=fam,
                      n_pred_safe=int(safe.sum()), n_false_safe=int(false_safe.sum()),
                      false_safe_cells=[f"{cs.label.iloc[i]} / {cs.kernel.iloc[i]} (pred {pr[i]:.3f}, obs {obs[i]:.3f})" for i in np.where(false_safe)[0]])
        sse[a] = (e ** 2, (obs - pr) ** 2)
    # cluster bootstrap over DGP configs for paired RMSE improvement vs tr
    idx_by = {u: np.where(clusters == u)[0] for u in uc}
    for scale_i, scale_name in ((0, "logit"), (1, "prob")):
        imp = {a: [] for a in ARMS_ALL if a != "tr"}
        for _ in range(n_boot):
            samp = rng.choice(uc, size=len(uc), replace=True)
            ii = np.concatenate([idx_by[u] for u in samp])
            base = math.sqrt(sse["tr"][scale_i][ii].mean())
            for a in imp:
                imp[a].append(1 - math.sqrt(sse[a][scale_i][ii].mean()) / base)
        for a in imp:
            lo_, hi_ = np.quantile(imp[a], [0.025, 0.975])
            out[a][f"rmse_{scale_name}_improvement_vs_tr"] = float(1 - out[a][f"rmse_{scale_name}"] / out["tr"][f"rmse_{scale_name}"])
            out[a][f"rmse_{scale_name}_improvement_ci"] = [float(lo_), float(hi_)]
    return out


def gate_verdict(sc, tests_ok):
    v, rows = {}, []
    for a in ARMS:
        s = sc[a]
        c = dict(spearman=s["spearman_mean"] >= 0.85, slope=0.80 <= s["slope"] <= 1.25, false_safe=s["n_false_safe"] == 0)
        if a != "tr":
            ci = s["rmse_logit_improvement_ci"]
            c["rmse_gain>=20%&CI>0"] = (s["rmse_logit_improvement_vs_tr"] >= 0.20) and (ci[0] > 0)
        v[a] = c
    passing_nontr = [a for a in ARMS if a != "tr" and all(v[a].values())]
    if passing_nontr:
        win = min(passing_nontr, key=lambda a: sc[a]["rmse_logit"]); reason = "Sat/Spec arm meets all Gate-1 criteria incl. >=20% paired RMSE gain"
    elif all(v["tr"].values()):
        win = "tr"; reason = "no Sat/Spec arm clears the 20% paired-RMSE gate; Lambda_tr-implied meets the calibration criteria"
    else:
        win = None; reason = "NO arm meets all criteria"
    return dict(per_arm=v, winner=win, reason=reason, unit_tests_ok=bool(tests_ok),
                gate_pass=bool(win is not None and tests_ok))


def anomaly_list(cs, sc, win):
    an = []
    # monotonicity of size in rho (DGP1), per (d, kernel)
    d1 = cs[cs.dgp == "dgp1"]
    for (d, k), g in d1.groupby(["d", "kernel"]):
        g = g.sort_values("rho_x")
        for (_, a), (_, b) in zip(g.iterrows(), list(g.iterrows())[1:]):
            se = math.sqrt(a.mcse05 ** 2 + b.mcse05 ** 2)
            if b.size05 < a.size05 - 2 * se:
                an.append(f"MONOTONICITY: DGP1 d={d} {k}: size({a.rho_x:+.2f})={a.size05:.3f} > size({b.rho_x:+.2f})={b.size05:.3f} (>2 SE)")
    for _, r in cs[(cs.rho_x == 0) & (cs.rho_y == 0)].iterrows():
        if not (0.02 <= r.size05 <= 0.08):
            an.append(f"IID SIZE OFF: {r.label} {r.kernel}: size05={r.size05:.3f} (MCSE {r.mcse05:.3f})")
    for _, r in cs.iterrows():
        if max(r.clip_ft_pct, r.clip_psd_pct, r.clip_negeig_pct) > 10:
            an.append(f"HIGH CLIP RATE: {r.label} {r.kernel}: ft {r.clip_ft_pct:.0f}% psd {r.clip_psd_pct:.0f}% negeig {r.clip_negeig_pct:.0f}%")
        if r.sigma_cv > 0.15:
            an.append(f"BANDWIDTH CV high: {r.label} {r.kernel}: CV={r.sigma_cv:.2f}")
        if r.n_nan > 0:
            an.append(f"NaN/inf: {r.label} {r.kernel}: {r.n_nan}")
    if win:
        e = (cs[f"pred_{win}_05"] - cs.size05).values
        worst = np.argsort(-np.abs(e))[:8]
        for i in worst:
            if abs(e[i]) > 0.15:
                an.append(f"LARGE CALIBRATION ERROR ({ARM_NAME[win]}): {cs.label.iloc[i]} / {cs.kernel.iloc[i]}: pred {cs[f'pred_{win}_05'].iloc[i]:.3f} vs obs {cs.size05.iloc[i]:.3f}")
    return an


# ======================================================================================
# 9. FIGURES
# ======================================================================================
def _save(fig, paths, name):
    fig.savefig(f"{paths['figs']}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{paths['figs']}/{name}.pdf", bbox_inches="tight")


def _prob_ticks(ax, axis="both"):
    pts = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    tk = lg(pts, 1e-9)
    if axis in ("both", "x"):
        ax.set_xticks(tk); ax.set_xticklabels([str(p) for p in pts], fontsize=7)
    if axis in ("both", "y"):
        ax.set_yticks(tk); ax.set_yticklabels([str(p) for p in pts], fontsize=7)


def fig1(cs, sc, paths, alpha="05"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(C.KERNELS, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 10), sharex=True, sharey=True)
    R = cs.R.iloc[0]
    lobs = lg(np.clip(cs[f"size{alpha}"], 0.5 / R, 1 - 0.5 / R), 1e-9)
    axs.ravel()[5].axis("off")
    for ax, a in zip(axs.ravel(), ARMS_ALL):
        lpr = lg(cs[f"pred_{a}_{alpha}"])
        for k in C.KERNELS:
            m = (cs.kernel == k).values
            for dg, mk in (("dgp1", "o"), ("dgp2", "s")):
                mm = m & (cs.dgp == dg).values
                ax.scatter(lpr[mm], lobs[mm], c=cols[k], marker=mk, s=28, alpha=.85, edgecolor="k", linewidth=.3,
                           label=f"{k}" if dg == "dgp1" else None)
        lim = [lg(0.002, 1e-9), lg(0.99995, 1e-9)]
        ax.plot(lim, lim, "k--", lw=.8)
        s = sc[a]
        xs = np.array(lim); ax.plot(xs, s["slope"] * xs + s["intercept"], color="grey", lw=1)
        ax.axvspan(lim[0], lg(0.075, 1e-9), ymin=(lg(0.10, 1e-9) - lim[0]) / (lim[1] - lim[0]), ymax=1, color="red", alpha=.08)
        ax.set_xlim(lim); ax.set_ylim(lim); _prob_ticks(ax)
        txt = (f"slope {s['slope']:.2f}  intercept {s['intercept']:.2f}\nRMSE(logit) {s['rmse_logit']:.2f}  R2 {s['r2']:.2f}\n"
               f"within-family Spearman mean {s['spearman_mean']:.2f} (min {s['spearman_min']:.2f})\n"
               f"false-safe cells {s['n_false_safe']}/{s['n_pred_safe']} predicted-safe")
        if a != "tr":
            ci = s["rmse_logit_improvement_ci"]
            txt += f"\nRMSE gain vs tr {100*s['rmse_logit_improvement_vs_tr']:.0f}% [{100*ci[0]:.0f},{100*ci[1]:.0f}]"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.5, bbox=dict(fc="white", ec="grey", alpha=.9))
        ax.set_title(ARM_NAME[a], fontsize=10)
    for ax in axs[1][:2]: ax.set_xlabel("predicted permutation size (logit scale)")
    for ax in axs[:, 0]: ax.set_ylabel(f"observed permutation size, alpha=0.{alpha} (logit scale)")
    h, l = axs[0, 0].get_legend_handles_labels()
    axs.ravel()[5].legend(h, l, loc="center", fontsize=9, title="kernel (circle = DGP1, square = DGP2)\nred zone in panels = false-safe")
    fig.suptitle(f"Fig 1. Gate-1 diagnostic calibration: {len(cs)} cells, n=250, R={R}, B=499", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    _save(fig, paths, "fig1_diagnostic_calibration_logit"); plt.close(fig)


def fig2(cs, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(C.KERNELS, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axs[0]
    ok = cs.lambda_oracle.notna()
    for k in C.KERNELS:
        m = (cs.kernel == k) & ok
        ax.scatter(cs.lambda_oracle[m], cs.lambda_tr_mean[m] / cs.lambda_oracle[m] - 1, c=cols[k], s=22, label=k, marker="o", alpha=.8)
        ax.scatter(cs.lambda_oracle[m], cs.lambda_tr_psd_mean[m] / cs.lambda_oracle[m] - 1, c=cols[k], s=22, marker="^", alpha=.5)
    ax.axhline(0, c="k", lw=.7); ax.set_xscale("log")
    ax.set_xlabel("oracle Lambda_tr (long path, N=50k)"); ax.set_ylabel("mean(Lambda_hat)/oracle - 1")
    ax.set_title("(a) Operator estimation error\n circle = flat-top, triangle = Parzen(PSD)", fontsize=9); ax.legend(fontsize=6)
    ax = axs[1]
    d = lg(cs.pred_satpsd_05) - lg(cs.pred_spec_05)
    for k in C.KERNELS:
        m = (cs.kernel == k)
        ax.scatter(lg(cs.pred_spec_05[m]), d[m], c=cols[k], s=22, alpha=.8)
    ax.axhline(0, c="k", lw=.7); _prob_ticks(ax, "x")
    ax.set_xlabel("spectral-arm predicted size (alpha=.05, logit scale)"); ax.set_ylabel("logit(Sat_psd) - logit(Spec)")
    ax.set_title("(b) Two-moment approximation error\n (same PSD operator)", fontsize=9)
    ax = axs[2]
    R = cs.R.iloc[0]
    e1 = lg(np.clip(cs.size05, .5 / R, 1 - .5 / R), 1e-9) - lg(cs.pred_spec_05)
    e2 = lg(cs.pred_spec_05) - lg(cs.pred_satpsd_05)
    t = pd.DataFrame(dict(label=cs.label, plug=e1, approx=e2)).groupby("label", sort=False).agg(["mean", "sem"])
    xs = np.arange(len(t))
    ax.bar(xs - .2, t[("plug", "mean")], .4, yerr=t[("plug", "sem")], label="logit(obs)-logit(Spec): plug-in operator + test deviation", color="#4c72b0")
    ax.bar(xs + .2, t[("approx", "mean")], .4, yerr=t[("approx", "sem")], label="logit(Spec)-logit(Sat_psd): 2-moment error", color="#dd8452")
    ax.axhline(0, c="k", lw=.7); ax.set_xticks(xs); ax.set_xticklabels(t.index, rotation=90, fontsize=6)
    ax.legend(fontsize=6); ax.set_title("(c) Error decomposition by regime (mean over 5 kernels, +/-SE)", fontsize=9)
    fig.suptitle("Fig 2. Where does diagnostic error come from?"); fig.tight_layout()
    _save(fig, paths, "fig2_error_decomposition"); plt.close(fig)


def fig3(cs, df, odf, paths, n=250):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    npz = np.load(f"{paths['oracles']}/kernel_acf_oracles.npz")
    cfgs = {(c["d"], c["rho_x"], c["rho_y"]): c for c in pilot_configs()}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
    thr = 2 * math.sqrt(math.log10(n) / n)
    cols = dict(zip(C.KERNELS, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
    # estimated mean kernel ACF requires lag traces -> recompute on a small number of fresh replicates
    H = 40
    for ax, rho in zip(axs[0], (0.6, 0.85, -0.5)):
        cfg = cfgs[(5, rho, rho)]
        est = {k: [] for k in C.KERNELS}
        for rep in range(25):
            X, Y = G.generate_pair(cfg, C.make_rng(MASTER_SEED, 95, cfg["config_id"], rep, "data"))
            D = C.pairwise_dist(X, Y); s = C.median_bandwidth(D)
            for k in C.KERNELS:
                Kc = C.block_center(C.kernel_matrix(D, k, s), n)
                R = C.lag_traces(Kc[:n, :n], H); est[k].append(R / R[0])
        for k in C.KERNELS:
            ax.plot(np.arange(H + 1), np.mean(est[k], 0), "-", c=cols[k], lw=1.2, label=k)
            key = f"var1_d5_rho{rho:+.2f}|{k}"
            ax.plot(np.arange(61)[:H + 1], npz[key][:H + 1], ":", c=cols[k], lw=2)
        ax.axhline(thr, c="grey", ls="--", lw=.7); ax.axhline(-thr, c="grey", ls="--", lw=.7)
        ax.set_title(f"VAR(1) rho={rho:+.2f}, d=5 (solid: mean estimate, n=250; dotted: oracle)", fontsize=8)
        ax.set_xlabel("lag h"); ax.set_ylabel("kernel trace-ACF rho_k(h)")
    axs[0, 0].legend(fontsize=6)
    axs[1, 0].set_visible(True)
    for ax, key, ttl in zip(axs[1], ("garch_a0.15_b0.80_d1", "garch_a0.20_b0.75_d1", "garch_a0.15_b0.80_d5_common"),
                            ("GARCH(.15,.80) d=1", "GARCH(.20,.75) d=1", "GARCH(.15,.80) d=5 common vol")):
        for k in C.KERNELS:
            ax.plot(np.arange(61), npz[f"{key}|{k}"], c=cols[k], lw=1.2, label=k)
        ax.axhline(thr, c="grey", ls="--", lw=.7, label="PW threshold c*sqrt(log10 n/n), n=250")
        ax.set_title(f"Oracle preview: {ttl} (raw linear ACF ~ 0)", fontsize=8)
        ax.set_xlabel("lag h"); ax.set_ylabel("oracle rho_k(h)")
    axs[1, 0].legend(fontsize=6)
    fig.suptitle("Fig 3. Kernel trace-ACF: estimates vs long-path oracle (top); GARCH oracle preview (bottom)")
    fig.tight_layout(); _save(fig, paths, "fig3_kernel_acf_vs_oracle"); plt.close(fig)


# ======================================================================================
# 10. PART 1B driver (pilot + engine sweep) and PART 1C/1D finalisation
# ======================================================================================
def run_part1b(root=None, R=500, B=499, shard_size=50, n_workers=2, engine_R=300, stop_after=None,
               configs=None, run_engine=True):
    global ROOT
    if root:
        ROOT = root
    paths = P(ROOT)
    limit_threads()
    cfgs = configs or pilot_configs()
    store = ShardStore(paths["ckpt"], LOCAL_TMP + "/stage1_pilot")
    tasks = make_tasks(cfgs, R, shard_size, "pilot", kernels=C.KERNELS, B=B)
    log(f"PART 1B: {len(cfgs)} configs x {len(C.KERNELS)} kernels = {len(cfgs)*len(C.KERNELS)} cells, R={R}, B={B}, "
        f"{len(tasks)} shards of {shard_size} reps, workers={n_workers}")
    st = run_sharded(store, tasks, "pilot_shard", n_workers=n_workers, stop_after=stop_after, tag="pilot")
    entry = dict(time=now(), part="1B-pilot", **st)
    if run_engine:
        sn_path = f"{paths['oracles']}/sn_pivot_cdf.npz"
        ecfgs = [dict(config_id=100, dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.0, rho_y=0.0, label="ENG iid rho=0 d=5"),
                 dict(config_id=101, dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.6, rho_y=0.6, label="ENG rho=0.6 d=5")]
        etasks = make_tasks(ecfgs, engine_R, shard_size, "engine", kernels=("gaussian", "energy_q1.0"), B=B, sn_path=sn_path, eta=0.35)
        st2 = run_sharded(store, etasks, "engine_shard", n_workers=n_workers, stop_after=None, tag="engine")
        entry["engine"] = st2
    with open(f"{paths['ckpt']}/run_log.jsonl", "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    # manifest
    man = []
    for t in tasks + (etasks if run_engine else []):
        if store.verify_drive(t["name"]):
            m = json.load(open(store.ds(t["name"]))); man.append(dict(name=t["name"], sha256=m["sha256"], rows=m["rows"]))
    jdump(dict(created=now(), n_shards=len(man), rows_total=int(sum(m["rows"] for m in man)), shards=man),
          f"{paths['ckpt']}/manifest_stage1.json")
    log(f"PART 1B finished. Verified shards: {len(man)}/{len(tasks) + (len(etasks) if run_engine else 0)}")
    return dict(tasks=tasks, stats=st)


def engine_summary(edf):
    rows = []
    meths = [m for m in ("p_perm", "p_dwb20", "p_dwb_ad", "p_rcbb", "p_rsb", "p_ssn", "p_lrsat") if m in edf.columns]
    for (cid, kern), g in edf.groupby(["config_id", "kernel"]):
        r = dict(config="rho=%.1f" % g.rho_x.iloc[0], kernel=kern, R=len(g), b_cb_med=float(np.median(np.r_[g.b_hat_x, g.b_hat_y])),
                 b_sb_med=float(np.median(np.r_[g.bsb_hat_x, g.bsb_hat_y])), ssn_nan=int(g.p_ssn.isna().sum()))
        for m in meths:
            x = g[m].dropna()
            r[m[2:] + "_05"] = float(np.mean(x <= 0.05)); r[m[2:] + "_10"] = float(np.mean(x <= 0.10))
        rows.append(r)
    return pd.DataFrame(rows)


def _fmt(x, n=3):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def build_report(paths, a1, df, cs, sc, verdict, anomalies, esum, run_info, R, B):
    L = []
    A = L.append
    A("# Stage 1 audit report (send_to_claude.md)\n")
    A(f"Generated {now()} | Master seed {MASTER_SEED} | PSD window: Parzen, truncation = {PSD_STRETCH:g} x M (M = 2 m_hat, Politis-White) | "
      f"spectral arm: MC {SPEC_M} draws, top {SPEC_R} eigenvalues + moment-matched gamma remainder\n")
    A("## 1. Run metadata")
    pf = a1.get("platform", {})
    A(f"- Python {pf.get('python')} | numpy {pf.get('numpy')} | scipy {pf.get('scipy')} | pandas {pf.get('pandas')} | pyarrow {pf.get('pyarrow','n/a')}")
    A(f"- CPU: {pf.get('cpu_model')} (os.cpu_count={pf.get('cpu_count')}) | GPU: {pf.get('gpu')} | dtype {pf.get('dtype')} | threads {pf.get('threads')}")
    A(f"- Pilot: R={R}, B={B}, n_x=n_y=250, 21 configs x 5 kernels = {cs.shape[0]} cells, {len(df):,} replicate-kernel rows")
    A(f"- Part 1A wall time {a1.get('wall_min', float('nan')):.1f} min | Part 1B: {run_info['pilot_cpu_hours']:.2f} worker-hours "
      f"(wall {run_info['pilot_wall_min']:.1f} min across invocations)")
    A(f"- Restarts/resumes: {run_info['n_invocations']} invocation(s) logged, {run_info['n_resumed']} resumed from checkpoints; "
      f"shard manifest: {run_info['manifest_status']}")
    A(f"- NaN/inf in numeric result columns: {run_info['nan_inf']}")
    ex = a1.get("extrapolation", {})
    A(f"- Measured cost: mean {ex.get('mean_ms_per_rep_kernel', float('nan')):.0f} ms per replicate-kernel for the locked Stage-3 roster "
      f"(Perm, DWB-20, DWB-ad, RCBB, 2S-SS-SN, LR-Sat; B=499); extrapolated Stage 3A = {ex.get('cpu_hours_3A', float('nan')):.1f} h, "
      f"3B = {ex.get('cpu_hours_3B', float('nan')):.1f} h (single-core CPU-hours), 3A+3B+1h(3C) = {ex.get('cpu_hours_3AB_plus_3C_1h', float('nan')):.1f} h "
      f"(limit 15 h). Assumptions: 3A = (113x2 + 18x3) x 1000 reps; 3B = 100 cfg x 2 kernels x 500 reps; n-mix 25/45/20% at n=100/250/500 + 10% (200,500).")
    gb = a1.get("gpu_bench", {})
    A(f"- GPU micro-benchmark: {json.dumps(gb, default=str)}\n")

    A("## 2. Unit-test table (exact residuals)")
    A("| test | pass | threshold | residuals / details |\n|---|:-:|---|---|")
    for t in a1["tests"]:
        det = {k: v for k, v in t.items() if k not in ("test", "passed", "threshold", "seconds", "trace")}
        s = json.dumps(det, default=lambda o: float(o) if hasattr(o, "item") else str(o))
        A(f"| {t['test']} | {'PASS' if t['passed'] else '**FAIL**'} | {t['threshold']} | `{s[:900]}` |")
    A("\nSupplementary checks:")
    for s in a1.get("supplementary", []):
        A(f"- {'PASS' if s['passed'] else '**FAIL**'} {s['check']}: residual {s['residual']:.3e} (thr {s['threshold']}) {s.get('detail','')}")
    A("\nMicro-benchmark (median ms per replicate-kernel, locked roster, B=499):\n")
    A("| n/sample | d | kernel | data | dist+kernel | diagnostics | resampling+SN+LR | total |\n|---|---|---|---|---|---|---|---|")
    for r in a1.get("microbench_rows", []):
        A(f"| {r['n_per_sample']} | {r['d']} | {r['kernel']} | {r['ms_data']:.1f} | {r['ms_dist_kernel']:.1f} | {r['ms_diag']:.1f} | {r['ms_resample']:.1f} | {r['ms_total']:.1f} |")

    A("\n## 3. Gate 1 scorecard (alpha = 0.05; 105 cells; observed = permutation-test rejection rate)")
    A("| arm | slope | intercept | RMSE logit | RMSE prob | bias logit | Spearman (mean / min over 5 families) | false-safe / predicted-safe | RMSE(logit) gain vs tr [95% cluster-boot CI] | RMSE(prob) gain vs tr [CI] |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in ARMS_ALL:
        s = sc[a]
        g1 = g2 = "-"
        if a != "tr":
            c1, c2 = s["rmse_logit_improvement_ci"], s["rmse_prob_improvement_ci"]
            g1 = f"{100*s['rmse_logit_improvement_vs_tr']:.0f}% [{100*c1[0]:.0f}, {100*c1[1]:.0f}]"
            g2 = f"{100*s['rmse_prob_improvement_vs_tr']:.0f}% [{100*c2[0]:.0f}, {100*c2[1]:.0f}]"
        A(f"| {s['arm']} | {s['slope']:.3f} | {s['intercept']:.3f} | {s['rmse_logit']:.3f} | {s['rmse_prob']:.3f} | {s['bias_logit']:+.3f} | "
          f"{s['spearman_mean']:.3f} / {s['spearman_min']:.3f} | {s['n_false_safe']} / {s['n_pred_safe']} | {g1} | {g2} |")
    A("\nSafe := predicted size <= 0.075; false-safe := safe and observed size > 0.10. Spearman is computed within each kernel family across the 21 configs. "
      "Paired bootstrap resamples the 21 DGP configs (clusters of 5 kernel cells sharing data), 2000 draws.\n")
    A("Within-family Spearman by kernel:\n")
    A("| arm | " + " | ".join(C.KERNELS) + " |\n|---|" + "---|" * len(C.KERNELS))
    for a in ARMS_ALL:
        A(f"| {ARM_NAME[a]} | " + " | ".join(f"{sc[a]['spearman_by_family'][k]:.3f}" for k in C.KERNELS) + " |")
    for a in ARMS_ALL:
        if sc[a]["false_safe_cells"]:
            A(f"\nFalse-safe cells for {ARM_NAME[a]}: " + "; ".join(sc[a]["false_safe_cells"][:12]))
    A("\nSecondary alphas (slope / RMSE-logit):")
    for al in ("01", "10"):
        s2 = arm_scorecard(cs, al, n_boot=200)
        A(f"- alpha=0.{al}: " + "; ".join(f"{ARM_NAME[a]} {s2[a]['slope']:.2f} / {s2[a]['rmse_logit']:.2f}" for a in ARMS_ALL))
    A("\n**Automated criteria** (family-mean Spearman >= 0.85; slope in [0.80,1.25]; zero false-safe; Sat/Spec need >=20% logit-RMSE gain with CI > 0):\n")
    for a in ARMS:
        A(f"- {ARM_NAME[a]}: " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in verdict["per_arm"][a].items()))
    A(f"\n**Automated Gate-1 outcome:** unit tests {'ok' if verdict['unit_tests_ok'] else 'FAIL'}; winner = "
      f"{ARM_NAME.get(verdict['winner'], 'none')}; {verdict['reason']}; gate_pass = {verdict['gate_pass']}  (final sign-off is by Claude audit)")
    sp = sc["satpsdfl"]
    A(f"Supplementary (not gated) {ARM_NAME['satpsdfl']}: slope {sp['slope']:.2f}, RMSE(logit) {sp['rmse_logit']:.2f}, Spearman mean {sp['spearman_mean']:.2f}, "
      f"false-safe {sp['n_false_safe']}/{sp['n_pred_safe']} -- diagnostic of whether PW truncation (m_hat=0) is what drives false-safe cells.\n")

    A("## 4. Engine sanity sweep (n=250, R=300, B=499; rejection rates at alpha=0.05 / 0.10)")
    if esum is not None and len(esum):
        cols = [c for c in esum.columns if c.endswith("_05")]
        A("| config | kernel | b_CB med | b_SB med | " + " | ".join(c[:-3] for c in cols) + " | SN NaN |\n|---|---|---|---|" + "---|" * len(cols) + "---|")
        for _, r in esum.iterrows():
            A(f"| {r.config} | {r.kernel} | {r.b_cb_med:.0f} | {r.b_sb_med:.0f} | " +
              " | ".join(f"{r[c]:.3f} / {r[c[:-3]+'_10']:.3f}" for c in cols) + f" | {r.ssn_nan} |")
        A(f"(MCSE at alpha=.05 with R=300 is {math.sqrt(.05*.95/300):.3f})")
    else:
        A("not available")

    A("\n## 5. Compact summary of all cells (full table: `checkpoints/stage_1/summary_105_cells.csv`)")
    A("obs = permutation rejection rate at alpha .01/.05/.10 (MCSE at .05 = {m:.3f}); pred = mean+-SD over replicates of predicted size at .05 for tr | sat-flattop | sat-psd | spec | supplementary psd+M-floor (not gated); "
      "L = mean Lambda_tr (flat-top) [Parzen] (oracle); clip% = flat-top/psd/neg-eig; m = median PW m_hat [Q1,Q3]\n".format(m=cs.mcse05.iloc[0]))
    A("| cell | obs .01/.05/.10 | sigma (CV) | pred tr | pred ft | pred psd | pred spec | supp psd+Mfloor | L [psd] (oracle) | clip% | m |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in cs.sort_values(["config_id", "kernel"]).iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | {r.size01:.3f}/{r.size05:.3f}/{r.size10:.3f} | {r.sigma_mean:.2f} ({r.sigma_cv:.2f}) | "
          f"{r.pred_tr_05:.2f}±{r.pred_tr_05_sd:.2f} | {r.pred_satft_05:.2f}±{r.pred_satft_05_sd:.2f} | {r.pred_satpsd_05:.2f}±{r.pred_satpsd_05_sd:.2f} | "
          f"{r.pred_spec_05:.2f}±{r.pred_spec_05_sd:.2f} | {r.pred_satpsdfl_05:.2f}±{r.pred_satpsdfl_05_sd:.2f} | {r.lambda_tr_mean:.2f} [{r.lambda_tr_psd_mean:.2f}] ({_fmt(r.lambda_oracle,2)}) | "
          f"{r.clip_ft_pct:.0f}/{r.clip_psd_pct:.0f}/{r.clip_negeig_pct:.0f} | {r.m_hat_med:.0f} [{r.m_hat_q1:.0f},{r.m_hat_q3:.0f}] |")

    A("\n## 6. Auto-generated anomaly list")
    if anomalies:
        for a in anomalies[:60]:
            A(f"- {a}")
        if len(anomalies) > 60:
            A(f"- ... {len(anomalies)-60} more (see full CSV)")
    else:
        A("- none")
    A("\n## 7. Files")
    A("- `checkpoints/stage_1/summary_105_cells.csv`, `replicates_all.parquet`, `manifest_stage1.json`, `run_log.jsonl`\n"
      "- `figures/stage_1/fig1_diagnostic_calibration_logit|fig2_error_decomposition|fig3_kernel_acf_vs_oracle` (.png 300 DPI + .pdf)\n"
      "- `oracles/kernel_acf_oracles.npz`, `oracle_lambda_tr.csv`, `sn_pivot_cdf.npz`; `reports/stage_1/part1a_results.json`")
    txt = "\n".join(L)
    return txt


def finalize(root=None, R=500, B=499, engine=True, shard_size=50, engine_R=300):
    global ROOT
    if root:
        ROOT = root
    import matplotlib; matplotlib.use("Agg")
    paths = P(ROOT)
    cfgs = pilot_configs()
    store = ShardStore(paths["ckpt"], LOCAL_TMP + "/stage1_pilot")
    tasks = make_tasks(cfgs, R, shard_size, "pilot", kernels=C.KERNELS, B=B)
    ok = [t for t in tasks if store.verify_drive(t["name"])]
    if len(ok) < len(tasks):
        log(f"WARNING: only {len(ok)}/{len(tasks)} pilot shards verified -- report will be PARTIAL")
    df = load_all(store, tasks)
    df.to_parquet(f"{paths['ckpt']}/replicates_all.parquet", index=False)
    odf = pd.read_csv(f"{paths['oracles']}/oracle_lambda_tr.csv")
    a1 = json.load(open(f"{paths['reports']}/part1a_results.json"))
    cs = cell_summary(df, cfgs, odf)
    cs.to_csv(f"{paths['ckpt']}/summary_105_cells.csv", index=False)
    sc = arm_scorecard(cs, "05")
    tests_ok = all(t["passed"] for t in a1["tests"]) and all(s["passed"] for s in a1.get("supplementary", []))
    verdict = gate_verdict(sc, tests_ok)
    anomalies = anomaly_list(cs, sc, verdict["winner"] or "satpsd")
    esum = None
    if engine:
        ecfg = [dict(config_id=100, dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.0, rho_y=0.0), dict(config_id=101, dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.6, rho_y=0.6)]
        et = make_tasks(ecfg, engine_R, shard_size, "engine", kernels=("gaussian", "energy_q1.0"), B=B)
        edf = load_all(store, et)
        if len(edf):
            esum = engine_summary(edf)
    # figures
    log("figures ...")
    fig1(cs, sc, paths); fig2(cs, paths); fig3(cs, df, odf, paths)
    # run info
    runs = [json.loads(l) for l in open(f"{paths['ckpt']}/run_log.jsonl")] if os.path.exists(f"{paths['ckpt']}/run_log.jsonl") else []
    num = df.select_dtypes(include=[np.number])
    man = f"{paths['ckpt']}/manifest_stage1.json"
    ms = json.load(open(man)) if os.path.exists(man) else {}
    wt = 0.0
    for t in ok:
        try:
            wt += json.load(open(store.ds(t["name"]))).get("runtime_s", 0.0)
        except Exception:
            pass
    run_info = dict(n_invocations=len(runs), n_resumed=sum(1 for r in runs if r.get("skipped_ok", 0) + r.get("synced_local", 0) > 0),
                    pilot_cpu_hours=wt / 3600, pilot_wall_min=sum(r.get("wall_s", 0.0) for r in runs) / 60,
                    nan_inf=f"NaN={int(num.isna().sum().sum())} (spectral/diag columns), inf={int(np.isinf(num.to_numpy()).sum())}",
                    manifest_status=f"{ms.get('n_shards','?')} shards verified (sha256 + rows), {ms.get('rows_total','?')} rows; {len(ok)}/{len(tasks)} pilot shards verified at report time")
    txt = build_report(paths, a1, df, cs, sc, verdict, anomalies, esum, run_info, R, B)
    out = f"{paths['reports']}/send_to_claude.md"
    open(out, "w").write(txt)
    kb = len(txt.encode()) / 1024
    log(f"report written: {out} ({kb:.1f} KB)")
    if kb > 50:
        log("NOTE: report >50 KB; consider trimming section 5")
    return dict(report=out, kb=kb, verdict=verdict, scorecard=sc)


# ======================================================================================
# 11. GATE 1b  (pre-registered; held-out configs, fresh seeds, leakage-free w.r.t. Stage 2 tuning set)
# ======================================================================================
STAGE_ID_1B = 11
G1B_KERNELS = ("gaussian", "laplacian", "energy_q1.0")
G1B_VARIANTS = {"s2d": dict(stretch=2, floor=True, demean=True),    # PRIMARY (pre-registered selection rule below)
                "s4d": dict(stretch=4, floor=True, demean=True),    # sensitivity: longer window + demeaning
                "s2": dict(stretch=2, floor=True, demean=False)}    # sensitivity: isolates the demeaning adjustment
G1B_ARMS = {"base_tr": "pred_base_tr_{a}", "tr_floor": "pred_s2d_tr_{a}", "sat_floor": "pred_s2d_sat_{a}",
            "sens_s4d_tr": "pred_s4d_tr_{a}", "sens_s4d_sat": "pred_s4d_sat_{a}",
            "sens_s2_tr": "pred_s2_tr_{a}", "sens_s2_sat": "pred_s2_sat_{a}"}
G1B_GATED = ("tr_floor", "sat_floor")
G1B_NAME = {"base_tr": "lambda_tr_implied (unfloored, audited Stage-1 arm 1)", "tr_floor": "lambda_tr_implied + M-floor (PSD, demeaned)",
            "sat_floor": "lambda_sat_psd + M-floor (PSD, demeaned)", "sens_s4d_tr": "sens: tr, L=4M, demeaned", "sens_s4d_sat": "sens: sat, L=4M, demeaned",
            "sens_s2_tr": "sens: tr, L=2M, no demean", "sens_s2_sat": "sens: sat, L=2M, no demean"}

# design-selection evidence: OLD Stage-1 DGP1 configs (15 cfg x 3 kernels), fresh seeds (stage_id 97), R=50, truth = Stage-1 R=500 table
G1B_SELECTION_EVIDENCE = [
    dict(variant="unfloored (Stage-1 arm 1)", arm="tr", iid_pred_d1_5_20=[0.05, 0.05, 0.05], false_safe=7, rmse_prob=0.163),
    dict(variant="floor, L=1M, no demean", arm="sat", iid_pred_d1_5_20=[0.049, 0.043, 0.038], false_safe=0, rmse_prob=0.077),
    dict(variant="floor, L=2M, no demean", arm="sat", iid_pred_d1_5_20=[0.048, 0.036, 0.025], false_safe=0, rmse_prob=0.048),
    dict(variant="floor, L=4M, no demean (Stage-1 SUPP arm)", arm="sat", iid_pred_d1_5_20=[0.041, 0.024, 0.009], false_safe=0, rmse_prob=0.062),
    dict(variant="floor, L=1M, demean", arm="sat", iid_pred_d1_5_20=[0.053, 0.051, 0.053], false_safe=0, rmse_prob=0.067),
    dict(variant="floor, L=2M, demean  <-- PRE-REGISTERED PRIMARY", arm="sat", iid_pred_d1_5_20=[0.057, 0.051, 0.049], false_safe=0, rmse_prob=0.029),
    dict(variant="floor, L=2M, demean", arm="tr", iid_pred_d1_5_20=[0.057, 0.053, 0.056], false_safe=0, rmse_prob=0.030),
    dict(variant="floor, L=4M, demean", arm="sat", iid_pred_d1_5_20=[0.056, 0.048, 0.034], false_safe=0, rmse_prob=0.024),
    dict(variant="NO floor, L=4M, demean", arm="sat", iid_pred_d1_5_20=[0.051, 0.052, 0.053], false_safe=7, rmse_prob=0.154)]

G1B_PREREG = dict(
    title="Gate 1b pre-registration", stage="1b",
    selection_rule=("Primary variant fixed BEFORE Gate-1b data: among PSD-Parzen floored variants with 0 false-safe cells and iid predicted size in "
                    "[0.04,0.07] at d=1,5,20 (old Stage-1 DGP1 configs, fresh seeds), take lowest Satterthwaite prob-RMSE -> L=2*M_f with demeaning (s2d)."),
    primary_variant=G1B_VARIANTS["s2d"], sensitivity_variants={k: v for k, v in G1B_VARIANTS.items() if k != "s2d"},
    demeaning_adjustment="Parzen window multiplied by kappa = 1/(1 - W/n), W = sum_{h=-L}^{L} w(h/L) (first-order undo of sample-mean-centring bias); tr0 / nu0 untouched (they are the permutation-null moments)",
    floor="M_s = max(2*m_hat_s, ceil(n_s^(1/3)))", arms_gated=list(G1B_GATED), baseline="base_tr",
    apples_to_apples="tr_floor and sat_floor share the same PSD operator, M-floor, demeaning, c0 and nu0 (U-corrected); only nu differs (nu0 vs nu_LR)",
    configs="AR(1) rho in {0,0.15,0.45,0.75} x d in {1,5,20}; DGP2 (0.10,0.55) d=5; GARCH(0.12,0.82) d=1; kernels gaussian/laplacian/energy_q1.0; n=250/250; R=500; B=499; seed namespace stage_id=11",
    excluded_for_stage2_leakage="rho=0.7 and GARCH(0.10,0.85) never touched",
    pass_rules=dict(false_safe="0 cells with pred_0.05 <= 0.075 and obs_0.05 > 0.10 (all 42 cells)",
                    spearman="mean within-kernel-family Spearman >= 0.85", slope="logit slope in [0.80,1.25] on non-saturated cells (obs_0.05 in [0.005,0.99])",
                    rmse_gain="prob-scale RMSE gain >= 20% over base_tr with 95% cluster-bootstrap CI (14 config clusters, 2000 draws) excluding 0",
                    iid="all 9 iid cells (rho=0; d=1,5,20; 3 kernels): mean predicted size at 0.05 in [0.03,0.10]"),
    winner_rule="if both gated arms pass: tr_floor unless sat_floor beats it in prob-RMSE with CI excluding 0 (parsimony); if one passes: that one; else Gate 1b fails",
    t6_ledger="T6 budget = 2-process wall-clock <= 15 h (user clarification): Stage 3 extrapolation 15.9 single-core h = ~8 h wall -> PASS")


def gate1b_configs(nx=250, ny=250):
    cfgs, cid = [], 200
    for d in (1, 5, 20):
        for rho in (0.0, 0.15, 0.45, 0.75):
            cfgs.append(dict(config_id=cid, dgp="dgp1", d=d, nx=nx, ny=ny, rho_x=rho, rho_y=rho, label=f"DGP1 rho={rho:+.2f} d={d}")); cid += 1
    cfgs.append(dict(config_id=cid, dgp="dgp2", d=5, nx=nx, ny=ny, rho_x=0.10, rho_y=0.55, label="DGP2 (+0.1,+0.55) d=5")); cid += 1
    cfgs.append(dict(config_id=cid, dgp="dgp3", d=1, nx=nx, ny=ny, rho_x=float("nan"), rho_y=float("nan"), alpha=0.12, beta=0.82,
                     label="DGP3 GARCH(0.12,0.82) d=1"))
    return cfgs


def g1b_shard(task):
    cfg, kernels, B = task["cfg"], task["kernels"], task["B"]
    seed, st = task.get("master_seed", MASTER_SEED), task.get("stage_id", STAGE_ID_1B)
    cid, nx, ny = cfg["config_id"], cfg["nx"], cfg["ny"]
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        X, Y = G.generate_pair(cfg, C.make_rng(seed, st, cid, rep, "data"))
        t_rep = time.perf_counter()
        D = C.pairwise_dist(X, Y)
        sigma = C.median_bandwidth(D)
        W = C.perm_matrix(C.make_rng(seed, st, cid, rep, "perm"), nx, ny, B)
        t_shared = (time.perf_counter() - t_rep) * 1000.0
        for kernel in kernels:
            t0 = time.perf_counter()
            K = C.kernel_matrix(D, kernel, sigma)
            dg = C.gate1b_diagnostics(K, nx, ny, G1B_VARIANTS)
            T_obs = C.mmd2_biased(K, nx)
            p = C.pvalue(T_obs, C.quad_rows(W, K))
            row = dict(config_id=cid, rep_id=rep, kernel=kernel, dgp=cfg["dgp"], d=cfg["d"], rho_x=cfg["rho_x"], rho_y=cfg["rho_y"],
                       nx=nx, ny=ny, p_value=p, stat=T_obs, sigma=sigma)
            row.update(dg)
            row["b_hat_x"], row["b_hat_y"] = row.pop("b_cb_x"), row.pop("b_cb_y")
            row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0 + t_shared / len(kernels)
            rows.append(row)
    return pd.DataFrame(rows)


def g1b_oracles(paths, cfgs, N=50000, H=300):
    f_csv = f"{paths['oracles']}/oracle_lambda_tr_gate1b.csv"
    if os.path.exists(f_csv):
        return pd.read_csv(f_csv)
    specs, seen = [], set()
    for c in cfgs:
        if c["dgp"] == "dgp3":
            specs.append((f"garch_a{c['alpha']:.2f}_b{c['beta']:.2f}_d{c['d']}", dict(dgp="dgp3", d=c["d"], alpha=c["alpha"], beta=c["beta"])))
            continue
        for rho in (c["rho_x"], c["rho_y"]):
            key = f"var1_d{c['d']}_rho{rho:+.2f}"
            if key not in seen:
                seen.add(key); specs.append((key, dict(dgp="dgp1", d=c["d"], rho_x=rho, rho_y=rho)))
    rows = []
    for idx, (key, cfg) in enumerate(specs):
        path = G.generate_long_path(cfg, N, C.make_rng(MASTER_SEED, 92, 500 + idx, 0, "data"))
        sigma, R = oracle_for_path(path, C.make_rng(MASTER_SEED, 92, 500 + idx, 1, "data"), H=H, kernels=G1B_KERNELS)
        for k in G1B_KERNELS:
            lam, m, M = oracle_lambda(R[k], N)
            rows.append(dict(key=key, kernel=k, sigma=sigma, R0=R[k][0], lambda_tr_oracle=lam, m_hat_oracle=m))
    df = pd.DataFrame(rows); df.to_csv(f_csv, index=False)
    return df


def g1b_oracle_lookup(odf, cfg, kernel):
    if cfg["dgp"] == "dgp3":
        key = f"garch_a{cfg['alpha']:.2f}_b{cfg['beta']:.2f}_d{cfg['d']}"
        r = odf[(odf.key == key) & (odf.kernel == kernel)]
        return float(r.lambda_tr_oracle.iloc[0]) if len(r) else np.nan
    return oracle_lookup(odf, cfg, kernel)


def run_gate1b(root=None, R=500, B=499, shard_size=50, n_workers=2, configs=None, stop_after=None):
    global ROOT
    if root:
        ROOT = root
    paths = P(ROOT)
    limit_threads()
    ck = f"{ROOT}/checkpoints/stage_1b"
    os.makedirs(ck, exist_ok=True)
    pre = f"{paths['reports']}/gate1b_preregistration.json"
    body = json.dumps(dict(G1B_PREREG, selection_evidence=G1B_SELECTION_EVIDENCE), sort_keys=True, default=str)
    sha = hashlib.sha256(body.encode()).hexdigest()
    if not os.path.exists(pre):
        jdump(dict(G1B_PREREG, selection_evidence=G1B_SELECTION_EVIDENCE, written=now(), sha256_of_body=sha), pre)
        log(f"pre-registration written BEFORE any Gate-1b data: {pre} (sha256 {sha[:12]})")
    else:
        log(f"pre-registration already on Drive: {pre}")
    cfgs = configs or gate1b_configs()
    t0 = time.time(); g1b_oracles(paths, cfgs); log(f"gate-1b oracles ready ({time.time()-t0:.0f}s)")
    store = ShardStore(ck, LOCAL_TMP + "/stage1b")
    tasks = make_tasks(cfgs, R, shard_size, "g1b", kernels=G1B_KERNELS, B=B)
    log(f"GATE 1b: {len(cfgs)} configs x {len(G1B_KERNELS)} kernels = {len(cfgs)*len(G1B_KERNELS)} cells, R={R}, B={B}, {len(tasks)} shards, workers={n_workers}")
    st = run_sharded(store, tasks, "g1b_shard", n_workers=n_workers, stop_after=stop_after, tag="g1b")
    with open(f"{ck}/run_log.jsonl", "a") as f:
        f.write(json.dumps(dict(time=now(), part="gate1b", **st), default=str) + "\n")
    man = [dict(name=t["name"], sha256=json.load(open(store.ds(t["name"])))["sha256"], rows=json.load(open(store.ds(t["name"])))["rows"])
           for t in tasks if store.verify_drive(t["name"])]
    jdump(dict(created=now(), n_shards=len(man), rows_total=int(sum(m["rows"] for m in man)), shards=man), f"{ck}/manifest_gate1b.json")
    log(f"GATE 1b run finished: {len(man)}/{len(tasks)} shards verified")
    return st


# ---------------------------------- scoring ----------------------------------
def g1b_cell_summary(df, cfgs, odf):
    cmap = {c["config_id"]: c for c in cfgs}
    rows = []
    for (cid, kern), g in df.groupby(["config_id", "kernel"]):
        c = cmap[cid]; Rn = len(g)
        r = dict(config_id=cid, label=c["label"], dgp=c["dgp"], d=c["d"], rho_x=c["rho_x"], rho_y=c["rho_y"], kernel=kern, R=Rn)
        for al, sfx in ((0.01, "01"), (0.05, "05"), (0.10, "10")):
            r[f"size{sfx}"] = float(np.mean(g.p_value <= al)); r[f"mcse{sfx}"] = float(math.sqrt(al * (1 - al) / Rn))
        r["sigma_mean"] = float(g.sigma.mean()); r["sigma_cv"] = float(g.sigma.std() / g.sigma.mean())
        for a, pat in G1B_ARMS.items():
            for sfx in ("01", "05", "10"):
                r[f"{a}_{sfx}"] = float(g[pat.format(a=sfx)].mean())
            r[f"{a}_05_sd"] = float(g[pat.format(a="05")].std())
        r["lam_base"] = float(g.lambda_tr_base.mean()); r["lam_s2d"] = float(g.lambda_s2d.mean())
        r["lam_oracle"] = g1b_oracle_lookup(odf, c, kern)
        r["m_hat_med"] = float(np.median(np.r_[g.m_hat_x, g.m_hat_y]))
        r["clip_s2d_pct"] = 100 * float((g.clip_s2d > 0).mean())
        r["n_nan"] = int(g[["p_value", "lambda_tr_base", "pred_s2d_sat_05", "pred_s2d_tr_05"]].isna().sum().sum())
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["config_id", "kernel"]).reset_index(drop=True)


def g1b_score(cs, n_boot=2000, seed=11):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    obs = cs.size05.values
    ns = (obs >= 0.005) & (obs <= 0.99)
    lobs = lg(np.clip(obs, 1e-3, 1 - 1e-3), 1e-9)
    clusters = cs.config_id.values; uc = np.unique(clusters)
    idx_by = {u: np.where(clusters == u)[0] for u in uc}
    iid = ((cs.rho_x == 0) & (cs.rho_y == 0)).values
    out, sq = {}, {}
    for a in G1B_ARMS:
        pr = cs[f"{a}_05"].values
        lpr = lg(pr)
        A = np.vstack([lpr[ns], np.ones(ns.sum())]).T
        beta, *_ = np.linalg.lstsq(A, lobs[ns], rcond=None)
        fam = {k: float(spearmanr(g.size05, g[f"{a}_05"]).statistic) for k, g in cs.groupby("kernel")}
        fs = (pr <= 0.075) & (obs > 0.10)
        out[a] = dict(name=G1B_NAME[a], slope=float(beta[0]), intercept=float(beta[1]), n_nonsat=int(ns.sum()),
                      rmse_prob=float(np.sqrt(np.mean((pr - obs) ** 2))), rmse_prob_nonsat=float(np.sqrt(np.mean((pr[ns] - obs[ns]) ** 2))),
                      rmse_logit_nonsat=float(np.sqrt(np.mean((lobs[ns] - lpr[ns]) ** 2))), bias_prob=float(np.mean(pr - obs)),
                      spearman_mean=float(np.nanmean(list(fam.values()))), spearman_min=float(np.nanmin(list(fam.values()))), spearman_by_family=fam,
                      n_pred_safe=int((pr <= 0.075).sum()), n_false_safe=int(fs.sum()),
                      false_safe_cells=[f"{cs.label.iloc[i]} / {cs.kernel.iloc[i]} (pred {pr[i]:.3f}, obs {obs[i]:.3f})" for i in np.where(fs)[0]],
                      iid_min=float(pr[iid].min()), iid_max=float(pr[iid].max()), iid_mean=float(pr[iid].mean()),
                      iid_pass=bool(np.all((pr[iid] >= 0.03) & (pr[iid] <= 0.10))))
        sq[a] = (pr - obs) ** 2
    def boot(f):
        v = []
        for _ in range(n_boot):
            samp = rng.choice(uc, size=len(uc), replace=True)
            ii = np.concatenate([idx_by[u] for u in samp]); v.append(f(ii))
        return [float(x) for x in np.quantile(v, [0.025, 0.975])]
    for a in G1B_ARMS:
        if a == "base_tr":
            continue
        out[a]["gain_vs_base"] = float(1 - out[a]["rmse_prob"] / out["base_tr"]["rmse_prob"])
        out[a]["gain_vs_base_ci"] = boot(lambda ii: 1 - math.sqrt(sq[a][ii].mean()) / math.sqrt(sq["base_tr"][ii].mean()))
    # apples-to-apples: sat_floor vs tr_floor (positive = Sat better)
    for s_, t_ in (("sat_floor", "tr_floor"), ("sens_s4d_sat", "sens_s4d_tr"), ("sens_s2_sat", "sens_s2_tr")):
        out[s_]["gain_vs_trsame"] = float(1 - out[s_]["rmse_prob"] / out[t_]["rmse_prob"])
        out[s_]["gain_vs_trsame_ci"] = boot(lambda ii, s_=s_, t_=t_: 1 - math.sqrt(sq[s_][ii].mean()) / math.sqrt(sq[t_][ii].mean()))
        out[s_]["delta_rmse_prob_vs_trsame"] = float(out[t_]["rmse_prob"] - out[s_]["rmse_prob"])
    # demeaning isolation: s2 (no demean) vs primary s2d
    out["_demean_effect"] = dict(
        tr_iid_mean_demean=out["tr_floor"]["iid_mean"], tr_iid_mean_nodemean=out["sens_s2_tr"]["iid_mean"],
        sat_iid_mean_demean=out["sat_floor"]["iid_mean"], sat_iid_mean_nodemean=out["sens_s2_sat"]["iid_mean"])
    return out


def g1b_verdict(sc):
    v = {}
    for a in G1B_GATED:
        s = sc[a]; ci = s["gain_vs_base_ci"]
        v[a] = {"zero_false_safe": s["n_false_safe"] == 0, "spearman>=0.85": s["spearman_mean"] >= 0.85,
                "slope_in_[0.8,1.25]": 0.80 <= s["slope"] <= 1.25, "rmse_gain>=20%&CI>0": (s["gain_vs_base"] >= 0.20 and ci[0] > 0),
                "iid_in_[0.03,0.10]": s["iid_pass"]}
    passed = [a for a in G1B_GATED if all(v[a].values())]
    if len(passed) == 2:
        ci = sc["sat_floor"]["gain_vs_trsame_ci"]
        win = "sat_floor" if ci[0] > 0 else "tr_floor"
        reason = ("both gated arms pass; sat_floor beats tr_floor with CI excluding 0 -> lock Satterthwaite" if win == "sat_floor"
                  else "both gated arms pass; Satterthwaite's 2nd moment adds no CI-significant gain -> lock the simpler scale-only tr_floor")
    elif len(passed) == 1:
        win, reason = passed[0], "only this arm passes all pre-registered rules"
    else:
        win, reason = None, "no gated arm passes all pre-registered rules"
    return dict(per_arm=v, winner=win, reason=reason, gate_pass=win is not None)


def g1b_figure(cs, sc, paths, R):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(G1B_KERNELS, ["#1b9e77", "#d95f02", "#e7298a"]))
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    obs = cs.size05.values; lobs = lg(np.clip(obs, 1e-3, 1 - 1e-3), 1e-9)
    for ax, a in zip(axs[:3], ("base_tr", "tr_floor", "sat_floor")):
        lpr = lg(cs[f"{a}_05"])
        for k in G1B_KERNELS:
            for dg_, mk in (("dgp1", "o"), ("dgp2", "s"), ("dgp3", "^")):
                m = ((cs.kernel == k) & (cs.dgp == dg_)).values
                ax.scatter(lpr[m], lobs[m], c=cols[k], marker=mk, s=34, edgecolor="k", linewidth=.3, label=k if dg_ == "dgp1" else None)
        lim = [lg(0.003, 1e-9), lg(0.9997, 1e-9)]
        ax.plot(lim, lim, "k--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim); _prob_ticks(ax)
        ax.axvspan(lim[0], lg(0.075, 1e-9), ymin=(lg(0.10, 1e-9) - lim[0]) / (lim[1] - lim[0]), ymax=1, color="red", alpha=.08)
        s = sc[a]
        t = f"slope {s['slope']:.2f} (non-sat n={s['n_nonsat']})\nRMSE prob {s['rmse_prob']:.3f}  Spearman {s['spearman_mean']:.2f}\nfalse-safe {s['n_false_safe']}/{s['n_pred_safe']}"
        if a != "base_tr":
            t += f"\ngain vs base {100*s['gain_vs_base']:.0f}% [{100*s['gain_vs_base_ci'][0]:.0f},{100*s['gain_vs_base_ci'][1]:.0f}]"
        ax.text(.03, .97, t, transform=ax.transAxes, va="top", fontsize=8, bbox=dict(fc="w", ec="grey", alpha=.9))
        ax.set_title(G1B_NAME[a], fontsize=8.5); ax.set_xlabel("predicted size (logit)"); ax.set_ylabel("observed permutation size (logit)")
    axs[0].legend(fontsize=7, title="circle AR(1), square DGP2, triangle GARCH", title_fontsize=7, loc="lower right")
    ax = axs[3]
    iid = cs[(cs.rho_x == 0) & (cs.rho_y == 0)].copy(); iid["lab"] = iid.kernel.str[:3] + " d" + iid.d.astype(str)
    iid = iid.sort_values(["d", "kernel"]); xs = np.arange(len(iid)); w = .2
    for j, (a, c) in enumerate((("base_tr", "#999"), ("tr_floor", "#4c72b0"), ("sat_floor", "#dd8452"))):
        ax.bar(xs + (j - 1) * w, iid[f"{a}_05"], w, color=c, label=a)
    ax.plot(xs, iid.size05, "k_", ms=14, mew=2, label="observed perm size")
    ax.axhline(0.05, c="k", lw=.6, ls=":"); ax.set_xticks(xs); ax.set_xticklabels(iid.lab, rotation=90, fontsize=7)
    ax.set_title("iid (rho=0) calibration check", fontsize=9); ax.set_ylabel("size at alpha=.05"); ax.legend(fontsize=7)
    fig.suptitle(f"Fig 4. Gate 1b (held-out configs, {len(cs)} cells, R={R})"); fig.tight_layout()
    _save(fig, paths, "fig4_gate1b_calibration"); plt.close(fig)


def build_gate1b_report(paths, cs, sc, verdict, run_info, R, B):
    L = []; A = L.append
    A("# Gate 1b audit report (send_to_claude_gate1b.md)\n")
    A(f"Generated {now()} | master seed {MASTER_SEED} | seed namespace stage_id={STAGE_ID_1B} | pre-registration: `reports/stage_1/gate1b_preregistration.json`\n")
    A("## 1. Run metadata")
    pf = platform_info()
    A(f"- Python {pf['python']} | numpy {pf['numpy']} | scipy {pf['scipy']} | CPU {pf['cpu_model']} (cpu_count {pf['cpu_count']}) | dtype float64 | threads {pf['threads']}")
    A(f"- Design: {cs.config_id.nunique()} held-out configs x {cs.kernel.nunique()} kernels = {len(cs)} cells; n_x=n_y=250, R={R}, B={B}; spectral arm off; "
      f"{run_info['rows']:,} replicate-kernel rows; NaN count in key columns = {int(cs.n_nan.sum())}")
    A(f"- Compute: {run_info['cpu_hours']:.2f} worker-hours; {run_info['n_invocations']} invocation(s), {run_info['n_resumed']} resumed; "
      f"{run_info['verified']}/{run_info['n_tasks']} shards verified (sha256).")
    A("- T6 ledger: budget = 2-process wall-clock <= 15 h (user clarification) -> Stage 3 = 15.9 single-core h = ~8 h wall: PASS.")
    A("- Pre-registered primary variant `s2d`: Parzen truncation L = 2*M_f, M_f = max(2 m_hat, ceil(n^(1/3))), window scaled by kappa = 1/(1-W/n) (demeaning). "
      "Sensitivity: `s4d` (L=4M_f, demeaned), `s2` (L=2M_f, no demeaning).\n")
    A("## 2. Gate 1b scorecard (alpha=0.05; 42 cells)")
    A("| arm | slope [non-sat n] | RMSE prob | RMSE prob non-sat | RMSE logit non-sat | bias prob | Spearman mean/min | false-safe / pred-safe | iid pred range (mean) | gain vs base_tr [95% CI] | Sat vs same-window tr: gain [CI] |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for a in G1B_ARMS:
        s = sc[a]
        g1 = "-" if a == "base_tr" else f"{100*s['gain_vs_base']:.0f}% [{100*s['gain_vs_base_ci'][0]:.0f}, {100*s['gain_vs_base_ci'][1]:.0f}]"
        g2 = "-" if "gain_vs_trsame" not in s else f"{100*s['gain_vs_trsame']:.0f}% [{100*s['gain_vs_trsame_ci'][0]:.0f}, {100*s['gain_vs_trsame_ci'][1]:.0f}] (dRMSE {s['delta_rmse_prob_vs_trsame']:+.4f})"
        A(f"| {s['name']} | {s['slope']:.2f} [{s['n_nonsat']}] | {s['rmse_prob']:.3f} | {s['rmse_prob_nonsat']:.3f} | {s['rmse_logit_nonsat']:.2f} | {s['bias_prob']:+.3f} | "
          f"{s['spearman_mean']:.3f}/{s['spearman_min']:.3f} | {s['n_false_safe']}/{s['n_pred_safe']} | {s['iid_min']:.3f}-{s['iid_max']:.3f} ({s['iid_mean']:.3f}) | {g1} | {g2} |")
    A("\nWithin-family Spearman: " + "; ".join(f"{G1B_NAME[a].split(' (')[0]}: " + ", ".join(f"{k.replace('energy_q','E')} {v:.3f}" for k, v in sc[a]['spearman_by_family'].items()) for a in ("base_tr", "tr_floor", "sat_floor")))
    for a in ("base_tr",) + G1B_GATED:
        if sc[a]["false_safe_cells"]:
            A(f"\nFalse-safe cells for {a}: " + "; ".join(sc[a]["false_safe_cells"][:15]))
    A("\n## 3. Pre-registered pass rules")
    for a in G1B_GATED:
        A(f"- {G1B_NAME[a]}: " + ", ".join(f"{k}={'ok' if x else 'FAIL'}" for k, x in verdict["per_arm"][a].items()))
    A(f"\n**Gate 1b outcome:** winner = {verdict['winner']}; {verdict['reason']}; gate_pass = {verdict['gate_pass']} (final sign-off by Claude audit)\n")
    A("## 4. iid (rho=0) and demeaning check (mean predicted size at alpha=.05 vs observed permutation size)")
    iid = cs[(cs.rho_x == 0) & (cs.rho_y == 0)]
    A("| cell | observed | base_tr | tr_floor | sat_floor | sens s2 tr (no demean) | sens s2 sat (no demean) | lam_hat base / s2d |\n|---|---|---|---|---|---|---|---|")
    for _, r in iid.iterrows():
        A(f"| d={r.d} {r.kernel} | {r.size05:.3f} | {r.base_tr_05:.3f} | {r.tr_floor_05:.3f} | {r.sat_floor_05:.3f} | {r.sens_s2_tr_05:.3f} | {r.sens_s2_sat_05:.3f} | {r.lam_base:.3f} / {r.lam_s2d:.3f} |")
    A("\n## 5. Design-selection evidence (old Stage-1 DGP1 configs, fresh seeds, R=50; truth = Stage-1 R=500)")
    A("| variant | arm | iid pred d=1/5/20 | false-safe (of 45) | prob RMSE |\n|---|---|---|---|---|")
    for e in G1B_SELECTION_EVIDENCE:
        A(f"| {e['variant']} | {e['arm']} | {'/'.join(f'{x:.3f}' for x in e['iid_pred_d1_5_20'])} | {e['false_safe']} | {e['rmse_prob']:.3f} |")
    A("\n## 6. All 42 cells (observed vs mean predicted size at alpha=.05; full table: `checkpoints/stage_1b/summary_gate1b_cells.csv`)")
    A("| cell | obs .01/.05/.10 | base_tr | tr_floor | sat_floor | sens s4d sat | lam base [s2d] (oracle) | m_hat med | clip% |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in cs.iterrows():
        lo = "nan" if not np.isfinite(r.lam_oracle) else f"{r.lam_oracle:.2f}"
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | {r.size01:.3f}/{r.size05:.3f}/{r.size10:.3f} | {r.base_tr_05:.2f}±{r.base_tr_05_sd:.2f} | {r.tr_floor_05:.2f}±{r.tr_floor_05_sd:.2f} | "
          f"{r.sat_floor_05:.2f}±{r.sat_floor_05_sd:.2f} | {r.sens_s4d_sat_05:.2f} | {r.lam_base:.2f} [{r.lam_s2d:.2f}] ({lo}) | {r.m_hat_med:.0f} | {r.clip_s2d_pct:.0f} |")
    an = []
    for _, r in cs.iterrows():
        if r.rho_x == 0 and r.rho_y == 0 and not (0.02 <= r.size05 <= 0.08):
            an.append(f"IID observed size off: {r.label} {r.kernel}: {r.size05:.3f}")
        if r.clip_s2d_pct > 10:
            an.append(f"HIGH CLIP: {r.label} {r.kernel}: {r.clip_s2d_pct:.0f}%")
        if r.n_nan:
            an.append(f"NaN: {r.label} {r.kernel}")
        for a in G1B_GATED:
            e = r[f"{a}_05"] - r.size05
            if abs(e) > 0.15:
                an.append(f"LARGE ERROR ({a}): {r.label} {r.kernel}: pred {r[f'{a}_05']:.3f} vs obs {r.size05:.3f}")
    d1 = cs[cs.dgp == "dgp1"]
    for (d, k), g in d1.groupby(["d", "kernel"]):
        g = g.sort_values("rho_x")
        for (_, a_), (_, b_) in zip(g.iterrows(), list(g.iterrows())[1:]):
            if b_.size05 < a_.size05 - 2 * math.sqrt(a_.mcse05 ** 2 + b_.mcse05 ** 2):
                an.append(f"MONOTONICITY: d={d} {k}: size({a_.rho_x:+.2f})={a_.size05:.3f} > size({b_.rho_x:+.2f})={b_.size05:.3f}")
    A("\n## 7. Auto-generated anomaly list")
    A("\n".join(f"- {x}" for x in an[:50]) if an else "- none")
    return "\n".join(L)


def finalize_gate1b(root=None, R=500, B=499, shard_size=50):
    global ROOT
    if root:
        ROOT = root
    paths = P(ROOT)
    ck = f"{ROOT}/checkpoints/stage_1b"
    cfgs = gate1b_configs()
    store = ShardStore(ck, LOCAL_TMP + "/stage1b")
    tasks = make_tasks(cfgs, R, shard_size, "g1b", kernels=G1B_KERNELS, B=B)
    ok = [t for t in tasks if store.verify_drive(t["name"])]
    if len(ok) < len(tasks):
        log(f"WARNING: {len(ok)}/{len(tasks)} shards verified -- PARTIAL report")
    df = load_all(store, tasks)
    df.to_parquet(f"{ck}/replicates_gate1b.parquet", index=False)
    odf = g1b_oracles(paths, cfgs)
    cs = g1b_cell_summary(df, cfgs, odf)
    cs.to_csv(f"{ck}/summary_gate1b_cells.csv", index=False)
    sc = g1b_score(cs)
    verdict = g1b_verdict(sc)
    g1b_figure(cs, sc, paths, R)
    runs = [json.loads(l) for l in open(f"{ck}/run_log.jsonl")] if os.path.exists(f"{ck}/run_log.jsonl") else []
    wt = sum(json.load(open(store.ds(t["name"]))).get("runtime_s", 0.0) for t in ok)
    run_info = dict(rows=len(df), cpu_hours=wt / 3600, n_invocations=len(runs), n_resumed=sum(1 for r in runs if r.get("skipped_ok", 0) + r.get("synced_local", 0) > 0),
                    verified=len(ok), n_tasks=len(tasks))
    txt = build_gate1b_report(paths, cs, sc, verdict, run_info, R, B)
    out = f"{paths['reports']}/send_to_claude_gate1b.md"
    open(out, "w").write(txt)
    kb = len(txt.encode()) / 1024
    log(f"report written: {out} ({kb:.1f} KB)")
    return dict(report=out, kb=kb, verdict=verdict, scorecard=sc)
