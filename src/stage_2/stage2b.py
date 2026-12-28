"""
stage2b.py -- Stage 2B: calibration engines & hyper-parameter lock on HELD-OUT tuning DGPs.  stage_id = 21.
"""
import os, sys, json, time, math, hashlib, shutil, traceback
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import core_mmd_energy as C
import dgps as G
import block_selection as BS
import calibration_methods as CM
import stage1_pipeline as S1

STAGE_ID_2B = 21
MASTER_SEED = S1.MASTER_SEED
KERNELS_2B = ("gaussian", "energy_q1.0")
LOCKED = {"s2d": dict(stretch=2, floor=True, demean=True)}
BAND = (0.025, 0.075)
ROOT = S1.ROOT
log, jdump, now = S1.log, S1.jdump, S1.now


def P3(root=None):
    r = root or ROOT
    d = dict(root=r, src=f"{r}/src", oracles=f"{r}/oracles", ckpt=f"{r}/checkpoints/stage_2b", figs=f"{r}/figures/stage_2b",
             reports=f"{r}/reports/stage_2", ck1b=f"{r}/checkpoints/stage_1b", ck2a=f"{r}/checkpoints/stage_2a")
    for k, v in d.items():
        if k not in ("root", "ck1b", "ck2a"):
            os.makedirs(v, exist_ok=True)
    return d


# ======================================================================================
# 1. held-out tuning grid
# ======================================================================================
def s2b_configs():
    nan = float("nan")
    c = []
    def add(**kw):
        kw["config_id"] = len(c); c.append(kw)
    for d in (1, 5):
        add(dgp="dgp1", d=d, nx=250, ny=250, rho_x=0.0, rho_y=0.0, family="iid", R=500, regime=f"iid d={d}", label=f"iid d={d} n=250")
    for d in (1, 5):
        add(dgp="dgp1", d=d, nx=250, ny=250, rho_x=0.7, rho_y=0.7, family="AR", R=500, regime=f"AR rho=0.70 d={d}", label=f"AR(1) rho=+0.70 d={d} n=250")
    add(dgp="dgp2", d=5, nx=250, ny=250, rho_x=0.25, rho_y=0.70, family="unequal", R=500, regime="unequal (0.25,0.70) d=5", label="DGP2 (0.25,0.70) d=5 n=250")
    for d, vol, nm in ((1, "independent", "GARCH(.10,.85) d=1"), (5, "independent", "GARCH(.10,.85) d=5 indep-vol"), (5, "common", "GARCH(.10,.85) d=5 common-vol")):
        add(dgp="dgp3", d=d, nx=250, ny=250, rho_x=nan, rho_y=nan, alpha=0.10, beta=0.85, vol=vol, family="GARCH", R=500, regime=nm, label=nm + " n=250")
    add(dgp="dgp1", d=5, nx=500, ny=500, rho_x=0.0, rho_y=0.0, family="iid", R=500, regime="iid d=5", label="iid d=5 n=500")
    add(dgp="dgp1", d=5, nx=500, ny=500, rho_x=0.7, rho_y=0.7, family="AR", R=500, regime="AR rho=0.70 d=5", label="AR(1) rho=+0.70 d=5 n=500")
    add(dgp="dgp3", d=1, nx=500, ny=500, rho_x=nan, rho_y=nan, alpha=0.10, beta=0.85, vol="independent", family="GARCH", R=500,
        regime="GARCH(.10,.85) d=1", label="GARCH(.10,.85) d=1 n=500")
    add(dgp="dgp3", d=5, nx=500, ny=500, rho_x=nan, rho_y=nan, alpha=0.10, beta=0.85, vol="common", family="GARCH", R=500,
        regime="GARCH(.10,.85) d=5 common-vol", label="GARCH(.10,.85) d=5 common-vol n=500")
    add(dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.7, rho_y=0.7, family="power", R=500, shift=0.25, mode="sn_power",
        regime="POWER AR rho=0.70 d=5 shift=0.25", label="POWER AR(1) rho=+0.70 d=5 n=250 shift=0.25")
    return c


def size_cfgs(cfgs):
    return [c for c in cfgs if c["family"] != "power"]


# ======================================================================================
# 2. worker
# ======================================================================================
def s2b_shard(task):
    cfg, kernels, B = task["cfg"], task["kernels"], task["B"]
    seed, st = task.get("master_seed", MASTER_SEED), task.get("stage_id", STAGE_ID_2B)
    cid, n = cfg["config_id"], cfg["nx"]
    mode = cfg.get("mode", "full")
    sn = S1.get_sn_sorted(task.get("sn_path"))
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        X, Y = G.generate_pair(cfg, C.make_rng(seed, st, cid, rep, "data"))
        if cfg.get("shift"):
            Y = Y + cfg["shift"]
        t_rep = time.perf_counter()
        D = C.pairwise_dist(X, Y); sigma = C.median_bandwidth(D)
        co = BS.coord_selectors(X, Y)
        rngs = {s: C.make_rng(seed, st, cid, rep, s) for s in ("perm", "dwb", "rcbb", "rsb")}
        t_shared = (time.perf_counter() - t_rep) * 1000.0
        for kernel in kernels:
            t0 = time.perf_counter()
            K = C.kernel_matrix(D, kernel, sigma); Kc = C.block_center(K, n)
            rk = BS.rkhs_selectors(Kc, n, n)
            dg = C.gate1b_diagnostics(K, n, n, LOCKED, Kc=Kc)
            bmap = CM.make_bmap(rk, co, n)
            res, ncalls, nnames = CM.calibrate_2b(K, n, n, rngs, dg, bmap, sn, B=B, mode=mode)
            row = dict(config_id=cid, rep_id=rep, kernel=kernel, dgp=cfg["dgp"], d=cfg["d"], n=n, sigma=sigma,
                       pred_tr_floor_05=dg["pred_s2d_tr_05"], pred_tr_floor_01=dg["pred_s2d_tr_01"], pred_tr_floor_10=dg["pred_s2d_tr_10"],
                       lambda_tr_floor=dg["lambda_s2d"], nu_lr=dg["nu_s2d"], nu0_U=dg["nu0_U"], tr0=dg["tr0"], safeguard_flag=int(dg["clip_s2d"]),
                       n_resample_calls=ncalls, n_names=nnames)
            row.update(res)
            for (sel, cap), v in bmap.items():
                for kind in ("cb", "sb"):
                    row[f"b_{sel}_{cap}_{kind}_x"], row[f"b_{sel}_{cap}_{kind}_y"] = v[kind]
            row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0 + t_shared / len(kernels)
            rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================================
# 3. pre-registration
# ======================================================================================
PREREG = dict(
    title="Stage 2B pre-registration", stage_id=STAGE_ID_2B,
    tuning_dgps="iid (d=1,5); AR(1) rho=0.70 (d=1,5); unequal (0.25,0.70) d=5; GARCH(0.10,0.85) d=1, d=5 indep-vol, d=5 common-vol; n=500: iid d=5, AR 0.70 d=5, GARCH d=1, GARCH d=5 common-vol; "
                "SN power slice AR rho=0.70 d=5 mean shift 0.25 per coordinate; kernels gaussian, energy_q1.0; n=250 (8 configs) and n=500 (4 configs), R=500 each; 24 size cells; B=499",
    leakage="Stage 3 grid parameters (rho in {0,.3,.6,.85,-.5}, GARCH (.15,.80)/(.20,.75), ...) never used here except the rho=0 sanity cell; seeds stage_id=21",
    engines="Perm; DWB (l = b_SB); RCBB (b_CB); RSB (b_SB); fixed-b grid {2,5,10,20,40} for DWB and RCBB (DWB-20 == dwb_f20); 2S-SS-SN eta in {.20,.35,.50} (common grid, one-sided, gap = b_CB, PW cap); "
            "LR-Sat and LR-tr on the LOCKED operator (Parzen L=2 M_f, M_f=max(2 m_hat, ceil(n^(1/3))), kappa=1/(1-W/n), U-corrected c0/nu0)",
    selectors="rkhs_pw_raw (raw), rkhs_planB1_portmanteau (b1), ppw_steelman_x_x2 max-over-coordinates (st); Plan B2 dropped; caps: PW ceil(min(3 sqrt n, n/3)) default, tight floor(sqrt n) robustness",
    sensitivity_not_gated="pdm_*: demeaning-corrected p-values (T* multiplied by kappa=1/(1-W/n), W = window mass of the engine) from the SAME resamples; reported, ranked separately, NOT eligible for the lock without a separate approval",
    candidates="18 = selector {raw,b1,st} x engine {dwb,rcbb,rsb} x cap {pw,ti}",
    lock_rules=dict(
        band="Bradley [0.025,0.075] on empirical size at alpha=0.05; non-frontier = n_eff = n/mean(lambda_tr_floor) >= 25 (all tuning cells expected)",
        eligibility="pass_frac >= 0.90 over the 24 size cells AND paired-McNemar non-inferiority to fixed-20 at rho=0 (DWB -> dwb_f20; RCBB and RSB -> rcbb_f20): exact one-sided p > 0.05 for 'adaptive rejects more', pooled over the 6 iid cells",
        winner="eligible candidate with the smallest RMSE(size - 0.05) over the 24 cells; none eligible -> report best available by (pass_frac, RMSE) and flag Gate 2 as not met",
        selector_cap="selector and cap of the winner",
        cb_vs_sb="under the locked selector/cap compare RCBB (b_CB) vs RSB (b_SB) by (pass_frac, RMSE); tie -> RCBB",
        dwb_mapping="l_n = b_SB (fixed); report in-band status and gap to dwb_f20",
        eta="eta maximising the share of cells in band (SN with locked-selector gap); ties -> higher mean power in the power slice; ties -> 0.35",
        H2="Plan B1 beats PPW(X,X^2) on GARCH iff best-b1 GARCH pass count (10 GARCH cells) > best-st pass count, or equal with >=10% lower GARCH RMSE; otherwise H2 reported as nuanced"),
    threshold_sweep="offline FS/FA vs safe threshold for the locked tr_floor from Stage 1b, Stage 2A and Stage 2B-tuning replicate files",
    seeds=f"SeedSequence({MASTER_SEED}, spawn_key=(21, config_id, rep_id, stream_id))")


# ======================================================================================
# 4. unit checks
# ======================================================================================
def _chk(name, ok, thr, **kw):
    d = dict(test=name, passed=bool(ok), threshold=thr); d.update(kw); return d


def _mini_dataset(cfg, rep=0, kernel="gaussian"):
    n = cfg["nx"]
    X, Y = G.generate_pair(cfg, C.make_rng(MASTER_SEED, 94, cfg["config_id"], rep, "data"))
    D = C.pairwise_dist(X, Y); K = C.kernel_matrix(D, kernel, C.median_bandwidth(D)); Kc = C.block_center(K, n)
    return X, Y, K, Kc


def v1_weights_and_mapping():
    cfg = dict(config_id=0, dgp="dgp1", d=3, nx=250, ny=250, rho_x=0.6, rho_y=0.6)
    X, Y, K, Kc = _mini_dataset(cfg)
    rk, co = BS.rkhs_selectors(Kc, 250, 250), BS.coord_selectors(X, Y)
    bm = CM.make_bmap(rk, co, 250)
    rng = np.random.default_rng(5); mx = 0.0
    for (sel, cap), v in bm.items():
        for eng in CM.ENGS:
            kind = "cb" if eng == "rcbb" else "sb"; bx, by = v[kind]
            W = (C.dwb_weights(rng, 250, 250, 300, bx, by) if eng == "dwb" else C.block_weights(rng, 250, 250, 300, bx, by, "cb" if eng == "rcbb" else "sb"))
            mx = max(mx, np.abs(W[:, :250].sum(1)).max(), np.abs(W[:, 250:].sum(1)).max())
    caps_ok = all(1 <= v[k][i] <= BS.cap_pw(250) for v in bm.values() for k in ("cb", "sb") for i in (0, 1)) and \
              all(bm[(s, "ti")][k][i] <= BS.cap_tight(250) for s in CM.SELS for k in ("cb", "sb") for i in (0, 1))
    return _chk("V1 engine weights sum to 0 per sample for all selector/cap/engine maps; caps respected", mx < 1e-12 and caps_ok, "max |sum w| < 1e-12",
                max_abs_weight_sum=float(mx), caps_ok=bool(caps_ok))


def v2_dedupe_determinism():
    cfg = dict(config_id=1, dgp="dgp3", d=1, nx=250, ny=250, alpha=0.10, beta=0.85, vol="independent", rho_x=float("nan"), rho_y=float("nan"))
    X, Y, K, Kc = _mini_dataset(cfg)
    rk, co = BS.rkhs_selectors(Kc, 250, 250), BS.coord_selectors(X, Y)
    dg = C.gate1b_diagnostics(K, 250, 250, LOCKED, Kc=Kc); bm = CM.make_bmap(rk, co, 250)
    sn = S1.get_sn_sorted()
    r = []
    for _ in range(2):
        rngs = {s: C.make_rng(MASTER_SEED, 94, 9, 0, s) for s in ("perm", "dwb", "rcbb", "rsb")}
        r.append(CM.calibrate_2b(K, 250, 250, rngs, dg, bm, sn))
    same = all((np.isnan(r[0][0][k]) and np.isnan(r[1][0][k])) or r[0][0][k] == r[1][0][k] for k in r[0][0])
    return _chk("V2 de-duplicated engine bank is deterministic; fewer resampling calls than names", same and r[0][1] < r[0][2], "identical outputs; calls < names",
                identical=bool(same), unique_resampling_calls=r[0][1], names=r[0][2])


def v3_demean_scale(R=120):
    """iid, d=1, gaussian: bootstrap-null mean / true null mean for DWB-20 before and after kappa."""
    cfg = dict(config_id=2, dgp="dgp1", d=1, nx=250, ny=250, rho_x=0.0, rho_y=0.0)
    mT, Tsc, ks = [], [], []
    sn = S1.get_sn_sorted()
    for rep in range(R):
        X, Y, K, Kc = _mini_dataset(cfg, rep)
        W = C.dwb_weights(C.make_rng(MASTER_SEED, 94, 2, rep, "dwb"), 250, 250, 499, 20, 20)
        mT.append(C.quad_rows(W, K).mean()); Tsc.append(C.mmd2_biased(K, 250))
    kap = CM.dm_kappa("dwb", 20, 250)
    ratio = float(np.mean(mT) / np.mean(Tsc))
    ok = ratio < 0.95 and 0.92 <= ratio * kap <= 1.08
    return _chk("V3 demeaning bias of DWB-20 null scale at iid and its kappa correction", ok, "raw ratio < 0.95; corrected in [0.92,1.08]",
                mean_Tstar_over_mean_Tobs=ratio, kappa=float(kap), corrected_ratio=float(ratio * kap))


def v4_lr_identity():
    cfg = dict(config_id=3, dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.7, rho_y=0.7)
    X, Y, K, Kc = _mini_dataset(cfg)
    dg = C.gate1b_diagnostics(K, 250, 250, LOCKED, Kc=Kc)
    mx, nf = C.pw_mhat(C.lag_traces(Kc[:250, :250], C.n_lags(250)), 250); my, _ = C.pw_mhat(C.lag_traces(Kc[250:, 250:], C.n_lags(250)), 250)
    tr0, tr02, nz0, _ = C.shortrun_pieces(Kc, 250, 250)
    tr02U = float(np.clip(tr02 - nz0, tr0 ** 2 / 498, tr0 ** 2))
    r = C.psd_variant(Kc, 250, 250, mx, my, tr0, tr02U, C.ALPHAS, 2, True, True)
    t1 = r["lam"] * tr0
    p_sat, p_tr = CM.lr_pvalues(C.mmd2_biased(K, 250), 250, 250, dg)
    c_nu = (t1 / r["nu"]) * r["nu"]
    res = abs(dg["lambda_s2d"] - r["lam"]) / r["lam"] + abs(dg["nu_s2d"] - r["nu"]) / r["nu"] + abs(c_nu - dg["lambda_s2d"] * dg["tr0"]) / t1
    return _chk("V4 LR-Sat uses exactly the locked floored+demeaned Parzen operator (lambda, nu, c*nu = lambda*tr0)", res < 1e-9 and 0 <= p_sat <= 1 and 0 <= p_tr <= 1, "residual < 1e-9",
                residual=float(res), p_lrsat=p_sat, p_lrtr=p_tr)


def v5_kill_resume(paths, tmpdir):
    cfgs = [dict(config_id=0, dgp="dgp1", d=2, nx=100, ny=100, rho_x=0.0, rho_y=0.0, family="iid", R=20),
            dict(config_id=1, dgp="dgp3", d=1, nx=100, ny=100, rho_x=float("nan"), rho_y=float("nan"), alpha=0.1, beta=0.85, vol="independent", family="GARCH", R=20)]
    ex = dict(kernels=KERNELS_2B, B=49, master_seed=MASTER_SEED, stage_id=92, sn_path=f"{paths['oracles']}/sn_pivot_cdf.npz")
    tasks = S1.make_tasks(cfgs, 20, 5, "kr2b", **ex)
    shutil.rmtree(tmpdir, ignore_errors=True)
    A = S1.ShardStore(f"{tmpdir}/A_drive", f"{tmpdir}/A_local"); Bs = S1.ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    S1.run_sharded(A, tasks, "stage2b:s2b_shard", n_workers=1, tag="kr-ref")
    killed = False
    try:
        S1.run_sharded(Bs, tasks, "stage2b:s2b_shard", n_workers=2, stop_after=3, tag="kr-int")
    except S1.SimulatedKill:
        killed = True
    done = [t["name"] for t in tasks if Bs.verify_drive(t["name"])]
    if done:
        with open(Bs.dp(done[0]), "r+b") as f:
            f.truncate(50)
    shutil.rmtree(f"{tmpdir}/B_local", ignore_errors=True); os.makedirs(f"{tmpdir}/B_local")
    Bs = S1.ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    st = S1.run_sharded(Bs, tasks, "stage2b:s2b_shard", n_workers=2, tag="kr-resume")
    def dig(store):
        df = S1.load_all(store, tasks)
        df = df.drop(columns=[c for c in df.columns if "runtime" in c]).sort_values(["config_id", "rep_id", "kernel"]).reset_index(drop=True)
        return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest(), len(df)
    (hA, nA), (hB, nB) = dig(A), dig(Bs)
    return _chk("V5 kill/resume bit-identity (Stage 2B worker, full engine bank)", killed and hA == hB and nA == nB and st["corrupt_recompute"] >= 1, "hashes identical",
                interrupted=killed, rows_ref=nA, rows_resumed=nB, corrupt_detected=st["corrupt_recompute"], sha_ref=hA[:16], sha_resumed=hB[:16])


# ======================================================================================
# 5. run driver
# ======================================================================================
def make_tasks_2b(cfgs, shard_for, **extra):
    tasks = []
    for c in cfgs:
        ss = shard_for(c)
        for sid, lo in enumerate(range(0, c["R"], ss)):
            tasks.append(dict(name=f"s2b_c{c['config_id']:03d}_s{sid:03d}", cfg=c, config_id=c["config_id"], shard_id=sid, rep_lo=lo,
                              rep_hi=min(c["R"], lo + ss), **extra))
    return tasks


def shard_size_for(c):
    return 25 if c["nx"] >= 500 else 50


def run_stage2b(root=None, B=499, n_workers=2, configs=None, stop_after=None, quick_unit=False):
    global ROOT
    if root:
        ROOT = root; S1.ROOT = root
    paths = P3(ROOT)
    S1.limit_threads()
    t0 = time.time()
    pre = f"{paths['reports']}/stage2b_preregistration.json"
    body = json.dumps(PREREG, sort_keys=True, default=str)
    if not os.path.exists(pre):
        jdump(dict(PREREG, written=now(), sha256_of_body=hashlib.sha256(body.encode()).hexdigest()), pre)
        log(f"pre-registration written BEFORE any 2B data: {pre}")
    else:
        log("pre-registration already on Drive")
    sn_path = f"{paths['oracles']}/sn_pivot_cdf.npz"
    if not os.path.exists(sn_path):
        raise FileNotFoundError("oracles/sn_pivot_cdf.npz missing -- run Stage 1 Part 1A first")
    uc = []
    for fn in (v1_weights_and_mapping, v2_dedupe_determinism, lambda: v3_demean_scale(60 if quick_unit else 120), v4_lr_identity,
               lambda: v5_kill_resume(paths, f"{S1.LOCAL_TMP}/_kr2b")):
        t1 = time.time()
        try:
            r = fn()
        except Exception as e:
            r = _chk("crashed", False, "", error=repr(e), trace=traceback.format_exc()[-600:])
        r["seconds"] = time.time() - t1; uc.append(r)
        log(f"  {r['test']}: {'PASS' if r['passed'] else 'FAIL'} ({r['seconds']:.0f}s)")
    jdump(dict(unit_checks=uc, written=now()), f"{paths['reports']}/stage2b_unit_checks.json")
    cfgs = configs or s2b_configs()
    store = S1.ShardStore(paths["ckpt"], S1.LOCAL_TMP + "/stage2b")
    tasks = make_tasks_2b(cfgs, shard_size_for, kernels=KERNELS_2B, B=B, master_seed=MASTER_SEED, stage_id=STAGE_ID_2B, sn_path=sn_path)
    log(f"STAGE 2B: {len(cfgs)} configs, {len(tasks)} shards, workers={n_workers}")
    st = S1.run_sharded(store, tasks, "stage2b:s2b_shard", n_workers=n_workers, stop_after=stop_after, tag="s2b")
    st["total_wall_min"] = (time.time() - t0) / 60
    with open(f"{paths['ckpt']}/run_log.jsonl", "a") as f:
        f.write(json.dumps(dict(time=now(), part="2B", **st), default=str) + "\n")
    man = []
    for t in tasks:
        if store.verify_drive(t["name"]):
            m = json.load(open(store.ds(t["name"]))); man.append(dict(name=t["name"], sha256=m["sha256"], rows=m["rows"]))
    jdump(dict(created=now(), n_shards=len(man), rows_total=int(sum(m["rows"] for m in man)), shards=man), f"{paths['ckpt']}/manifest_stage2b.json")
    log(f"STAGE 2B run finished: {len(man)}/{len(tasks)} shards verified ({(time.time()-t0)/60:.1f} min)")
    return st


# ======================================================================================
# 6. scoring
# ======================================================================================
ADAPT = [f"{e}_{s}_{c}" for e in CM.ENGS for s in CM.SELS for c in CM.CAPS]
FIXED = [f"{e}_f{b}" for e in CM.FIXED_ENGS for b in CM.FIXED_B]
SNN = [f"ssn_{s}_e{int(round(100*e))}" for s in CM.SELS for e in CM.ETAS]
OTHER = ["perm", "lrsat", "lrtr"]
ALLNAMES = OTHER + FIXED + ADAPT + SNN
SEL_LAB = {"raw": "raw", "b1": "B1", "st": "st"}


def cell_sizes(df, cfgs, alpha=0.05):
    cmap = {c["config_id"]: c for c in cfgs}
    rows = []
    for (cid, kern), g in df.groupby(["config_id", "kernel"]):
        c = cmap[cid]; R = len(g)
        r = dict(config_id=cid, kernel=kern, label=c["label"], regime=c["regime"], family=c["family"], dgp=c["dgp"], d=c["d"], n=c["nx"], R=R,
                 rho=c["rho_x"], mcse=math.sqrt(alpha * (1 - alpha) / R), n_eff=c["nx"] / float(g.lambda_tr_floor.mean()),
                 lam_floor=float(g.lambda_tr_floor.mean()), pred_tr_floor=float(g.pred_tr_floor_05.mean()))
        for nm in ALLNAMES:
            if f"p_{nm}" in g and g[f"p_{nm}"].notna().any():
                r[nm] = float(np.mean(g[f"p_{nm}"].dropna() <= alpha))
            if f"pdm_{nm}" in g and g[f"pdm_{nm}"].notna().any():
                r["dm_" + nm] = float(np.mean(g[f"pdm_{nm}"].dropna() <= alpha))
        if f"mT_perm" in g and g.mT_perm.notna().any():
            Tobs = g["stat"].to_numpy()
            for nm in FIXED + ADAPT + ["perm"]:
                if f"mT_{nm}" in g and g[f"mT_{nm}"].notna().any():
                    r["scale_" + nm] = float(g[f"mT_{nm}"].mean() / Tobs.mean()); r["spread_" + nm] = float(g[f"sT_{nm}"].mean() / Tobs.std())
        for sel in CM.SELS:
            for kind in ("cb", "sb"):
                r[f"bmed_{sel}_{kind}"] = float(np.median(np.r_[g[f"b_{sel}_pw_{kind}_x"], g[f"b_{sel}_pw_{kind}_y"]]))
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["n", "config_id", "kernel"]).reset_index(drop=True)


def inband(x):
    return (x >= BAND[0]) & (x <= BAND[1])


def mcnemar_iid(df, col, ref, iid_cfgs):
    g = df[df.config_id.isin(iid_cfgs)]
    a, b = g[col] <= 0.05, g[ref] <= 0.05
    bb, cc = int((a & ~b).sum()), int((~a & b).sum())
    p = float(binomtest(bb, bb + cc, 0.5, alternative="greater").pvalue) if bb + cc > 0 else 1.0
    return dict(adaptive_only=bb, fixed_only=cc, p_one_sided=p, noninferior=bool(p > 0.05))


def rank_candidates(sz, df, iid_cfgs, prefix="", pcol="p_"):
    cells = sz[sz.family != "power"]
    gar = (cells.family == "GARCH").values
    rows = []
    for sel in CM.SELS:
        for eng in CM.ENGS:
            for cap in CM.CAPS:
                nm = f"{eng}_{sel}_{cap}"; col = prefix + nm
                x = cells[col].to_numpy(); ib = inband(x)
                ref = ("dwb_f20" if eng == "dwb" else "rcbb_f20")
                mc = mcnemar_iid(df, pcol + nm, pcol + ref, iid_cfgs)
                rows.append(dict(name=nm, sel=sel, eng=eng, cap=cap, pass_frac=float(ib.mean()), n_pass=int(ib.sum()), rmse=float(np.sqrt(np.mean((x - 0.05) ** 2))),
                                 garch_pass=int(ib[gar].sum()), garch_rmse=float(np.sqrt(np.mean((x[gar] - 0.05) ** 2))), max_size=float(x.max()),
                                 nongarch_pass=int(ib[~gar].sum()), mc_p=mc["p_one_sided"], mc_adaptive_only=mc["adaptive_only"], mc_fixed_only=mc["fixed_only"],
                                 mc_ok=mc["noninferior"], eligible=bool(ib.mean() >= 0.90 and mc["noninferior"])))
    return pd.DataFrame(rows)


def lock_decisions(sz, df, iid_cfgs):
    cells = sz[sz.family != "power"]
    rk = rank_candidates(sz, df, iid_cfgs)
    elig = rk[rk.eligible]
    if len(elig):
        win = elig.sort_values(["rmse", "name"]).iloc[0]; met = True
    else:
        win = rk.sort_values(["pass_frac", "rmse"], ascending=[False, True]).iloc[0]; met = False
    sel, cap = win.sel, win.cap
    d = dict(winner=win.to_dict(), gate2_band_criterion_met=met, n_eligible=int(len(elig)))
    # CB vs SB
    pair = rk[(rk.sel == sel) & (rk.cap == cap) & (rk.eng.isin(["rcbb", "rsb"]))].sort_values(["pass_frac", "rmse", "eng"], ascending=[False, True, True])
    best_pair = pair.iloc[0]; rc = pair[pair.eng == "rcbb"].iloc[0]; rs = pair[pair.eng == "rsb"].iloc[0]
    if abs(rc.pass_frac - rs.pass_frac) < 1e-9 and abs(rc.rmse - rs.rmse) < 1e-9:
        cbsb = "rcbb (tie)"
    else:
        cbsb = best_pair.eng
    d["cb_vs_sb"] = dict(choice=cbsb, rcbb=rc.to_dict(), rsb=rs.to_dict())
    dw = rk[(rk.sel == sel) & (rk.cap == cap) & (rk.eng == "dwb")].iloc[0]
    d["dwb"] = dict(in_band_cells=int(dw.n_pass), pass_frac=float(dw.pass_frac), rmse=float(dw.rmse))
    d["dwb_f20"] = dict(pass_frac=float(inband(cells["dwb_f20"]).mean()), rmse=float(np.sqrt(np.mean((cells["dwb_f20"] - 0.05) ** 2))))
    # eta lock
    pw = sz[sz.family == "power"]
    eta_rows = []
    for e in CM.ETAS:
        nm = f"ssn_{sel}_e{int(round(100*e))}"
        x = cells[nm].dropna(); ib = inband(x)
        eta_rows.append(dict(eta=e, pass_frac=float(ib.mean()), n_cells=int(len(x)), rmse=float(np.sqrt(np.mean((x - 0.05) ** 2))), max_size=float(x.max()),
                             min_size=float(x.min()), power=float(pw[nm].mean()) if len(pw) else float("nan")))
    et = pd.DataFrame(eta_rows)
    top = et[et.pass_frac >= et.pass_frac.max() - 1e-12]
    if len(top) > 1 and top.power.notna().all() and top.power.max() - top.power.min() > 0.02:
        eta = float(top.sort_values("power", ascending=False).iloc[0].eta)
    elif len(top) > 1:
        eta = 0.35 if 0.35 in set(top.eta) else float(top.eta.iloc[0])
    else:
        eta = float(top.eta.iloc[0])
    d["eta"] = dict(choice=eta, table=et.to_dict("records"))
    # H2 verdict
    b1 = rk[rk.sel == "b1"].sort_values(["garch_pass", "garch_rmse"], ascending=[False, True]).iloc[0]
    st = rk[rk.sel == "st"].sort_values(["garch_pass", "garch_rmse"], ascending=[False, True]).iloc[0]
    sup = (b1.garch_pass > st.garch_pass) or (b1.garch_pass == st.garch_pass and b1.garch_rmse <= 0.9 * st.garch_rmse)
    d["H2"] = dict(best_b1=b1.to_dict(), best_st=st.to_dict(), supported=bool(sup),
                   garch_cells=int((cells.family == "GARCH").sum()))
    d["ranking"] = rk
    return d


def fixed_b_comparison(sz, locked_sel, locked_cap, eng_pairs=(("rcbb", "rcbb"), ("dwb", "dwb"))):
    rows = []
    cells = sz[sz.family != "power"]
    for _, r in cells.iterrows():
        for fam, eng in eng_pairs:
            fx = {b: r[f"{eng}_f{b}"] for b in CM.FIXED_B}
            bestb = min(fx, key=lambda b: abs(fx[b] - 0.05)); ad = r[f"{eng}_{locked_sel}_{locked_cap}"]
            rows.append(dict(label=r.label, kernel=r.kernel, eng=eng, best_fixed_b=bestb, best_fixed_size=fx[bestb], adaptive_size=ad,
                             adaptive_within_0p01_of_best=bool(abs(ad - 0.05) <= abs(fx[bestb] - 0.05) + 0.01),
                             bmed=r[f"bmed_{locked_sel}_{'cb' if eng == 'rcbb' else 'sb'}"]))
    return pd.DataFrame(rows)


# ---------------------------------- offline FS/FA threshold sweep ----------------------------------
def threshold_sweep(paths, df2b, cfgs2b, grid=None):
    import stage2a as T2A
    grid = grid if grid is not None else np.round(np.arange(0.03, 0.2501, 0.005), 3)
    parts = []
    f = f"{paths['ck1b']}/replicates_gate1b.parquet"
    if os.path.exists(f):
        d = pd.read_parquet(f)
        parts.append(pd.DataFrame(dict(src="1b", cell=d.config_id.astype(str) + "|" + d.kernel, family=np.where(d.dgp == "dgp3", "GARCH", "AR"), p=d.p_value, pred=d.pred_s2d_tr_05)))
    f = f"{paths['ck2a']}/replicates_2a.parquet"
    if os.path.exists(f):
        d = pd.read_parquet(f); fam = {c["config_id"]: ("GARCH" if c["family"] == "GARCH" else "AR") for c in T2A.s2a_configs()}
        parts.append(pd.DataFrame(dict(src="2A", cell=d.config_id.astype(str) + "|" + d.kernel, family=d.config_id.map(fam), p=d.p_value, pred=d.pred_tr_floor_05)))
    cm = {c["config_id"]: c for c in cfgs2b}
    d = df2b[df2b.config_id.map(lambda i: cm[i]["family"] != "power")]
    parts.append(pd.DataFrame(dict(src="2B-tuning", cell=d.config_id.astype(str) + "|" + d.kernel, family=d.config_id.map(lambda i: "GARCH" if cm[i]["family"] == "GARCH" else "AR"),
                                   p=d.p_perm, pred=d.pred_tr_floor_05)))
    A = pd.concat(parts, ignore_index=True)
    obs = A.groupby(["src", "cell"]).p.apply(lambda p: float(np.mean(p <= 0.05))).rename("obs")
    A = A.join(obs, on=["src", "cell"])
    A["danger"], A["benign"] = A.obs > DANGER, A.obs <= SAFE
    groups = {"ALL": A, "AR/linear": A[A.family == "AR"], "GARCH": A[A.family == "GARCH"]}
    rows = []
    for gname, g in groups.items():
        dg, bn = g[g.danger], A[A.benign]            # FA always over ALL benign rows (a family-specific threshold is not deployable)
        for t in grid:
            rows.append(dict(group=gname, t=float(t), FS=float((dg.pred <= t).mean()) if len(dg) else np.nan, FA=float((bn.pred > t).mean()) if len(bn) else np.nan,
                             n_danger_rows=len(dg), n_benign_rows=len(bn)))
    sw = pd.DataFrame(rows)
    chk = {}
    for s in A.src.unique():
        g = A[A.src == s]; chk[s] = dict(FS_at_0p075=float((g[g.danger].pred <= SAFE).mean()), FA_at_0p075=float((g[g.benign].pred > SAFE).mean()),
                                        n_danger_rows=int(g.danger.sum()), n_benign_rows=int(g.benign.sum()))
    ops = {}
    for gname in groups:
        s = sw[sw.group == gname]
        for fs_cap in (0.02, 0.05, 0.10):
            ok = s[s.FS <= fs_cap]
            ops[(gname, fs_cap)] = None if ok.empty else dict(t=float(ok.sort_values("FA").iloc[0].t), FA=float(ok.sort_values("FA").iloc[0].FA), FS=float(ok.sort_values("FA").iloc[0].FS))
    return sw, chk, ops, A


SAFE, DANGER = 0.075, 0.10


# ======================================================================================
# 7. figures
# ======================================================================================
def _save(fig, paths, name):
    fig.savefig(f"{paths['figs']}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{paths['figs']}/{name}.pdf", bbox_inches="tight")


SEL_COL = {"raw": "#777777", "b1": "#1b9e77", "st": "#e7298a"}


def fig1(sz, paths):
    import matplotlib, matplotlib.ticker; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("iid d=5 n=250", 1), ("AR rho=.7 d=1 n=250", 2), ("AR rho=.7 d=5 n=250", 3), ("GARCH(.10,.85) d=1 n=250", 5)]
    fig, axs = plt.subplots(2, 4, figsize=(19, 8), sharey=True)
    for i, kern in enumerate(KERNELS_2B):
        for j, (ttl, cid) in enumerate(cols):
            ax = axs[i, j]; r = sz[(sz.config_id == cid) & (sz.kernel == kern)].iloc[0]
            ax.axhspan(*BAND, color="green", alpha=.10); ax.axhline(0.05, c="k", lw=.6, ls=":")
            for eng, mk, c in (("rcbb", "o-", "#1f77b4"), ("dwb", "s-", "#ff7f0e")):
                y = [r[f"{eng}_f{b}"] for b in CM.FIXED_B]
                ax.errorbar(CM.FIXED_B, y, yerr=2 * r.mcse, fmt=mk, c=c, lw=1.4, ms=5, capsize=2, label=f"fixed-b {eng.upper()}")
            ax.axhline(r.perm, c="grey", lw=1.2, ls="--", label="permutation")
            for sel in CM.SELS:
                for eng, mk, kind in (("rcbb", "o", "cb"), ("dwb", "s", "sb")):
                    ax.scatter(max(r[f"bmed_{sel}_{kind}"], 1), r[f"{eng}_{sel}_pw"], marker=mk, s=95, c=SEL_COL[sel], edgecolor="k", linewidth=.8, zorder=5,
                               label=(f"adaptive {SEL_LAB[sel]} (PW cap): RCBB circle, DWB square" if (eng == 'rcbb') else None))
            ax.set_xscale("log"); ax.set_xticks(CM.FIXED_B); ax.set_xticklabels(CM.FIXED_B); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{ttl} | {kern}", fontsize=9); ax.set_xlabel("block length b (DWB: l = b)")
            if j == 0:
                ax.set_ylabel("empirical size at alpha=.05")
    axs[0, 0].legend(fontsize=6, loc="upper left")
    fig.suptitle("Fig 1. Size vs fixed b (lines, +/-2 MCSE) with adaptive selections overlaid at their median b_hat; green band = Bradley [0.025, 0.075]"); fig.tight_layout()
    _save(fig, paths, "fig1_size_vs_fixed_b_adaptive_overlay"); plt.close(fig)


def fig2(sz, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cells = sz[sz.family != "power"].reset_index(drop=True)
    colsm = ["perm", "dwb_f20", "rcbb_f20", "lrsat"] + [f"{e}_{s}_pw" for e in CM.ENGS for s in CM.SELS] + [f"ssn_{s}_e35" for s in CM.SELS]
    heads = ["Perm", "DWB-20", "RCBB-20", "LR-Sat"] + [f"{e.upper()}\n{SEL_LAB[s]}" for e in CM.ENGS for s in CM.SELS] + [f"SN .35\n{SEL_LAB[s]}" for s in CM.SELS]
    M = cells[colsm].to_numpy()
    cat = np.where(M < BAND[0], 0, np.where(M <= BAND[1], 1, np.where(M <= 0.10, 2, 3)))
    fig, ax = plt.subplots(figsize=(15, 11))
    ax.imshow(cat, cmap=ListedColormap(["#9ecae1", "#a1d99b", "#fdae6b", "#de2d26"]), aspect="auto", vmin=0, vmax=3)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(len(colsm))); ax.set_xticklabels(heads, fontsize=7)
    ax.set_yticks(range(len(cells))); ax.set_yticklabels([f"{r.label} | {r.kernel.replace('energy_q','E')}" for r in cells.itertuples()], fontsize=7)
    ax.set_title("Fig 2. Empirical size at alpha=.05 across the 24 tuning cells (blue < .025 | green in Bradley band | orange (.075,.10] | red > .10); adaptive = PW cap", fontsize=9)
    fig.tight_layout(); _save(fig, paths, "fig2_size_by_method_bradley"); plt.close(fig)


def fig3(sw, chk, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.4))
    cc = {"ALL": "k", "AR/linear": "#1f77b4", "GARCH": "#d62728"}
    for g, c in cc.items():
        s = sw[sw.group == g]
        axs[0].plot(s.t, s.FS, "-", c=c, lw=1.8, label=f"FS (miss) {g}"); axs[0].plot(s.t, s.FA, "--", c=c, lw=1.2, label=f"FA {g}")
        axs[1].plot(s.FS, s.FA, "-", c=c, lw=1.6, label=g)
        r = s[np.isclose(s.t, 0.075)]
        if len(r):
            axs[1].scatter(r.FS, r.FA, marker="*", s=160, c=c, edgecolor="k", zorder=5)
    axs[0].axvline(0.075, c="grey", ls=":"); axs[0].set_xlabel("safe threshold t  (label 'safe' iff predicted size <= t)"); axs[0].set_ylabel("per-dataset rate (FA over all benign rows)")
    axs[0].set_title("(a) False-safe (danger cells) and false-alarm (benign cells) vs threshold", fontsize=9); axs[0].legend(fontsize=7, ncol=2)
    axs[1].set_xlabel("false-safe rate (FS)"); axs[1].set_ylabel("false-alarm rate (FA)"); axs[1].set_xlim(0, 1); axs[1].set_ylim(0, 1)
    axs[1].set_title("(b) Operating curve (star = locked t = 0.075)", fontsize=9); axs[1].legend(fontsize=8)
    fig.suptitle("Fig 3. Offline FS/FA trade-off of the locked tr_floor diagnostic (Stage 1b + 2A + 2B-tuning replicates)"); fig.tight_layout()
    _save(fig, paths, "fig3_fs_fa_threshold_curve"); plt.close(fig)


# ======================================================================================
# 8. report
# ======================================================================================
def _fz(x):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.3f}" if BAND[0] <= x <= BAND[1] else f"**{x:.3f}**"


def _tab(cells, cols, heads):
    L = ["| cell | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
    for _, r in cells.iterrows():
        L.append(f"| {r.label} {r.kernel.replace('energy_q','E')} | " + " | ".join(_fz(r[c]) if c in r else "-" for c in cols) + " |")
    return "\n".join(L)


def build_report_2b(paths, uc, sz, lk, fixedcmp, sw, chk, ops, run_info, rk_dm):
    cells = sz[sz.family != "power"].reset_index(drop=True)
    L = []; A = L.append
    A("# Stage 2B audit report (send_to_claude_2b.md)\n")
    A(f"Generated {now()} | master seed {MASTER_SEED} | stage_id={STAGE_ID_2B} | pre-registration: `reports/stage_2/stage2b_preregistration.json`\n")
    pf = S1.platform_info()
    A("## 1. Run metadata")
    A(f"- Python {pf['python']} | numpy {pf['numpy']} | scipy {pf['scipy']} | CPU {pf['cpu_model']} (cpu_count {pf['cpu_count']}) | float64 | threads {pf['threads']}")
    A(f"- Design: 12 size configs x 2 kernels = {len(cells)} cells (n=250: 16, n=500: 8), R=500 each, B=499; + SN power slice; {run_info['rows']:,} rows; NaN in p-value columns = {run_info['nan_p']}")
    A(f"- Compute: {run_info['cpu_hours']:.2f} worker-hours; wall {run_info['wall_min']:.1f} min (last invocation incl. unit checks); {run_info['n_invocations']} invocation(s), "
      f"{run_info['n_resumed']} resumed; shards verified {run_info['verified']}/{run_info['n_tasks']} (sha256). Mean unique resampling calls per dataset-kernel: {run_info['calls']:.1f} of 28 names.")
    A(f"- Non-frontier check: n_eff = n / mean(lambda_tr_floor) ranges {cells.n_eff.min():.0f}-{cells.n_eff.max():.0f} (all cells >= 25: {bool((cells.n_eff >= 25).all())}).")
    A("- Out-of-band sizes are **bold** in all tables (Bradley [0.025, 0.075]; MCSE ~0.0097).\n")
    A("## 2. Unit checks")
    A("| check | pass | threshold | detail |\n|---|:-:|---|---|")
    for t in uc:
        det = {k: v for k, v in t.items() if k not in ("test", "passed", "threshold", "seconds", "trace")}
        A(f"| {t['test']} | {'PASS' if t['passed'] else '**FAIL**'} | {t['threshold']} | `{json.dumps(det, default=lambda o: float(o) if hasattr(o,'item') else str(o))[:500]}` |")
    # ---------------- lock
    w = lk["winner"]
    A("\n## 3. Gate 2 lock decisions (pre-registered rules, applied mechanically)")
    A(f"- Candidates eligible (>= 90% of the 24 cells in band AND McNemar-non-inferior to fixed-20 at iid): **{lk['n_eligible']} of 18**. Band criterion met: **{lk['gate2_band_criterion_met']}**.")
    A(f"- **Winner:** selector `{w['sel']}`, engine `{w['eng']}`, cap `{w['cap']}`: in-band {w['n_pass']}/24 cells ({100*w['pass_frac']:.0f}%), RMSE(size-0.05) {w['rmse']:.4f}, max size {w['max_size']:.3f}, "
      f"McNemar vs fixed-20 p={w['mc_p']:.3f} (adaptive-only {w['mc_adaptive_only']}, fixed-only {w['mc_fixed_only']}).")
    cb = lk["cb_vs_sb"]
    A(f"- **CB vs SB** under `{w['sel']}`/`{w['cap']}`: RCBB in-band {cb['rcbb']['n_pass']}/24 (RMSE {cb['rcbb']['rmse']:.4f}) vs RSB {cb['rsb']['n_pass']}/24 (RMSE {cb['rsb']['rmse']:.4f}) -> **{cb['choice']}**.")
    A(f"- **DWB mapping l = b_SB** under the locked selector/cap: in band {lk['dwb']['in_band_cells']}/24 (RMSE {lk['dwb']['rmse']:.4f}); fixed DWB-20: in band {int(round(24*lk['dwb_f20']['pass_frac']))}/24 (RMSE {lk['dwb_f20']['rmse']:.4f}).")
    A(f"- **2S-SS-SN eta** (gap = b_CB of `{w['sel']}`, PW cap): **{lk['eta']['choice']}**.")
    A("\n| eta | in-band cells | size min / max | RMSE | power (shift slice, mean of 2 kernels) |\n|---|---|---|---|---|")
    for r in lk["eta"]["table"]:
        A(f"| {r['eta']:.2f} | {int(round(r['pass_frac']*r['n_cells']))}/{r['n_cells']} | {r['min_size']:.3f} / {r['max_size']:.3f} | {r['rmse']:.4f} | {r['power']:.3f} |")
    h = lk["H2"]
    A(f"\n- **H2 / Gate 2 verdict on GARCH ({h['garch_cells']} GARCH cells):** best Plan-B1 config `{h['best_b1']['name']}`: {h['best_b1']['garch_pass']} in band, GARCH RMSE {h['best_b1']['garch_rmse']:.4f}; "
      f"best steelman config `{h['best_st']['name']}`: {h['best_st']['garch_pass']} in band, RMSE {h['best_st']['garch_rmse']:.4f} -> **Plan B1 beats PPW(X,X^2): {h['supported']}** "
      f"({'H2 supported on size control' if h['supported'] else 'H2 reported as nuanced: kernel-aware selection does not beat the steelman on GARCH size control'}).")
    A("\n### 3a. Candidate ranking (18; pre-registered metrics)")
    A("| selector | engine | cap | in-band /24 | RMSE | max size | GARCH in-band /10 | non-GARCH in-band /14 | McNemar p (adaptive>fixed-20 at iid) | eligible |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in lk["ranking"].sort_values(["eligible", "pass_frac", "rmse"], ascending=[False, False, True]).itertuples():
        A(f"| {r.sel} | {r.eng} | {r.cap} | {r.n_pass} | {r.rmse:.4f} | {r.max_size:.3f} | {r.garch_pass} | {r.nongarch_pass} | {r.mc_p:.3f} | {'yes' if r.eligible else 'no'} |")
    A("\n### 3b. Sensitivity (NOT gated): demeaning-corrected p-values from the same resamples (pdm_*)")
    A("| selector | engine | cap | in-band /24 | RMSE | max size | GARCH in-band /10 | eligible if allowed |\n|---|---|---|---|---|---|---|---|")
    for r in rk_dm.sort_values(["eligible", "pass_frac", "rmse"], ascending=[False, False, True]).head(12).itertuples():
        A(f"| {r.sel} | {r.eng} | {r.cap} | {r.n_pass} | {r.rmse:.4f} | {r.max_size:.3f} | {r.garch_pass} | {'yes' if r.eligible else 'no'} |")
    A("(top 12 by the same ranking; adopting any `dm` variant for Stage 3 needs a separate, explicit approval.)")
    # ---------------- size tables
    A("\n## 4. Empirical size at alpha=.05 (24 cells)")
    A("### 4a. Baselines and fixed-b grid\n")
    cols = ["perm", "dwb_f2", "dwb_f5", "dwb_f10", "dwb_f20", "dwb_f40", "rcbb_f2", "rcbb_f5", "rcbb_f10", "rcbb_f20", "rcbb_f40", "lrsat", "lrtr"]
    A(_tab(cells, cols, ["Perm", "DWB 2", "DWB 5", "DWB 10", "DWB 20", "DWB 40", "RCBB 2", "RCBB 5", "RCBB 10", "RCBB 20", "RCBB 40", "LR-Sat", "LR-tr"]))
    A("\n### 4b. Adaptive engines, PW cap (selector: raw / B1 / steelman)\n")
    cols = [f"{e}_{s}_pw" for e in CM.ENGS for s in CM.SELS]
    A(_tab(cells, cols, [f"{e.upper()} {SEL_LAB[s]}" for e in CM.ENGS for s in CM.SELS]))
    A("\n### 4c. Adaptive engines, tight cap\n")
    A(_tab(cells, [c.replace("_pw", "_ti") for c in cols], [f"{e.upper()} {SEL_LAB[s]}" for e in CM.ENGS for s in CM.SELS]))
    A("\n### 4d. 2S-SS-SN (gap = b_CB of the selector, PW cap)\n")
    A(_tab(cells, SNN, [f"{SEL_LAB[s]} eta={e/100:.2f}" for s in CM.SELS for e in (20, 35, 50)]))
    A("\n### 4e. Median selected block lengths (PW cap; b_CB / b_SB)\n")
    A("| cell | raw | B1 | steelman |\n|---|---|---|---|")
    for _, r in cells.iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | " + " | ".join(f"{r[f'bmed_{s}_cb']:.0f} / {r[f'bmed_{s}_sb']:.0f}" for s in CM.SELS) + " |")
    A("\n## 5. Mechanism diagnosis (carry-forward): why DWB-20 over-rejects at iid and adaptive engines over-reject under dependence")
    A("Entries: size (demeaning-corrected size) [scale ratio = mean T* / mean T_obs; spread ratio = mean sd(T*) / sd(T_obs across datasets)]. "
      "A scale ratio < 1 means the bootstrap null is shifted left of the true null -> over-rejection.\n")
    mm = ["dwb_f2", "dwb_f10", "dwb_f20", "dwb_f40", "dwb_b1_pw", "rcbb_f10", "rcbb_b1_pw", "rsb_b1_pw"]
    A("| cell | perm | " + " | ".join(mm) + " |\n|---|---|" + "---|" * len(mm))
    for _, r in cells[cells.family.isin(["iid", "AR"])].iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | {r.perm:.3f} [s{r.get('scale_perm', float('nan')):.2f}] | " +
          " | ".join(f"{r[m]:.3f} ({r['dm_'+m]:.3f}) [s{r['scale_'+m]:.2f} / v{r['spread_'+m]:.2f}]" for m in mm) + " |")
    A("\n## 6. LR tests on the locked operator (zero resampling)")
    A("Stage-1 reference (old unfloored stretch-4 operator, n=250, rho=0.6): LR-Sat 0.077-0.137.\n")
    A(_tab(cells, ["lrsat", "lrtr", "perm", "pred_tr_floor"], ["LR-Sat", "LR-tr (nu=nu0)", "Perm", "mean pred size (tr_floor)"]))
    A("\n## 7. Adaptive vs best fixed b (locked selector/cap)")
    wsel, wcap = lk["winner"]["sel"], lk["winner"]["cap"]
    fb = fixedcmp
    A(f"Locked selector `{wsel}` / cap `{wcap}`. For each cell the fixed b in {{2,5,10,20,40}} with size closest to 0.05 is compared with the adaptive engine.\n")
    A("| engine | cells | adaptive within 0.01 of best-fixed deviation | adaptive in band | best fixed in band |\n|---|---|---|---|---|")
    for eng, g in fb.groupby("eng"):
        A(f"| {eng} | {len(g)} | {int(g.adaptive_within_0p01_of_best.sum())} | {int(inband(g.adaptive_size).sum())} | {int(inband(g.best_fixed_size).sum())} |")
    A("\n## 8. Offline FS/FA threshold sweep for the locked tr_floor (Stage 1b + 2A + 2B-tuning replicates)")
    A("FS is computed within each group's danger-cell rows; FA is always computed over ALL benign-cell rows (benign cells are linear/iid; a family-specific threshold is not deployable).")
    A("Cross-check of the sweep at t=0.075 against earlier reports: " + "; ".join(f"{k}: FS {v['FS_at_0p075']:.3f} (danger rows {v['n_danger_rows']}), FA {v['FA_at_0p075']:.3f} (benign rows {v['n_benign_rows']})" for k, v in chk.items()) +
      ". (Stage 2A report: FS 0.050 / FA 0.029; Stage 1b report: FS 0.025 / FA 0.086.)\n")
    A("| t | " + " | ".join(f"FS {g} | FA {g}" for g in ("ALL", "AR/linear", "GARCH")) + " |\n|---|" + "---|---|" * 3)
    for t in (0.05, 0.06, 0.075, 0.09, 0.10, 0.125, 0.15, 0.20):
        row = []
        for g in ("ALL", "AR/linear", "GARCH"):
            r = sw[(sw.group == g) & np.isclose(sw.t, t)]
            row += [f"{r.FS.iloc[0]:.3f}", f"{r.FA.iloc[0]:.3f}"] if len(r) else ["-", "-"]
        A(f"| {t:.3f} | " + " | ".join(row) + " |")
    A("\nOperating points (smallest FA subject to FS cap):\n\n| group | FS <= 0.02 | FS <= 0.05 | FS <= 0.10 |\n|---|---|---|---|")
    for g in ("ALL", "AR/linear", "GARCH"):
        cells_ = []
        for cap in (0.02, 0.05, 0.10):
            o = ops.get((g, cap))
            cells_.append("unattainable on grid" if o is None else f"t={o['t']:.3f} (FS {o['FS']:.3f}, FA {o['FA']:.3f})")
        A(f"| {g} | " + " | ".join(cells_) + " |")
    A("\n## 9. Ledger notes\n- **Stage 2A oracle invalid cells (6):** GARCH(.15,.80) d=5 common-vol (gaussian and energy_q1.0, n=250 and 500) and GARCH(.15,.80) d=5 independent-vol energy_q1.0 (n=250: b*=0.8; n=500: b*=1.0). "
      "The long-path oracle used lag-by-lag PW truncation (m_hat*=0 or 1) and is a lower bound in low-amplitude long-memory cells; permutation sizes there are 0.20-0.43. Stage 2B is size-based and does not use the oracle.\n"
      "- Plan B2 dropped (iid-unstable, median b 3.5).\n- Files: `checkpoints/stage_2b/summary_2b_cells.csv`, `candidate_ranking_2b.csv`, `threshold_sweep.csv`, `replicates_2b.parquet`, `manifest_stage2b.json`; "
      "`figures/stage_2b/fig1_size_vs_fixed_b_adaptive_overlay | fig2_size_by_method_bradley | fig3_fs_fa_threshold_curve` (.png 300 DPI + .pdf).")
    return "\n".join(L)


def finalize_stage2b(root=None):
    global ROOT
    if root:
        ROOT = root; S1.ROOT = root
    import matplotlib; matplotlib.use("Agg")
    paths = P3(ROOT)
    cfgs = s2b_configs()
    store = S1.ShardStore(paths["ckpt"], S1.LOCAL_TMP + "/stage2b")
    sn_path = f"{paths['oracles']}/sn_pivot_cdf.npz"
    tasks = make_tasks_2b(cfgs, shard_size_for, kernels=KERNELS_2B, B=499, master_seed=MASTER_SEED, stage_id=STAGE_ID_2B, sn_path=sn_path)
    ok = [t for t in tasks if store.verify_drive(t["name"])]
    if len(ok) < len(tasks):
        log(f"WARNING: {len(ok)}/{len(tasks)} shards verified -- PARTIAL report")
    df = S1.load_all(store, tasks)
    df.to_parquet(f"{paths['ckpt']}/replicates_2b.parquet", index=False)
    sz = cell_sizes(df, cfgs); sz.to_csv(f"{paths['ckpt']}/summary_2b_cells.csv", index=False)
    iid_cfgs = [c["config_id"] for c in cfgs if c["family"] == "iid"]
    lk = lock_decisions(sz, df, iid_cfgs)
    lk["ranking"].to_csv(f"{paths['ckpt']}/candidate_ranking_2b.csv", index=False)
    rk_dm = rank_candidates(sz.rename(columns={f"dm_{n}": f"dm_{n}" for n in ADAPT}), df, iid_cfgs, prefix="dm_", pcol="pdm_")
    fixedcmp = fixed_b_comparison(sz, lk["winner"]["sel"], lk["winner"]["cap"])
    sw, chk, ops, _ = threshold_sweep(paths, df, cfgs)
    sw.to_csv(f"{paths['ckpt']}/threshold_sweep.csv", index=False)
    log("figures ..."); fig1(sz, paths); fig2(sz, paths); fig3(sw, chk, paths)
    uc = json.load(open(f"{paths['reports']}/stage2b_unit_checks.json"))["unit_checks"] if os.path.exists(f"{paths['reports']}/stage2b_unit_checks.json") else []
    runs = [json.loads(l) for l in open(f"{paths['ckpt']}/run_log.jsonl")] if os.path.exists(f"{paths['ckpt']}/run_log.jsonl") else []
    wt = sum(json.load(open(store.ds(t["name"]))).get("runtime_s", 0.0) for t in ok)
    pcols = [c for c in df.columns if c.startswith("p_")]
    run_info = dict(rows=len(df), cpu_hours=wt / 3600, wall_min=(runs[-1].get("total_wall_min", float("nan")) if runs else float("nan")), n_invocations=len(runs),
                    n_resumed=sum(1 for r in runs if r.get("skipped_ok", 0) + r.get("synced_local", 0) > 0), verified=len(ok), n_tasks=len(tasks),
                    nan_p=int(df[df.config_id != 12][[c for c in pcols if "ssn" not in c]].isna().sum().sum()), calls=float(df[df.n_resample_calls > 0].n_resample_calls.mean()))
    txt = build_report_2b(paths, uc, sz, lk, fixedcmp, sw, chk, ops, run_info, rk_dm)
    out = f"{paths['reports']}/send_to_claude_2b.md"
    open(out, "w").write(txt)
    kb = len(txt.encode()) / 1024
    log(f"report written: {out} ({kb:.1f} KB)")
    return dict(report=out, kb=kb, lock=lk)
