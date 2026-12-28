"""
gate2b.py -- Gate 2b: kappa-correction and size-oriented block length b = c * b_hat on FRESH held-out DGPs.  stage_id = 22.
(AR(1) rho in {0.5, 0.8}, GARCH(0.08, 0.88), iid; rho = 0.7 and GARCH(0.10, 0.85) are retired.)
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

STAGE_ID_G2B = 22
MASTER_SEED = S1.MASTER_SEED
KERNELS = ("gaussian", "energy_q1.0")
LOCKED = {"s2d": dict(stretch=2, floor=True, demean=True)}
BAND = (0.025, 0.075)
ROOT = S1.ROOT
log, jdump, now = S1.log, S1.jdump, S1.now


def P4(root=None):
    r = root or ROOT
    d = dict(root=r, src=f"{r}/src", oracles=f"{r}/oracles", ckpt=f"{r}/checkpoints/stage_2b_gate2b", figs=f"{r}/figures/stage_2b_gate2b", reports=f"{r}/reports/stage_2")
    for k, v in d.items():
        if k != "root":
            os.makedirs(v, exist_ok=True)
    return d


# ======================================================================================
# 1. fresh held-out grid (11 size configs = 22 cells; + one power slice)
# ======================================================================================
def g2b_configs():
    nan = float("nan"); c = []
    def add(**kw):
        kw["config_id"] = len(c); c.append(kw)
    for d in (1, 5):
        add(dgp="dgp1", d=d, nx=250, ny=250, rho_x=0.0, rho_y=0.0, family="iid", grp="iid", R=500, label=f"iid d={d} n=250")
    for rho in (0.5, 0.8):
        for d in (1, 5):
            add(dgp="dgp1", d=d, nx=250, ny=250, rho_x=rho, rho_y=rho, family="AR", grp=f"AR {rho}", R=500, label=f"AR(1) rho=+{rho:.2f} d={d} n=250")
    for d, vol, nm in ((1, "independent", "GARCH(.08,.88) d=1"), (5, "independent", "GARCH(.08,.88) d=5 indep-vol")):
        add(dgp="dgp3", d=d, nx=250, ny=250, rho_x=nan, rho_y=nan, alpha=0.08, beta=0.88, vol=vol, family="GARCH", grp="GARCH", R=500, label=nm + " n=250")
    add(dgp="dgp1", d=5, nx=500, ny=500, rho_x=0.0, rho_y=0.0, family="iid", grp="iid", R=500, label="iid d=5 n=500")
    add(dgp="dgp1", d=5, nx=500, ny=500, rho_x=0.8, rho_y=0.8, family="AR", grp="AR 0.8", R=500, label="AR(1) rho=+0.80 d=5 n=500")
    add(dgp="dgp3", d=1, nx=500, ny=500, rho_x=nan, rho_y=nan, alpha=0.08, beta=0.88, vol="independent", family="GARCH", grp="GARCH", R=500, label="GARCH(.08,.88) d=1 n=500")
    add(dgp="dgp1", d=5, nx=250, ny=250, rho_x=0.5, rho_y=0.5, family="power", grp="power", R=300, shift=0.15, label="POWER AR(1) rho=+0.50 d=5 n=250 shift=0.15")
    return c


# ======================================================================================
# 2. worker
# ======================================================================================
def g2b_shard(task):
    cfg, kernels, B = task["cfg"], task["kernels"], task["B"]
    seed, st = task.get("master_seed", MASTER_SEED), task.get("stage_id", STAGE_ID_G2B)
    cid, n = cfg["config_id"], cfg["nx"]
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
            res, ncalls, nnames = CM.calibrate_g2b(K, n, n, rngs, dg, bmap, sn, B=B)
            row = dict(config_id=cid, rep_id=rep, kernel=kernel, dgp=cfg["dgp"], d=cfg["d"], n=n, sigma=sigma,
                       pred_tr_floor_05=dg["pred_s2d_tr_05"], lambda_tr_floor=dg["lambda_s2d"], n_resample_calls=ncalls, n_names=nnames)
            row.update(res)
            for sel in CM.G2B_SELS:
                for kind in ("cb", "sb"):
                    row[f"b_{sel}_{kind}_x"], row[f"b_{sel}_{kind}_y"] = bmap[(sel, "pw")][kind]
            row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0 + t_shared / len(kernels)
            rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================================
# 3. pre-registration
# ======================================================================================
PREREG = dict(
    title="Gate 2b pre-registration", stage_id=STAGE_ID_G2B,
    purpose="Stage 2B: Gate 2 not met (no bootstrap candidate in band in any dependent cell). Test two amendments on FRESH DGPs: (i) kappa = 1/(1-W/n) demeaning correction of the bootstrap statistic "
            "(same resamples, p-values pdm_*), (ii) size-oriented block length b = c * b_hat with c in {1,1.5,2,3}, applied ONLY when b_hat > 1 (b_hat = 1 stays 1), capped at the PW cap.",
    fresh_dgps="iid (d=1,5); AR(1) rho in {0.5,0.8} (d=1,5); GARCH(0.08,0.88) d=1, d=5 independent-vol; n=500: iid d=5, AR 0.8 d=5, GARCH d=1; kernels gaussian, energy_q1.0; R=500; B=499. "
               "Retired: rho=0.7, GARCH(0.10,0.85), (0.25,0.70). Power slice: AR rho=0.5 d=5 n=250 mean shift 0.15, R=300 (tie-break only).",
    candidates="32 = selector {b1, st} x engine {DWB (l=b_SB), RCBB (b_CB)} x c {1,1.5,2,3} x kappa {off,on}; PW cap",
    side_by_side="2S-SS-SN eta=0.35 (gap = b_CB of b1 and of st), LR-Sat, LR-tr, permutation, fixed DWB/RCBB 20 and 40 (kappa off/on) on the same datasets",
    size_cells="22 = 11 configs x 2 kernels (non-GARCH: 16 cells; GARCH: 6 cells)",
    rules=dict(
        tier1="eligible iff in-band (Bradley [0.025,0.075] at alpha=0.05) in >= 20 of 22 cells AND iid McNemar non-inferior to the plain fixed-20 of the same engine (exact one-sided p > 0.05 for 'candidate rejects more', pooled over the 6 iid cells)",
        tier2="declared in advance because GARCH(0.10,0.85) was beyond every resampling engine in Stage 2B: eligible iff in-band in >= 15 of the 16 NON-GARCH cells AND McNemar as above; GARCH cells are then reported, not gated, and the ledger reads 'Gate 2 met for linear dependence only'",
        winner="among eligible (tier 1 if any, else tier 2): smallest RMSE(size-0.05) over that tier's cells; candidates within 10% of the smallest RMSE are tied -> highest mean power in the shift slice -> smaller c -> kappa off",
        locks="selector, engine (DWB vs RCBB), c, kappa of the winner; none eligible -> Gate 2b fails and the ledger reads so; amendments are then NOT adopted",
        amendment_value="report best (c=1,kappa off) vs best kappa-only vs best c-only vs best both, in-band counts and RMSE"),
    seeds=f"SeedSequence({MASTER_SEED}, spawn_key=(22, config_id, rep_id, stream_id))")


# ======================================================================================
# 4. unit checks
# ======================================================================================
def _chk(name, ok, thr, **kw):
    d = dict(test=name, passed=bool(ok), threshold=thr); d.update(kw); return d


def _mini(cfg, rep=0, kernel="gaussian"):
    n = cfg["nx"]
    X, Y = G.generate_pair(cfg, C.make_rng(MASTER_SEED, 95, cfg["config_id"], rep, "data"))
    D = C.pairwise_dist(X, Y); K = C.kernel_matrix(D, kernel, C.median_bandwidth(D)); Kc = C.block_center(K, n)
    return X, Y, K, Kc


def u1_inflation_rule():
    ok, bad = True, []
    for n in (250, 500):
        cap = BS.cap_pw(n)
        for c in CM.G2B_CS:
            if CM.inflate_b(1, c, n) != 1:
                ok = False; bad.append(("b=1", c, n))
        for b in range(2, cap + 1):
            vals = [CM.inflate_b(b, c, n) for c in CM.G2B_CS]
            if vals[0] != b or any(v2 < v1 for v1, v2 in zip(vals, vals[1:])) or max(vals) > cap:
                ok = False; bad.append((b, vals, n))
    return _chk("G1 inflation rule: b_hat=1 stays 1 for all c; c=1 is identity; monotone in c; never above the PW cap", ok, "no violations", violations=bad[:5])


def u2_bank_determinism():
    cfg = dict(config_id=1, dgp="dgp1", d=2, nx=250, ny=250, rho_x=0.0, rho_y=0.0)
    X, Y, K, Kc = _mini(cfg)
    rk, co = BS.rkhs_selectors(Kc, 250, 250), BS.coord_selectors(X, Y)
    dg = C.gate1b_diagnostics(K, 250, 250, LOCKED, Kc=Kc); bm = CM.make_bmap(rk, co, 250); sn = S1.get_sn_sorted()
    r = []
    for _ in range(2):
        rngs = {s: C.make_rng(MASTER_SEED, 95, 9, 0, s) for s in ("perm", "dwb", "rcbb", "rsb")}
        r.append(CM.calibrate_g2b(K, 250, 250, rngs, dg, bm, sn))
    same = all((np.isnan(r[0][0][k]) and np.isnan(r[1][0][k])) or r[0][0][k] == r[1][0][k] for k in r[0][0])
    # at iid every c collapses to one key per (selector, engine) when b_hat = 1: calls < names
    return _chk("G2 arm bank deterministic; iid datasets collapse c-arms by de-duplication", same and r[0][1] < r[0][2], "identical; calls < names",
                identical=bool(same), unique_calls=r[0][1], names=r[0][2])


def u3_weights_with_inflation():
    cfg = dict(config_id=2, dgp="dgp1", d=3, nx=250, ny=250, rho_x=0.8, rho_y=0.8)
    X, Y, K, Kc = _mini(cfg)
    rk, co = BS.rkhs_selectors(Kc, 250, 250), BS.coord_selectors(X, Y); bm = CM.make_bmap(rk, co, 250)
    rng = np.random.default_rng(3); mx = 0.0; bs = []
    for sel in CM.G2B_SELS:
        for eng in CM.G2B_ENGS:
            kind = "cb" if eng == "rcbb" else "sb"; b0 = bm[(sel, "pw")][kind]
            for c in CM.G2B_CS:
                bx, by = CM.inflate_b(b0[0], c, 250), CM.inflate_b(b0[1], c, 250); bs.append(bx)
                W = (C.dwb_weights(rng, 250, 250, 200, bx, by) if eng == "dwb" else C.block_weights(rng, 250, 250, 200, bx, by, "cb"))
                mx = max(mx, np.abs(W[:, :250].sum(1)).max(), np.abs(W[:, 250:].sum(1)).max())
    return _chk("G3 resampling weights sum to 0 per sample for every inflated block length", mx < 1e-12, "max |sum w| < 1e-12", max_abs_weight_sum=float(mx), b_range=[int(min(bs)), int(max(bs))])


def u4_kappa_monotone():
    k = [CM.dm_kappa("dwb", b, 250) for b in (1, 5, 10, 20, 40)]; r = [CM.dm_kappa("rcbb", b, 250) for b in (1, 5, 10, 20, 40)]
    ok = all(a <= b for a, b in zip(k, k[1:])) and all(a <= b for a, b in zip(r, r[1:])) and abs(CM.dm_kappa("rcbb", 1, 250) - 1 / (1 - 1 / 250)) < 1e-12
    return _chk("G4 kappa = 1/(1 - W/n) is monotone in the block length and equals n/(n-1) at b=1 (RCBB)", ok, "monotone", dwb=[round(x, 4) for x in k], rcbb=[round(x, 4) for x in r])


def u5_kill_resume(paths, tmpdir):
    cfgs = [dict(config_id=0, dgp="dgp1", d=2, nx=100, ny=100, rho_x=0.0, rho_y=0.0, family="iid", R=20),
            dict(config_id=1, dgp="dgp3", d=1, nx=100, ny=100, rho_x=float("nan"), rho_y=float("nan"), alpha=0.08, beta=0.88, vol="independent", family="GARCH", R=20)]
    ex = dict(kernels=KERNELS, B=49, master_seed=MASTER_SEED, stage_id=91, sn_path=f"{paths['oracles']}/sn_pivot_cdf.npz")
    tasks = S1.make_tasks(cfgs, 20, 5, "krg2b", **ex)
    shutil.rmtree(tmpdir, ignore_errors=True)
    A = S1.ShardStore(f"{tmpdir}/A_drive", f"{tmpdir}/A_local"); Bs = S1.ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    S1.run_sharded(A, tasks, "gate2b:g2b_shard", n_workers=1, tag="kr-ref")
    killed = False
    try:
        S1.run_sharded(Bs, tasks, "gate2b:g2b_shard", n_workers=2, stop_after=3, tag="kr-int")
    except S1.SimulatedKill:
        killed = True
    done = [t["name"] for t in tasks if Bs.verify_drive(t["name"])]
    if done:
        with open(Bs.dp(done[0]), "r+b") as f:
            f.truncate(50)
    shutil.rmtree(f"{tmpdir}/B_local", ignore_errors=True); os.makedirs(f"{tmpdir}/B_local")
    Bs = S1.ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    st = S1.run_sharded(Bs, tasks, "gate2b:g2b_shard", n_workers=2, tag="kr-resume")
    def dig(store):
        df = S1.load_all(store, tasks)
        df = df.drop(columns=[c for c in df.columns if "runtime" in c]).sort_values(["config_id", "rep_id", "kernel"]).reset_index(drop=True)
        return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest(), len(df)
    (hA, nA), (hB, nB) = dig(A), dig(Bs)
    return _chk("G5 kill/resume bit-identity (Gate 2b worker)", killed and hA == hB and nA == nB and st["corrupt_recompute"] >= 1, "hashes identical",
                interrupted=killed, rows_ref=nA, rows_resumed=nB, corrupt_detected=st["corrupt_recompute"], sha_ref=hA[:16], sha_resumed=hB[:16])


# ======================================================================================
# 5. run driver
# ======================================================================================
def make_tasks_g2b(cfgs, **extra):
    tasks = []
    for c in cfgs:
        ss = 25 if c["nx"] >= 500 else 50
        for sid, lo in enumerate(range(0, c["R"], ss)):
            tasks.append(dict(name=f"g2b_c{c['config_id']:03d}_s{sid:03d}", cfg=c, config_id=c["config_id"], shard_id=sid, rep_lo=lo, rep_hi=min(c["R"], lo + ss), **extra))
    return tasks


def run_gate2b(root=None, B=499, n_workers=2, configs=None, stop_after=None):
    global ROOT
    if root:
        ROOT = root; S1.ROOT = root
    paths = P4(ROOT)
    S1.limit_threads()
    t0 = time.time()
    pre = f"{paths['reports']}/gate2b_preregistration.json"
    body = json.dumps(PREREG, sort_keys=True, default=str)
    if not os.path.exists(pre):
        jdump(dict(PREREG, written=now(), sha256_of_body=hashlib.sha256(body.encode()).hexdigest()), pre)
        log(f"pre-registration written BEFORE any Gate-2b data: {pre}")
    else:
        log("pre-registration already on Drive")
    sn_path = f"{paths['oracles']}/sn_pivot_cdf.npz"
    if not os.path.exists(sn_path):
        raise FileNotFoundError("oracles/sn_pivot_cdf.npz missing")
    uc = []
    for fn in (u1_inflation_rule, u2_bank_determinism, u3_weights_with_inflation, u4_kappa_monotone, lambda: u5_kill_resume(paths, f"{S1.LOCAL_TMP}/_krg2b")):
        t1 = time.time()
        try:
            r = fn()
        except Exception as e:
            r = _chk("crashed", False, "", error=repr(e), trace=traceback.format_exc()[-600:])
        r["seconds"] = time.time() - t1; uc.append(r)
        log(f"  {r['test']}: {'PASS' if r['passed'] else 'FAIL'} ({r['seconds']:.0f}s)")
    jdump(dict(unit_checks=uc, written=now()), f"{paths['reports']}/gate2b_unit_checks.json")
    cfgs = configs or g2b_configs()
    store = S1.ShardStore(paths["ckpt"], S1.LOCAL_TMP + "/gate2b")
    tasks = make_tasks_g2b(cfgs, kernels=KERNELS, B=B, master_seed=MASTER_SEED, stage_id=STAGE_ID_G2B, sn_path=sn_path)
    log(f"GATE 2b: {len(cfgs)} configs, {len(tasks)} shards, workers={n_workers}")
    st = S1.run_sharded(store, tasks, "gate2b:g2b_shard", n_workers=n_workers, stop_after=stop_after, tag="g2b")
    st["total_wall_min"] = (time.time() - t0) / 60
    with open(f"{paths['ckpt']}/run_log.jsonl", "a") as f:
        f.write(json.dumps(dict(time=now(), part="gate2b", **st), default=str) + "\n")
    man = []
    for t in tasks:
        if store.verify_drive(t["name"]):
            m = json.load(open(store.ds(t["name"]))); man.append(dict(name=t["name"], sha256=m["sha256"], rows=m["rows"]))
    jdump(dict(created=now(), n_shards=len(man), rows_total=int(sum(m["rows"] for m in man)), shards=man), f"{paths['ckpt']}/manifest_gate2b.json")
    log(f"GATE 2b run finished: {len(man)}/{len(tasks)} shards verified ({(time.time()-t0)/60:.1f} min)")
    return st


# ======================================================================================
# 6. scoring
# ======================================================================================
REFS = ["perm", "lrsat", "lrtr", "ssn_b1_e35", "ssn_st_e35", "dwb_f20", "dwb_f40", "rcbb_f20", "rcbb_f40"]
ARMS = [f"{e}_{s}_{CM.cname(c)}" for s in CM.G2B_SELS for e in CM.G2B_ENGS for c in CM.G2B_CS]
SEL_LAB = {"b1": "B1", "st": "st"}
GRP_ORDER = ["iid", "AR 0.5", "AR 0.8", "GARCH"]


def cell_sizes(df, cfgs, alpha=0.05):
    cmap = {c["config_id"]: c for c in cfgs}; rows = []
    for (cid, kern), g in df.groupby(["config_id", "kernel"]):
        c = cmap[cid]; R = len(g)
        r = dict(config_id=cid, kernel=kern, label=c["label"], family=c["family"], grp=c["grp"], d=c["d"], n=c["nx"], R=R, mcse=math.sqrt(alpha * (1 - alpha) / R),
                 lam=float(g.lambda_tr_floor.mean()), pred_tr_floor=float(g.pred_tr_floor_05.mean()))
        Tobs = g["stat"].to_numpy()
        for nm in REFS + ARMS:
            if f"p_{nm}" in g and g[f"p_{nm}"].notna().any():
                r[nm] = float(np.mean(g[f"p_{nm}"] <= alpha))
            if f"pdm_{nm}" in g and g[f"pdm_{nm}"].notna().any():
                r["dm_" + nm] = float(np.mean(g[f"pdm_{nm}"] <= alpha))
            if f"mT_{nm}" in g and g[f"mT_{nm}"].notna().any():
                r["scale_" + nm] = float(g[f"mT_{nm}"].mean() / Tobs.mean()); r["spread_" + nm] = float(g[f"sT_{nm}"].mean() / Tobs.std())
        for sel in CM.G2B_SELS:
            for kind in ("cb", "sb"):
                r[f"bmed_{sel}_{kind}"] = float(np.median(np.r_[g[f"b_{sel}_{kind}_x"], g[f"b_{sel}_{kind}_y"]]))
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["n", "config_id", "kernel"]).reset_index(drop=True)


def inband(x):
    return (x >= BAND[0]) & (x <= BAND[1])


def mcnemar_iid(df, col, ref, iid_cfgs):
    g = df[df.config_id.isin(iid_cfgs)]
    a, b = g[col] <= 0.05, g[ref] <= 0.05
    bb, cc = int((a & ~b).sum()), int((~a & b).sum())
    p = float(binomtest(bb, bb + cc, 0.5, alternative="greater").pvalue) if bb + cc > 0 else 1.0
    return bb, cc, p


def candidate_table(sz, df, cfgs):
    cells = sz[sz.family != "power"]; pw = sz[sz.family == "power"]
    gar = (cells.family == "GARCH").values
    iid_cfgs = [c["config_id"] for c in cfgs if c["family"] == "iid"]
    rows = []
    for sel in CM.G2B_SELS:
        for eng in CM.G2B_ENGS:
            for c in CM.G2B_CS:
                nm = f"{eng}_{sel}_{CM.cname(c)}"
                for kap in (False, True):
                    col = ("dm_" if kap else "") + nm
                    x = cells[col].to_numpy(); ib = inband(x)
                    bb, cc, mcp = mcnemar_iid(df, ("pdm_" if kap else "p_") + nm, f"p_{eng}_f20", iid_cfgs)
                    mc_ok = mcp > 0.05
                    n_all, n_non = int(ib.sum()), int(ib[~gar].sum())
                    rows.append(dict(name=nm, col=col, sel=sel, eng=eng, c=c, kappa=kap, n_pass_all=n_all, n_pass_nong=n_non, garch_pass=int(ib[gar].sum()),
                                     rmse_all=float(np.sqrt(np.mean((x - 0.05) ** 2))), rmse_nong=float(np.sqrt(np.mean((x[~gar] - 0.05) ** 2))), garch_rmse=float(np.sqrt(np.mean((x[gar] - 0.05) ** 2))),
                                     max_size=float(x.max()), power=float(pw[col].mean()) if len(pw) else float("nan"), mc_p=mcp, mc_ok=mc_ok, mc_adaptive_only=bb, mc_fixed_only=cc,
                                     tier1=bool(n_all >= 20 and mc_ok), tier2=bool(n_non >= 15 and mc_ok)))
    return pd.DataFrame(rows)


def decide(ct):
    t1, t2 = ct[ct.tier1], ct[ct.tier2]
    if len(t1):
        pool, metric, tier = t1, "rmse_all", 1
    elif len(t2):
        pool, metric, tier = t2, "rmse_nong", 2
    else:
        best = ct.sort_values(["n_pass_all", "rmse_all"], ascending=[False, True]).iloc[0]
        return dict(tier=0, winner=None, best_available=best.to_dict(), pool_size=0)
    m = pool[metric].min(); tie = pool[pool[metric] <= 1.10 * m].copy()
    tie["pw_bin"] = -np.round(tie.power / 0.01)
    win = tie.sort_values(["pw_bin", "c", "kappa", "name"], ascending=[True, True, True, True]).iloc[0]
    return dict(tier=tier, winner=win.to_dict(), pool_size=int(len(pool)), tie_size=int(len(tie)), metric=metric)


def amendment_value(ct):
    out = {}
    for lab, mask in (("baseline (c=1, kappa off)", (ct.c == 1.0) & (~ct.kappa)), ("kappa only (c=1, kappa on)", (ct.c == 1.0) & (ct.kappa)),
                      ("c only (c>1, kappa off)", (ct.c > 1.0) & (~ct.kappa)), ("both (c>1, kappa on)", (ct.c > 1.0) & (ct.kappa))):
        r = ct[mask].sort_values(["n_pass_all", "rmse_all"], ascending=[False, True]).iloc[0]
        out[lab] = r.to_dict()
    return out


# ======================================================================================
# 7. figures
# ======================================================================================
def _save(fig, paths, name):
    fig.savefig(f"{paths['figs']}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{paths['figs']}/{name}.pdf", bbox_inches="tight")


def fig1(sz, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = [("iid d=5 n=250", "iid d=5 n=250"), ("AR(1) rho=+0.50 d=5 n=250", "AR .5 d=5"), ("AR(1) rho=+0.80 d=5 n=250", "AR .8 d=5 n=250"),
            ("AR(1) rho=+0.80 d=5 n=500", "AR .8 d=5 n=500"), ("GARCH(.08,.88) d=1 n=250", "GARCH d=1 n=250"), ("GARCH(.08,.88) d=1 n=500", "GARCH d=1 n=500")]
    fig, axs = plt.subplots(2, 6, figsize=(24, 7.5), sharey=True)
    col = {("b1", "dwb"): "#1b9e77", ("st", "dwb"): "#e7298a", ("b1", "rcbb"): "#7570b3", ("st", "rcbb"): "#d95f02"}
    for i, kern in enumerate(KERNELS):
        for j, (lab, ttl) in enumerate(pick):
            ax = axs[i, j]; r = sz[(sz.label == lab) & (sz.kernel == kern)].iloc[0]
            ax.axhspan(*BAND, color="green", alpha=.10); ax.axhline(0.05, c="k", lw=.5, ls=":")
            for (sel, eng), cc in col.items():
                for kap, ls in ((False, "-"), (True, "--")):
                    y = [r[("dm_" if kap else "") + f"{eng}_{sel}_{CM.cname(c)}"] for c in CM.G2B_CS]
                    ax.plot(CM.G2B_CS, y, ls, c=cc, marker="o", ms=4, lw=1.3, label=f"{eng.upper()} {SEL_LAB[sel]} kappa {'on' if kap else 'off'}" if j == 0 and i == 0 else None)
            ax.axhline(r.ssn_b1_e35, c="k", lw=1.6, label="2S-SS-SN .35 (B1 gap)" if (i, j) == (0, 0) else None)
            ax.axhline(r.lrsat, c="grey", lw=1.4, ls="-.", label="LR-Sat" if (i, j) == (0, 0) else None)
            ax.axhline(r.perm, c="red", lw=1, ls=":", label="permutation" if (i, j) == (0, 0) else None)
            ax.set_xticks(CM.G2B_CS); ax.set_title(f"{ttl} | {kern.replace('energy_q','E')}", fontsize=8.5); ax.set_xlabel("c  (b = c * b_hat, only if b_hat > 1)")
            ax.set_ylim(0, min(1.0, max(0.45, r[[f'dm_dwb_b1_c10', 'dwb_b1_c10']].max() * 1.15)))
            if j == 0:
                ax.set_ylabel("size at alpha=.05")
    axs[0, 0].legend(fontsize=5.5, ncol=2, loc="upper right")
    fig.suptitle("Gate 2b, Fig 1. Size vs block-length multiplier c (solid: kappa off, dashed: kappa on); green = Bradley band"); fig.tight_layout()
    _save(fig, paths, "fig1_gate2b_size_vs_c_kappa"); plt.close(fig)


def fig2(sz, ct, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cells = sz[sz.family != "power"].reset_index(drop=True)
    top = ct.sort_values(["n_pass_all", "rmse_all"], ascending=[False, True]).head(8)
    cols = ["perm", "lrsat", "ssn_b1_e35", "ssn_st_e35", "dwb_f20", "dm_dwb_f20", "dm_dwb_f40", "dm_rcbb_f20"] + list(top.col)
    heads = ["Perm", "LR-Sat", "SN B1", "SN st", "DWB-20", "DWB-20 k", "DWB-40 k", "RCBB-20 k"] + [f"{r.eng.upper()} {SEL_LAB[r.sel]}\nc={r.c:g} {'k' if r.kappa else ''}" for r in top.itertuples()]
    M = cells[cols].to_numpy(); cat = np.where(M < BAND[0], 0, np.where(M <= BAND[1], 1, np.where(M <= 0.10, 2, 3)))
    fig, ax = plt.subplots(figsize=(15, 9))
    ax.imshow(cat, cmap=ListedColormap(["#9ecae1", "#a1d99b", "#fdae6b", "#de2d26"]), aspect="auto", vmin=0, vmax=3)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(heads, fontsize=7); ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([f"{r.label} | {r.kernel.replace('energy_q','E')}" for r in cells.itertuples()], fontsize=7)
    ax.set_title("Gate 2b, Fig 2. Size at alpha=.05, 22 fresh cells: references and the 8 best candidates (k = kappa on)", fontsize=9)
    fig.tight_layout(); _save(fig, paths, "fig2_gate2b_size_heatmap"); plt.close(fig)


def fig3(ct, sz, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pw = sz[sz.family == "power"]; cells = sz[(sz.family != "power") & (sz.family != "GARCH")]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    cmap = {1.0: "#1b9e77", 1.5: "#7570b3", 2.0: "#d95f02", 3.0: "#e7298a"}
    for r in ct.itertuples():
        x = float(np.mean(np.abs(cells[r.col] - 0.05)))
        ax.scatter(x, r.power, c=cmap[r.c], marker="o" if not r.kappa else "^", s=42, alpha=.85, edgecolor="k", linewidth=.4)
    for nm, lab in (("ssn_b1_e35", "SN .35 (B1)"), ("lrsat", "LR-Sat"), ("perm", "Perm")):
        ax.scatter(float(np.mean(np.abs(cells[nm] - 0.05))), pw[nm].mean(), marker="*", s=200, c="k"); ax.annotate(lab, (float(np.mean(np.abs(cells[nm] - 0.05))), pw[nm].mean()), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("mean |size - 0.05| over non-GARCH cells (lower = better)"); ax.set_ylabel("raw power, shift slice (AR rho=.5, d=5, n=250)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", c=c, label=f"c={k:g}") for k, c in cmap.items()] + [Line2D([], [], marker="o", ls="", c="grey", label="kappa off"), Line2D([], [], marker="^", ls="", c="grey", label="kappa on")], fontsize=7)
    ax.set_title("Gate 2b, Fig 3. Size accuracy vs raw power (slice sizes are comparable only among in-band arms)", fontsize=9); fig.tight_layout()
    _save(fig, paths, "fig3_gate2b_size_vs_power"); plt.close(fig)


# ======================================================================================
# 8. report
# ======================================================================================
def _fz(x):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.3f}" if BAND[0] <= x <= BAND[1] else f"**{x:.3f}**"


def _lab(r):
    return f"{r['eng'].upper()} {SEL_LAB[r['sel']]} c={r['c']:g} kappa {'on' if r['kappa'] else 'off'}"


def build_report(paths, uc, sz, ct, dec, amend, run_info):
    cells = sz[sz.family != "power"].reset_index(drop=True); pw = sz[sz.family == "power"]
    L = []; A = L.append
    A("# Gate 2b audit report (send_to_claude_2b_gate2b.md)\n")
    A(f"Generated {now()} | master seed {MASTER_SEED} | stage_id={STAGE_ID_G2B} | pre-registration: `reports/stage_2/gate2b_preregistration.json`\n")
    pf = S1.platform_info()
    A("## 1. Run metadata")
    A(f"- Python {pf['python']} | numpy {pf['numpy']} | scipy {pf['scipy']} | CPU {pf['cpu_model']} (cpu_count {pf['cpu_count']}) | float64 | threads {pf['threads']}")
    A(f"- Design: 11 size configs x 2 kernels = {len(cells)} cells (non-GARCH {int((cells.family != 'GARCH').sum())}, GARCH {int((cells.family == 'GARCH').sum())}); R=500, B=499; power slice R=300; "
      f"{run_info['rows']:,} rows; NaN in p-value columns = {run_info['nan_p']}")
    A(f"- Compute: {run_info['cpu_hours']:.2f} worker-hours; wall {run_info['wall_min']:.1f} min; {run_info['n_invocations']} invocation(s), {run_info['n_resumed']} resumed; "
      f"shards verified {run_info['verified']}/{run_info['n_tasks']}. Mean unique resampling calls per dataset-kernel {run_info['calls']:.1f} of 20 names.")
    A("- Bold = outside Bradley [0.025, 0.075]; MCSE ~0.0097.\n")
    A("## 2. Unit checks")
    A("| check | pass | threshold | detail |\n|---|:-:|---|---|")
    for t in uc:
        det = {k: v for k, v in t.items() if k not in ("test", "passed", "threshold", "seconds", "trace")}
        A(f"| {t['test']} | {'PASS' if t['passed'] else '**FAIL**'} | {t['threshold']} | `{json.dumps(det, default=lambda o: float(o) if hasattr(o, 'item') else str(o))[:400]}` |")
    A("\n## 3. Gate 2b outcome (pre-registered rules, applied mechanically)")
    A(f"- Tier-1 eligible (>= 20/22 cells in band AND McNemar ok): **{int(ct.tier1.sum())} of 32**; tier-2 eligible (>= 15/16 non-GARCH cells in band AND McNemar ok): **{int(ct.tier2.sum())} of 32**.")
    if dec["tier"] == 0:
        b = dec["best_available"]
        A(f"- **Gate 2b FAILED.** No candidate is eligible under either tier. Best available: {_lab(b)} with {b['n_pass_all']}/22 cells in band ({b['n_pass_nong']}/16 non-GARCH), RMSE {b['rmse_all']:.4f}. Amendments are NOT adopted.")
        A("- Ledger text: `Gate 2b failed: kappa and c*b_hat do not restore Bradley size control; resampling engines reported as size-inflated; SN eta=0.35 remains the size-controlled method`.")
    else:
        w = dec["winner"]
        A(f"- **Gate 2b MET at tier {dec['tier']}**" + (" (all dependence families)" if dec["tier"] == 1 else " (**linear dependence only**; GARCH cells reported, not gated)") +
          f". Pool {dec['pool_size']} eligible, {dec['tie_size']} within 10% of the best RMSE; tie broken by power slice, then smaller c, then kappa off.")
        A(f"- **Lock:** selector `{w['sel']}`, engine `{w['eng'].upper()}` ({'b_SB' if w['eng']=='dwb' else 'b_CB'}), c = {w['c']:g}, kappa {'ON' if w['kappa'] else 'off'}: "
          f"in band {w['n_pass_all']}/22 ({w['n_pass_nong']}/16 non-GARCH, {w['garch_pass']}/6 GARCH), RMSE all {w['rmse_all']:.4f} / non-GARCH {w['rmse_nong']:.4f}, max size {w['max_size']:.3f}, "
          f"McNemar p={w['mc_p']:.3f} (candidate-only {w['mc_adaptive_only']}, fixed-20-only {w['mc_fixed_only']}), shift-slice power {w['power']:.3f}.")
        A("- Ledger text: " + ("`Gate 2 met (all families)`" if dec["tier"] == 1 else "`Gate 2 met for linear dependence only (tier 2); GARCH: resampling engines out of band, 2S-SS-SN eta=0.35 is the robust method`")
          + f"; locks: {w['sel']}/{w['eng']}/c={w['c']:g}/kappa={'on' if w['kappa'] else 'off'}.")
    A("\n### 3a. Value of each amendment (best candidate by in-band count then RMSE)")
    A("| variant | best candidate | in band /22 | non-GARCH /16 | GARCH /6 | RMSE all | RMSE non-GARCH | power |\n|---|---|---|---|---|---|---|---|")
    for k, r in amend.items():
        A(f"| {k} | {_lab(r)} | {r['n_pass_all']} | {r['n_pass_nong']} | {r['garch_pass']} | {r['rmse_all']:.4f} | {r['rmse_nong']:.4f} | {r['power']:.3f} |")
    A("\n### 3b. Candidate ranking (32; top 20)")
    A("| selector | engine | c | kappa | in band /22 | non-GARCH /16 | GARCH /6 | RMSE all | RMSE non-GARCH | max size | McNemar p | tier1 | tier2 | power |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in ct.sort_values(["tier1", "tier2", "n_pass_all", "rmse_all"], ascending=[False, False, False, True]).head(20).itertuples():
        A(f"| {r.sel} | {r.eng} | {r.c:g} | {'on' if r.kappa else 'off'} | {r.n_pass_all} | {r.n_pass_nong} | {r.garch_pass} | {r.rmse_all:.4f} | {r.rmse_nong:.4f} | {r.max_size:.3f} | {r.mc_p:.3f} | {'Y' if r.tier1 else '-'} | {'Y' if r.tier2 else '-'} | {r.power:.3f} |")
    A("\n## 4. Side-by-side on identical datasets (22 cells; bold = out of band)")
    top = ct.sort_values(["n_pass_all", "rmse_all"], ascending=[False, True]).head(8)
    cols = ["perm", "lrsat", "lrtr", "ssn_b1_e35", "ssn_st_e35", "dwb_f20", "dm_dwb_f20", "dwb_f40", "dm_dwb_f40", "rcbb_f20", "dm_rcbb_f20"] + list(top.col)
    heads = ["Perm", "LR-Sat", "LR-tr", "SN B1 .35", "SN st .35", "DWB-20", "DWB-20 k", "DWB-40", "DWB-40 k", "RCBB-20", "RCBB-20 k"] + [f"{r.eng.upper()} {SEL_LAB[r.sel]} c={r.c:g}{' k' if r.kappa else ''}" for r in top.itertuples()]
    A("| cell | " + " | ".join(heads) + " |\n|---|" + "---|" * len(heads))
    for _, r in cells.iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | " + " | ".join(_fz(r[c]) if c in r else "-" for c in cols) + " |")
    A("\n## 5. Effect of c and kappa by regime (mean size over the group's cells; columns: engine selector kappa)")
    hdr = [(e, s, k) for e in CM.G2B_ENGS for s in CM.G2B_SELS for k in (False, True)]
    A("| group | c | " + " | ".join(f"{e.upper()} {SEL_LAB[s]} {'k' if k else '-'}" for e, s, k in hdr) + " |\n|---|---|" + "---|" * len(hdr))
    for g in GRP_ORDER:
        sub = cells[cells.grp == g]
        for c in CM.G2B_CS:
            A(f"| {g} | {c:g} | " + " | ".join(_fz(float(sub[("dm_" if k else "") + f"{e}_{s}_{CM.cname(c)}"].mean())) for e, s, k in hdr) + " |")
    A("\n## 6. Median selected block lengths at c=1 (PW cap; b_CB / b_SB)")
    A("| cell | B1 | steelman |\n|---|---|---|")
    for _, r in cells.iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | " + " | ".join(f"{r[f'bmed_{s}_cb']:.0f} / {r[f'bmed_{s}_sb']:.0f}" for s in CM.G2B_SELS) + " |")
    A("\n## 7. Power slice (AR rho=0.5, d=5, n=250, mean shift 0.15 per coordinate; raw rejection at alpha=.05, mean of 2 kernels; R=300, MCSE ~0.03)")
    A("Raw power is comparable only among arms with comparable size; sizes at the matching null cell (AR rho=0.5 d=5 n=250) are given for context.\n")
    nullrow = cells[(cells.label == "AR(1) rho=+0.50 d=5 n=250")]
    A("| method | power | null size (mean of 2 kernels) |\n|---|---|---|")
    for nm in ["perm", "lrsat", "ssn_b1_e35", "ssn_st_e35", "dwb_f20", "dm_dwb_f20"] + list(top.col[:5]):
        lab = nm if nm in REFS or nm.startswith("dm_") else nm
        A(f"| {lab} | {pw[nm].mean():.3f} | {nullrow[nm].mean():.3f} |")
    A("\n## 8. Mechanism: bootstrap null scale/spread vs the true null (AR cells; c=1,2,3; DWB; kappa off sizes)")
    A("| cell | arm | size (kappa on) | scale ratio | spread ratio |\n|---|---|---|---|---|")
    for _, r in cells[cells.family == "AR"].iterrows():
        for sel in CM.G2B_SELS:
            for c in (1.0, 2.0, 3.0):
                nm = f"dwb_{sel}_{CM.cname(c)}"
                A(f"| {r.label} {r.kernel.replace('energy_q','E')} | DWB {SEL_LAB[sel]} c={c:g} | {r[nm]:.3f} ({r['dm_'+nm]:.3f}) | {r['scale_'+nm]:.2f} | {r['spread_'+nm]:.2f} |")
    A("\n## 9. Files\n- `checkpoints/stage_2b_gate2b/summary_gate2b_cells.csv`, `candidate_ranking_gate2b.csv`, `replicates_gate2b.parquet`, `manifest_gate2b.json`\n"
      "- `figures/stage_2b_gate2b/fig1_gate2b_size_vs_c_kappa | fig2_gate2b_size_heatmap | fig3_gate2b_size_vs_power` (.png 300 DPI + .pdf)")
    return "\n".join(L)


def finalize_gate2b(root=None):
    global ROOT
    if root:
        ROOT = root; S1.ROOT = root
    import matplotlib; matplotlib.use("Agg")
    paths = P4(ROOT)
    cfgs = g2b_configs()
    store = S1.ShardStore(paths["ckpt"], S1.LOCAL_TMP + "/gate2b")
    sn_path = f"{paths['oracles']}/sn_pivot_cdf.npz"
    tasks = make_tasks_g2b(cfgs, kernels=KERNELS, B=499, master_seed=MASTER_SEED, stage_id=STAGE_ID_G2B, sn_path=sn_path)
    ok = [t for t in tasks if store.verify_drive(t["name"])]
    if len(ok) < len(tasks):
        log(f"WARNING: {len(ok)}/{len(tasks)} shards verified -- PARTIAL report")
    df = S1.load_all(store, tasks)
    df.to_parquet(f"{paths['ckpt']}/replicates_gate2b.parquet", index=False)
    sz = cell_sizes(df, cfgs); sz.to_csv(f"{paths['ckpt']}/summary_gate2b_cells.csv", index=False)
    ct = candidate_table(sz, df, cfgs); ct.to_csv(f"{paths['ckpt']}/candidate_ranking_gate2b.csv", index=False)
    dec = decide(ct); amend = amendment_value(ct)
    log("figures ..."); fig1(sz, paths); fig2(sz, ct, paths); fig3(ct, sz, paths)
    uc = json.load(open(f"{paths['reports']}/gate2b_unit_checks.json"))["unit_checks"] if os.path.exists(f"{paths['reports']}/gate2b_unit_checks.json") else []
    runs = [json.loads(l) for l in open(f"{paths['ckpt']}/run_log.jsonl")] if os.path.exists(f"{paths['ckpt']}/run_log.jsonl") else []
    wt = sum(json.load(open(store.ds(t["name"]))).get("runtime_s", 0.0) for t in ok)
    pcols = [c for c in df.columns if c.startswith("p_")]
    run_info = dict(rows=len(df), cpu_hours=wt / 3600, wall_min=(runs[-1].get("total_wall_min", float("nan")) if runs else float("nan")), n_invocations=len(runs),
                    n_resumed=sum(1 for r in runs if r.get("skipped_ok", 0) + r.get("synced_local", 0) > 0), verified=len(ok), n_tasks=len(tasks),
                    nan_p=int(df[pcols].isna().sum().sum()), calls=float(df.n_resample_calls.mean()))
    txt = build_report(paths, uc, sz, ct, dec, amend, run_info)
    out = f"{paths['reports']}/send_to_claude_2b_gate2b.md"
    open(out, "w").write(txt)
    kb = len(txt.encode()) / 1024
    log(f"report written: {out} ({kb:.1f} KB)")
    return dict(report=out, kb=kb, decision=dec)
