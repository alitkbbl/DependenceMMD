"""
stage2a.py -- Stage 2A: selector-only audit (no bootstrap).  stage_id = 20.
Imports kernels / distances / locked tr_floor diagnostic from core_mmd_energy, DGPs from dgps, selectors from block_selection,
and the shard store / sharded runner from stage1_pipeline.
"""
import os, sys, json, time, math, hashlib, shutil, datetime, traceback
import numpy as np
import pandas as pd

import core_mmd_energy as C
import dgps as G
import block_selection as BS
import stage1_pipeline as S1

STAGE_ID_2A = 20
MASTER_SEED = S1.MASTER_SEED
KERNELS_2A = ("gaussian", "energy_q1.0")
LOCKED = {"s2d": dict(stretch=2, floor=True, demean=True)}          # locked tr_floor diagnostic (Gate 1b)
SAFE_THR, DANGER_THR = 0.075, 0.10
ROOT = S1.ROOT
log, jdump, now = S1.log, S1.jdump, S1.now


def P2(root=None):
    r = root or ROOT
    d = dict(root=r, src=f"{r}/src", oracles=f"{r}/oracles", ckpt=f"{r}/checkpoints/stage_2a", figs=f"{r}/figures/stage_2a",
             reports=f"{r}/reports/stage_2", stage1_ckpt=f"{r}/checkpoints/stage_1b")
    for k, v in d.items():
        if k not in ("root", "stage1_ckpt"):
            os.makedirs(v, exist_ok=True)
    return d


# ======================================================================================
# 1. configs (28)
# ======================================================================================
GARCH_SPECS = [(0.15, 0.80, 1, "independent", "GARCH(.15,.80) d=1"), (0.20, 0.75, 1, "independent", "GARCH(.20,.75) d=1"),
               (0.15, 0.80, 5, "independent", "GARCH(.15,.80) d=5 indep-vol"), (0.15, 0.80, 5, "common", "GARCH(.15,.80) d=5 common-vol")]


def s2a_configs():
    cfgs, cid = [], 0
    for n in (250, 500):
        for d in (1, 5):
            for rho in (0.0, 0.3, 0.6, 0.85, -0.5):
                cfgs.append(dict(config_id=cid, dgp="dgp1", d=d, nx=n, ny=n, rho_x=rho, rho_y=rho, family="iid" if rho == 0 else "AR",
                                 okey=f"var1_d{d}_rho{rho:+.2f}", regime=f"AR rho={rho:+.2f} d={d}", label=f"AR(1) rho={rho:+.2f} d={d} n={n}")); cid += 1
        for a, b, d, vol, nm in GARCH_SPECS:
            cfgs.append(dict(config_id=cid, dgp="dgp3", d=d, nx=n, ny=n, rho_x=float("nan"), rho_y=float("nan"), alpha=a, beta=b, vol=vol,
                             family="GARCH", okey=f"garch_a{a:.2f}_b{b:.2f}_d{d}_{vol}", regime=nm, label=f"{nm} n={n}")); cid += 1
    return cfgs


# ======================================================================================
# 2. worker
# ======================================================================================
def s2a_shard(task):
    cfg, kernels, Bp = task["cfg"], task["kernels"], task["B_perm"]
    seed, st = task.get("master_seed", MASTER_SEED), task.get("stage_id", STAGE_ID_2A)
    cid, n = cfg["config_id"], cfg["nx"]
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        X, Y = G.generate_pair(cfg, C.make_rng(seed, st, cid, rep, "data"))
        t_rep = time.perf_counter()
        D = C.pairwise_dist(X, Y)
        sigma = C.median_bandwidth(D)
        W = C.perm_matrix(C.make_rng(seed, st, cid, rep, "perm"), n, n, Bp)
        coord = BS.coord_selectors(X, Y)
        t_shared = (time.perf_counter() - t_rep) * 1000.0
        for kernel in kernels:
            t0 = time.perf_counter()
            K = C.kernel_matrix(D, kernel, sigma)
            Kc = C.block_center(K, n)
            row = dict(config_id=cid, rep_id=rep, kernel=kernel, dgp=cfg["dgp"], d=cfg["d"], n=n, sigma=sigma)
            row.update(BS.rkhs_selectors(Kc, n, n))
            row.update(coord)
            dg = C.gate1b_diagnostics(K, n, n, LOCKED, Kc=Kc)
            row["pred_tr_floor_05"] = dg["pred_s2d_tr_05"]; row["pred_tr_floor_01"] = dg["pred_s2d_tr_01"]; row["pred_tr_floor_10"] = dg["pred_s2d_tr_10"]
            row["pred_base_tr_05"] = dg["pred_base_tr_05"]; row["lambda_tr_floor"] = dg["lambda_s2d"]; row["lambda_tr_base"] = dg["lambda_tr_base"]
            row["safeguard_flag"] = int(dg["clip_s2d"]); row["m_hat_x"], row["m_hat_y"] = dg["m_hat_x"], dg["m_hat_y"]
            T_obs = C.mmd2_biased(K, n)
            row["p_value"] = C.pvalue(T_obs, C.quad_rows(W, K)); row["stat"] = T_obs
            row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0 + t_shared / len(kernels)
            rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================================
# 3. oracles (long-path, N = 50,000) -> oracle b*, Lambda*, g*, G*  for both n
# ======================================================================================
def build_oracles_2a(paths, cfgs, N=50000, H=300, force=False):
    f_csv, f_npz = f"{paths['oracles']}/oracle_2a.csv", f"{paths['oracles']}/oracle_2a_acf.npz"
    if os.path.exists(f_csv) and os.path.exists(f_npz) and not force:
        log("2A oracles: found existing files")
        return pd.read_csv(f_csv)
    specs = {}
    for c in cfgs:
        if c["okey"] not in specs:
            cc = dict(dgp=c["dgp"], d=c["d"])
            if c["dgp"] == "dgp1":
                cc.update(rho_x=c["rho_x"], rho_y=c["rho_y"])
            else:
                cc.update(alpha=c["alpha"], beta=c["beta"], vol=c["vol"])
            specs[c["okey"]] = cc
    rows, arrs = [], {}
    t0 = time.time()
    for idx, (key, cc) in enumerate(specs.items()):
        path = G.generate_long_path(cc, N, C.make_rng(MASTER_SEED, 92, 800 + idx, 0, "data"))
        sigma, R = S1.oracle_for_path(path, C.make_rng(MASTER_SEED, 92, 800 + idx, 1, "data"), H=H, kernels=KERNELS_2A)
        for k in KERNELS_2A:
            Rk = R[k]
            arrs[f"{key}|{k}"] = Rk
            iid = (cc["dgp"] == "dgp1" and cc["rho_x"] == 0)
            if iid:
                m, M, e = 0, 0, BS.flattop_gG(Rk, 0, N)
                e["G"] = 0.0; e["g"] = Rk[0]; e["lam"] = 1.0; e["b_cb"] = 0.0; e["b_sb"] = 0.0
            else:
                m, _ = C.pw_mhat(Rk, N)
                M = int(min(2 * m, H))
                e = BS.flattop_gG(Rk, M, N)
            r = dict(key=key, kernel=k, sigma=sigma, R0=float(Rk[0]), m_or=m, M_or=M, g=e["g"], G=e["G"], lam_or=e["lam"])
            for n in (250, 500):
                r[f"bcb_{n}"] = ((2 * e["G"] ** 2) / (4 / 3 * e["g"] ** 2)) ** (1 / 3) * n ** (1 / 3)
                r[f"bsb_{n}"] = ((2 * e["G"] ** 2) / (2 * e["g"] ** 2)) ** (1 / 3) * n ** (1 / 3)
            rows.append(r)
        if (idx + 1) % 4 == 0:
            log(f"2A oracles: {idx+1}/{len(specs)} paths ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(f_csv, index=False)
    np.savez_compressed(f_npz, **arrs)
    return df


# ======================================================================================
# 4. pre-registration (written BEFORE any 2A data)
# ======================================================================================
PREREG = dict(
    title="Stage 2A pre-registration", stage_id=STAGE_ID_2A,
    selectors=dict(
        rkhs_pw_raw="Politis-White lag-by-lag rule on kernel trace-ACF (c=2, K_n=max(5,ceil(sqrt(log10 n))), M=2 m_hat); no adjustment",
        rkhs_planB1="z_h^2 = n(n+2) nu0 rho_k(h)^2/(n-h) (nu0 = U-corrected effective dimension); Q(p)=sum z^2; p_tilde=argmax_p {Q(p)-2p}, p<=H=ceil(sqrt n)+K_n; "
                    "detect iff Q(p_tilde)-2 p_tilde > tau=4.16 (95% null quantile of the scan statistic, H-independent); m_hat=p_tilde else 0; M=2 m_hat; demeaning-adjusted",
        rkhs_planB2="M_f = max(2 m_hat_PW, ceil(n^(1/3))) in the flat-top g(0), G; demeaning-adjusted (g_adj=g/(1-W/n), G_adj=G+(sum lam|k|/n) g_adj)",
        ppw_coord_raw="coordinate-wise PPW on raw X; headline = max over coordinates; median logged",
        ppw_steelman_x_x2="coordinate-wise PPW on X and X^2; per coordinate max over levels; headline = max over coordinates; median logged"),
    constants="b = (2G^2/D)^(1/3) n^(1/3); D_CB=(4/3)g^2, D_SB=2 g^2 (Patton-Politis-White 2009)",
    caps="tight = floor(sqrt n); PW = ceil(min(3 sqrt n, n/3)); both reported from the same real-valued b",
    grid="DGP1 rho in {0,.3,.6,.85,-.5} x d in {1,5}; DGP3 GARCH(.15,.80) d=1, (.20,.75) d=1, (.15,.80) d=5 independent-vol and common-vol; n in {250,500}; kernels gaussian, energy_q1.0; R=500; permutation reference B=199 (size reference only, no bootstrap engines)",
    oracle="long path N=50,000; PW at N for M (iid b*=1 exactly); b*(n)=(2G^2/D)^(1/3) n^(1/3) with population g, G; accuracy ~ +/-20%",
    decision_rules=dict(
        activate_planB="raw PW median b_CB (tight cap) < 3 over GARCH d=1 cells -> activate Plan B",
        axes="E_garch = median over GARCH cells of |log2(b_med/b*)|; E_ar = same over AR cells with rho != 0; iid: median b_med and P(b>2) over iid cells",
        eligibility="Plan B eligible iff iid median b <= 2 and iid P(b>2) <= 0.10",
        winner="eligible selector with smallest max(E_garch, E_ar); if none eligible -> no Plan B carried (report H2 nuanced)",
        steelman="report whether the winner's E_garch is below ppw_steelman_x_x2's"),
    per_dataset_false_safe="danger cell: permutation size(0.05) > 0.10; safe label: tr_floor predicted size <= 0.075; FS rate = P(safe label | danger cell); FA rate = P(pred>0.075 | benign cell with size <= 0.075)",
    seeds=f"SeedSequence({MASTER_SEED}, spawn_key=(20, config_id, rep_id, stream_id))")


# ======================================================================================
# 5. unit checks
# ======================================================================================
def _chk(name, ok, thr, **kw):
    d = dict(test=name, passed=bool(ok), threshold=thr); d.update(kw); return d


def u1_ppw_constants():
    out, ok = {}, True
    for phi in (0.5, 0.8):
        n = 250
        R = phi ** np.arange(0, 700)
        e = BS.flattop_gG(R, 400, n)                       # flat-top weight 1 up to lag 200, R(k) < 1e-19 there
        cf = (2 * phi / (1 - phi ** 2)) ** (2 / 3) * n ** (1 / 3)
        rel_sb = abs(e["b_sb"] / cf - 1); rel_ratio = abs(e["b_cb"] / e["b_sb"] / (1.5) ** (1 / 3) - 1)
        # agreement with the integer-valued core routine (ceil, tight cap)
        core = C.rkhs_block_length(R[:401], 80, n)
        e80 = BS.flattop_gG(R, 80, n)
        same = (core["b_cb"] == int(BS.apply_cap(e80["b_cb"], n, "tight")[()])) and (core["b_sb"] == int(BS.apply_cap(e80["b_sb"], n, "tight")[()]))
        out[f"phi{phi}"] = {"b_sb_closed_form_rel_err": float(rel_sb), "cb_over_sb_vs_(3/2)^(1/3)_rel_err": float(rel_ratio), "matches_core_integer_routine": bool(same)}
        ok &= rel_sb < 1e-9 and rel_ratio < 1e-12 and same
    return _chk("U1 PPW 2009 constants (D_CB=4/3 g^2, D_SB=2 g^2) vs AR(1) closed form", ok, "rel err < 1e-9", **out)


def u2_null_behaviour(R=150, n=250):
    res = {}
    ok = True
    allz, det, bcap = [], [], {s: [] for s in ("raw", "b1", "b2", "b1na", "b2na", "ppw", "st")}
    for d in (1, 5):
        for rep in range(R):
            X, Y = G.generate_pair(dict(dgp="dgp1", d=d, nx=n, ny=n, rho_x=0.0, rho_y=0.0), C.make_rng(MASTER_SEED, 94, d, rep, "data"))
            D = C.pairwise_dist(X, Y); sg = C.median_bandwidth(D)
            for k in KERNELS_2A:
                Kc = C.block_center(C.kernel_matrix(D, k, sg), n)
                o = BS.rkhs_selectors(Kc, n, n); o.update(BS.coord_selectors(X, Y))
                allz += [o["b1_z2mean_x"], o["b1_z2mean_y"]]; det += [o["b1_m_x"] > 0, o["b1_m_y"] > 0]
                for s in bcap:
                    pre, stat = BS._REG[s]
                    for sm in ("x", "y"):
                        key = f"{pre}_bcb_{sm}" if stat is None else f"{pre}_bcb_{stat}_{sm}"
                        bcap[s].append(o[key])
    med = {s: float(np.median(BS.apply_cap(np.array(v), n, "tight"))) for s, v in bcap.items()}
    p2 = {s: float(np.mean(BS.apply_cap(np.array(v), n, "tight") > 2)) for s, v in bcap.items()}
    res.update(z2_mean=float(np.mean(allz)), b1_false_detect_rate=float(np.mean(det)), median_b_cb_tight=med, P_b_gt_2=p2)
    ok &= 0.9 <= res["z2_mean"] <= 1.2 and res["b1_false_detect_rate"] <= 0.10
    ok &= med["raw"] == 1 and med["b1"] == 1 and med["ppw"] == 1 and med["st"] <= 2
    note = f"Plan B2 (info only, not a pass criterion): median b={med['b2']:.0f}, P(b>2)={p2['b2']:.2f}"
    return _chk("U2 iid behaviour (b_hat~1; B1 null calibration z^2 mean~1, false-detect<=10%)", ok, "z2 in [0.9,1.2]; detect<=0.10; medians=1", note=note, **res)


def u3_scan_tau():
    rng = np.random.default_rng(31)
    z2 = rng.standard_normal((200000, 21)) ** 2
    mx = np.maximum(np.cumsum(z2 - 2.0, axis=1).max(axis=1), 0)
    q = float(np.quantile(mx, 0.95))
    return _chk("U3 B1 scan critical value tau (95% null quantile)", abs(q - BS.B1_TAU) < 0.25, "|q95 - 4.16| < 0.25", q95=q, tau=BS.B1_TAU)


def u4_demeaning(R=300, n=250):
    ga, gu, Ga, Gu = [], [], [], []
    for rep in range(R):
        X, Y = G.generate_pair(dict(dgp="dgp1", d=1, nx=n, ny=n, rho_x=0.0, rho_y=0.0), C.make_rng(MASTER_SEED, 95, 0, rep, "data"))
        D = C.pairwise_dist(X, Y); Kc = C.block_center(C.kernel_matrix(D, "gaussian", C.median_bandwidth(D)), n)
        Rr = C.lag_traces(Kc[:n, :n], BS.lags_needed(n))
        a = BS.flattop_gG(Rr, 14, n, adjust=True); u = BS.flattop_gG(Rr, 14, n, adjust=False)
        ga.append(a["g"] / Rr[0]); gu.append(u["g"] / Rr[0]); Ga.append(a["G"] / Rr[0]); Gu.append(u["G"] / Rr[0])
    ok = abs(np.mean(ga) - 1) < 0.05 and abs(np.mean(Ga)) < 0.25 and abs(np.mean(Gu)) > abs(np.mean(Ga))
    return _chk("U4 demeaning adjustment removes the iid bias of g(0), G (M=14)", ok, "|mean g_adj/R0 - 1|<0.05, |mean G_adj/R0|<0.25",
                g_unadj=float(np.mean(gu)), g_adj=float(np.mean(ga)), G_unadj=float(np.mean(Gu)), G_adj=float(np.mean(Ga)))


def u5_kill_resume(paths, tmpdir):
    cfgs = [dict(config_id=0, dgp="dgp1", d=2, nx=100, ny=100, rho_x=0.0, rho_y=0.0, family="iid", okey="x", label="kr0"),
            dict(config_id=1, dgp="dgp3", d=1, nx=100, ny=100, rho_x=float("nan"), rho_y=float("nan"), alpha=0.15, beta=0.8, vol="independent",
                 family="GARCH", okey="y", label="kr1")]
    ex = dict(kernels=KERNELS_2A, B_perm=49, master_seed=MASTER_SEED, stage_id=93)
    tasks = S1.make_tasks(cfgs, 20, 5, "kr2a", **ex)
    shutil.rmtree(tmpdir, ignore_errors=True)
    A = S1.ShardStore(f"{tmpdir}/A_drive", f"{tmpdir}/A_local"); Bs = S1.ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    S1.run_sharded(A, tasks, "stage2a:s2a_shard", n_workers=1, tag="kr-ref")
    killed = False
    try:
        S1.run_sharded(Bs, tasks, "stage2a:s2a_shard", n_workers=2, stop_after=3, tag="kr-int")
    except S1.SimulatedKill:
        killed = True
    done = [t["name"] for t in tasks if Bs.verify_drive(t["name"])]
    if done:
        with open(Bs.dp(done[0]), "r+b") as f:
            f.truncate(50)
    shutil.rmtree(f"{tmpdir}/B_local", ignore_errors=True); os.makedirs(f"{tmpdir}/B_local")
    Bs = S1.ShardStore(f"{tmpdir}/B_drive", f"{tmpdir}/B_local")
    st = S1.run_sharded(Bs, tasks, "stage2a:s2a_shard", n_workers=2, tag="kr-resume")

    def dig(store):
        df = S1.load_all(store, tasks)
        df = df.drop(columns=[c for c in df.columns if "runtime" in c]).sort_values(["config_id", "rep_id", "kernel"]).reset_index(drop=True)
        return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest(), len(df)
    (hA, nA), (hB, nB) = dig(A), dig(Bs)
    ok = killed and hA == hB and nA == nB and st["corrupt_recompute"] >= 1
    return _chk("U5 kill/resume bit-identity (Stage 2A worker)", ok, "hashes identical", interrupted=killed, rows_ref=nA, rows_resumed=nB,
                corrupt_detected=st["corrupt_recompute"], sha_ref=hA[:16], sha_resumed=hB[:16])


def u6_oracle_closed_form(odf):
    r = odf[(odf.key == "var1_d5_rho+0.60") & (odf.kernel == "gaussian")].iloc[0]
    hh = np.arange(0, 3000)
    Rc = S1.gaussian_var1_Rk(hh, 0.6, 5, r.sigma)
    m, _ = C.pw_mhat(Rc[:300], 50000); e_pw = BS.flattop_gG(Rc[:301], int(min(2 * m, 300)), 50000)
    e_inf = BS.flattop_gG(Rc, 2000, 250)
    d_lam = abs(r.lam_or / e_inf["lam"] - 1); d_b = abs(r.bcb_250 / e_inf["b_cb"] - 1)
    return dict(check="U6 long-path oracle vs closed form (Gaussian VAR(1), rho=.6, d=5)", passed=bool(d_lam < 0.15 and d_b < 0.25),
                threshold="Lambda* within 15%, b*_CB(250) within 25%", lam_rel_diff=float(d_lam), bcb_rel_diff=float(d_b),
                detail=f"oracle Lambda {r.lam_or:.3f} / b* {r.bcb_250:.2f}; closed form Lambda {e_inf['lam']:.3f} / b* {e_inf['b_cb']:.2f}")


# ======================================================================================
# 6. run driver
# ======================================================================================
def run_stage2a(root=None, R=500, B_perm=199, shard_size=50, n_workers=2, configs=None, stop_after=None, quick_unit=False):
    global ROOT
    if root:
        ROOT = root
        S1.ROOT = root
    paths = P2(ROOT)
    S1.limit_threads()
    t0 = time.time()
    pre = f"{paths['reports']}/stage2a_preregistration.json"
    body = json.dumps(PREREG, sort_keys=True, default=str)
    if not os.path.exists(pre):
        jdump(dict(PREREG, written=now(), sha256_of_body=hashlib.sha256(body.encode()).hexdigest()), pre)
        log(f"pre-registration written BEFORE any 2A data: {pre}")
    else:
        log("pre-registration already on Drive")
    cfgs = configs or s2a_configs()
    odf = build_oracles_2a(paths, cfgs)
    log(f"2A oracles ready ({time.time()-t0:.0f}s)")
    # unit checks (cheap; re-run on every invocation, results saved)
    uc = []
    for fn in (u1_ppw_constants, lambda: u2_null_behaviour(60 if quick_unit else 150), u3_scan_tau, lambda: u4_demeaning(200 if quick_unit else 300),
               lambda: u5_kill_resume(paths, f"{S1.LOCAL_TMP}/_kr2a")):
        t1 = time.time()
        try:
            r = fn()
        except Exception as e:
            r = _chk("crashed", False, "", error=repr(e), trace=traceback.format_exc()[-600:])
        r["seconds"] = time.time() - t1; uc.append(r)
        log(f"  {r['test']}: {'PASS' if r['passed'] else 'FAIL'} ({r['seconds']:.0f}s)")
    u6 = u6_oracle_closed_form(odf); u6["passed"] = bool(u6["passed"]); uc.append(dict(u6, test=u6["check"]))
    log(f"  {u6['check']}: {'PASS' if u6['passed'] else 'FAIL'}")
    jdump(dict(unit_checks=uc, written=now()), f"{paths['reports']}/stage2a_unit_checks.json")
    store = S1.ShardStore(paths["ckpt"], S1.LOCAL_TMP + "/stage2a")
    tasks = S1.make_tasks(cfgs, R, shard_size, "s2a", kernels=KERNELS_2A, B_perm=B_perm, stage_id=STAGE_ID_2A)
    log(f"STAGE 2A: {len(cfgs)} configs x {len(KERNELS_2A)} kernels = {len(cfgs)*len(KERNELS_2A)} cells, R={R}, {len(tasks)} shards, workers={n_workers}")
    st = S1.run_sharded(store, tasks, "stage2a:s2a_shard", n_workers=n_workers, stop_after=stop_after, tag="s2a")
    st["total_wall_min"] = (time.time() - t0) / 60
    with open(f"{paths['ckpt']}/run_log.jsonl", "a") as f:
        f.write(json.dumps(dict(time=now(), part="2A", **st), default=str) + "\n")
    man = []
    for t in tasks:
        if store.verify_drive(t["name"]):
            m = json.load(open(store.ds(t["name"]))); man.append(dict(name=t["name"], sha256=m["sha256"], rows=m["rows"]))
    jdump(dict(created=now(), n_shards=len(man), rows_total=int(sum(m["rows"] for m in man)), shards=man), f"{paths['ckpt']}/manifest_stage2a.json")
    log(f"STAGE 2A run finished: {len(man)}/{len(tasks)} shards verified ({(time.time()-t0)/60:.1f} min)")
    return st


# ======================================================================================
# 7. scoring
# ======================================================================================
SEL_TAB = ("raw", "b1", "b2", "ppw", "st")
SEL_ALL = SEL_TAB + ("b1na", "b2na", "ppwm", "stm")
RKHS_ALL = ("raw", "b1", "b2", "b1na", "b2na")


def _q(x):
    return [float(v) for v in np.quantile(x, [0.25, 0.5, 0.75])]


def cell_summary_2a(df, cfgs, odf):
    cmap = {c["config_id"]: c for c in cfgs}
    rows = []
    for (cid, kern), g in df.groupby(["config_id", "kernel"]):
        c = cmap[cid]; n = c["nx"]; ct, cp = BS.cap_tight(n), BS.cap_pw(n)
        o = odf[(odf.key == c["okey"]) & (odf.kernel == kern)].iloc[0]
        r = dict(config_id=cid, label=c["label"], regime=c["regime"], family=c["family"], dgp=c["dgp"], d=c["d"], n=n, kernel=kern, R=len(g),
                 rho=c["rho_x"], bstar_cb=float(o[f"bcb_{n}"]), bstar_sb=float(o[f"bsb_{n}"]), lam_or=float(o.lam_or), m_or=int(o.m_or), cap_tight=ct, cap_pw=cp)
        r["bstar_cb_tight"] = float(max(1, min(math.ceil(r["bstar_cb"] - 1e-12), ct)))
        r["bstar_sb_tight"] = float(max(1, min(math.ceil(r["bstar_sb"] - 1e-12), ct)))
        for s in SEL_ALL:
            for kind in ("cb", "sb"):
                br = BS.get_b(g, s, kind)
                bt, bp = BS.apply_cap(br, n, "tight"), BS.apply_cap(br, n, "pw")
                q1, md, q3 = _q(bt)
                r.update({f"{s}_{kind}_q1": q1, f"{s}_{kind}_med": md, f"{s}_{kind}_q3": q3, f"{s}_{kind}_med_pw": float(np.median(bp)),
                          f"{s}_{kind}_pfloor": float(np.mean(bt == 1)), f"{s}_{kind}_pcap": float(np.mean(np.ceil(br - 1e-12) >= ct)),
                          f"{s}_{kind}_pcap_pw": float(np.mean(np.ceil(br - 1e-12) >= cp)), f"{s}_{kind}_pgt2": float(np.mean(bt > 2))})
                if kind == "cb":
                    r[f"{s}_cb_hit"] = float(np.mean(bt >= 0.5 * r["bstar_cb_tight"]))      # sensitivity: at least half the oracle length
            if s in RKHS_ALL:
                r[f"{s}_gfl"] = float(np.mean(np.r_[g[f"{s}_gfl_x"], g[f"{s}_gfl_y"]]))
                ratio = np.r_[g[f"{s}_lam_x"], g[f"{s}_lam_y"]] / r["lam_or"]
                q1, md, q3 = _q(ratio); r.update({f"{s}_lrv_q1": q1, f"{s}_lrv_med": md, f"{s}_lrv_q3": q3})
        r["b1_detect"] = float(np.mean(np.r_[g.b1_m_x > 0, g.b1_m_y > 0]))
        r["pw_m_med"] = float(np.median(np.r_[g.raw_m_x, g.raw_m_y])); r["nu0_med"] = float(np.median(np.r_[g.nu0_x, g.nu0_y]))
        r["size05"] = float(np.mean(g.p_value <= 0.05)); r["mcse05"] = math.sqrt(0.05 * 0.95 / len(g))
        r["pred_tr_floor"] = float(g.pred_tr_floor_05.mean()); r["pred_tr_floor_sd"] = float(g.pred_tr_floor_05.std())
        r["pred_base_tr"] = float(g.pred_base_tr_05.mean())
        r["n_nan"] = int(g[["p_value", "pred_tr_floor_05", "raw_bcb_x", "b1_bcb_x", "b2_bcb_x", "ppw_bcb_max_x", "st_bcb_max_x"]].isna().sum().sum())
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["n", "config_id", "kernel"]).reset_index(drop=True)


def regime_group(r):
    if r["family"] == "GARCH":
        return "GARCH"
    if r["family"] == "iid":
        return "iid"
    return {0.3: "AR weak (0.3)", -0.5: "AR neg (-0.5)", 0.6: "AR mid (0.6)", 0.85: "AR strong (0.85)"}[round(r["rho"], 2)]


def decision_gate(cs):
    g1 = cs[(cs.family == "GARCH") & (cs.d == 1)]
    raw_med = float(np.median(g1.raw_cb_med)); activate = raw_med < 3
    ax = {}
    garch, ar, iid = cs[cs.family == "GARCH"], cs[cs.family == "AR"], cs[cs.family == "iid"]
    for s in SEL_ALL:
        e = lambda sub: float(np.median(np.abs(np.log2(sub[f"{s}_cb_med"] / sub.bstar_cb_tight))))
        ax[s] = dict(E_garch=e(garch), E_ar=e(ar), iid_med=float(np.median(iid[f"{s}_cb_med"])), iid_pgt2=float(iid[f"{s}_cb_pgt2"].mean()),
                     garch_hit=float(garch[f"{s}_cb_hit"].mean()), ar_hit=float(ar[f"{s}_cb_hit"].mean()),
                     garch_d1_med=float(np.median(g1[f"{s}_cb_med"])))
        ax[s]["eligible"] = bool(ax[s]["iid_med"] <= 2 and ax[s]["iid_pgt2"] <= 0.10)
        ax[s]["worst"] = max(ax[s]["E_garch"], ax[s]["E_ar"])
    cand = [s for s in ("b1", "b2") if ax[s]["eligible"]]
    winner = min(cand, key=lambda s: ax[s]["worst"]) if cand else None
    beats_steelman = None if winner is None else bool(ax[winner]["E_garch"] < ax["st"]["E_garch"])
    return dict(raw_median_garch_d1=raw_med, activate_planB=activate, axes=ax, winner=winner, beats_steelman_garch=beats_steelman,
                steelman_E_garch=ax["st"]["E_garch"])


def per_dataset_fs(df, pred_col="pred_tr_floor_05", obs_thr=DANGER_THR, safe_thr=SAFE_THR, fam_col=None):
    obs = df.groupby(["config_id", "kernel"]).p_value.apply(lambda p: float(np.mean(p <= 0.05))).rename("obs")
    d2 = df.join(obs, on=["config_id", "kernel"])
    safe = d2[pred_col] <= safe_thr
    danger, benign = d2.obs > obs_thr, d2.obs <= safe_thr
    out = dict(fs_rate_danger=float(safe[danger].mean()) if danger.any() else float("nan"), n_danger_rows=int(danger.sum()),
               fa_rate_benign=float((~safe[benign]).mean()) if benign.any() else float("nan"), n_benign_rows=int(benign.sum()))
    cell = d2.groupby(["config_id", "kernel"]).agg(obs=("obs", "first"), pred_mean=(pred_col, "mean"), pred_sd=(pred_col, "std"),
                                                    frac_safe=(pred_col, lambda x: float(np.mean(x <= safe_thr)))).reset_index()
    cell["cls"] = np.where(cell.obs > obs_thr, "danger", np.where(cell.obs <= safe_thr, "benign", "borderline"))
    cell["cell_false_safe"] = (cell.pred_mean <= safe_thr) & (cell.obs > obs_thr)
    return out, cell


def fs_by_family(cell, famlookup):
    cell = cell.copy(); cell["family"] = cell.config_id.map(famlookup)
    res = {}
    for fam, g in cell.groupby("family"):
        dg, bn = g[g["cls"] == "danger"], g[g["cls"] == "benign"]
        res[fam] = dict(n_danger_cells=len(dg), fs_rate=float(dg.frac_safe.mean()) if len(dg) else float("nan"),
                        n_benign_cells=len(bn), fa_rate=float(1 - bn.frac_safe.mean()) if len(bn) else float("nan"))
    return res


# ======================================================================================
# 8. figures
# ======================================================================================
def _save(fig, paths, name):
    fig.savefig(f"{paths['figs']}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{paths['figs']}/{name}.pdf", bbox_inches="tight")


SEL_COL = {"raw": "#999999", "b1": "#1b9e77", "b2": "#d95f02", "ppw": "#7570b3", "st": "#e7298a"}


def fig1(cfgs, paths, n_data=60, H=40):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    npz = np.load(f"{paths['oracles']}/oracle_2a_acf.npz")
    n = 250
    sel = [c for c in cfgs if c["nx"] == n and c["family"] == "GARCH" and c["alpha"] == 0.15]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    kc = {"gaussian": "#1b9e77", "energy_q1.0": "#d95f02"}
    for ax, c in zip(axs, sel):
        acf = {k: [] for k in KERNELS_2A}; nus = []; lin, sq = [], []
        for rep in range(n_data):
            X, Y = G.generate_pair(c, C.make_rng(MASTER_SEED, STAGE_ID_2A, c["config_id"], rep, "data"))
            D = C.pairwise_dist(X, Y); sg = C.median_bandwidth(D)
            for k in KERNELS_2A:
                Kc = C.block_center(C.kernel_matrix(D, k, sg), n)
                for blk in (Kc[:n, :n], Kc[n:, n:]):
                    R = C.lag_traces(blk, H); acf[k].append(R / R[0])
                    if k == "gaussian":
                        nus.append(BS.kernel_nu0(blk)[0])
            for Z in (X, Y):
                lin.append(BS._autocov(Z, H).mean(1)); sq.append(BS._autocov(Z ** 2, H).mean(1))
        hh = np.arange(1, H + 1)
        for k in KERNELS_2A:
            A = np.array(acf[k])[:, 1:H + 1]
            ax.plot(hh, A.mean(0), "-", c=kc[k], lw=1.8, label=f"kernel trace-ACF ({k})")
            ax.fill_between(hh, np.quantile(A, .25, 0), np.quantile(A, .75, 0), color=kc[k], alpha=.18)
            Ro = npz[f"{c['okey']}|{k}"]; ax.plot(hh, (Ro / Ro[0])[1:H + 1], ":", c=kc[k], lw=2)
        L = np.array(lin); Q = np.array(sq)
        ax.plot(hh, (L[:, 1:H + 1] / L[:, :1]).mean(0), "k-", lw=1, label="linear ACF of X (coordinate mean)")
        ax.plot(hh, (Q[:, 1:H + 1] / Q[:, :1]).mean(0), c="#8c564b", lw=1.2, label="ACF of X^2")
        thr = 2 * math.sqrt(math.log10(n) / n); nu = float(np.median(nus))
        ax.axhline(thr, c="grey", ls="--", lw=1, label="PW lag-by-lag cutoff 2 sqrt(log10 n / n)")
        ax.axhline(2 / math.sqrt(n * nu), c="#1b9e77", ls="-.", lw=1, label=f"kernel-null 2SE = 2/sqrt(n nu0), nu0~{nu:.1f} (gaussian)")
        ax.axhline(0, c="k", lw=.5); ax.set_title(f"{c['regime']} (n=250); solid=mean est., band=IQR, dotted=oracle", fontsize=8)
        ax.set_xlabel("lag h")
    axs[0].set_ylabel("autocorrelation"); axs[0].legend(fontsize=6.5)
    fig.suptitle("Fig 1. Why raw PW stops at m_hat = 0 on GARCH: kernel memory is below the lag-by-lag cutoff but persistent"); fig.tight_layout()
    _save(fig, paths, "fig1_garch_acf_vs_threshold"); plt.close(fig)


def fig2(df, cs, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    regs = [("AR rho=+0.00 d=1", "iid d=1"), ("AR rho=+0.30 d=1", "AR .3 d=1"), ("AR rho=+0.60 d=1", "AR .6 d=1"), ("AR rho=+0.85 d=1", "AR .85 d=1"),
            ("GARCH(.15,.80) d=1", "G(.15,.80) d=1"), ("GARCH(.20,.75) d=1", "G(.20,.75) d=1"),
            ("GARCH(.15,.80) d=5 indep-vol", "G d=5 indep"), ("GARCH(.15,.80) d=5 common-vol", "G d=5 common")]
    fig, axs = plt.subplots(2, 1, figsize=(17, 9), sharey=False)
    for ax, n in zip(axs, (250, 500)):
        pos, k0 = 0, 0
        for reg, short in regs:
            sub = cs[(cs.regime == reg) & (cs.n == n) & (cs.kernel == "gaussian")].iloc[0]
            g = df[(df.config_id == sub.config_id) & (df.kernel == "gaussian")]
            data = [BS.apply_cap(BS.get_b(g, s, "cb"), n, "tight") for s in SEL_TAB]
            bp = ax.boxplot(data, positions=pos + np.arange(5), widths=.8, patch_artist=True, showfliers=False)
            for patch, s in zip(bp["boxes"], SEL_TAB):
                patch.set_facecolor(SEL_COL[s]); patch.set_alpha(.75)
            for m in bp["medians"]:
                m.set_color("k")
            ax.hlines(sub.bstar_cb_tight, pos - .5, pos + 4.5, colors="k", linestyles="--", lw=1.6)
            for j, s in enumerate(SEL_TAB):
                ax.text(pos + j, -0.02 * BS.cap_tight(n), f"{100*sub[f'{s}_cb_pfloor']:.0f}/{100*sub[f'{s}_cb_pcap']:.0f}", fontsize=5.5, ha="center", va="top", rotation=90)
            ax.text(pos + 2, BS.cap_tight(n) * 1.03, short, ha="center", fontsize=8)
            pos += 6
        ax.set_ylim(-0.2 * BS.cap_tight(n), BS.cap_tight(n) * 1.12); ax.set_xticks([]); ax.set_ylabel(f"b_CB (tight cap {BS.cap_tight(n)}), n={n}")
        ax.set_title(f"n={n}: boxes = selected b_CB over {int(sub.R)*2} samples (gaussian kernel); dashed = oracle b*; labels = %floor/%cap", fontsize=8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=SEL_COL[s], label=BS.SEL_NAME[s]) for s in SEL_TAB], ncol=5, fontsize=8, loc="lower center")
    fig.suptitle("Fig 2. Selected block lengths vs oracle optimum"); fig.tight_layout(rect=[0, 0.04, 1, 0.98]); _save(fig, paths, "fig2_block_length_distributions"); plt.close(fig)


def fig3(cs, cell_fs, s1b_cell, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(17, 5.2))
    ax = axs[0]
    sub = cs[(cs.kernel == "gaussian")].copy(); sub["grp"] = sub.apply(regime_group, axis=1)
    order = ["iid", "AR neg (-0.5)", "AR weak (0.3)", "AR mid (0.6)", "AR strong (0.85)", "GARCH"]
    w = 0.25
    for j, s in enumerate(("raw", "b1", "b2")):
        med, lo, hi = [], [], []
        for g in order:
            v = sub[sub.grp == g][f"{s}_lrv_med"]; med.append(v.median()); lo.append(sub[sub.grp == g][f"{s}_lrv_q1"].median()); hi.append(sub[sub.grp == g][f"{s}_lrv_q3"].median())
        x = np.arange(len(order)) + (j - 1) * w
        ax.bar(x, med, w, color=SEL_COL[s], alpha=.85, label=BS.SEL_NAME[s], yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)], capsize=2, error_kw=dict(lw=.7))
    ax.axhline(1, c="k", ls="--", lw=1); ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(order, rotation=20, fontsize=8)
    ax.set_ylabel("g_hat(0) / g_oracle(0)  (median over cells; bar = median IQR)"); ax.set_title("(a) Long-run trace accuracy (gaussian)", fontsize=9); ax.legend(fontsize=7)
    ax = axs[1]
    c2 = cell_fs[cell_fs["cls"] == "danger"].sort_values("frac_safe", ascending=False)
    lab = [f"{r.label_short}" for r in c2.itertuples()]
    ax.barh(np.arange(len(c2)), c2.frac_safe, color=["#c44e52" if f == "GARCH" else "#4c72b0" for f in c2.family])
    ax.set_yticks(np.arange(len(c2))); ax.set_yticklabels(lab, fontsize=5.5); ax.invert_yaxis()
    ax.set_xlabel("per-dataset false-safe rate  P(pred <= 0.075 | danger cell)"); ax.set_xlim(0, 1)
    ax.set_title("(b) Locked tr_floor, per-dataset false-safe by danger cell (red = GARCH)", fontsize=9)
    fig.suptitle("Fig 3. LRV accuracy and per-dataset false-safe"); fig.tight_layout(); _save(fig, paths, "fig3_lrv_accuracy_and_per_dataset_fs"); plt.close(fig)


# ======================================================================================
# 9. report + finalize
# ======================================================================================
def _cellfmt(r, s, kind="cb"):
    return (f"{r[f'{s}_{kind}_med']:.0f} [{r[f'{s}_{kind}_q1']:.0f},{r[f'{s}_{kind}_q3']:.0f}] f{100*r[f'{s}_{kind}_pfloor']:.0f}/c{100*r[f'{s}_{kind}_pcap']:.0f}")


def build_report_2a(paths, uc, cs, gate, fs2a, fs_cell, fs_fam, fs1b, fs1b_fam, odf, run_info, R):
    L = []; A = L.append
    A("# Stage 2A audit report (send_to_claude_2a.md)\n")
    A(f"Generated {now()} | master seed {MASTER_SEED} | stage_id={STAGE_ID_2A} | pre-registration: `reports/stage_2/stage2a_preregistration.json`\n")
    pf = S1.platform_info()
    A("## 1. Run metadata")
    A(f"- Python {pf['python']} | numpy {pf['numpy']} | scipy {pf['scipy']} | CPU {pf['cpu_model']} (cpu_count {pf['cpu_count']}) | float64 | threads {pf['threads']}")
    A(f"- Design: {cs.config_id.nunique()} configs x {cs.kernel.nunique()} kernels = {len(cs)} cells; R={R} datasets/cell (each yields 2 selector outputs, x and y); permutation reference B=199; "
      f"{run_info['rows']:,} rows; NaN in key columns = {int(cs.n_nan.sum())}")
    A(f"- Compute: {run_info['cpu_hours']:.2f} worker-hours; wall {run_info['wall_min']:.1f} min (last invocation incl. oracles + unit checks); {run_info['n_invocations']} invocation(s), "
      f"{run_info['n_resumed']} resumed; shards verified {run_info['verified']}/{run_info['n_tasks']} (sha256).")
    A("- Caps: tight = floor(sqrt n) (15 @250, 22 @500); PW = ceil(min(3 sqrt n, n/3)) (48 @250, 68 @500). Main tables use the tight cap; PW-cap comparison in section 6.\n")
    A("## 2. Unit checks")
    A("| check | pass | threshold | detail |\n|---|:-:|---|---|")
    for t in uc:
        det = {k: v for k, v in t.items() if k not in ("test", "check", "passed", "threshold", "seconds", "trace")}
        s = json.dumps(det, default=lambda o: float(o) if hasattr(o, "item") else str(o))
        A(f"| {t.get('test', t.get('check'))} | {'PASS' if t['passed'] else '**FAIL**'} | {t['threshold']} | `{s[:700]}` |")
    A("\n## 3. Stage 2A decision gate (rules pre-registered)")
    A(f"- **Raw PW median b_CB (tight cap) over GARCH d=1 cells = {gate['raw_median_garch_d1']:.1f}**  -> rule 'median < 3' => **Plan B {'ACTIVATED' if gate['activate_planB'] else 'not activated'}**.")
    A("\n| selector | E_garch | E_ar | iid median b | iid P(b>2) | eligible (iid<=2, P<=0.10) | GARCH hit-rate (b>=b*/2) | AR hit-rate | GARCH d=1 median b |\n|---|---|---|---|---|---|---|---|---|")
    for s in SEL_ALL:
        a = gate["axes"][s]
        A(f"| {BS.SEL_NAME[s]} | {a['E_garch']:.2f} | {a['E_ar']:.2f} | {a['iid_med']:.1f} | {a['iid_pgt2']:.2f} | {'yes' if a['eligible'] else 'no'} | {a['garch_hit']:.2f} | {a['ar_hit']:.2f} | {a['garch_d1_med']:.1f} |")
    A("\nE_* = median over cells of |log2(median b_hat / oracle b*)| (both tight-capped; lower is better). Hit-rate = share of datasets with b_hat >= b*/2.")
    w = gate["winner"]
    A(f"\n**Plan B carried to Stage 2B: {BS.SEL_NAME[w] if w else 'NONE (neither Plan B is iid-stable) -> report H2 as nuanced/negative unless Stage 2B finds otherwise'}.** "
      + ("" if w is None else f"Beats the steelman PPW(X,X^2) on GARCH (E_garch {gate['axes'][w]['E_garch']:.2f} vs {gate['steelman_E_garch']:.2f}): **{gate['beats_steelman_garch']}**."))
    A("\n## 4. Selector comparison: median [Q1,Q3] of b_CB (tight cap; pooled x and y), f = % at floor (b=1), c = % at cap")
    A("| cell | oracle b* (raw / capped) | raw PW | Plan B1 | Plan B2 | PPW coord (max) | steelman X,X^2 (max) | B1 detect % | PW m_hat med |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in cs.iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | {r.bstar_cb:.1f} / {r.bstar_cb_tight:.0f} | " + " | ".join(_cellfmt(r, s) for s in SEL_TAB) +
          f" | {100*r.b1_detect:.0f} | {r.pw_m_med:.0f} |")
    A("\n## 5. b_SB medians (tight cap) vs oracle")
    A("| cell | b*_SB | raw | B1 | B2 | PPW | steelman |\n|---|---|---|---|---|---|---|")
    for _, r in cs.iterrows():
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | {r.bstar_sb:.1f} | " + " | ".join(f"{r[f'{s}_sb_med']:.0f}" for s in SEL_TAB) + " |")
    A("\n## 6. Cap-rule comparison (mean over cells in group): median b under tight cap / PW cap  |  % at cap tight / PW")
    cs2 = cs.copy(); cs2["grp"] = cs2.apply(regime_group, axis=1)
    A("| group | n | raw | B1 | B2 | PPW | steelman |\n|---|---|---|---|---|---|---|")
    for (g, n), sub in cs2.groupby(["grp", "n"], sort=False):
        A(f"| {g} | {n} | " + " | ".join(f"{sub[f'{s}_cb_med'].mean():.1f}/{sub[f'{s}_cb_med_pw'].mean():.1f} | {100*sub[f'{s}_cb_pcap'].mean():.0f}%/{100*sub[f'{s}_cb_pcap_pw'].mean():.0f}%".replace(" | ", "  |  ") for s in SEL_TAB) + " |")
    A("\n## 7. Long-run trace accuracy  g_hat(0)/g_oracle(0): median [Q1,Q3];  % datasets where g(0) floor (0.1 R0) is active")
    A("| cell | Lambda* | raw | B1 (adj) | B2 (adj) | B2 (no adj) | g-floor % raw/B1/B2 |\n|---|---|---|---|---|---|---|")
    for _, r in cs.iterrows():
        f = lambda s: f"{r[f'{s}_lrv_med']:.2f} [{r[f'{s}_lrv_q1']:.2f},{r[f'{s}_lrv_q3']:.2f}]"
        A(f"| {r.label} {r.kernel.replace('energy_q','E')} | {r.lam_or:.2f} | {f('raw')} | {f('b1')} | {f('b2')} | {f('b2na')} | {100*r.raw_gfl:.0f}/{100*r.b1_gfl:.0f}/{100*r.b2_gfl:.0f} |")
    A("\n## 8. Per-dataset (replicate-level) false-safe rate of the locked tr_floor diagnostic")
    A("Definitions: danger cell = permutation size(0.05) > 0.10; benign = size <= 0.075; safe label = predicted size <= 0.075. "
      "FS = P(safe label | dataset in danger cell). FA = P(not safe | dataset in benign cell). Cell-level (mean-prediction) false-safe cells listed separately.\n")
    A("| source | FS rate (danger rows) | #danger rows | FA rate (benign rows) | #benign rows | cell-level false-safe cells |\n|---|---|---|---|---|---|")
    A(f"| Stage 2A, locked tr_floor | {fs2a['fs_rate_danger']:.3f} | {fs2a['n_danger_rows']} | {fs2a['fa_rate_benign']:.3f} | {fs2a['n_benign_rows']} | {int(fs_cell.cell_false_safe.sum())} |")
    if fs1b is not None:
        A(f"| Stage 1b (held-out, locked tr_floor) | {fs1b['fs_rate_danger']:.3f} | {fs1b['n_danger_rows']} | {fs1b['fa_rate_benign']:.3f} | {fs1b['n_benign_rows']} | - |")
    A(f"| Stage 2A, unfloored baseline (reference) | {fs2a['base_fs']:.3f} | {fs2a['n_danger_rows_base']} | {fs2a['base_fa']:.3f} | - | - |")
    A("\nBy family (cell-averaged):\n\n| source | family | danger cells | FS rate | benign cells | FA rate |\n|---|---|---|---|---|---|")
    for fam, v in fs_fam.items():
        A(f"| 2A | {fam} | {v['n_danger_cells']} | {v['fs_rate']:.3f} | {v['n_benign_cells']} | {v['fa_rate']:.3f} |")
    if fs1b_fam:
        for fam, v in fs1b_fam.items():
            A(f"| 1b | {fam} | {v['n_danger_cells']} | {v['fs_rate']:.3f} | {v['n_benign_cells']} | {v['fa_rate']:.3f} |")
    A("\nPer-cell detail (2A):\n\n| cell | perm size | class | mean pred (sd) | per-dataset P(safe) |\n|---|---|---|---|---|")
    for r in fs_cell.sort_values(["n", "config_id", "kernel"]).itertuples():
        A(f"| {r.label_short} | {r.obs:.3f} | {r.cls} | {r.pred_mean:.3f} ({r.pred_sd:.3f}) | {r.frac_safe:.3f} |")
    A("\n## 9. Oracle table (long path N=50,000)")
    A("| key | kernel | Lambda* | m_hat* | M* | b*_CB(250) | b*_CB(500) | b*_SB(250) | b*_SB(500) |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in odf.iterrows():
        A(f"| {r.key} | {r.kernel.replace('energy_q','E')} | {r.lam_or:.2f} | {r.m_or} | {r.M_or} | {r.bcb_250:.1f} | {r.bcb_500:.1f} | {r.bsb_250:.1f} | {r.bsb_500:.1f} |")
    an = []
    for _, r in cs.iterrows():
        if r.family == "iid" and (r.raw_cb_med != 1):
            an.append(f"IID: raw PW median b != 1 in {r.label} {r.kernel}")
        if r.family == "iid" and r.b1_detect > 0.12:
            an.append(f"IID: B1 false-detect {100*r.b1_detect:.0f}% in {r.label} {r.kernel}")
        for s in SEL_TAB:
            if r[f"{s}_cb_pcap"] > 0.30:
                an.append(f"CAP: {BS.SEL_NAME[s]} hits the tight cap in {100*r[f'{s}_cb_pcap']:.0f}% of samples: {r.label} {r.kernel}")
        if r.n_nan:
            an.append(f"NaN in {r.label} {r.kernel}")
    A("\n## 10. Auto-generated anomaly list")
    A("\n".join(f"- {x}" for x in an[:60]) if an else "- none")
    A("\n## 11. Files\n- `checkpoints/stage_2a/summary_2a_cells.csv`, `per_dataset_fs_2a.csv`, `replicates_2a.parquet`, `manifest_stage2a.json`, `run_log.jsonl`\n"
      "- `figures/stage_2a/fig1_garch_acf_vs_threshold | fig2_block_length_distributions | fig3_lrv_accuracy_and_per_dataset_fs` (.png 300 DPI + .pdf)\n"
      "- `oracles/oracle_2a.csv`, `oracle_2a_acf.npz`; `reports/stage_2/stage2a_preregistration.json`, `stage2a_unit_checks.json`")
    return "\n".join(L)


def finalize_stage2a(root=None, R=500, shard_size=50):
    global ROOT
    if root:
        ROOT = root; S1.ROOT = root
    import matplotlib; matplotlib.use("Agg")
    paths = P2(ROOT)
    cfgs = s2a_configs()
    store = S1.ShardStore(paths["ckpt"], S1.LOCAL_TMP + "/stage2a")
    tasks = S1.make_tasks(cfgs, R, shard_size, "s2a", kernels=KERNELS_2A, B_perm=199, stage_id=STAGE_ID_2A)
    ok = [t for t in tasks if store.verify_drive(t["name"])]
    if len(ok) < len(tasks):
        log(f"WARNING: {len(ok)}/{len(tasks)} shards verified -- PARTIAL report")
    df = S1.load_all(store, tasks)
    df.to_parquet(f"{paths['ckpt']}/replicates_2a.parquet", index=False)
    odf = pd.read_csv(f"{paths['oracles']}/oracle_2a.csv")
    cs = cell_summary_2a(df, cfgs, odf)
    cs.to_csv(f"{paths['ckpt']}/summary_2a_cells.csv", index=False)
    gate = decision_gate(cs)
    # per-dataset false-safe
    fs2a, fs_cell = per_dataset_fs(df, "pred_tr_floor_05")
    base = per_dataset_fs(df, "pred_base_tr_05")[0]
    fs2a["base_fs"], fs2a["base_fa"], fs2a["n_danger_rows_base"] = base["fs_rate_danger"], base["fa_rate_benign"], base["n_danger_rows"]
    cmap = {c["config_id"]: c for c in cfgs}
    fs_cell["label"] = fs_cell.config_id.map(lambda i: cmap[i]["label"]); fs_cell["n"] = fs_cell.config_id.map(lambda i: cmap[i]["nx"])
    fs_cell["family"] = fs_cell.config_id.map(lambda i: cmap[i]["family"].replace("iid", "AR"))
    fs_cell["label_short"] = fs_cell.label + " " + fs_cell.kernel.str.replace("energy_q", "E")
    fs_cell.to_csv(f"{paths['ckpt']}/per_dataset_fs_2a.csv", index=False)
    fs_fam = fs_by_family(fs_cell.assign(config_id=fs_cell.config_id), {i: cmap[i]["family"].replace("iid", "AR") for i in cmap})
    # Stage 1b reference (if its replicate file is on Drive)
    fs1b, fs1b_fam = None, None
    f1b = f"{paths['stage1_ckpt']}/replicates_gate1b.parquet"
    if os.path.exists(f1b):
        d1 = pd.read_parquet(f1b)
        fs1b, c1 = per_dataset_fs(d1, "pred_s2d_tr_05")
        fam1 = d1.groupby("config_id").dgp.first().map(lambda x: "GARCH" if x == "dgp3" else "AR").to_dict()
        fs1b_fam = fs_by_family(c1, fam1)
    uc = json.load(open(f"{paths['reports']}/stage2a_unit_checks.json"))["unit_checks"] if os.path.exists(f"{paths['reports']}/stage2a_unit_checks.json") else []
    log("figures ...")
    fig1(cfgs, paths); fig2(df, cs, paths); fig3(cs, fs_cell, None, paths)
    runs = [json.loads(l) for l in open(f"{paths['ckpt']}/run_log.jsonl")] if os.path.exists(f"{paths['ckpt']}/run_log.jsonl") else []
    wt = sum(json.load(open(store.ds(t["name"]))).get("runtime_s", 0.0) for t in ok)
    run_info = dict(rows=len(df), cpu_hours=wt / 3600, wall_min=(runs[-1].get("total_wall_min", float("nan")) if runs else float("nan")),
                    n_invocations=len(runs), n_resumed=sum(1 for r in runs if r.get("skipped_ok", 0) + r.get("synced_local", 0) > 0),
                    verified=len(ok), n_tasks=len(tasks))
    txt = build_report_2a(paths, uc, cs, gate, fs2a, fs_cell, fs_fam, fs1b, fs1b_fam, odf, run_info, R)
    out = f"{paths['reports']}/send_to_claude_2a.md"
    open(out, "w").write(txt)
    kb = len(txt.encode()) / 1024
    log(f"report written: {out} ({kb:.1f} KB)")
    return dict(report=out, kb=kb, gate=gate, fs=fs2a)
