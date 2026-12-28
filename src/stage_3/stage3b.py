"""
stage3b.py -- Stage 3B (stage_id = 31): raw + size-adjusted power, matched-null rerun with continuous z, sensitivity
slices, and the 25 s synthetic-EEG null check.  Requires stage3a.py and the Stage 1-2 modules in the same folder.

Seeding
  Power and matched-null cells deliberately REUSE the Stage 3A (stage_id=30) data and weight streams of the base config:
  H1 data = deterministic transform of the H0 draw (common random numbers), so effect = 0 reproduces the null p-values.
  Everything new (EEG 25 s data and weights, bootstrap CIs) uses stage_id = 31.
Size adjustment
  Null ordering key = (p ascending, z descending), z = (T - mean T*) / sd T* (with kappa where the method has it; the SN
  statistic for 2S-SS-SN; the Satterthwaite standard score for LR-Sat).  Reject H1 draw if its key is at least as extreme
  as the k-th most extreme null key, k = floor(0.05 * R_null).  This keeps each method's own ordering; z only breaks ties.
"""
import os, json, time, math, glob, hashlib, traceback
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.signal import firwin, oaconvolve
from scipy.spatial.distance import cdist, pdist

import core_mmd_energy as C
import dgps as G
import block_selection as BS
import calibration_methods as CM
import stage1_pipeline as S1
import stage3a as A

STAGE_ID, B, R_POWER, R_NULL, R_EEG, R_DIAG, R_FULL = 31, 499, 500, 1000, 1000, 50, 200
SEED = A.MASTER_SEED
PRIMARY, MLAB, MCOL = A.PRIMARY, A.MLAB, A.MCOL
CORE = (("gaussian", "base"), ("energy_q1.0", "base"))
FIVE = tuple((k, "base") for k in A.ALL_K)
T25_ROBUST = 0.6020773          # IQR/1.349 of the unit-variance-innovation t_2.5 AR(0.5) marginal (4e6-point path)
EEG_PAD, EEG_N = 200, 4000
_LP = firwin(321, 19.0, fs=160.0)   # zero-phase low-pass: flat to 18 Hz, stop from ~20 Hz (new Nyquist)


def paths():
    r = S1.ROOT
    d = dict(oracles=f"{r}/oracles", ckpt=f"{r}/checkpoints/stage_3b", ckpt3a=f"{r}/checkpoints/stage_3a",
             figs=f"{r}/figures/stage_3b", reports=f"{r}/reports/stage_3", local=f"{S1.LOCAL_TMP}/stage3b")
    for k, v in d.items():
        if k != "ckpt3a":
            os.makedirs(v, exist_ok=True)
    return d


# ======================================================================================
# 1. grid
# ======================================================================================
def power_cells():
    cells = {}

    def add(base, alt, effect, group, unit="sd", kv=CORE):
        cid = f"c{base}_{alt}{'' if unit == 'sd' else unit}_{effect:g}"
        if cid in cells:
            cells[cid]["kv"] = tuple(dict.fromkeys(cells[cid]["kv"] + tuple(kv)))
        else:
            cells[cid] = dict(cell=cid, base=base, alt=alt, effect=effect, unit=unit, group=group, kv=tuple(kv))

    curves = {   # base config id (Stage 3A): {alternative: levels}
        4:   dict(loc=(.15, .3, .5), scale=(.2, .3, .4), xcorr=(.2, .25, .3)),
        19:  dict(loc=(.15, .3, .5), scale=(.8, 1.5, 3.0)),
        22:  dict(loc=(.15, .3, .5), scale=(.4, .8, 1.2), xcorr=(.4, .5, .6)),
        67:  dict(loc=(.15, .3, .5), scale=(.8, 1.5, 3.0)),
        57:  dict(loc=(.5, .8, 1.2), scale=(.8, 1.5, 3.0), xcorr=(.6, .7, .8)),
        102: dict(loc=(1.0, 1.5, 2.0), scale=(1.0, 2.0, 3.0)),
    }
    for base, spec in curves.items():
        for alt, levels in spec.items():
            for e in levels:
                add(base, alt, e, "curve")
    for alt, levels in (("loc", (.1, .2, .3)), ("scale", (.05, .1, .2))):
        for e in levels:
            add(43, alt, e, "negdep")
    for base in (97, 77):                                    # nu = inf anchor, nu = 2.5  (rho=.5, d=1, n=250)
        for e in (.15, .3, .5):
            add(base, "loc", e, "heavy", kv=FIVE)
        for e in (.8, 1.5):
            add(base, "scale", e, "heavy", kv=FIVE)
    for e in (.15, .3, .5):
        add(77, "loc", e, "heavy", unit="iqr", kv=FIVE)
    for alt, e in (("loc", .3), ("scale", .8)):              # bandwidth multipliers
        add(22, alt, e, "curve", kv=(("gaussian", "bw0.5"), ("gaussian", "bw2")))
    for base, alt, e in ((31, "loc", .9), (31, "scale", 1.5), (102, "loc", 1.5), (102, "scale", 2.0)):   # cap rule
        add(base, alt, e, "curve" if base == 102 else "cap", kv=CORE + (("gaussian", "tight"),))
    return list(cells.values())


def null_cells():
    kv = {}
    for c in power_cells():
        kv[c["base"]] = tuple(dict.fromkeys(kv.get(c["base"], ()) + c["kv"]))
    return [dict(cell=f"null_c{b}", base=b, kv=v) for b, v in sorted(kv.items())]


def transform(cfg, Y, cell):
    a, e, d = cell["alt"], cell["effect"], Y.shape[1]
    if a == "loc":
        unit = T25_ROBUST if cell["unit"] == "iqr" else 1.0
        return Y + e * unit / math.sqrt(d)                              # Euclidean norm of the shift = e (x unit)
    if a == "scale":
        return Y * math.sqrt(1.0 + e)                                   # Var(Y) = (1+e) Var(X)
    if a == "xcorr":
        L = np.linalg.cholesky((1 - e) * np.eye(d) + e * np.ones((d, d)))
        return Y @ L.T                                                  # same margins, cross-channel correlation e
    raise ValueError(a)


# ======================================================================================
# 2. one replicate (arbitrary X, Y): p and z for the six methods
# ======================================================================================
def replicate(X, Y, kv, key, sn, median=None):
    """key = (stage_id, config_id, rep) for the resampling weights (fresh generator per engine and block pair)."""
    nx, ny = len(X), len(Y)
    D = C.pairwise_dist(X, Y)
    sigma0 = C.median_bandwidth(D) if median is None else median
    raw = BS.ppw_coord(X, "x_x2"), BS.ppw_coord(Y, "x_x2")
    cache = {}

    def weights(eng, bx, by):
        k = (eng, bx, by)
        if k not in cache:
            rng = C.make_rng(SEED, key[0], key[1], key[2], eng)
            if eng == "perm":
                cache[k] = C.perm_matrix(rng, nx, ny, B)
            elif eng == "dwb":
                cache[k] = C.dwb_weights(rng, nx, ny, B, bx, by)
            else:
                cache[k] = C.block_weights(rng, nx, ny, B, bx, by, "cb")
        return cache[k]

    out = []
    for kernel, variant in kv:
        sigma = sigma0 * (float(variant[2:]) if variant.startswith("bw") else 1.0)
        rule = "tight" if variant == "tight" else "pw"
        cap = BS.cap_tight if rule == "tight" else BS.cap_pw
        st = {k: (int(BS.apply_cap(raw[0][f"b{k}_max"], nx, rule)), int(BS.apply_cap(raw[1][f"b{k}_max"], ny, rule)))
              for k in ("cb", "sb")}
        K = C.kernel_matrix(D, kernel, sigma)
        T = C.mmd2_biased(K, nx)
        infl = lambda p: tuple(min(CM.inflate_b(b, A.C_INFL, n), cap(n)) for b, n in zip(p, (nx, ny)))
        arms = dict(perm=("perm", 0, 0), dwb20=("dwb", 20, 20), dwb_ad=("dwb",) + infl(st["sb"]),
                    rcbb_ad=("rcbb",) + infl(st["cb"]))
        uniq = list(dict.fromkeys(arms.values()))
        Tb = dict(zip(uniq, C.quad_rows(np.vstack([weights(*u) for u in uniq]), K).reshape(len(uniq), B)))
        row = dict(kernel=kernel, variant=variant, T=T)
        for m, u in arms.items():
            eng, bx, by = u
            t = Tb[u]
            if m in ("dwb_ad", "rcbb_ad"):
                t = 0.5 * (CM.dm_kappa(eng, bx, nx) + CM.dm_kappa(eng, by, ny)) * t
            row[f"p_{m}"] = C.pvalue(T, t)
            row[f"z_{m}"] = float((T - t.mean()) / t.std())
        dg = C.gate1b_diagnostics(K, nx, ny, A.LOCKED, Kc=C.block_center(K, nx))
        row["p_lrsat"] = CM.lr_pvalues(T, nx, ny, dg)[0]
        t1 = dg["lambda_s2d"] * dg["tr0"]
        row["z_lrsat"] = float((nx * ny / (nx + ny) * T - t1) / (t1 * math.sqrt(2.0 / dg["nu_s2d"])))
        U = C.sn_stat(K, nx, ny, st["cb"][0], st["cb"][1], A.ETA)
        row["p_ssn"], row["z_ssn"] = C.sn_pvalue(U, sn), float(U)
        row.update(lambda_tr=dg["lambda_s2d"], pred_tr_floor=dg["pred_s2d_tr_05"])
        out.append(row)
    return out


# ======================================================================================
# 3. EEG 25 s: 160 Hz (n=4000) and low-pass + 40 Hz (n=1000) from the SAME draw
# ======================================================================================
def eeg25_data(d, rep):
    rng = C.make_rng(SEED, STAGE_ID, 900 + d, rep, "data")
    out = []
    for _ in range(2):
        Z = G.eeg_path(EEG_N + 2 * EEG_PAD, d, rng)
        low = oaconvolve(Z, _LP[:, None], mode="same", axes=0)
        out.append((Z[EEG_PAD:EEG_PAD + EEG_N], low[EEG_PAD:EEG_PAD + EEG_N:4]))
    (X160, X40), (Y160, Y40) = out
    return (X160, Y160), (X40, Y40)


def sn_only(X, Y, sn, kernels=("gaussian", "energy_q1.0")):
    """2S-SS-SN through the frozen C.sn_stat, evaluating only the (held-out x training) kernel block it reads."""
    n = len(X)
    Z = np.vstack([X, Y])
    med = float(np.median(pdist(Z), overwrite_input=True))           # same value as C.median_bandwidth
    st = A.steelman_lengths(X, Y)["cb"]
    n1 = int(math.floor(A.ETA * n))
    rows = np.r_[np.arange(n1 + max(st[0], 1), n), n + np.arange(n1 + max(st[1], 1), n)]
    cols = np.r_[np.arange(n1), n + np.arange(n1)]
    Dsub = cdist(Z[rows], Z[cols])
    out = []
    for kernel in kernels:
        K = np.zeros((2 * n, 2 * n))
        K[np.ix_(rows, cols)] = C.kernel_matrix(Dsub, kernel, med)
        U = C.sn_stat(K, n, n, st[0], st[1], A.ETA)
        out.append(dict(kernel=kernel, variant="base", p_ssn=C.sn_pvalue(U, sn), z_ssn=float(U), gap=st[0]))
    return out


def diag_only(X, Y, kernels=("gaussian", "energy_q1.0")):
    n = len(X)
    Z = np.vstack([X, Y])
    med = float(np.median(pdist(Z), overwrite_input=True))
    D = C.pairwise_dist(X, Y)
    out = []
    for kernel in kernels:
        K = C.kernel_matrix(D, kernel, med)
        T = C.mmd2_biased(K, n)
        dg = C.gate1b_diagnostics(K, n, n, A.LOCKED, Kc=C.block_center(K, n))
        out.append(dict(kernel=kernel, variant="base", p_lrsat=CM.lr_pvalues(T, n, n, dg)[0],
                        lambda_tr=dg["lambda_s2d"], pred_tr_floor=dg["pred_s2d_tr_05"]))
    return out


# ======================================================================================
# 4. tasks and worker
# ======================================================================================
_CFGS = None


def _cfgs():
    global _CFGS
    if _CFGS is None:
        _CFGS = {c["config_id"]: c for c in A._base_configs()}
    return _CFGS


def run_rep(t, rep, sn):
    ph, c = t["phase"], t["cell"]
    if ph in ("null", "power"):
        cfg = _cfgs()[c["base"]]
        X, Y = A.null_data(cfg, rep)
        if ph == "power":
            Y = transform(cfg, Y, c)
        rows = replicate(X, Y, c["kv"], (A.STAGE_ID, c["base"], rep), sn)
    else:
        nat, low = eeg25_data(c["d"], rep)
        if ph == "eeg40":
            rows = replicate(*low, CORE, (STAGE_ID, 900 + c["d"], rep), sn, median=float(np.median(pdist(np.vstack(low)))))
        elif ph == "eeg160sn":
            rows = sn_only(*nat, sn)
        elif ph == "eeg160diag":
            rows = diag_only(*nat)
        else:
            rows = replicate(*nat, CORE, (STAGE_ID, 900 + c["d"], rep), sn, median=float(np.median(pdist(np.vstack(nat)))))
    for r in rows:
        r.update(phase=ph, cell=c["cell"], rep_id=rep)
    return rows


def shard(task):
    sn = S1.get_sn_sorted(task["sn_path"])
    rows = []
    for rep in range(task["rep_lo"], task["rep_hi"]):
        rows += run_rep(task, rep, sn)
    return pd.DataFrame(rows)


def make_tasks(full_4000=False):
    sn = f"{paths()['oracles']}/sn_pivot_cdf.npz"
    tasks = []

    def add(phase, cell, R, size):
        for s, lo in enumerate(range(0, R, size)):
            tasks.append(dict(name=f"s3b_{phase}_{cell['cell']}_s{s:03d}", phase=phase, cell=cell, rep_lo=lo,
                              rep_hi=min(R, lo + size), sn_path=sn))

    for c in null_cells():
        add("null", c, R_NULL, 100)
    for c in power_cells():
        add("power", c, R_POWER, 100)
    eeg = [dict(cell=f"eeg_d{d}", d=d) for d in (8, 19)]
    for c in eeg:
        add("eeg40", c, R_EEG, 50)
    for c in eeg:
        add("eeg160sn", c, R_EEG, 50)
    for c in eeg:
        add("eeg160diag", c, R_DIAG, 5)
    if full_4000:
        for c in eeg:
            add("eeg160full", c, R_FULL, 5)
    return tasks


def _signature(t):
    """Tasks with the same signature cost about the same per replicate."""
    c = t["cell"]
    if t["phase"] in ("null", "power"):
        cfg = _cfgs()[c["base"]]
        return f"mc_N{cfg['nx'] + cfg['ny']}_kv{len(c['kv'])}"
    return f"{t['phase']}_d{c['d']}"


# ======================================================================================
# 5. benchmark and runner
# ======================================================================================
def _bench(args):
    task, reps = args
    sn = S1.get_sn_sorted(task["sn_path"])
    if task["phase"] in ("null", "power"):
        run_rep(task, 5000, sn)                                     # warm-up
    t = time.perf_counter()
    for r in range(reps):
        run_rep(task, 5001 + r, sn)
    return (time.perf_counter() - t) / reps


def benchmark(n_workers=2, try_full_4000=True):
    """Times every task signature with all workers busy, then prints the calibrated ETA on THIS machine."""
    tasks = make_tasks(full_4000=False)
    sigs = {}
    for t in tasks:
        sigs.setdefault(_signature(t), t)
    cost = {}
    pool = A._pool(n_workers)
    try:
        for s, t in sigs.items():
            reps = 1 if s.startswith("eeg160diag") else 2 if s.startswith("eeg") else 3
            cost[s] = float(np.mean(pool.map(_bench, [(t, reps)] * n_workers, chunksize=1)))
            S1.log(f"bench {s:18s}: {cost[s]:.2f} s per replicate per worker")
        if try_full_4000:
            t = dict(tasks[-1], phase="eeg160full", cell=dict(cell="eeg_d8", d=8))
            try:
                cost["eeg160full_d8"] = float(pool.apply_async(_bench, ((t, 1),)).get(timeout=900))
                S1.log(f"bench eeg160full (all 6 methods, n=4000): {cost['eeg160full_d8']:.0f} s per replicate, one worker")
            except Exception as e:
                S1.log(f"eeg160full benchmark failed ({type(e).__name__}): treat n=4000 resampling as infeasible")
    finally:
        pool.terminate(); pool.join()
    hours = {}
    for t in tasks:
        hours[t["phase"]] = hours.get(t["phase"], 0.0) + (t["rep_hi"] - t["rep_lo"]) * cost[_signature(t)] / n_workers / 3600
    total = sum(hours.values())
    S1.log("REVISED ETA by phase (h): " + ", ".join(f"{k} {v:.2f}" for k, v in hours.items()))
    S1.log(f"TOTAL {total:.1f} h  (plan for {0.9 * total:.1f}-{1.25 * total:.1f} h)")
    if "eeg160full_d8" in cost:
        S1.log(f"Optional RUN_FULL_4000 adds about {2 * R_FULL * cost['eeg160full_d8'] * 1.3 / n_workers / 3600:.1f} h "
               f"(R={R_FULL}, d=8 and 19)")
    S1.jdump(dict(cost=cost, hours=hours), f"{paths()['ckpt']}/benchmark_stage3b.json")
    return cost


def _grid_hash():
    spec = [power_cells(), null_cells(), R_POWER, R_NULL, R_EEG, R_DIAG, R_FULL, B, T25_ROBUST]
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def preregister(p):
    f = f"{p['reports']}/stage3b_preregistration.json"
    if os.path.exists(f):
        if json.load(open(f))["grid_sha256"] != _grid_hash():
            raise RuntimeError("Stage 3B grid differs from the pre-registration on Drive; shards must not be mixed.")
        return
    S1.jdump(dict(written=S1.now(), stage_id=STAGE_ID, grid_sha256=_grid_hash(), src=A.src_hashes(), power=power_cells(),
                  calibration="lexicographic (p asc, z desc), k=floor(.05*R_null)",
                  effects="location levels follow proposal where the pilot (oracle statistic only, seeds stage 39) was "
                          "not flat or saturated; other levels chosen from the same pilot, before any method was run"), f)


def _manifest(store, tasks, p):
    man = []
    for t in tasks:
        if os.path.exists(store.ds(t["name"])):
            m = json.load(open(store.ds(t["name"])))
            man.append(dict(name=t["name"], sha256=m["sha256"], rows=m["rows"]))
    S1.jdump(dict(created=S1.now(), n_shards=len(man), n_expected=len(tasks), rows_total=int(sum(m["rows"] for m in man)),
                  shards=man), f"{p['ckpt']}/manifest_stage3b.json")


def run(n_workers=2, full_4000=False, max_hours=None):
    p = paths(); preregister(p)
    tasks = make_tasks(full_4000)
    store = S1.ShardStore(p["ckpt"], p["local"])
    bf = f"{p['ckpt']}/benchmark_stage3b.json"
    cost = json.load(open(bf))["cost"] if os.path.exists(bf) else {}
    w = lambda t: (t["rep_hi"] - t["rep_lo"]) * cost.get(_signature(t), cost.get("eeg160full_d8", 1.0))
    S1.log(f"checking {len(tasks)} shards on Drive ...")
    pending = []
    for t in tasks:
        if store.verify_drive(t["name"]):
            continue
        if store.verify_local(t["name"]):
            store.commit(t["name"]); continue
        pending.append(t)
    S1.log(f"{len(tasks) - len(pending)} verified, {len(pending)} to compute")
    if not pending:
        _manifest(store, tasks, p); return True
    by = {t["name"]: t for t in pending}
    total, done, t0, last, k, complete = sum(map(w, pending)), 0.0, time.time(), 0.0, 0, False
    pool = A._pool(n_workers)
    try:
        args = [("stage3b:shard", t, store.local_dir, store.drive_dir) for t in pending]
        for meta in pool.imap_unordered(S1._call_worker, args):
            store.commit(meta["name"])
            done += w(by[meta["name"]]); k += 1
            el = time.time() - t0
            if el - last > 120 or k <= n_workers or k == len(pending):
                last = el
                S1.log(f"{k}/{len(pending)} shards | {100 * done / total:.1f}% | {el / 3600:.2f} h | "
                       f"ETA {el * (total - done) / done / 3600:.2f} h | {by[meta['name']]['phase']}")
                _manifest(store, tasks, p)
            if max_hours and el > max_hours * 3600:
                S1.log("max_hours reached; rerun to resume"); break
        complete = k == len(pending)
    except KeyboardInterrupt:
        S1.log("interrupted: committed shards are safe on Drive; finalize() gives a partial report")
    finally:
        pool.terminate(); pool.join()
        _manifest(store, tasks, p)
    return complete


# ======================================================================================
# 6. unit checks
# ======================================================================================
def unit_checks():
    out = []

    def chk(name, ok, detail=""):
        out.append(dict(test=name, passed=bool(ok), detail=str(detail)))
        S1.log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    p = paths(); sn = S1.get_sn_sorted(f"{p['oracles']}/sn_pivot_cdf.npz")
    cfg = _cfgs()[22]
    X, Y = A.null_data(cfg, 0)
    mine = replicate(X, Y, CORE, (A.STAGE_ID, 22, 0), sn)
    ref = A.replicate(cfg, 0, "core", sn)
    same = all(m[f"p_{k}"] == r[f"p_{k}"] for m, r in zip(mine, ref) for k in PRIMARY)
    chk("V1 matched-null p-values equal Stage 3A code (6 methods, 2 kernels)", same)
    zero = transform(cfg, Y, dict(alt="loc", effect=0.0, unit="sd"))
    chk("V2 effect 0 reproduces the null draw", np.array_equal(zero, Y) and
        np.array_equal(transform(cfg, Y, dict(alt="scale", effect=0.0)), Y) and
        np.allclose(transform(cfg, Y, dict(alt="xcorr", effect=0.0)), Y))
    rng = np.random.default_rng(1)
    r = adjusted(rng.integers(1, 30, 1000) / 500, rng.standard_normal(1000), None, None, boot=0)
    chk("V3 size-adjusted null rejection is exactly 50/1000 despite heavy p ties", r["null_rate"] == 0.05, r["null_rate"])
    Xe, Ye = G.eeg_path(300, 8, rng), G.eeg_path(300, 8, rng)
    D = C.pairwise_dist(Xe, Ye); med = C.median_bandwidth(D)
    st = A.steelman_lengths(Xe, Ye)["cb"]
    full = C.sn_stat(C.kernel_matrix(D, "gaussian", med), 300, 300, st[0], st[1], A.ETA)
    chk("V4 SN sub-block evaluation equals C.sn_stat on the full kernel", sn_only(Xe, Ye, sn)[0]["z_ssn"] == full
        and med == float(np.median(pdist(np.vstack([Xe, Ye])))), full)
    t = np.arange(4000) / 160.0
    gain = lambda f: np.std(oaconvolve(np.sin(2 * np.pi * f * t), _LP, mode="same")[500:-500]) / np.std(np.sin(2 * np.pi * f * t)[500:-500])
    g = [round(float(gain(f)), 3) for f in (1.0, 10.0, 18.0, 22.0)]
    chk("V5 anti-alias filter: gain ~1 at 1/10/18 Hz, ~0 at 22 Hz", all(abs(x - 1) < .02 for x in g[:3]) and g[3] < .01, g)
    (a, b), (c, d) = eeg25_data(8, 0)
    chk("V6 EEG shapes: 25 s at 160 Hz and 40 Hz", a.shape == (4000, 8) and c.shape == (1000, 8), (a.shape, c.shape))
    cells = power_cells()
    chk("V7 grid", len(cells) == len({x['cell'] for x in cells}) == 66 and len(null_cells()) == 10, (len(cells), len(null_cells())))
    S1.jdump(dict(written=S1.now(), checks=out), f"{p['reports']}/stage3b_unit_checks.json")
    if not all(o["passed"] for o in out):
        raise AssertionError("unit checks failed -- do not launch")
    return out


# ======================================================================================
# 7. size adjustment
# ======================================================================================
def adjusted(p0, z0, p1, z1, boot=1000, seed=0):
    """Returns null_rate, raw, adj and a 95% percentile CI (null and H1 resampled jointly on replicate index)."""
    R0 = len(p0); R1 = 0 if p1 is None else len(p1)
    pa = np.r_[p0, p1] if R1 else np.asarray(p0, float)
    za = np.r_[z0, z1] if R1 else np.asarray(z0, float)
    za = np.nan_to_num(za, nan=-np.inf); pa = np.nan_to_num(pa, nan=1.0)
    order = np.lexsort((-za, pa))                                        # most extreme first
    new = np.r_[True, (np.diff(pa[order]) != 0) | (za[order][1:] != za[order][:-1])]
    rank = np.empty(len(pa), np.int64); rank[order] = np.cumsum(new)
    r0, r1 = rank[:R0], rank[R0:]
    k = max(int(math.floor(0.05 * R0)), 1)
    crit = np.partition(r0, k - 1)[k - 1]
    res = dict(null_rate=float(np.mean(r0 <= crit)))
    if not R1:
        return res
    res["adj"] = float(np.mean(r1 <= crit))
    res["raw"] = float(np.mean(np.asarray(p1) <= 0.05))
    if boot:
        rng = C.make_rng(SEED, STAGE_ID, 0, seed, "rsb")
        idx = rng.integers(0, R0, (boot, R0))
        cr = np.partition(r0[idx], k - 1, axis=1)[:, k - 1]
        v = idx < R1
        hit = v & (r1[np.where(v, idx, 0)] <= cr[:, None])
        res["lo"], res["hi"] = (float(q) for q in np.quantile(hit.sum(1) / np.maximum(v.sum(1), 1), (.025, .975)))
    return res


# ======================================================================================
# 8. aggregation
# ======================================================================================
def load(full_4000=None):
    p = paths()
    tasks = make_tasks(True)
    store = S1.ShardStore(p["ckpt"], p["local"])
    frames, n_ver, n_full = [], 0, 0
    for t in tasks:
        if store.verify_drive(t["name"]):
            frames.append(store.read(t["name"])); n_ver += 1
            n_full += t["phase"] == "eeg160full"
    if not frames:
        raise RuntimeError("no verified shards yet")
    df = pd.concat(frames, ignore_index=True)
    info = dict(verified=n_ver, expected=len(make_tasks(bool(n_full))), rows=len(df),
                dup=int(df.duplicated(["phase", "cell", "rep_id", "kernel", "variant"]).sum()))
    return df, info


def reproduction_check(df):
    """Compare the rerun null p-values with the Stage 3A replicates stored on Drive."""
    f = f"{paths()['ckpt3a']}/replicates_stage3a.parquet"
    if not os.path.exists(f):
        return None
    cols = [f"p_{m}" for m in PRIMARY]
    old = pd.read_parquet(f, columns=["config_id", "rep_id", "kernel"] + cols)
    new = df[(df.phase == "null") & (df.variant == "base")].copy()
    new["config_id"] = new.cell.str.replace("null_c", "", regex=False).astype(int)
    m = new.merge(old, on=["config_id", "rep_id", "kernel"], suffixes=("", "_3a"))
    return {MLAB[k]: dict(compared=len(m), mismatches=int((np.abs(m[f"p_{k}"] - m[f"p_{k}_3a"]) > 1e-9).sum()),
                          rate_diff=float((m[f"p_{k}"] <= .05).mean() - (m[f"p_{k}_3a"] <= .05).mean())) for k in PRIMARY}


def power_table(df, boot=1000):
    cells = {c["cell"]: c for c in power_cells()}
    null = {k: g.sort_values("rep_id") for k, g in df[df.phase == "null"].groupby(["cell", "kernel", "variant"])}
    rows = []
    for (cell, kern, var), g in df[df.phase == "power"].groupby(["cell", "kernel", "variant"]):
        c = cells[cell]
        n = null.get((f"null_c{c['base']}", kern, var))
        if n is None or len(n) < R_NULL or len(g) < R_POWER:       # only complete pairs
            continue
        g = g.sort_values("rep_id")
        for m in PRIMARY:
            a = adjusted(n[f"p_{m}"].to_numpy(), n[f"z_{m}"].to_numpy(), g[f"p_{m}"].to_numpy(), g[f"z_{m}"].to_numpy(), boot=boot)
            rows.append(dict(cell=cell, base=c["base"], group=c["group"], alt=c["alt"], unit=c["unit"], effect=c["effect"],
                             kernel=kern, variant=var, method=m, null_size=float((n[f"p_{m}"] <= .05).mean()),
                             share_null_floor=float((n[f"p_{m}"] <= 1 / (B + 1) + 1e-12).mean()),
                             raw=a["raw"], adj=a["adj"], lo=a.get("lo"), hi=a.get("hi")))
    return pd.DataFrame(rows)


def eeg_table(df):
    rows = []
    e = df[df.phase.str.startswith("eeg")]
    rep = {"eeg40": "40 Hz n=1000", "eeg160sn": "160 Hz n=4000", "eeg160diag": "160 Hz n=4000", "eeg160full": "160 Hz n=4000"}
    full_reps = e[e.phase == "eeg160full"].groupby("cell").rep_id.nunique().to_dict()
    has_sn = set(e[e.phase == "eeg160sn"].cell)
    for (ph, cell, kern), g in e.groupby(["phase", "cell", "kernel"]):
        for m in PRIMARY:
            col = f"p_{m}"
            if col not in g or g[col].isna().all():
                continue
            nf = full_reps.get(cell, 0)
            if (ph == "eeg160diag" and nf >= R_DIAG) or (ph == "eeg160full" and m == "lrsat" and nf < R_DIAG):
                continue                                            # one LR-Sat row per cell: the larger sample
            if ph == "eeg160full" and m == "ssn" and cell in has_sn:
                continue                                            # SN comes from the R = 1000 SN-only phase
            x = g[col].dropna()
            rows.append(dict(cell=cell, rep=rep[ph], kernel=kern, method=m, size=float((x <= .05).mean()), R=len(x),
                             pred_tr_floor=float(g.pred_tr_floor.mean()) if "pred_tr_floor" in g and g.pred_tr_floor.notna().any() else np.nan,
                             lambda_tr=float(g.lambda_tr.median()) if "lambda_tr" in g and g.lambda_tr.notna().any() else np.nan))
    return pd.DataFrame(rows)


def anomalies(pt, et, rc):
    """Severity first; each category is capped so none can bury another."""
    cats = {}

    def add(cat, sev, msg):
        cats.setdefault(cat, []).append((sev, msg))

    if rc:
        for m, v in rc.items():
            if v["mismatches"] > 0.001 * v["compared"]:
                add("0 REPRODUCTION MISMATCH vs Stage 3A", v["mismatches"], f"{m}: {v['mismatches']}/{v['compared']} p-values differ")
    if len(pt):
        base = pt[pt.variant == "base"]
        for key, g in base.groupby(["base", "alt", "unit", "kernel", "method"]):
            g = g.sort_values("effect")
            where = f"c{key[0]} {key[1]}{'' if key[2] == 'sd' else '-iqr'} [{key[3]}] {MLAB[key[4]]}"
            v, r = g.adj.to_numpy(), g.raw.to_numpy()
            for i in range(len(g) - 1):
                se = math.sqrt((v[i] * (1 - v[i]) + v[i + 1] * (1 - v[i + 1])) / R_POWER)
                if v[i] - v[i + 1] > max(.05, 2 * se):
                    add("1 POWER INVERSION (adjusted power falls as effect grows)", v[i] - v[i + 1],
                        f"{where}: {v[i]:.2f} -> {v[i + 1]:.2f} at effect {g.effect.iloc[i]:g} -> {g.effect.iloc[i + 1]:g}")
            if len(g) >= 2 and v[-1] <= .15:
                add("2 NO USEFUL POWER at the largest effect", .15 - v[-1], f"{where}: adjusted {v[-1]:.2f}, raw {r[-1]:.2f}")
        for key, g in base.groupby(["cell", "kernel"]):
            best = g.adj.max()
            for _, x in g.iterrows():
                if best - x.adj > .25:
                    add("3 LARGE ADJUSTED-POWER DEFICIT vs best method", best - x.adj,
                        f"{x.cell} [{x.kernel}] {MLAB[x.method]}: {x.adj:.2f} vs best {best:.2f}")
                if x.null_size < .025 and x.adj - x.raw > .25:
                    add("4 CONSERVATISM COST (raw far below adjusted)", x.adj - x.raw,
                        f"{x.cell} [{x.kernel}] {MLAB[x.method]}: null {x.null_size:.3f}, raw {x.raw:.2f}, adjusted {x.adj:.2f}")
        h = base[(base.group == "heavy")]
        heavy = h[h.base == 77].merge(h[(h.base == 97)], on=["alt", "effect", "kernel", "method"], suffixes=("_t", "_g"))
        for _, x in heavy.iterrows():
            if x.adj_g - x.adj_t > .15:
                add("5 HEAVY-TAIL POWER LOSS (nu=2.5 below nu=inf)", x.adj_g - x.adj_t,
                    f"{x.alt}{'' if x.unit_t == 'sd' else '-iqr'} {x.effect:g} [{x.kernel}] {MLAB[x.method]}: {x.adj_t:.2f} vs {x.adj_g:.2f}")
    if len(et):
        for _, x in et.iterrows():
            if x["size"] > .10:
                add("6 EEG 25 s SIZE FAILURE", x["size"], f"{x.cell} {x.rep} [{x.kernel}] {MLAB[x.method]}: size {x['size']:.3f}")
    out = []
    for cat in sorted(cats):
        items = sorted(cats[cat], reverse=True)
        out.append(f"\n**{cat[2:]}** ({len(items)} flags; worst {min(len(items), 10)})")
        out += [f"- {m}" for _, m in items[:10]]
    return out or ["- none"]


# ======================================================================================
# 9. figures
# ======================================================================================
def fig_trfloor(p):
    plt = A._plt()
    f = f"{p['ckpt3a']}/summary_stage3a_cells.csv"
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    s = s[s.kernel.isin(A.CORE_K)]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for i, (blk, mk) in enumerate(A.BLOCK_MARK.items()):
        g = s[s.block == blk]
        ax.scatter(g.pred_tr_floor, g.perm, marker=mk, s=26, color=plt.cm.tab10(i), label=blk, alpha=.8)
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    for v in (.06, .10):
        ax.axvline(v, c="grey", lw=.6, ls=":"); ax.axhline(v, c="grey", lw=.6, ls=":")
    ax.set_xlabel("tr_floor predicted permutation size (mean per cell)"); ax.set_ylabel("observed permutation size")
    ax.legend(fontsize=8); ax.set_title("Stage 3A core cells: predicted vs observed Type I error")
    A._save(plt, fig, p, "fig1_trfloor_predicted_vs_observed")


def fig_curves(pt, p, kernel):
    plt = A._plt()
    bases, alts = (4, 19, 22, 67, 57, 102, 43), ("loc", "scale", "xcorr")
    names = {c: _cfgs()[c]["label"] for c in bases}
    fig, axs = plt.subplots(len(bases), 3, figsize=(12, 2.7 * len(bases)), squeeze=False)
    for i, b in enumerate(bases):
        for j, a in enumerate(alts):
            ax = axs[i, j]
            g = pt[(pt.base == b) & (pt.alt == a) & (pt.kernel == kernel) & (pt.variant == "base")]
            if not len(g):
                ax.axis("off"); continue
            for m in PRIMARY:
                h = g[g.method == m].sort_values("effect")
                ax.plot(h.effect, h.adj, c=MCOL[m], marker="o", ms=3, label=MLAB[m])
                ax.fill_between(h.effect, h.lo, h.hi, color=MCOL[m], alpha=.12, lw=0)
                ax.plot(h.effect, h.raw, c=MCOL[m], ls="--", lw=.9)
            ax.set_ylim(0, 1.02); ax.set_title(f"{names[b]} | {a}", fontsize=8)
            if j == 0:
                ax.set_ylabel("power")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(.5, 1.0))
    fig.suptitle(f"{kernel}: solid = size-adjusted (95% band), dashed = raw at nominal 5%", y=1.012)
    fig.tight_layout(); A._save(plt, fig, p, f"fig2_power_curves_{kernel.replace('.', '')}")


def fig_negdep(pt, p):
    plt = A._plt()
    g = pt[(pt.base == 43) & (pt.variant == "base") & (pt.kernel == "gaussian")]
    if not len(g):
        return
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    x = np.arange(len(PRIMARY))
    for ax, a in zip(axs, ("loc", "scale")):
        e = sorted(g[g.alt == a].effect.unique())
        if not e:
            continue
        h = g[(g.alt == a) & (g.effect == e[len(e) // 2])].set_index("method").reindex(list(PRIMARY))
        ax.bar(x - .27, h.null_size, .27, label="null size", color="#bbb")
        ax.bar(x, h.raw, .27, label="raw power", color="#6baed6")
        ax.bar(x + .27, h.adj, .27, label="size-adjusted power", color="#08519c")
        ax.axhline(.05, c="k", lw=.6, ls=":"); ax.set_xticks(x); ax.set_xticklabels([MLAB[m] for m in PRIMARY], rotation=30)
        ax.set_title(f"d=20, rho=-0.5, {a} effect {e[len(e) // 2]:g}")
    axs[0].legend()
    fig.tight_layout(); A._save(plt, fig, p, "fig3_negdep_tradeoff")


def fig_heavy(pt, p):
    plt = A._plt()
    g = pt[(pt.group == "heavy") & (pt.variant == "base")]
    if not len(g):
        return
    rows = (("loc", "gaussian"), ("loc", "energy_q1.5"), ("scale", "gaussian"), ("scale", "energy_q1.5"))
    series = (("nu=inf", 97, "sd", "k", "-"), ("nu=2.5, SD units", 77, "sd", "#d62728", "-"), ("nu=2.5, IQR units", 77, "iqr", "#d62728", "--"))
    fig, axs = plt.subplots(4, 6, figsize=(17, 10), sharey=True, squeeze=False)
    for i, (a, k) in enumerate(rows):
        for j, m in enumerate(PRIMARY):
            ax = axs[i, j]
            for lab, b, unit, col, ls in series:
                h = g[(g.base == b) & (g.unit == unit) & (g.alt == a) & (g.kernel == k) & (g.method == m)].sort_values("effect")
                if len(h):
                    ax.plot(h.effect, h.adj, ls, c=col, marker="o", ms=3, label=lab)
            ax.set_ylim(0, 1.02)
            if i == 0:
                ax.set_title(MLAB[m])
            if j == 0:
                ax.set_ylabel(f"{a} | {k}\nadjusted power")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Heavy-tail power (rho=0.5, d=1, n=250)")
    fig.tight_layout(); A._save(plt, fig, p, "fig4_heavy_tail_power")


def fig_eeg(et, p):
    plt = A._plt()
    if not len(et):
        return
    g = et[et.kernel == "gaussian"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    x = np.arange(len(PRIMARY))
    for ax, d in zip(axs, (8, 19)):
        for off, rep, col in ((-.2, "160 Hz n=4000", "#08519c"), (.2, "40 Hz n=1000", "#fd8d3c")):
            h = g[(g.cell == f"eeg_d{d}") & (g.rep == rep)].set_index("method").reindex(list(PRIMARY))
            err = 1.96 * np.sqrt(h["size"] * (1 - h["size"]) / h.R)
            ax.bar(x + off, h["size"], .4, yerr=err, color=col, label=rep, capsize=2)
        ax.axhspan(*A.BAND, color="green", alpha=.12); ax.set_xticks(x); ax.set_xticklabels([MLAB[m] for m in PRIMARY], rotation=30)
        ax.set_title(f"synthetic EEG d={d}, 25 s, null")
    axs[0].set_ylabel("size at 0.05"); axs[0].legend()
    fig.tight_layout(); A._save(plt, fig, p, "fig5_eeg25_null_size")


# ======================================================================================
# 10. report
# ======================================================================================
def build_report(df, info, pt, et, rc, p):
    L = []; a = L.append
    a("# Stage 3B report (send_to_claude_3b.md)\n")
    a(f"Generated {S1.now()} | stage_id={STAGE_ID} | B={B} | R_power={R_POWER}, R_null={R_NULL} | size-adjusted: (p, -z) ordering")
    a("Power cells reuse the Stage 3A data/weight streams of their base config (common random numbers).\n")
    a(f"## 1. Integrity\n- shards {info['verified']}/{info['expected']}" + (" **(PARTIAL)**" if info["verified"] < info["expected"] else "")
      + f"; rows {info['rows']:,}; duplicate keys {info['dup']}")
    uc = f"{p['reports']}/stage3b_unit_checks.json"
    if os.path.exists(uc):
        a("- unit checks: " + "; ".join(f"{c['test'].split()[0]}={'PASS' if c['passed'] else 'FAIL'}" for c in json.load(open(uc))["checks"]))
    if rc:
        a("- matched-null reproduction vs Stage 3A (mismatched p / compared): " +
          "; ".join(f"{m} {v['mismatches']}/{v['compared']}" for m, v in rc.items()))
    else:
        a("- Stage 3A replicates not found or no null rows yet: reproduction not checked")
    a("\n## 2. Anomalies, most severe first")
    L += anomalies(pt, et, rc)

    short = [MLAB[m] for m in PRIMARY]
    if len(pt):
        base = pt[(pt.variant == "base")]
        a("\n## 3. Power summary over all cells (mean)")
        a(A._md([[MLAB[m], f"{g.adj.mean():.3f}", f"{g.raw.mean():.3f}", f"{g.null_size.mean():.3f}",
                  f"{int((g.null_size > .10).sum())}/{len(g)}"] for m in PRIMARY for g in [base[base.method == m]]],
                ["method", "size-adjusted", "raw", "null size", "cells with null > .10 (raw power not valid)"]))
        ok = base[base.null_size.between(*A.BAND)]
        wide = ok.pivot_table(index=["cell", "kernel"], columns="method", values="adj")
        pairs = []
        for m in ("dwb_ad", "rcbb_ad"):
            if m in wide and "ssn" in wide:
                d = (wide[m] - wide["ssn"]).dropna()
                if len(d):
                    pairs.append([MLAB[m], len(d), f"{d.mean():+.3f}", f"{d.median():+.3f}"])
        if pairs:
            a("\nPower cost of 2S-SS-SN, restricted to cells where both methods have null size in band (adjusted):")
            a(A._md(pairs, ["method minus SN", "cells", "mean", "median"]))

        a("\n## 4. Matched-null size per base (raw power is not valid where bold)")
        ns = base.drop_duplicates(["base", "kernel", "method"])
        a(A._md([[f"c{b} {_cfgs()[b]['label']}", k] + [A._f(g.set_index('method').null_size.get(m)) for m in PRIMARY]
                 for (b, k), g in ns.groupby(["base", "kernel"])], ["base", "kernel"] + short))
        a("\nShare of null p-values at the 1/500 floor above 5% (z tie-break decides the threshold): " +
          (", ".join(sorted({f"c{x.base} {MLAB[x.method]} {x.share_null_floor:.0%}" for x in ns[ns.kernel == 'gaussian'].itertuples()
                             if x.share_null_floor > .05})) or "none"))

        for title, group in (("5. Power curves", ["curve", "cap"]), ("6. Negative dependence d=20", ["negdep"]), ("7. Heavy tails", ["heavy"])):
            a(f"\n## {title}: size-adjusted / raw")
            g = base[base.group.isin(group)]
            rows = []
            for (b, alt, unit, e, k), h in g.groupby(["base", "alt", "unit", "effect", "kernel"]):
                h = h.set_index("method")
                rows.append([f"c{b} {alt}{'' if unit == 'sd' else '-iqr'} {e:g}", k.replace("energy_", "E ").replace("gaussian", "G").replace("laplacian", "L")]
                            + [f"{h.adj[m]:.2f}/{h.raw[m]:.2f}" for m in PRIMARY])
            if rows:
                a(A._md(rows, ["cell", "k"] + short))
        a("\n## 8. Sensitivity (bandwidth multiplier and block cap; Gaussian; adjusted/raw/null)")
        sens = pt[pt.variant != "base"]
        cells = set(sens.cell)
        rows = []
        for (cell, var), h in pt[pt.cell.isin(cells) & (pt.kernel == "gaussian")].groupby(["cell", "variant"]):
            h = h.set_index("method")
            rows.append([cell, var] + [f"{h.adj[m]:.2f}/{h.raw[m]:.2f}/{h.null_size[m]:.2f}" for m in PRIMARY])
        if rows:
            a(A._md(rows, ["cell", "variant"] + short))
    if len(et):
        a("\n## 9. EEG 25 s null check (size at .05; same underlying draws for both representations)")
        rows = []
        for (cell, rep, k), h in et.groupby(["cell", "rep", "kernel"]):
            h = h.set_index("method")
            vals = [f"{h['size'][m]:.3f} ({int(h.R[m])})" if m in h.index else "-" for m in PRIMARY]
            pred = h.pred_tr_floor.dropna()
            rows.append([cell, rep, k] + vals + [f"{pred.iloc[0]:.2f}" if len(pred) else "-",
                        f"{h.lambda_tr.dropna().iloc[0]:.1f}" if h.lambda_tr.notna().any() else "-"])
        a(A._md(rows, ["cell", "representation", "kernel"] + short + ["tr_floor pred", "Lambda_tr"]))
        a("PW block cap is min(3 sqrt n, n/3) samples: 1.19 s at 160 Hz n=4000 vs 2.4 s at 40 Hz n=1000, so the two "
          "representations differ in the longest block allowed as well as in sampling rate.")
    a("\n## 10. Files\n- checkpoints/stage_3b/summary_stage3b_power.csv (CIs), summary_stage3b_eeg.csv, replicates_stage3b.parquet, "
      "manifest_stage3b.json\n- figures/stage_3b/fig1..fig5 (.png 300 DPI + .pdf)")
    txt = "\n".join(L)
    if len(txt.encode()) > 55_000:
        txt = txt.encode()[:54_500].decode(errors="ignore") + "\n\n_Truncated at 55 KB: see the CSV files._"
    return txt


def finalize(boot=1000):
    p = paths()
    df, info = load()
    df.to_parquet(f"{p['ckpt']}/replicates_stage3b.parquet", index=False)
    pt = power_table(df, boot) if (df.phase == "power").any() else pd.DataFrame()
    et = eeg_table(df) if df.phase.str.startswith("eeg").any() else pd.DataFrame()
    pt.to_csv(f"{p['ckpt']}/summary_stage3b_power.csv", index=False)
    et.to_csv(f"{p['ckpt']}/summary_stage3b_eeg.csv", index=False)
    rc = reproduction_check(df) if (df.phase == "null").any() else None
    figs = [(fig_trfloor, (p,)), (fig_curves, (pt, p, "gaussian")), (fig_curves, (pt, p, "energy_q1.0")),
            (fig_negdep, (pt, p)), (fig_heavy, (pt, p)), (fig_eeg, (et, p))]
    for fn, args in figs:
        try:
            if len(pt) or fn in (fig_trfloor, fig_eeg):
                fn(*args); S1.log(f"{fn.__name__} done")
        except Exception:
            S1.log(f"{fn.__name__} FAILED:\n{traceback.format_exc()}")
    txt = build_report(df, info, pt, et, rc, p)
    out = f"{p['reports']}/send_to_claude_3b.md"
    open(out, "w").write(txt)
    S1.log(f"report: {out} ({len(txt.encode()) / 1024:.1f} KB)")
    return out
