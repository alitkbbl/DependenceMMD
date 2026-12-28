"""
stage4.py -- Stage 4 (stage_id = 40): empirical validation on PhysioNet EEGBCI (eegmmidb 1.0.0).
Requires the Stage 1-3 modules in the same folder.  Methods are the frozen ones (stage3b.replicate: six methods + tr_floor;
stage3c.sn_block / tr_floor_lean for n = 4000).

NULL CONSTRUCTIONS
  A1_sm  primary surrogate null: two independent Gaussian draws from the frequency-smoothed cross-spectrum of the
         subject's eyes-closed record (X*(f_k) = sum_j F(f_{k+j}) z_kj / sqrt(2m+1), z iid complex normal, shared across
         channels).  Keeps the smoothed power and cross-channel spectra in expectation, with sampling variability.
  A1_pt  Prichard-Theiler phase randomisation (as originally specified).  Keeps every periodogram and cross-periodogram
         exactly, which removes the between-sample variability a two-sample test must see: reported as a CONSERVATIVE
         control, not as a calibration result.
  A2     split rest, [5,30] s against [35,60] s of the same run (real data; not a guaranteed null).
"""
import os, json, time, math, hashlib, traceback, tempfile, urllib.request
import concurrent.futures as cf
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, oaconvolve
from scipy.spatial.distance import pdist

import core_mmd_energy as C
import stage1_pipeline as S1
import stage3a as A
import stage3b as S3B
import stage3c as S3C

STAGE_ID, SEED, B, FS = 40, A.MASTER_SEED, 499, 160
PRIMARY, MLAB, MCOL, KERNELS = A.PRIMARY, A.MLAB, A.MCOL, A.CORE_K
BASE_URLS = ["https://physionet.org/files/eegmmidb/1.0.0", "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"]
ALL_SUBJECTS = tuple(range(1, 110))
LIT_FLAGGED = (88, 89, 92, 100, 104, 106)          # reported as problematic in the literature
BASE_RUNS, MI_RUNS = (1, 2), (4, 8, 12)            # R01 eyes open, R02 eyes closed; imagined left/right fist
WIN1, WIN2, SEG = 5 * FS, 35 * FS, 25 * FS
PAIRS = dict(sm19=8, sm8=8, sm64=2, pt19=2, sm19_hp0=4, bridge=3)
MI_SUBJECTS, MI_PAIRS, MI_LEN = 30, 8, 4 * FS

CH19 = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2"]
ROI8 = dict(
    left_frontal=["FP1", "AF7", "AF3", "F7", "F5", "F3", "F1"], right_frontal=["FP2", "AF8", "AF4", "F2", "F4", "F6", "F8"],
    left_central=["FC5", "FC3", "FC1", "C5", "C3", "C1", "CP5", "CP3", "CP1"],
    right_central=["FC2", "FC4", "FC6", "C2", "C4", "C6", "CP2", "CP4", "CP6"],
    left_temporal=["FT7", "T7", "T9", "TP7"], right_temporal=["FT8", "T8", "T10", "TP8"],
    parietal=["P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8"],
    occipital=["PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2", "IZ"])
_HP = butter(4, 1.0, "highpass", fs=FS, output="sos")


def paths():
    r = S1.ROOT
    d = dict(oracles=f"{r}/oracles", cache=f"{r}/data/eegbci_cache", ckpt=f"{r}/checkpoints/stage_4",
             figs=f"{r}/figures/stage_4", reports=f"{r}/reports/stage_4",
             local=os.environ.get("MMD_EEG_LOCAL", "/content/eegbci_local"), shards=f"{S1.LOCAL_TMP}/stage4")
    for k, v in d.items():
        if k != "oracles":
            os.makedirs(v, exist_ok=True)
    return d


# ======================================================================================
# 1. download, cache, screening
# ======================================================================================
def _fetch(rel, tries=4):
    err = None
    for k in range(tries):
        for base in BASE_URLS:
            try:
                with urllib.request.urlopen(f"{base}/{rel}", timeout=90) as r:
                    return r.read()
            except Exception as e:
                err = e
        time.sleep(2 ** k)
    raise IOError(f"download failed: {rel}: {err}")


def _fname(s, run):
    return f"S{s:03d}R{run:02d}"


def _edf_to_npz(blob, out):
    import mne
    with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as f:
        f.write(blob); tmp = f.name
    try:
        raw = mne.io.read_raw_edf(tmp, preload=True, verbose="ERROR")
        names = np.array([c.replace(".", "").strip().upper() for c in raw.ch_names])
        ann = raw.annotations
        np.savez_compressed(out + ".tmp.npz", data=(raw.get_data() * 1e6).astype(np.float32), sfreq=float(raw.info["sfreq"]),
                            names=names, onset=np.asarray(ann.onset, float), duration=np.asarray(ann.duration, float),
                            label=np.array([str(x) for x in ann.description]), edf_sha256=hashlib.sha256(blob).hexdigest())
        os.replace(out + ".tmp.npz", out)
    finally:
        os.remove(tmp)


def download(subjects=ALL_SUBJECTS, runs=BASE_RUNS, threads=8):
    """Cache each run as npz on Drive; existing files are never downloaded again."""
    p = paths()
    todo = [(s, r) for s in subjects for r in runs if not os.path.exists(f"{p['cache']}/{_fname(s, r)}.npz")]
    S1.log(f"cache: {len(subjects) * len(runs) - len(todo)} present, {len(todo)} to download")
    if not todo:
        return []
    try:
        sums = {l.split()[1].lstrip("*"): l.split()[0] for l in _fetch("SHA256SUMS.txt", tries=2).decode().splitlines() if l.strip()}
    except Exception:
        sums = {}
        S1.log("SHA256SUMS.txt not retrievable: files are not checksum-verified (their hashes are still recorded)")
    failed, done = [], 0

    def get(item):
        rel = f"S{item[0]:03d}/{_fname(*item)}.edf"
        blob = _fetch(rel)
        if rel in sums and hashlib.sha256(blob).hexdigest() != sums[rel]:
            raise IOError(f"checksum mismatch: {rel}")
        return blob

    with cf.ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(get, it): it for it in todo}
        for f in cf.as_completed(futs):
            it = futs[f]
            try:
                _edf_to_npz(f.result(), f"{p['cache']}/{_fname(*it)}.npz")
            except Exception as e:
                failed.append((it, repr(e)))
            done += 1
            if done % 25 == 0 or done == len(todo):
                S1.log(f"downloaded {done}/{len(todo)} (failed {len(failed)})")
    return failed


def _local(s, run):
    """Copy from Drive to fast local disk on first use (atomic)."""
    p = paths(); src = f"{p['cache']}/{_fname(s, run)}.npz"; dst = f"{p['local']}/{_fname(s, run)}.npz"
    if not os.path.exists(dst):
        tmp = f"{dst}.{os.getpid()}"
        with open(src, "rb") as a, open(tmp, "wb") as b:
            b.write(a.read())
        os.replace(tmp, dst)
    return dst


def load_run(s, run):
    z = np.load(_local(s, run))
    return dict(X=z["data"].astype(np.float64).T, sfreq=float(z["sfreq"]), names=list(z["names"]),
                onset=z["onset"], duration=z["duration"], label=z["label"])


def _problem(s, run, min_sec):
    if not os.path.exists(f"{paths()['cache']}/{_fname(s, run)}.npz"):
        return "file missing"
    r = load_run(s, run)
    if r["sfreq"] != FS:
        return f"sampling rate {r['sfreq']:g} Hz"
    if len(r["names"]) != 64 or any(c not in r["names"] for c in CH19 + [c for v in ROI8.values() for c in v]):
        return "channel set differs"
    if len(r["X"]) < min_sec * FS:
        return f"duration {len(r['X']) / FS:.1f} s < {min_sec} s"
    if not np.isfinite(r["X"]).all():
        return "non-finite samples"
    if (r["X"].std(0) < 1e-3).any():
        return "flat channel"
    return None


def screen(subjects=ALL_SUBJECTS, save=True):
    rows = []
    for s in subjects:
        why = "; ".join(f"R{r:02d}: {x}" for r in BASE_RUNS for x in [_problem(s, r, 60)] if x)
        rows.append(dict(subject=s, valid=not why, reason=why, literature_flag=s in LIT_FLAGGED))
    t = pd.DataFrame(rows)
    if save:
        t.to_csv(f"{paths()['ckpt']}/screening.csv", index=False)
        S1.log(f"screening: {int(t.valid.sum())} valid, excluded: "
               + (", ".join(f"S{x.subject:03d} ({x.reason})" for x in t[~t.valid].itertuples()) or "none"))
    return t


def mi_subjects(valid):
    """First MI_SUBJECTS valid, non-flagged subjects."""
    return [s for s in valid if s not in LIT_FLAGGED][:MI_SUBJECTS]


# ======================================================================================
# 2. signals
# ======================================================================================
def montage(X, names, m):
    idx = {c: i for i, c in enumerate(names)}
    if m == 19:
        return X[:, [idx[c] for c in CH19]]
    if m == 8:
        return np.column_stack([X[:, [idx[c] for c in v]].mean(1) for v in ROI8.values()])
    return X


def preprocess(X, hp):
    """hp1: zero-phase 1 Hz high-pass (primary). hp0: remove the run mean only (sensitivity arm)."""
    return sosfiltfilt(_HP, X, axis=0) if hp == "hp1" else X - X.mean(0)


def lowpass(Z):
    return oaconvolve(Z, S3B._LP[:, None], mode="same", axes=0)      # Stage 3B filter: flat to 18 Hz


def cut(Z, a, length, rate):
    if rate == "160":
        return Z[a:a + length]
    Zl = lowpass(Z)
    return Zl[a:a + length:4] if rate == "40" else Zl[a:a + length]   # "160bl": band-matched, not decimated


def standardize(X, Y):
    """Pooled per-channel mean/SD: differences between the two samples are preserved."""
    Z = np.vstack([X, Y]); m, s = Z.mean(0), Z.std(0)
    return (X - m) / s, (Y - m) / s


def surrogate_pt(Z, rng):
    F = np.fft.rfft(Z, axis=0)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, len(F)))[:, None]     # common to all channels
    ph[0] = 1
    if len(Z) % 2 == 0:
        ph[-1] = 1
    return np.fft.irfft(F * ph, n=len(Z), axis=0)


def surrogate_sm(Z, rng, m):
    F = np.fft.rfft(Z, axis=0); K = len(F)
    out = np.zeros_like(F)
    for j in range(-m, m + 1):
        idx = np.abs(np.arange(K) + j)
        idx = np.where(idx > K - 1, 2 * (K - 1) - idx, idx)
        z = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / math.sqrt(2)
        out += F[idx] * z[:, None]
    out /= math.sqrt(2 * m + 1)
    out[0] = 0                  # preprocessed records have zero mean (high-pass, or run mean removed in hp0)
    if len(Z) % 2 == 0:
        out[-1] = out[-1].real * math.sqrt(2)
    return np.fft.irfft(out, n=len(Z), axis=0)


def smooth_m(d):
    return max(8, d // 2)


# ======================================================================================
# 3. test specifications
# ======================================================================================
CODES = [(a, m, h) for a in ("B", "A2_ec", "A2_eo", "A1_sm", "A1_pt", "C_real", "C_sm") for m in (19, 8, 64) for h in ("hp1", "hp0")]


def spec(block, subject, analysis, m, hp, rate, rep=0):
    return dict(block=block, subject=subject, analysis=analysis, montage=m, hp=hp, rate=rate, rep=rep,
                config_id=subject * 1000 + CODES.index((analysis, m, hp)))


def specs(block, s):
    out = []
    if block == "real40":
        for m in (19, 8):
            for hp in ("hp1", "hp0"):
                out += [spec(block, s, a, m, hp, "40") for a in ("B", "A2_ec", "A2_eo")]
        out.append(spec(block, s, "B", 64, "hp1", "40"))
    elif block == "null40":
        for a, m, hp, key in (("A1_sm", 19, "hp1", "sm19"), ("A1_sm", 8, "hp1", "sm8"), ("A1_sm", 64, "hp1", "sm64"),
                              ("A1_pt", 19, "hp1", "pt19"), ("A1_sm", 19, "hp0", "sm19_hp0")):
            out += [spec(block, s, a, m, hp, "40", r) for r in range(PAIRS[key])]
    elif block == "bridge160":
        for rate in ("160", "160bl"):
            out += [spec(block, s, a, 19, "hp1", rate) for a in ("B", "A2_ec", "A2_eo")]
            out += [spec(block, s, "A1_sm", 19, "hp1", rate, r) for r in range(PAIRS["bridge"])]     # same draws as 40 Hz
    elif block == "mi":
        for rate in ("40", "160"):
            for a in ("C_real", "C_sm"):
                out += [spec(block, s, a, 19, "hp1", rate, r) for r in range(MI_PAIRS)]
    return out


class Subject:
    def __init__(self, s):
        self.s, self.runs, self.pre = s, {}, {}

    def run(self, r):
        if r not in self.runs:
            self.runs[r] = load_run(self.s, r)
        return self.runs[r]

    def rec(self, r, m, hp):
        k = (r, m, hp)
        if k not in self.pre:
            d = self.run(r)
            self.pre[k] = preprocess(montage(d["X"], d["names"], m), hp)
        return self.pre[k]

    def mi_pairs(self):
        """k-th T1 (left) with k-th T2 (right) trial of the same run, chronological; 4 s from onset."""
        out = []
        for r in MI_RUNS:
            if _problem(self.s, r, 100):
                continue
            d = self.run(r)
            on = {lab: [int(round(t * FS)) for t, x in zip(d["onset"], d["label"]) if x == lab
                        and int(round(t * FS)) + MI_LEN <= len(d["X"])] for lab in ("T1", "T2")}
            out += [(r, a, b) for a, b in zip(on["T1"], on["T2"])]
        return out[:MI_PAIRS]


def make_pair(sub, sp):
    """(X, Y) for a specification, standardised; None if the MI pair does not exist."""
    a, m, hp, rate = sp["analysis"], sp["montage"], sp["hp"], sp["rate"]
    rng = C.make_rng(SEED, STAGE_ID, sp["config_id"], sp["rep"], "data")          # same draws for every rate
    if a == "B":
        X, Y = cut(sub.rec(1, m, hp), WIN1, SEG, rate), cut(sub.rec(2, m, hp), WIN1, SEG, rate)
    elif a.startswith("A2"):
        Z = sub.rec(2 if a == "A2_ec" else 1, m, hp)
        X, Y = cut(Z, WIN1, SEG, rate), cut(Z, WIN2, SEG, rate)
    elif a.startswith("A1"):
        Z = sub.rec(2, m, hp)
        f = (lambda: surrogate_pt(Z, rng)) if a == "A1_pt" else (lambda: surrogate_sm(Z, rng, smooth_m(Z.shape[1])))
        X = cut(f(), WIN1, SEG, rate); Y = cut(f(), WIN1, SEG, rate)
    else:
        pairs = sub.mi_pairs()
        if sp["rep"] >= len(pairs):
            return None
        r, i, j = pairs[sp["rep"]]
        Z = sub.rec(r, m, hp)
        if a == "C_real":
            X, Y = cut(Z, i, MI_LEN, rate), cut(Z, j, MI_LEN, rate)
        else:
            X = cut(surrogate_sm(Z, rng, smooth_m(Z.shape[1])), i, MI_LEN, rate)
            Y = cut(surrogate_sm(Z, rng, smooth_m(Z.shape[1])), j, MI_LEN, rate)
    return standardize(X, Y)


def run_spec(sub, sp, sn):
    pair = make_pair(sub, sp)
    if pair is None:
        return []
    X, Y = pair
    meta = {k: sp[k] for k in ("block", "subject", "analysis", "montage", "hp", "rate", "rep")}
    rows = []
    if sp["block"] == "bridge160":                      # zero-resampling only at n = 4000
        n = len(X)
        if sp["rate"] == "160":
            med = float(np.median(pdist(np.vstack([X, Y])), overwrite_input=True))
            D = C.pairwise_dist(X, Y)
        for kern in KERNELS:
            p, _ = S3C.sn_block(X, Y, kern, sn)
            r = dict(meta, kernel=kern, p_ssn=p)
            if sp["rate"] == "160":
                pred, lam = S3C.tr_floor_lean(C.kernel_matrix(D, kern, med), n, n)
                r.update(pred_tr_floor=pred, lambda_tr=lam)
            rows.append(r)
        return rows
    for r in S3B.replicate(X, Y, S3B.CORE, (STAGE_ID, sp["config_id"], sp["rep"] + 1000 * (sp["rate"] == "160")), sn):
        keep = {k: r[k] for k in ("kernel", "pred_tr_floor", "lambda_tr", *[f"p_{m}" for m in PRIMARY])}
        rows.append(dict(meta, **keep))
    return rows


def shard(task):
    sn = S1.get_sn_sorted(task["sn_path"])
    sub = Subject(task["subject"])
    rows = []
    for sp in specs(task["block"], task["subject"]):
        rows += run_spec(sub, sp, sn)
    return pd.DataFrame(rows)


# ======================================================================================
# 4. tasks, benchmark, runner
# ======================================================================================
BLOCKS = ("real40", "null40", "bridge160", "mi")             # run order: most important first


def valid_subjects():
    t = pd.read_csv(f"{paths()['ckpt']}/screening.csv")
    return [int(s) for s in t[t.valid].subject]


def make_tasks(valid=None):
    valid = valid_subjects() if valid is None else valid
    sn = f"{paths()['oracles']}/sn_pivot_cdf.npz"
    mi = mi_subjects(valid)
    return [dict(name=f"s4_{b}_S{s:03d}", block=b, subject=s, sn_path=sn)
            for b in BLOCKS for s in (mi if b == "mi" else valid)]


def _signature(sp):
    return (sp["block"] if sp["block"] in ("bridge160", "mi") else "mc", sp["rate"], sp["montage"])


def _bench(args):
    s, sp, sn_path = args
    sn = S1.get_sn_sorted(sn_path)
    sub = Subject(s)
    run_spec(sub, sp, sn)                                     # warm-up (includes file read and filtering)
    t = time.perf_counter()
    run_spec(sub, dict(sp, rep=min(sp["rep"] + 1, 1)), sn)
    return time.perf_counter() - t


def benchmark(n_workers=2):
    valid = valid_subjects(); tasks = make_tasks(valid)
    sn = f"{paths()['oracles']}/sn_pivot_cdf.npz"
    count, proto = {}, {}
    for t in tasks:
        for sp in specs(t["block"], t["subject"]):
            k = _signature(sp); count[k] = count.get(k, 0) + 1; proto.setdefault(k, (t["subject"], sp))
    pool = A._pool(n_workers)
    cost = {}
    try:
        for k, (s, sp) in proto.items():
            others = [x for x in valid if x != s][:n_workers - 1]
            args = [(x, spec(sp["block"], x, sp["analysis"], sp["montage"], sp["hp"], sp["rate"], 0), sn) for x in [s] + others]
            cost[k] = float(np.mean(pool.map(_bench, args, chunksize=1)))
            S1.log(f"bench {k}: {cost[k]:.2f} s per test per worker x {count[k]} tests")
    finally:
        pool.terminate(); pool.join()
    hours = {}
    for k in count:
        name = k[0] if k[0] in ("bridge160", "mi") else f"mc_40Hz_d{k[2]}"
        hours[name] = hours.get(name, 0) + count[k] * cost[k] / n_workers / 3600
    total = sum(hours.values())
    S1.log("ETA by part (h): " + ", ".join(f"{a} {b:.2f}" for a, b in hours.items()))
    S1.log(f"TOTAL {total:.1f} h (plan for {0.9 * total:.1f}-{1.3 * total:.1f} h) for {len(valid)} subjects, {len(tasks)} shards")
    S1.jdump(dict(hours=hours, total=total, workers=n_workers), f"{paths()['ckpt']}/benchmark_stage4.json")
    return hours


def _grid_hash(valid):
    spec_ = [valid, PAIRS, MI_SUBJECTS, MI_PAIRS, CH19, ROI8, B, [c for c in CODES], BLOCKS]
    return hashlib.sha256(json.dumps(spec_, sort_keys=True, default=str).encode()).hexdigest()


def preregister(valid):
    p = paths(); f = f"{p['reports']}/stage4_preregistration.json"
    if os.path.exists(f):
        if json.load(open(f))["grid_sha256"] != _grid_hash(valid):
            raise RuntimeError("Subjects or design differ from the pre-registration on Drive; shards must not be mixed.")
        return
    S1.jdump(dict(written=S1.now(), stage_id=STAGE_ID, grid_sha256=_grid_hash(valid), src=A.src_hashes(), valid_subjects=valid,
                  pairs=PAIRS, primary_null="smoothed-spectrum Gaussian surrogate (A1_sm)", smoothing_bins="max(8, d//2)",
                  pt_surrogate="conservative control only", primary_preprocessing="1 Hz high-pass (hp1); hp0 = sensitivity",
                  alpha=0.05, band=A.BAND), f)


def _manifest(store, tasks, p):
    man = [dict(name=t["name"], **{k: json.load(open(store.ds(t["name"])))[k] for k in ("sha256", "rows")})
           for t in tasks if os.path.exists(store.ds(t["name"]))]
    S1.jdump(dict(created=S1.now(), n_shards=len(man), n_expected=len(tasks), rows_total=int(sum(m["rows"] for m in man)),
                  shards=man), f"{p['ckpt']}/manifest_stage4.json")


def run(n_workers=2, max_hours=None, tasks=None, ckpt=None, local=None):
    """Resumable; interrupting is safe.  (tasks / ckpt / local are used by the preflight resume test.)"""
    p = paths()
    if tasks is None:
        valid = valid_subjects(); preregister(valid); tasks = make_tasks(valid)
    store = S1.ShardStore(ckpt or p["ckpt"], local or p["shards"])
    S1.log(f"checking {len(tasks)} shards ...")
    pending = []
    for t in tasks:
        if store.verify_drive(t["name"]):
            continue
        if store.verify_local(t["name"]):
            store.commit(t["name"]); continue
        pending.append(t)
    S1.log(f"{len(tasks) - len(pending)} verified, {len(pending)} to compute")
    if not pending:
        _manifest(store, tasks, p) if ckpt is None else None
        return True
    weight = dict(real40=13 * 1.2, null40=24 * 1.2, bridge160=12 * 2.5, mi=32 * 0.25)
    total, done, t0, last, k, complete = sum(weight[t["block"]] for t in pending), 0.0, time.time(), 0.0, 0, False
    by = {t["name"]: t for t in pending}
    pool = A._pool(n_workers)
    try:
        args = [("stage4:shard", t, store.local_dir, store.drive_dir) for t in pending]
        for meta in pool.imap_unordered(S1._call_worker, args):
            store.commit(meta["name"]); k += 1; done += weight[by[meta["name"]]["block"]]
            el = time.time() - t0
            if el - last > 120 or k <= n_workers or k == len(pending):
                last = el
                S1.log(f"{k}/{len(pending)} shards | {el / 3600:.2f} h | rough ETA {el * (total - done) / done / 3600:.2f} h | "
                       f"{by[meta['name']]['block']}")
                if ckpt is None:
                    _manifest(store, tasks, p)
            if max_hours and el > max_hours * 3600:
                S1.log("max_hours reached; rerun to resume"); break
        complete = k == len(pending)
    except KeyboardInterrupt:
        S1.log("interrupted: committed shards are safe on Drive; finalize() gives a partial report")
    finally:
        pool.terminate(); pool.join()
        if ckpt is None:
            _manifest(store, tasks, p)
    return complete


# ======================================================================================
# 5. preflight
# ======================================================================================
def validate_surrogates(R=150):
    """Synthetic truth (Stage 3 DGP5, d=8) against surrogates of ONE record: n*MMD^2 of the two samples."""
    import dgps as G
    L = 60 * FS
    out = []
    for hp in ("hp1", "hp0"):
        def rec(rng):
            return preprocess(G.eeg_path(L + 1600, 8, rng), hp)[800:800 + L]
        vals = dict(truth=[], smoothed=[], phase_randomised=[])
        for rep in range(R):
            rng = np.random.default_rng([SEED, STAGE_ID, 1, rep])
            Z = rec(rng)
            made = dict(truth=(Z, rec(rng)), smoothed=(surrogate_sm(Z, rng, 8), surrogate_sm(Z, rng, 8)),
                        phase_randomised=(surrogate_pt(Z, rng), surrogate_pt(Z, rng)))
            for k, (a, b) in made.items():
                X, Y = standardize(cut(a, WIN1, SEG, "40"), cut(b, WIN1, SEG, "40"))
                D = C.pairwise_dist(X, Y)
                K = C.kernel_matrix(D, "gaussian", float(np.median(pdist(np.vstack([X, Y])))))
                vals[k].append(len(X) * C.mmd2_biased(K, len(X)))
        for k, v in vals.items():
            out.append(dict(hp=hp, generator=k, R=R, mean=float(np.mean(v)), q50=float(np.median(v)), q95=float(np.quantile(v, .95))))
        S1.log(f"surrogate check {hp}: " + " | ".join(f"{k} mean {np.mean(v):.3f} q95 {np.quantile(v, .95):.3f}" for k, v in vals.items()))
    pd.DataFrame(out).to_csv(f"{paths()['ckpt']}/surrogate_validation.csv", index=False)
    return out


def preflight(subjects=(1, 2, 3, 4), n_workers=2, validate_R=150):
    p = paths(); out = []

    def chk(name, ok, detail=""):
        out.append(dict(test=name, passed=bool(ok), detail=str(detail)))
        S1.log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    failed = download(subjects, BASE_RUNS + MI_RUNS)
    chk("P1 download and cache", not failed, failed[:3])
    t = screen(subjects, save=False); good = [int(s) for s in t[t.valid].subject]
    chk("P2 screening: at least 3 usable subjects", len(good) >= 3, good)
    s = good[0]; sub = Subject(s)
    r = sub.run(2)
    chk("P3 montages: 19 channels, 8 ROIs, 64 channels", [montage(r["X"], r["names"], m).shape[1] for m in (19, 8, 64)] == [19, 8, 64])
    Z = sub.rec(2, 19, "hp1")
    S = surrogate_pt(Z, np.random.default_rng(0))
    F, G_ = np.fft.rfft(Z, axis=0), np.fft.rfft(S, axis=0)
    cross = lambda Q: np.einsum("ki,kj->kij", Q, Q.conj())
    e1 = np.max(np.abs(np.abs(G_) - np.abs(F))) / np.max(np.abs(F))
    e2 = np.max(np.abs(cross(G_) - cross(F))) / np.max(np.abs(cross(F)))
    chk("P4 phase randomisation keeps power and cross-spectra (relative error < 1e-12)", e1 < 1e-12 and e2 < 1e-12, (float(e1), float(e2)))
    rng = np.random.default_rng(1); m = 8
    avg = 0
    for _ in range(200):
        Q = np.fft.rfft(surrogate_sm(Z, rng, m), axis=0); avg = avg + np.abs(Q) ** 2 / 200
    P = np.abs(F) ** 2; K = len(P)
    target = sum(P[np.where(np.abs(np.arange(K) + j) > K - 1, 2 * (K - 1) - np.abs(np.arange(K) + j), np.abs(np.arange(K) + j))]
                 for j in range(-m, m + 1)) / (2 * m + 1)
    band = slice(2 * 60, 18 * 60)
    ratio = avg[band].sum(0) / target[band].sum(0)
    chk("P5 smoothed surrogate keeps the smoothed power spectrum on average", np.all(np.abs(ratio - 1) < .05), (round(float(ratio.min()), 3), round(float(ratio.max()), 3)))
    a, b = make_pair(sub, spec("null40", s, "A1_sm", 19, "hp1", "40", 0)), make_pair(Subject(s), spec("null40", s, "A1_sm", 19, "hp1", "40", 0))
    c = make_pair(sub, spec("bridge160", s, "A1_sm", 19, "hp1", "160", 0))
    chk("P6 deterministic; 40 Hz n=1000, 160 Hz n=4000", np.array_equal(a[0], b[0]) and a[0].shape == (1000, 19) and c[0].shape == (4000, 19),
        (a[0].shape, c[0].shape))
    n_mi = len(sub.mi_pairs())
    chk("P7 motor-imagery trial pairs found", n_mi >= 5, n_mi)
    sn = S1.get_sn_sorted(f"{p['oracles']}/sn_pivot_cdf.npz")
    X, Y = a; D = C.pairwise_dist(X, Y); K_ = C.kernel_matrix(D, "gaussian", C.median_bandwidth(D))
    ref = run_spec(sub, spec("null40", s, "A1_sm", 19, "hp1", "40", 0), sn)[0]["pred_tr_floor"]
    chk("P8 lean tr_floor equals the diagnostic used by the methods", math.isclose(S3C.tr_floor_lean(K_, 1000, 1000)[0], ref, rel_tol=1e-9), ref)
    # kill / resume bit-identity, on throw-away checkpoints
    tmp = tempfile.mkdtemp(); sn_path = f"{p['oracles']}/sn_pivot_cdf.npz"
    tasks = [dict(name=f"pre_real40_S{x:03d}", block="real40", subject=x, sn_path=sn_path) for x in good[:3]]
    os.makedirs(f"{tmp}/d"); os.makedirs(f"{tmp}/l")
    run(n_workers, tasks=tasks, ckpt=f"{tmp}/d", local=f"{tmp}/l")
    f = f"{tmp}/d/{tasks[1]['name']}.parquet"; before = pd.read_parquet(f)
    open(f, "r+b").truncate(40); os.remove(f"{tmp}/l/{tasks[1]['name']}.parquet")
    run(n_workers, tasks=tasks, ckpt=f"{tmp}/d", local=f"{tmp}/l")
    chk("P9 a damaged shard is detected and recomputed bit-identically", pd.read_parquet(f).equals(before), len(before))
    if validate_R:
        v = pd.DataFrame(validate_surrogates(validate_R)).set_index(["hp", "generator"])
        ratio = v.loc[("hp1", "smoothed"), "mean"] / v.loc[("hp1", "truth"), "mean"]
        chk("P10 smoothed surrogate reproduces the true two-sample statistic (mean ratio 0.85-1.15)", .85 < ratio < 1.15, round(float(ratio), 3))
    S1.jdump(dict(written=S1.now(), checks=out), f"{p['reports']}/stage4_preflight.json")
    if not all(o["passed"] for o in out):
        raise AssertionError("preflight failed -- do not launch")
    return out


# ======================================================================================
# 6. aggregation, figures, report
# ======================================================================================
KEYS = ["block", "analysis", "montage", "hp", "rate", "kernel"]
ALAB = {"A1_sm": "A1 smoothed surrogate", "A1_pt": "A1 phase randomised (control)", "A2_ec": "A2 split EC", "A2_eo": "A2 split EO",
        "B": "B eyes open vs closed", "C_real": "C T1 vs T2", "C_sm": "C surrogate null"}


def load():
    p = paths(); tasks = make_tasks(); store = S1.ShardStore(p["ckpt"], p["shards"])
    frames = [store.read(t["name"]) for t in tasks if store.verify_drive(t["name"])]
    if not frames:
        raise RuntimeError("no verified shards yet")
    df = pd.concat(frames, ignore_index=True)
    dup = int(df.duplicated(KEYS + ["subject", "rep"]).sum())
    return df, dict(verified=len(frames), expected=len(tasks), rows=len(df), dup=dup)


def cluster_rate(subject, reject, boot=2000):
    """Rejection rate with a 95% subject-cluster bootstrap interval."""
    g = pd.DataFrame(dict(s=np.asarray(subject), r=np.asarray(reject, float))).groupby("s").r.agg(["sum", "size"]).to_numpy()
    rate = g[:, 0].sum() / g[:, 1].sum()
    idx = np.random.default_rng(STAGE_ID).integers(0, len(g), (boot, len(g)))
    bs = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return float(rate), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def summarise(df):
    rows = []
    for key, g in df.groupby(KEYS):
        for m in PRIMARY:
            col = f"p_{m}"
            if col not in g or g[col].isna().all():
                continue
            x = g.dropna(subset=[col])
            r, lo, hi = cluster_rate(x.subject, x[col] <= .05)
            rows.append(dict(zip(KEYS, key), method=m, rej=r, lo=lo, hi=hi, tests=len(x), subjects=x.subject.nunique()))
    return pd.DataFrame(rows)


def agreement(df):
    """2S-SS-SN decisions on the same segments at 40 Hz and 160 Hz."""
    base = df[(df.montage == 19) & (df.hp == "hp1") & df.analysis.isin(["B", "A2_ec", "A2_eo", "A1_sm"])]
    low = base[base.rate == "40"][["subject", "analysis", "rep", "kernel", "p_ssn"]]
    rows = []
    for rate in ("160", "160bl"):
        hi_ = base[base.rate == rate][["subject", "analysis", "rep", "kernel", "p_ssn"]]
        m = low.merge(hi_, on=["subject", "analysis", "rep", "kernel"], suffixes=("_40", "_hi"))
        for (a, k), g in m.groupby(["analysis", "kernel"]):
            x, y = g.p_ssn_40 <= .05, g.p_ssn_hi <= .05
            b10, b01 = int((x & ~y).sum()), int((~x & y).sum())
            from scipy.stats import binomtest
            rows.append(dict(analysis=a, kernel=k, against=rate, pairs=len(g), both=int((x & y).sum()), only40=b10, only160=b01,
                             neither=int((~x & ~y).sum()), mcnemar_p=float(binomtest(b10, b10 + b01).pvalue) if b10 + b01 else 1.0))
    return pd.DataFrame(rows)


def diagnostic(df):
    """Per-subject tr_floor (split-rest EC pair) and predicted vs observed permutation size on the surrogate null."""
    d = df[(df.analysis == "A2_ec") & (df.rate == "40")][["subject", "montage", "hp", "kernel", "pred_tr_floor", "lambda_tr"]]
    d = d.assign(band=pd.cut(d.pred_tr_floor, [-1, .06, .10, 2], labels=["safe", "caution", "unsafe"]))
    s = df[(df.analysis == "A1_sm") & (df.rate == "40")]
    pv = s.assign(rej=s.p_perm <= .05).groupby(["montage", "hp", "kernel"])[["pred_tr_floor", "rej"]].mean().reset_index()
    return d, pv


def figures(df, sm, d, p):
    plt = A._plt()
    one = lambda **k: sm[np.logical_and.reduce([sm[a] == b for a, b in k.items()])].set_index("method").reindex(list(PRIMARY))
    x = np.arange(len(PRIMARY))

    def bars(ax, series, ylim=None):
        w = .8 / len(series)
        for i, (lab, t, col) in enumerate(series):
            err = np.vstack([(t.rej - t.lo).clip(lower=0), (t.hi - t.rej).clip(lower=0)])
            ax.bar(x - .4 + w * (i + .5), t.rej, w, yerr=err, label=lab, color=col, capsize=1.5)
        ax.set_xticks(x); ax.set_xticklabels([MLAB[m] for m in PRIMARY], rotation=35, fontsize=8)
        if ylim:
            ax.set_ylim(0, ylim)

    fig, axs = plt.subplots(2, 3, figsize=(17, 9), sharey=True)
    for i, k in enumerate(KERNELS):
        for j, m in enumerate((19, 8, 64)):
            ser = []
            for a, col in (("A1_sm", "#08519c"), ("A1_pt", "#9ecae1"), ("A2_ec", "#e6550d"), ("A2_eo", "#fdae6b")):
                t = one(analysis=a, montage=m, hp="hp1", rate="40", kernel=k)
                if t.rej.notna().any():
                    ser.append((ALAB[a], t, col))
            if ser:
                bars(axs[i, j], ser)
            axs[i, j].axhspan(*A.BAND, color="green", alpha=.12); axs[i, j].set_title(f"{m} channels | {k}")
    axs[0, 0].legend(fontsize=7); axs[0, 0].set_ylabel("rejection rate"); axs[1, 0].set_ylabel("rejection rate")
    fig.suptitle("Pillar A: null calibration at 25 s, 40 Hz (1 Hz high-pass)")
    fig.tight_layout(); A._save(plt, fig, p, "fig1_null_calibration")

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    ser = [(f"{m} channels", one(analysis="B", montage=m, hp="hp1", rate="40", kernel="gaussian"), col)
           for m, col in ((19, "#08519c"), (8, "#6baed6"), (64, "#c6dbef"))]
    bars(axs[0], [s for s in ser if s[1].rej.notna().any()], 1.02)
    axs[0].set_title("Eyes open vs closed: rejection rate (gaussian)"); axs[0].legend(fontsize=8)
    g = df[(df.analysis == "B") & (df.montage == 19) & (df.hp == "hp1") & (df.kernel == "gaussian")]
    m = g[g.rate == "40"][["subject", "p_ssn"]].merge(g[g.rate == "160"][["subject", "p_ssn"]], on="subject", suffixes=("_40", "_160"))
    if len(m):
        axs[1].loglog(m.p_ssn_160.clip(lower=1e-6), m.p_ssn_40.clip(lower=1e-6), "o", ms=4, alpha=.7)
        axs[1].plot([1e-6, 1], [1e-6, 1], "k:", lw=.8); axs[1].axhline(.05, c="grey", lw=.7); axs[1].axvline(.05, c="grey", lw=.7)
        axs[1].set_xlabel("2S-SS-SN p, 160 Hz"); axs[1].set_ylabel("2S-SS-SN p, 40 Hz"); axs[1].set_title("Same segments, one point per subject")
    fig.tight_layout(); A._save(plt, fig, p, "fig2_eoec_detection_and_bridge")

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for i, hp in enumerate(("hp1", "hp0")):
        for j, k in enumerate(KERNELS):
            ax = axs[i, j]
            ax.axhspan(0, .06, color="green", alpha=.12); ax.axhspan(.06, .10, color="orange", alpha=.18); ax.axhspan(.10, 1, color="red", alpha=.07)
            for mm, col in ((19, "#08519c"), (8, "#fd8d3c")):
                v = np.sort(d[(d.montage == mm) & (d.hp == hp) & (d.kernel == k)].pred_tr_floor.to_numpy())
                if len(v):
                    ax.plot(np.arange(1, len(v) + 1), v, ".", c=col, label=f"{mm} channels")
            ax.set_title(f"{k} | {'1 Hz high-pass' if hp == 'hp1' else 'no high-pass'}"); ax.set_ylim(0, 1)
    axs[0, 0].legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("subjects, sorted")
    for ax in axs[:, 0]:
        ax.set_ylabel("tr_floor predicted permutation size")
    fig.suptitle("Per-subject tr_floor on eyes-closed split rest")
    fig.tight_layout(); A._save(plt, fig, p, "fig3_trfloor_subject_profile")

    fig, axs = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for i, k in enumerate(KERNELS):
        for j, (title, null, alt) in enumerate((("Null", "C_sm", "A1_sm"), ("Two conditions", "C_real", "B"))):
            ser = [("4 s, 40 Hz", one(analysis=null, montage=19, hp="hp1", rate="40", kernel=k), "#e6550d"),
                   ("4 s, 160 Hz", one(analysis=null, montage=19, hp="hp1", rate="160", kernel=k), "#fdae6b"),
                   ("25 s, 40 Hz", one(analysis=alt, montage=19, hp="hp1", rate="40", kernel=k), "#08519c")]
            ser = [s for s in ser if s[1].rej.notna().any()]
            if ser:
                bars(axs[i, j], ser, 1.02)
            if j == 0:
                axs[i, j].axhspan(*A.BAND, color="green", alpha=.12)
            axs[i, j].set_title(f"{title} | {k}" + (" (4 s: T1 vs T2; 25 s: eyes open vs closed)" if j else ""), fontsize=9)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Pillar C: 4 s motor-imagery epochs against 25 s rest (19 channels)")
    fig.tight_layout(); A._save(plt, fig, p, "fig4_short_epoch_limit")


def build_report(df, info, sm, ag, d, pv, p):
    L = []; a = L.append
    a("# Stage 4 report (send_to_claude_4.md)\n")
    a(f"Generated {S1.now()} | stage_id={STAGE_ID} | B={B} | rejection at .05; [ ] = 95% subject-cluster bootstrap; band [0.025, 0.075]")
    pf = S1.platform_info()
    a(f"Python {pf['python']} | numpy {pf['numpy']} | scipy {pf['scipy']} | {pf['cpu_model']}")
    sc = pd.read_csv(f"{p['ckpt']}/screening.csv")
    a("\n## 1. Integrity and cohort")
    a(f"- shards {info['verified']}/{info['expected']}" + (" **(PARTIAL)**" if info["verified"] < info["expected"] else "")
      + f"; rows {info['rows']:,}; duplicate keys {info['dup']}")
    a(f"- subjects screened {len(sc)}, valid {int(sc.valid.sum())}; excluded: "
      + ("; ".join(f"S{x.subject:03d} ({x.reason})" for x in sc[~sc.valid].itertuples()) or "none"))
    a("- literature-flagged subjects retained by screening: "
      + (", ".join(f"S{s:03d}" for s in sc[sc.valid & sc.literature_flag].subject) or "none") + " (excluded from motor imagery)")
    pre = f"{p['reports']}/stage4_preflight.json"
    if os.path.exists(pre):
        a("- preflight: " + "; ".join(f"{c['test'].split()[0]}={'PASS' if c['passed'] else 'FAIL'}" for c in json.load(open(pre))["checks"]))
    f = f"{p['ckpt']}/surrogate_validation.csv"
    if os.path.exists(f):
        a("\n## 2. Surrogate generator check (synthetic process with known truth; n*MMD^2)")
        v = pd.read_csv(f)
        a(A._md([[x["hp"], x["generator"], f"{x['mean']:.3f}", f"{x['q50']:.3f}", f"{x['q95']:.3f}"]
                 for x in v.to_dict("records")], ["preprocessing", "generator", "mean", "median", "q95"]))

    short = [MLAB[m] for m in PRIMARY]

    def table(sel, label_cols):
        rows = []
        for key, g in sel.groupby(label_cols, sort=False):
            g = g.set_index("method")
            key = key if isinstance(key, tuple) else (key,)
            rows.append([ALAB.get(k, str(k).replace("energy_", "E ").replace("gaussian", "G")) for k in key]
                        + [f"{g.rej[m]:.3f} [{g.lo[m]:.2f},{g.hi[m]:.2f}]" if m in g.index else "-" for m in PRIMARY]
                        + [int(g.tests.iloc[0])])
        return A._md(rows, list(label_cols) + short + ["tests"]) if rows else "_no data yet_"

    s = sm[sm.block != "mi"]
    cols = ["analysis", "montage", "kernel"]
    a("\n## 3. Pillar A: null calibration (40 Hz, 25 s, 1 Hz high-pass)")
    a(table(s[(s.rate == "40") & (s.hp == "hp1") & s.analysis.str.startswith("A")], cols))
    a("\nA1 phase randomised is conservative by construction (identical periodograms): do not read it as calibration.")
    a("\n## 4. Pillar B: eyes open vs eyes closed (rejection rate; not power unless the method is calibrated in section 3)")
    a(table(s[(s.rate == "40") & (s.hp == "hp1") & (s.analysis == "B")], ["montage", "kernel"]))
    a("\n## 5. Sensitivity: no high-pass (run-mean removal only)")
    a(table(s[(s.rate == "40") & (s.hp == "hp0")], cols))
    a("\n## 6. 160 Hz bridge (19 channels; 2S-SS-SN)")
    b = sm[(sm.montage == 19) & (sm.hp == "hp1") & (sm.method == "ssn") & sm.block.isin(["real40", "null40", "bridge160"])
           & sm.analysis.isin(["B", "A1_sm", "A2_ec", "A2_eo"])]
    a(A._md([[ALAB[x["analysis"]], x["kernel"], x["rate"], f"{x['rej']:.3f} [{x['lo']:.2f},{x['hi']:.2f}]", x["tests"]]
             for x in b.sort_values(["analysis", "kernel", "rate"]).to_dict("records")],
            ["analysis", "kernel", "rate", "SN rejection", "tests"]))
    a("A1 at 40 Hz uses all pairs; the paired table below uses only the pairs run at both rates. 160 = high-pass only (full band); "
      "160bl = same 18 Hz low-pass as 40 Hz, not decimated.")
    if len(ag):
        a(A._md([[ALAB[x.analysis], x.kernel, x.against, x.pairs, x.both, x.only40, x.only160, x.neither, f"{x.mcnemar_p:.3f}"]
                 for x in ag.itertuples()], ["analysis", "kernel", "40 Hz vs", "pairs", "both", "only 40", "only other", "neither", "McNemar p"]))
    a("\n## 7. tr_floor: per-subject band (split-rest eyes closed) and prediction check")
    if len(d):
        t = d.groupby(["montage", "hp", "kernel"], observed=True)
        a(A._md([[*k, len(g), int((g.band == "safe").sum()), int((g.band == "caution").sum()), int((g.band == "unsafe").sum()),
                  f"{g.pred_tr_floor.median():.3f}", f"{g.lambda_tr.median():.2f}"] for k, g in t],
                ["montage", "hp", "kernel", "subjects", "safe <=.06", "caution", "unsafe >.10", "median pred", "median Lambda"]))
    if len(pv):
        a("\nSurrogate null, pooled: mean predicted vs observed permutation size")
        a(A._md([[x.montage, x.hp, x.kernel, f"{x.pred_tr_floor:.3f}", f"{x.rej:.3f}"] for x in pv.itertuples()],
                ["montage", "hp", "kernel", "predicted", "observed"]))
    a("\n## 8. Pillar C: 4 s motor-imagery epochs (19 channels)")
    a(table(sm[sm.block == "mi"], ["analysis", "rate", "kernel"]))
    a("\n## 9. Flags on the primary analyses (40 Hz, 1 Hz high-pass), largest first")
    nul = sm[(sm.analysis.isin(["A1_sm", "C_sm"])) & (sm.hp == "hp1") & (sm.block != "bridge160")]
    flags = []
    for x in nul.itertuples():
        where = f"{ALAB[x.analysis]} d={x.montage} {x.rate} Hz [{x.kernel}] {MLAB[x.method]}: {x.rej:.3f}"
        if x.lo > A.BAND[1]:
            flags.append((x.lo - A.BAND[1] + 1, "ANTI-CONSERVATIVE " + where))
        elif x.hi < A.BAND[0]:
            flags.append((A.BAND[0] - x.hi, "conservative " + where))
    L.extend([f"- {m}" for _, m in sorted(flags, reverse=True)[:30]] or ["- none"])
    a(f"({len(flags)} flags in total)")
    a("\n## 10. Files\n- checkpoints/stage_4/: replicates_stage4.parquet (per test p-values), summary_stage4_rates.csv, "
      "summary_stage4_agreement.csv, summary_stage4_trfloor.csv, screening.csv, surrogate_validation.csv, manifest_stage4.json\n"
      "- figures/stage_4/fig1..fig4 (.png 300 DPI + .pdf)")
    return "\n".join(L)


def finalize():
    p = paths()
    df, info = load()
    df.to_parquet(f"{p['ckpt']}/replicates_stage4.parquet", index=False)
    sm = summarise(df); ag = agreement(df); d, pv = diagnostic(df)
    sm.to_csv(f"{p['ckpt']}/summary_stage4_rates.csv", index=False)
    ag.to_csv(f"{p['ckpt']}/summary_stage4_agreement.csv", index=False)
    d.to_csv(f"{p['ckpt']}/summary_stage4_trfloor.csv", index=False)
    try:
        figures(df, sm, d, p); S1.log("figures saved")
    except Exception:
        S1.log("figures FAILED:\n" + traceback.format_exc())
    txt = build_report(df, info, sm, ag, d, pv, p)
    out = f"{p['reports']}/send_to_claude_4.md"
    open(out, "w").write(txt)
    S1.log(f"report: {out} ({len(txt.encode()) / 1024:.1f} KB)")
    return out
