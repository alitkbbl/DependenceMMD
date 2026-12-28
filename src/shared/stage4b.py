"""
stage4b.py -- (a) posterior-only blink-control check on the cached EEGBCI data (40 Hz, 25 s, 1 Hz high-pass);
              (b) paired differences from the saved Stage 4 replicates;  (c) Stage 3-4 repository bundle.
Preprocessing, segments and methods are those of stage4.py / stage3b.replicate.  stage_id stays 40 (new config codes).
"""
import os, glob, json, time, math, hashlib, zipfile, shutil
import numpy as np
import pandas as pd

import stage1_pipeline as S1
import stage3a as A
import stage3b as S3B
import stage4 as S4

POST8 = ["O1", "O2", "OZ", "P3", "P4", "PZ", "P7", "P8"]
TESTS = ("B", "A2_ec", "A2_eo")
PRIMARY, MLAB, KERNELS = A.PRIMARY, A.MLAB, A.CORE_K


def paths():
    r = S1.ROOT
    d = dict(ckpt=f"{r}/checkpoints/stage_4b", ck4=f"{r}/checkpoints/stage_4", reports=f"{r}/reports/stage_4",
             shards=f"{S1.LOCAL_TMP}/stage4b")
    for k in ("ckpt", "reports", "shards"):
        os.makedirs(d[k], exist_ok=True)
    os.makedirs(S4.paths()["local"], exist_ok=True)
    return d


def make_pair(s, analysis):
    """Posterior channels, same filtering / segments / pooled standardisation as Stage 4."""
    def rec(run):
        d = S4.load_run(s, run)
        return S4.preprocess(d["X"][:, [d["names"].index(c) for c in POST8]], "hp1")
    if analysis == "B":
        X, Y = S4.cut(rec(1), S4.WIN1, S4.SEG, "40"), S4.cut(rec(2), S4.WIN1, S4.SEG, "40")
    else:
        Z = rec(2 if analysis == "A2_ec" else 1)
        X, Y = S4.cut(Z, S4.WIN1, S4.SEG, "40"), S4.cut(Z, S4.WIN2, S4.SEG, "40")
    return S4.standardize(X, Y)


def shard(task):
    sn = S1.get_sn_sorted(task["sn_path"])
    s, rows = task["subject"], []
    for k, a in enumerate(TESTS):
        X, Y = make_pair(s, a)
        for r in S3B.replicate(X, Y, S3B.CORE, (S4.STAGE_ID, s * 1000 + 900 + k, 0), sn):
            keep = {c: r[c] for c in ("kernel", "pred_tr_floor", "lambda_tr", *[f"p_{m}" for m in PRIMARY])}
            rows.append(dict(subject=s, analysis=a, **keep))
    return pd.DataFrame(rows)


def make_tasks():
    sn = f"{S1.ROOT}/oracles/sn_pivot_cdf.npz"
    return [dict(name=f"s4b_S{s:03d}", subject=s, sn_path=sn) for s in S4.valid_subjects()]


def checks():
    """Quick: channel selection matches Stage 4's pipeline, and the run is deterministic."""
    s = S4.valid_subjects()[0]
    X, Y = make_pair(s, "B")
    sub = S4.Subject(s)
    names = sub.run(1)["names"]
    idx = [names.index(c) for c in POST8]
    full = [S4.cut(sub.rec(run, 64, "hp1"), S4.WIN1, S4.SEG, "40")[:, idx] for run in (1, 2)]
    ref = S4.standardize(*full)
    assert X.shape == (1000, 8) and np.allclose(X, ref[0], atol=1e-9) and np.allclose(Y, ref[1], atol=1e-9), "posterior data differ"
    t = dict(subject=s, sn_path=f"{S1.ROOT}/oracles/sn_pivot_cdf.npz")
    assert shard(t).equals(shard(t)), "not deterministic"
    S1.log("PASS  posterior data equal the Stage 4 64-channel pipeline restricted to 8 channels; rerun is identical")


def run(n_workers=2):
    p = paths(); tasks = make_tasks()
    store = S1.ShardStore(p["ckpt"], p["shards"])
    pending = [t for t in tasks if not store.verify_drive(t["name"])]
    S1.log(f"{len(tasks) - len(pending)} shards verified, {len(pending)} to compute")
    if not pending:
        return True
    pool = A._pool(n_workers)
    t0, k = time.time(), 0
    try:
        args = [("stage4b:shard", t, store.local_dir, store.drive_dir) for t in pending]
        for meta in pool.imap_unordered(S1._call_worker, args):
            store.commit(meta["name"]); k += 1
            if k in (n_workers, 10) or k % 25 == 0 or k == len(pending):
                el = (time.time() - t0) / 60
                S1.log(f"{k}/{len(pending)} subjects | {el:.1f} min | ETA {el * (len(pending) - k) / k:.1f} min")
    finally:
        pool.terminate(); pool.join()
    return k == len(pending)


def _paired(a, b, on):
    """Mean difference in rejection (a - b) on matched tests, subject-cluster bootstrap CI, discordant counts."""
    m = a.merge(b, on=on, suffixes=("_a", "_b"))
    if not len(m):
        return None
    x, y = m.p_a <= .05, m.p_b <= .05
    d, lo, hi = S4.cluster_rate(m.subject, x.astype(float) - y.astype(float))
    return dict(pairs=len(m), rate_a=float(x.mean()), rate_b=float(y.mean()), diff=d, lo=lo, hi=hi,
                only_a=int((x & ~y).sum()), only_b=int((~x & y).sum()))


def finalize():
    p = paths(); tasks = make_tasks()
    store = S1.ShardStore(p["ckpt"], p["shards"])
    got = [store.read(t["name"]) for t in tasks if store.verify_drive(t["name"])]
    df = pd.concat(got, ignore_index=True)
    df.to_parquet(f"{p['ckpt']}/replicates_stage4b.parquet", index=False)

    rows = []
    for (a, k), g in df.groupby(["analysis", "kernel"]):
        for m in PRIMARY:
            r, lo, hi = S4.cluster_rate(g.subject, g[f"p_{m}"] <= .05)
            rows.append(dict(analysis=a, montage="posterior8", kernel=k, method=m, rej=r, lo=lo, hi=hi, tests=len(g)))
    s4 = pd.read_csv(f"{p['ck4']}/summary_stage4_rates.csv")
    s4 = s4[(s4.hp == "hp1") & (s4.rate.astype(str) == "40") & s4.analysis.isin(TESTS) & s4.montage.isin([8, 19, 64])]
    for x in s4.itertuples():
        rows.append(dict(analysis=x.analysis, montage={8: "roi8", 19: "19ch", 64: "64ch"}[x.montage], kernel=x.kernel,
                         method=x.method, rej=x.rej, lo=x.lo, hi=x.hi, tests=x.tests))
    out = pd.DataFrame(rows)
    out.to_csv(f"{p['ckpt']}/summary_posterior.csv", index=False)

    rep = pd.read_parquet(f"{p['ck4']}/replicates_stage4.parquet")
    rep["rate"] = rep.rate.astype(str)
    diffs = []
    for k in KERNELS:
        for m in PRIMARY:
            post = df[(df.analysis == "B") & (df.kernel == k)][["subject", f"p_{m}"]].rename(columns={f"p_{m}": "p"})
            for mont, lab in ((8, "roi8"), (19, "19ch")):
                ref = rep[(rep.analysis == "B") & (rep.montage == mont) & (rep.hp == "hp1") & (rep.rate == "40") & (rep.kernel == k)]
                r = _paired(post, ref[["subject", f"p_{m}"]].rename(columns={f"p_{m}": "p"}), ["subject"])
                if r:
                    diffs.append(dict(comparison=f"posterior8 - {lab}", kernel=k, method=m, **r))
    bridge = []
    base = rep[(rep.montage == 19) & (rep.hp == "hp1") & rep.analysis.isin(["B", "A1_sm", "A2_ec", "A2_eo"])]
    for rate in ("160bl", "160"):
        for k in KERNELS:
            for a in ("B", "A1_sm", "A2_ec", "A2_eo"):
                sel = lambda rt: base[(base.rate == rt) & (base.kernel == k) & (base.analysis == a)][["subject", "rep", "p_ssn"]].rename(columns={"p_ssn": "p"})
                r = _paired(sel("40"), sel(rate), ["subject", "rep"])
                if r:
                    bridge.append(dict(against=rate, analysis=a, kernel=k, **r))
    pd.DataFrame(diffs).to_csv(f"{p['ckpt']}/summary_posterior_paired.csv", index=False)
    pd.DataFrame(bridge).to_csv(f"{p['ckpt']}/summary_bridge_paired_ci.csv", index=False)

    short = [MLAB[m] for m in PRIMARY]
    L = []; a = L.append
    ks = lambda k: "G" if k == "gaussian" else "E q1.0"
    a("# Stage 4b report: posterior-only blink-control check\n")
    a(f"Generated {S1.now()} | channels {', '.join(POST8)} | 40 Hz, 25 s, 1 Hz high-pass | B=499 | rejection at .05 "
      "[95% subject bootstrap]")
    a(f"Shards {len(got)}/{len(tasks)}" + (" **(PARTIAL)**" if len(got) < len(tasks) else "") + f"; rows {len(df):,}")
    titles = dict(B="Eyes open vs closed (detection rate)", A2_ec="Split rest, eyes closed (null check)",
                  A2_eo="Split rest, eyes open (null check)")
    for an in TESTS:
        a(f"\n## {titles[an]}")
        body = []
        for k in KERNELS:
            for mont in ("posterior8", "roi8", "19ch", "64ch"):
                g = out[(out.analysis == an) & (out.kernel == k) & (out.montage == mont)].set_index("method")
                if len(g):
                    body.append([mont, ks(k)] + [f"{g.rej[m]:.3f} [{g.lo[m]:.2f},{g.hi[m]:.2f}]" for m in PRIMARY])
        a(A._md(body, ["montage", "k"] + short))
    a("\n## Paired per-subject difference in eyes-open/closed detection")
    a(A._md([[x["comparison"], ks(x["kernel"]), MLAB[x["method"]], f"{x['diff']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]",
              x["only_a"], x["only_b"], x["pairs"]] for x in diffs],
            ["comparison", "k", "method", "difference", "only posterior", "only reference", "subjects"]))
    a("\n## tr_floor on posterior channels (split rest, eyes closed)")
    d = df[df.analysis == "A2_ec"]
    a(A._md([[ks(k), len(g), int((g.pred_tr_floor <= .06).sum()), int(((g.pred_tr_floor > .06) & (g.pred_tr_floor <= .10)).sum()),
              int((g.pred_tr_floor > .10).sum()), f"{g.pred_tr_floor.median():.3f}"] for k, g in d.groupby("kernel")],
            ["k", "subjects", "safe <=.06", "caution", "unsafe >.10", "median"]))
    a("\n## 40 Hz minus 160 Hz, 2S-SS-SN on identical segments (19 channels)")
    a(A._md([[x["against"], x["analysis"], ks(x["kernel"]), x["pairs"], f"{x['rate_a']:.3f}", f"{x['rate_b']:.3f}",
              f"{x['diff']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]", x["only_a"], x["only_b"]] for x in bridge],
            ["40 Hz vs", "analysis", "k", "pairs", "40 Hz", "other", "difference [95% CI]", "only 40", "only other"]))
    a("\nReading note: similar posterior detection argues that eyes-open/closed results do not depend on frontal electrodes. "
      "It does not rule out ocular activity spread through the recording reference, and posterior channels also carry the "
      "strongest alpha. A drop could reflect fewer informative channels as much as blinks.")
    f = f"{p['reports']}/send_to_claude_4b_posterior.md"
    open(f, "w").write("\n".join(L))
    S1.log(f"report: {f}")
    return f


# ======================================================================================
# repository bundle
# ======================================================================================
README = """# Dependence-aware two-sample testing with kernel MMD / energy distance: Stage 3-4 bundle

## Contents
- `src/`          all Python modules (Stages 3-4 import the Stage 1-2 modules, so those are included)
- `oracles/`      self-normalised pivot distribution used by 2S-SS-SN
- `checkpoints/`  summary CSV / JSON files and shard manifests (no replicate-level parquet)
- `reports/`      auto-generated reports and pre-registration files
- `figures/`      300 DPI PNG and vector PDF
- `MANIFEST_sha256.csv`, `requirements.txt`

## Run order
stage3a (size) -> stage3b (power, EEG 25 s) -> stage3c (runtime) -> stage4 (EEGBCI) -> stage4b (posterior check).
Set `MMD_ROOT` to this folder. Master seed 20261220; stage_id 30, 31, 32, 40. Replicate files are not shipped: rerunning a
stage regenerates them from the seeds.

## Data
PhysioNet EEG Motor Movement/Imagery Dataset (eegmmidb 1.0.0) is not redistributed here; `stage4.download()` fetches it.
"""


def package(out_name="stage3_stage4_repo_bundle.zip"):
    r = S1.ROOT
    pats = ["src/*.py", "oracles/sn_pivot_cdf.npz", "reports/stage_3/*.md", "reports/stage_3/*.json",
            "reports/stage_4/*.md", "reports/stage_4/*.json", "*.ipynb", "notebooks/*.ipynb"]
    for st in ("3a", "3b", "3c", "4", "4b"):
        pats += [f"checkpoints/stage_{st}/{x}" for x in ("*.csv", "manifest_*.json", "benchmark_*.json", "environment_*.json")]
    for st in ("3a", "3b", "3c", "4"):
        pats += [f"figures/stage_{st}/*.png", f"figures/stage_{st}/*.pdf"]
    files = sorted({f for x in pats for f in glob.glob(f"{r}/{x}") if os.path.isfile(f)})
    rel = [os.path.relpath(f, r) for f in files]
    want = [f"src/{m}.py" for m in ("core_mmd_energy", "dgps", "block_selection", "calibration_methods", "stage1_pipeline",
                                    "stage2a", "stage2b", "gate2b", "stage3a", "stage3b", "stage3c", "stage4", "stage4b")]
    want += [f"reports/stage_3/send_to_claude_3{x}.md" for x in "abc"]
    want += ["reports/stage_4/send_to_claude_4.md", "reports/stage_4/send_to_claude_4b_posterior.md", "oracles/sn_pivot_cdf.npz"]
    want += [f"figures/stage_{st}" for st in ("3a", "3b", "3c", "4")]
    missing = [w for w in want if not any(x == w or x.startswith(w + "/") for x in rel)]
    from importlib.metadata import version, PackageNotFoundError
    req = []
    for pkg in ("numpy", "scipy", "pandas", "matplotlib", "pyarrow", "mne", "threadpoolctl"):
        try:
            req.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            req.append(pkg)
    tmp = f"/tmp/{out_name}"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f, x in zip(files, rel):
            z.write(f, x)
        z.writestr("README.md", README)
        z.writestr("requirements.txt", "\n".join(req) + "\n")
        z.writestr("MANIFEST_sha256.csv", "path,bytes,sha256\n" + "".join(f"{x},{os.path.getsize(f)},{S1.sha256_file(f)}\n"
                                                                       for f, x in zip(files, rel)))
    out = f"{r}/{out_name}"
    shutil.copy(tmp, out)
    S1.log(f"bundle: {out} | {len(files)} files | {os.path.getsize(out) / 1e6:.1f} MB")
    if not any(x.endswith(".ipynb") for x in rel):
        S1.log("no notebooks found under the project folder: copy your .ipynb files into <project>/notebooks/ and rerun this cell")
    S1.log("MISSING expected items: " + ", ".join(missing) if missing else "all expected items are in the bundle")
    return out
