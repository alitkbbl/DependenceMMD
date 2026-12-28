"""
Two-stage (tr_floor pre-test) audit from saved outputs only. No simulation, no project imports.
Rules: tr_floor <= tau -> Perm, else fallback (DWB-ad / 2S-SS-SN / RCBB-ad). Primary tau = 0.06, nominal alpha = 0.05.
"""
import os, re, sys, json, shutil, zipfile, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
ROOT = os.environ.get("MMD_ROOT", "/content/drive/MyDrive/MMD_Energy_Research")
OUT = os.environ.get("TWOSTAGE_OUT", "/content/twostage_audit")
os.makedirs(OUT, exist_ok=True)

TAU, TAUS, ALPHA, BAND = 0.06, (0.055, 0.06, 0.075, 0.10), 0.05, (0.025, 0.075)
CORE = ("gaussian", "energy_q1.0")
RULES = {"2Stage-DWB": "p_dwb_ad", "2Stage-SN": "p_ssn", "2Stage-RCBB": "p_rcbb_ad"}
ALWAYS = {"Perm": "p_perm", "DWB-ad": "p_dwb_ad", "RCBB-ad": "p_rcbb_ad", "2S-SS-SN": "p_ssn"}
NEED_P = list(ALWAYS.values())
REP = []                                   # report lines
say = REP.append


def md(df, floats=3):
    f = lambda v: "-" if isinstance(v, float) and not np.isfinite(v) else (f"{v:.{floats}f}" if isinstance(v, float) else str(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(f(v) for v in row) + " |" for row in df.astype(object).values.tolist())


# ---------------------------------------------------------------- 1. schema check
def read(stage, name, key_cols, pred_names):
    path = f"{ROOT}/checkpoints/{stage}/{name}"
    if not os.path.exists(path):
        print(f"[schema] {stage}: MISSING FILE {path}")
        return None, f"{stage}: file not found ({name})"
    df = pd.read_parquet(path)
    pred = next((c for c in pred_names if c in df.columns), None)
    missing = [c for c in key_cols + NEED_P if c not in df.columns] + ([] if pred else [f"one of {pred_names}"])
    if missing:
        print(f"[schema] {stage}: MISSING COLUMNS {missing}\n  present: {list(df.columns)}")
        return None, f"{stage}: missing columns {missing}"
    df = df.rename(columns={pred: "pred"})
    dup = int(df.duplicated(key_cols).sum())
    print(f"[schema] {stage}: OK  rows={len(df):,}  tr_floor column='{pred}'  duplicate keys={dup}")
    if dup:
        return None, f"{stage}: {dup} duplicate keys, so rows cannot be trusted to be one replicate each"
    return df, f"{stage}: OK, {len(df):,} rows, tr_floor column `{pred}`, one row per replicate, no duplicate keys"


say("# Two-stage pre-test audit (send_to_claude_twostage.md)\n")
say(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} | tau = {TAU} (primary) | alpha = {ALPHA} | band [0.025, 0.075]")
say("This analysis was specified after Stages 3-4 were run: report it as a post-hoc audit. tau = 0.06 is the previously "
    "locked 'safe' cut; the sweep is sensitivity, not tuning.\n")
a3, s3 = read("stage_3a", "replicates_stage3a.parquet", ["config_id", "rep_id", "kernel"], ["pred_tr_floor_05", "pred_tr_floor"])
b3, sb = read("stage_3b", "replicates_stage3b.parquet", ["phase", "cell", "rep_id", "kernel", "variant"], ["pred_tr_floor", "pred_tr_floor_05"])
s4, s4s = read("stage_4", "replicates_stage4.parquet", ["block", "subject", "analysis", "montage", "hp", "rate", "rep", "kernel"],
               ["pred_tr_floor", "pred_tr_floor_05"])
say("## 1. Schema and alignment\n- " + "\n- ".join([s3, sb, s4s]))
cfg_path = f"{ROOT}/checkpoints/stage_3a/configs_stage3a.csv"
if a3 is None or not os.path.exists(cfg_path):
    raise SystemExit("Stage 3A replicates or configs are unavailable: stop here and send me the schema lines above.")
cfg = pd.read_csv(cfg_path)


# ---------------------------------------------------------------- 2. Stage 3A null
d = a3[a3.kernel.isin(CORE)].copy()
bad = int(d[NEED_P + ["pred"]].isna().sum().sum())
if bad:
    raise SystemExit(f"{bad} missing values in p-value / tr_floor columns of Stage 3A core rows: send me this message.")
for n, c in ALWAYS.items():
    d[n] = d[c] <= ALPHA
keys = ["config_id", "kernel"]
base = d.groupby(keys)[list(ALWAYS)].mean()
R = d.groupby(keys).size()
meta = cfg.set_index("config_id")
unit_meta = lambda ix: meta.loc[ix.get_level_values("config_id")]

by_cell = []
for tau in TAUS:
    route = d.pred <= tau
    for rule, fb in RULES.items():
        fbn = {v: k for k, v in ALWAYS.items()}[fb]
        two = np.where(route, d["Perm"], d[fbn])
        diff = two.astype(float) - d[fbn].astype(float)
        g = pd.DataFrame(dict(config_id=d.config_id, kernel=d.kernel, two=two, diff=diff, route=route)).groupby(keys)
        t = pd.DataFrame(dict(frac_perm=g.route.mean(), size=g.two.mean(), delta=g["diff"].mean(),
                              se_delta=g["diff"].std() / np.sqrt(g.size())))
        r = d[route].groupby(keys)
        t["perm_size_when_routed"] = r["Perm"].mean()
        t["fallback_size_when_routed"] = r[fbn].mean()
        t["size_perm"], t["size_fallback"], t["R"] = base["Perm"], base[fbn], R
        t["tau"], t["rule"] = tau, rule
        by_cell.append(t.reset_index())
by_cell = pd.concat(by_cell, ignore_index=True)
for c in ("label", "block", "seen_in_stage1", "seen_in_stage2"):
    if c in meta.columns:
        by_cell[c] = meta.loc[by_cell.config_id, c].values
by_cell["borderline"] = by_cell.frac_perm.between(0.05, 0.95)
by_cell.to_csv(f"{OUT}/twostage_by_cell.csv", index=False)
border = by_cell[by_cell.borderline].sort_values(["tau", "rule", "delta"], ascending=[True, True, False])
border.to_csv(f"{OUT}/twostage_borderline_cells.csv", index=False)


def score(x, fam, method, tau, frac=np.nan):
    x = np.asarray(x, float)
    return dict(family=fam, method=method, tau=tau, units=len(x), in_band=int(((x >= BAND[0]) & (x <= BAND[1])).sum()),
                conservative=int((x < BAND[0]).sum()), severe=int((x > .10).sum()),
                rmse=float(np.sqrt(np.mean((x - ALPHA) ** 2))), max_size=float(x.max()), mean_frac_perm=frac)


fam_of = meta.block
units_fam = pd.Series(fam_of.loc[base.index.get_level_values("config_id")].values, index=base.index)
families = ["ALL"] + list(dict.fromkeys(cfg.block))
rows = []
for fam in families:
    sel = units_fam.index if fam == "ALL" else units_fam[units_fam == fam].index
    if not len(sel):
        continue
    for n in ALWAYS:
        rows.append(score(base.loc[sel, n], fam, n, np.nan))
    for tau in TAUS:
        for rule in RULES:
            t = by_cell[(by_cell.tau == tau) & (by_cell.rule == rule)].set_index(keys).loc[sel]
            rows.append(score(t["size"], fam, rule, tau, float(t.frac_perm.mean())))
card = pd.DataFrame(rows)
card.to_csv(f"{OUT}/twostage_scorecard.csv", index=False)

order = ["Perm", "DWB-ad", "2Stage-DWB", "RCBB-ad", "2Stage-RCBB", "2S-SS-SN", "2Stage-SN"]
primary = card[card.tau.isna() | (card.tau == TAU)].copy()
primary["method"] = pd.Categorical(primary.method, order, ordered=True)
cols = ["method", "units", "in_band", "conservative", "severe", "rmse", "max_size", "mean_frac_perm"]
say(f"\n## 2. Stage 3A null scorecard (core units: {len(base)}; replicates per unit {int(R.min())}-{int(R.max())})")
al = primary[primary.family == "ALL"].sort_values("method")
say(md(al[cols], 4))
expected = {"Perm": 27, "DWB-ad": 131, "RCBB-ad": 141, "2S-SS-SN": 194}
got = dict(zip(al.method.astype(str), al.in_band))
say("Check against the published Stage 3A in-band counts: " + ("all four match." if all(got[k] == v for k, v in expected.items())
    else f"**MISMATCH** expected {expected}, got {{{', '.join(f'{k}: {got[k]}' for k in expected)}}}."))
say("\n### By DGP family")
for fam in families[1:]:
    t = primary[primary.family == fam].sort_values("method")
    if len(t):
        say(f"\n**{fam}**\n" + md(t[["method", "units", "in_band", "conservative", "severe", "rmse", "max_size"]]))
say("\n### Fraction of replicates routed to Perm (tau = 0.06; rows are the same for all three rules)")
one = by_cell[(by_cell.tau == TAU) & (by_cell.rule == "2Stage-SN")]
rt = one.groupby("block").frac_perm.agg(units="size", mean="mean", min="min", max="max").reset_index()
rt["borderline_units"] = one.groupby("block").borderline.sum().values
rt["always_perm_(>95%)"] = one.groupby("block").frac_perm.apply(lambda s: int((s > .95).sum())).values
say(md(rt))


def distortion(t):
    fb_in, two_in = t.size_fallback.between(*BAND), t["size"].between(*BAND)
    return dict(units=len(t), mean_delta=t.delta.mean(), max_delta=t.delta.max(), min_delta=t.delta.min(),
                inflated_over_1pt=int(((t.delta > .01) & (t.delta > 2 * t.se_delta)).sum()),
                deflated_over_1pt=int(((t.delta < -.01) & (-t.delta > 2 * t.se_delta)).sum()),
                left_band=int((fb_in & ~two_in).sum()), entered_band=int((~fb_in & two_in).sum()),
                max_two_stage_size=t["size"].max())


say("\n## 3. Switching regime: units with 5%-95% of replicates routed to Perm")
say("delta = size(two-stage) - size(always fallback), paired on the same replicates. 'over 1pt' also requires |delta| > 2 SE.")
dist = pd.DataFrame([dict(rule=r, **distortion(t)) for r, t in border[border.tau == TAU].groupby("rule")])
say(md(dist, 4) if len(dist) else "_no unit falls in the switching regime_")
say("\nUnits outside the switching regime (for comparison):")
rest = by_cell[(by_cell.tau == TAU) & ~by_cell.borderline]
say(md(pd.DataFrame([dict(rule=r, **distortion(t)) for r, t in rest.groupby("rule")]), 4))
say("\n### Worst inflation cells (tau = 0.06, ten largest delta per rule, switching regime)")
say("'routed' columns are sizes computed only on the replicates sent to Perm: the direct view of the selection effect.")
for rule, t in border[border.tau == TAU].groupby("rule"):
    t = t.nlargest(10, "delta")[["label", "kernel", "frac_perm", "size_fallback", "size", "delta", "se_delta",
                                 "perm_size_when_routed", "fallback_size_when_routed"]]
    say(f"\n**{rule}**\n" + md(t))

say("\n## 4. Threshold sensitivity (all core units)")
sw = card[(card.family == "ALL") & card.tau.notna()].copy()
extra = pd.DataFrame([dict(tau=tau, method=r, switching_units=int(t.borderline.sum()),
                           max_delta=t.delta.max(), worst_two_stage_size=t["size"].max())
                      for (tau, r), t in by_cell.groupby(["tau", "rule"])])
sw = sw.merge(extra, on=["tau", "method"])
say(md(sw[["method", "tau", "in_band", "conservative", "severe", "rmse", "max_size", "mean_frac_perm", "switching_units", "max_delta"]], 4))
if "seen_in_stage1" in by_cell:
    say("\n### tr_floor was developed in Stage 1: split by whether the config was used there (tau = 0.06)")
    t = by_cell[by_cell.tau == TAU]
    say(md(pd.DataFrame([dict(group=g, rule=r, units=len(x), in_band=int(x["size"].between(*BAND).sum()),
                              fallback_in_band=int(x.size_fallback.between(*BAND).sum()), severe=int((x["size"] > .10).sum()),
                              max_delta=x.delta.max()) for (g, r), x in t.groupby(["seen_in_stage1", "rule"])])))


# ---------------------------------------------------------------- 3. Stage 3B power
say("\n## 5. Stage 3B: two-stage raw power at nominal 0.05")
if b3 is None:
    say("_not evaluated: " + sb + "_")
else:
    q = b3[b3.phase.isin(["null", "power"]) & (b3.variant == "base") & b3.kernel.isin(CORE)].copy()
    for n, c in ALWAYS.items():
        q[n] = q[c] <= ALPHA
    for rule, c in RULES.items():
        q[rule] = np.where(q.pred <= TAU, q["Perm"], q[c] <= ALPHA)
    q["routed"] = q.pred <= TAU
    m = q.groupby(["phase", "cell", "kernel"])[list(ALWAYS) + list(RULES) + ["routed"]].mean().reset_index()
    null = m[m.phase == "null"].copy()
    null["base"] = null.cell.str.extract(r"null_c(\d+)").astype(int)
    pw = m[m.phase == "power"].copy()
    parts = pw.cell.str.extract(r"c(\d+)_(loc|scale|xcorr)(iqr)?_([\d.]+)$")
    pw["base"], pw["alt"], pw["effect"] = parts[0].astype(int), parts[1] + parts[2].map({"iqr": "-iqr"}).fillna(""), parts[3].astype(float)
    pw = pw.merge(null[["base", "kernel"] + list(ALWAYS) + list(RULES)], on=["base", "kernel"], suffixes=("", "_null"), how="left")
    pw["label"] = meta.loc[pw.base, "label"].values
    pw.to_csv(f"{OUT}/twostage_power_cells.csv", index=False)
    say("Matched-null size of each procedure (power is only usable where this is in band):")
    n2 = null.assign(label=meta.loc[null.base, "label"].values)
    say(md(n2[["label", "kernel", "routed", "Perm", "DWB-ad", "2Stage-DWB", "2S-SS-SN", "2Stage-SN", "RCBB-ad", "2Stage-RCBB"]]))
    act = pw[pw.routed >= .05]
    say(f"\nPower cells where the pre-test routes at least 5% to Perm: {len(act)} of {len(pw)}. Elsewhere two-stage equals the fallback.")
    summ = []
    for rule, fb in (("2Stage-SN", "2S-SS-SN"), ("2Stage-DWB", "DWB-ad"), ("2Stage-RCBB", "RCBB-ad")):
        for lab, sub in (("two-stage null in band", act[act[rule + "_null"].between(*BAND)]),
                         ("two-stage null out of band", act[~act[rule + "_null"].between(*BAND)])):
            if len(sub):
                g = sub[rule] - sub[fb]
                summ.append(dict(rule=rule, cells_group=lab, cells=len(sub), mean_power_fallback=sub[fb].mean(),
                                 mean_power_two_stage=sub[rule].mean(), mean_gain=g.mean(), min_gain=g.min(), max_gain=g.max()))
    say(md(pd.DataFrame(summ)) if summ else "_no routed power cells_")
    if len(act):
        say("\n2Stage-SN against always 2S-SS-SN, routed cells:")
        say(md(act.sort_values(["base", "alt", "effect", "kernel"])[["label", "alt", "effect", "kernel", "routed", "2S-SS-SN",
                                                                  "2Stage-SN", "Perm", "2Stage-SN_null"]]))


# ---------------------------------------------------------------- 4. Stage 4 EEG
say("\n## 6. Stage 4 EEG: rejection rates, [95% subject bootstrap]")
if s4 is None:
    say("_not evaluated: " + s4s + "_")
else:
    e = s4[s4.p_perm.notna() & s4.pred.notna()].copy()          # the 160 Hz bridge has no Perm, so it cannot be routed
    e["rate"] = e.rate.astype(str)
    for n, c in ALWAYS.items():
        e[n] = e[c] <= ALPHA
    for rule, c in RULES.items():
        e[rule] = np.where(e.pred <= TAU, e["Perm"], e[c] <= ALPHA)
    rng = np.random.default_rng(40)

    def ci(g, col):
        t = g.groupby("subject")[col].agg(["sum", "size"]).to_numpy(float)
        ix = rng.integers(0, len(t), (2000, len(t)))
        b = t[ix, 0].sum(1) / t[ix, 1].sum(1)
        return t[:, 0].sum() / t[:, 1].sum(), np.quantile(b, .025), np.quantile(b, .975)

    rows = []
    for key, g in e.groupby(["analysis", "montage", "hp", "rate", "kernel"]):
        frac = float((g.pred <= TAU).mean())
        for n in order:
            r, lo, hi = ci(g, n)
            rows.append(dict(zip(["analysis", "montage", "hp", "rate", "kernel"], key), method=n, rej=r, lo=lo, hi=hi,
                             frac_perm=frac, tests=len(g), subjects=g.subject.nunique()))
    eg = pd.DataFrame(rows)
    eg.to_csv(f"{OUT}/twostage_eeg.csv", index=False)
    names = dict(A1_sm="smoothed surrogate null", A1_pt="phase-randomised control (conservative by construction)",
                 A2_ec="split rest, eyes closed", A2_eo="split rest, eyes open", B="eyes open vs closed (detection)",
                 C_sm="4 s surrogate null", C_real="4 s T1 vs T2")
    for an, title in names.items():
        t = eg[eg.analysis == an]
        if not len(t):
            continue
        t = t.assign(cell=[f"{x.rej:.3f} [{x.lo:.2f},{x.hi:.2f}]" for x in t.itertuples()])
        w = t.pivot_table(index=["montage", "hp", "rate", "kernel", "frac_perm", "tests"], columns="method", values="cell",
                          aggfunc="first").reindex(columns=order).reset_index()
        say(f"\n**{title}**\n" + md(w))


# ---------------------------------------------------------------- 5. figure
col = {"2Stage-DWB": "#1b9e77", "2Stage-SN": "#000000", "2Stage-RCBB": "#7570b3", "Perm": "#d62728",
       "DWB-ad": "#8fd0bc", "RCBB-ad": "#bcb8da", "2S-SS-SN": "#999999"}
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
t = by_cell[by_cell.tau == TAU]
a = ax[0, 0]
a.axvspan(.05, .95, color="orange", alpha=.10)
for rule, mk in zip(RULES, ("o", "x", "+")):
    x = t[t.rule == rule]
    a.scatter(x.frac_perm, x.delta, s=42 if mk == "o" else 26, marker=mk, alpha=.8, label=rule,
              facecolors="none" if mk == "o" else col[rule], edgecolors=col[rule] if mk == "o" else None)
a.axhline(0, color="k", lw=.7)
a.set_xlabel("fraction of replicates routed to Perm"); a.set_ylabel("size(two-stage) - size(fallback)")
a.set_title("(a) Pre-test distortion per unit (shaded: switching regime)"); a.legend(fontsize=8)
a = ax[0, 1]
a.axhspan(*BAND, color="green", alpha=.12)
jit = np.random.default_rng(0)
for i, n in enumerate(order):
    y = base[n].to_numpy() if n in ALWAYS else t[t.rule == n]["size"].to_numpy()
    a.scatter(i + jit.uniform(-.22, .22, len(y)), y, s=7, alpha=.5, color=col[n])
a.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: np.square(v)))
a.set_yticks([0, .025, .075, .2, .4, .6, .8, 1]); a.set_ylim(0, 1)
a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=30, fontsize=8)
a.set_ylabel("size at 0.05 (sqrt scale)"); a.set_title("(b) Size across core units (band shaded)")
a = ax[1, 0]
for rule, fb in (("2Stage-DWB", "DWB-ad"), ("2Stage-SN", "2S-SS-SN"), ("2Stage-RCBB", "RCBB-ad")):
    x = sw[sw.method == rule].sort_values("tau")
    a.plot(x.tau, x.in_band / x.units, marker="o", color=col[rule], label=rule)
    a.axhline(card[(card.family == "ALL") & (card.method == fb)].in_band.iloc[0] / len(base), color=col[rule], ls=":", lw=1)
a.set_xlabel("threshold tau"); a.set_ylabel("share of units in band"); a.set_ylim(0, 1)
a.set_title("(c) Threshold sensitivity (dotted: always-fallback)"); a.legend(fontsize=8)
a = ax[1, 1]
o = t[t.rule == "2Stage-SN"].groupby("block").frac_perm.mean().reindex([f for f in families[1:]])
a.barh(range(len(o)), o.values, color="#6baed6")
a.set_yticks(range(len(o))); a.set_yticklabels(o.index, fontsize=8); a.invert_yaxis(); a.set_xlim(0, 1)
a.set_xlabel("mean fraction routed to Perm"); a.set_title("(d) Routing by DGP family (tau = 0.06)")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_twostage_pretest_audit.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

say("\n## 7. Scope\nThe two-stage rule reuses one data set for the pre-test and the test; these tables measure the effect "
    "empirically on the simulated processes and give no theoretical guarantee. Power figures are raw rejection rates, not "
    "size-adjusted.\n\nFiles: twostage_scorecard.csv, twostage_by_cell.csv, twostage_borderline_cells.csv, "
    "twostage_power_cells.csv, twostage_eeg.csv, fig_twostage_pretest_audit.pdf/.png")
open(f"{OUT}/send_to_claude_twostage.md", "w").write("\n".join(REP))

zpath = os.path.join(os.path.dirname(OUT) or ".", "twostage_audit_bundle.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)):
        z.write(os.path.join(OUT, f), f)
os.makedirs(f"{ROOT}/reports/twostage", exist_ok=True)
shutil.copy(zpath, f"{ROOT}/reports/twostage/twostage_audit_bundle.zip")
print(f"done: {zpath} (copy saved in {ROOT}/reports/twostage/)")
if IN_COLAB:
    from google.colab import files
    files.download(zpath)
