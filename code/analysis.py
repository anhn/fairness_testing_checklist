"""Recompute the summary numbers reported in the paper from the stored per-case results.

Usage:  python analysis.py [results_dir]
results_dir defaults to ../results/experiments (the stored results); point it to
../results/rerun after run_all.sh to check a reproduction.

Prints, and writes to <results_dir>/../paper_numbers.json:
  - RQ2 flip rates per item over ten splits, for all 40 systems and for decided systems,
    with 95% cluster-bootstrap intervals over datasets (Figure 4, RQ2 text)
  - bootstrap noise, negative controls, and both without the collapsed German MLP
  - intersectional permutation results (item 5)
  - synthetic test data fitted on the training split, all vs decided systems (item 6)
  - levelling down with a minimum change of 1.96 standard errors (item 7)
  - uniform inputs, all vs decided systems (item 8)
  - the audit table of 60 studies (RQ3) from the coding sheet
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "experiments")
REV = os.path.join(BASE, "review_runs")
FIRST = os.path.join(BASE, "first_run")
TAU = 0.10
rng = np.random.default_rng(0)


def load(prefix):
    return pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""])
                      for f in sorted(glob.glob(os.path.join(REV, prefix + "_*.csv")))], ignore_index=True)


def cluster_ci(vals, groups, B=2000):
    vals = np.asarray(vals, float); groups = np.asarray(groups)
    g = {k: vals[groups == k] for k in np.unique(groups)}; keys = list(g)
    bs = [np.concatenate([g[k] for k in rng.choice(keys, len(keys))]).mean() for _ in range(B)]
    return [round(float(vals.mean()), 3), *[round(float(x), 3) for x in np.quantile(bs, [.025, .975])]]


out = {}
# ---------------- RQ2: ten splits (items 1, 2, 4, 5)
r1 = load("r1")
single = r1[r1.inter_gap5.isna()].copy(); single["sys"] = single.setting + "/" + single.sut
d0 = single[single.seed == 0].copy(); d0["v"] = d0.eod.abs() > TAU
maj = d0.groupby("sys").v.mean(); decided = set(maj[(maj == 0) | (maj == 1)].index)
d0["decided"] = d0.sys.isin(decided)
out["systems"] = int(d0.sys.nunique()); out["decided_systems"] = len(decided)
alts = {"item1 favourable (TNRD)": d0.tnrd.abs() > TAU, "item2 SPD": d0.spd.abs() > TAU, "item2 AOD": d0.aod.abs() > TAU,
        "item2 DI four-fifths": d0.di < 0.8, "item2 tau 0.05": d0.eod.abs() > .05, "item2 tau 0.20": d0.eod.abs() > .20}
rates = {}
for k, v in alts.items():
    f = (v != d0.v).astype(float)
    rates[k] = {"all": cluster_ci(f, d0.dataset), "decided": cluster_ci(f[d0.decided], d0.dataset[d0.decided])}
sd = single[single.seed > 0].merge(d0[["sys", "split", "attr", "v"]], on=["sys", "split", "attr"])
sd["flip"] = ((sd.eod.abs() > TAU) != sd.v).astype(float); sd["decided"] = sd.sys.isin(decided)
gm = (sd.dataset == "german") & (sd.sut == "MLP")
rates["item4 seed (RF, XGB, MLP)"] = {"all": cluster_ci(sd.flip, sd.dataset), "decided": cluster_ci(sd.flip[sd.decided], sd.dataset[sd.decided]),
                                      "without German MLP": round(float(sd.flip[~gm].mean()), 3)}
mlp = sd.sut == "MLP"
rates["item4 seed (MLP)"] = {"all": cluster_ci(sd.flip[mlp], sd.dataset[mlp]), "without German MLP": round(float(sd.flip[mlp & ~gm].mean()), 3)}
it = r1[r1.inter_gap5.notna()].copy()
anyf = d0.groupby(["dataset", "sut", "split"]).v.any().rename("vany").reset_index()
it = it.merge(anyf, on=["dataset", "sut", "split"]); it["flip"] = ((it.inter_gap5 > TAU) != it.vany).astype(float)
st = it.groupby(["dataset", "sut"]).vany.mean(); idec = set(st[(st == 0) | (st == 1)].index)
it["decided"] = [(a, b) in idec for a, b in zip(it.dataset, it.sut)]
rates["item5 intersectional"] = {"all": cluster_ci(it.flip, it.dataset), "decided": round(float(it.flip[it.decided].mean()), 3),
                                 "decided_systems": len(idec), "min30_all": round(float(((it.inter_gap30 > TAU) != it.vany).mean()), 3)}
out["item5_permutation"] = {"null_q95_median": round(float(it.perm_q95.median()), 3),
                            "share_null_q95_above_tau": round(float((it.perm_q95 > TAU).mean()), 3),
                            "share_gaps_above_tau_significant": round(float((it[it.inter_gap5 > TAU].perm_p < .05).mean()), 3)}
out["noise"] = {"all": cluster_ci(d0.noise_flip, d0.dataset), "decided": cluster_ci(d0.noise_flip[d0.decided], d0.dataset[d0.decided]),
                "split_vs_majority": round(float((d0.v != (d0.sys.map(maj) >= .5)).mean()), 3)}
# ---------------- negative controls
r2 = load("r2"); r2["v"] = r2.eod.abs() > TAU
b = r2[r2.variant == "default"][["dataset", "split", "sut", "attr", "v"]]
c = r2[r2.variant != "default"].merge(b, on=["dataset", "split", "sut", "attr"], suffixes=("", "_0")); c["flip"] = c.v != c.v_0
out["controls"] = c.groupby("variant").flip.mean().round(3).to_dict()
out["controls_without_German_MLP"] = c[~((c.dataset == "german") & (c.sut == "MLP"))].groupby("variant").flip.mean().round(3).to_dict()
# ---------------- item 6: synthetic test data fitted on the training split
r4 = load("r4")
real = d0[d0.split == 0][["setting", "sut", "v", "sys"]]
q = r4[r4.fit_on == "train split"].merge(real, on=["setting", "sut"]); q["flip"] = (q.eod.abs() > TAU) != q.v
q["decided"] = q.sys.isin(decided)
rates["item6 synthetic test (train-fit)"] = {g: {"all": cluster_ci(x.flip.astype(float), x.dataset),
                                                 "decided": round(float(x.flip[x.decided].mean()), 3),
                                                 "real failures that pass": round(float(x.flip[x.v].mean()), 3)}
                                             for g, x in q.groupby("generator")}
qa = r4.merge(real, on=["setting", "sut"]); qa["flip"] = (qa.eod.abs() > TAU) != qa.v   # both fits pooled
qual = qa.groupby(["dataset", "generator", "fit_on", "seed"]).agg(qual=("quality", "first"))
fl = qa.groupby(["dataset", "generator", "fit_on", "seed"]).flip.mean().rename("flip")
j = qual.join(fl, how="inner"); out["item6_quality_vs_flip_spearman"] = round(float(j.qual.corr(j.flip, method="spearman")), 2)
# ---------------- item 7: levelling down with a minimum change
r3 = load("r3")
base = r3[r3.method == "Unmitigated"][["dataset", "split", "sut", "tpr0", "tpr1", "eod"]]
mm = r3[r3.method != "Unmitigated"].merge(base, on=["dataset", "split", "sut"], suffixes=("", "_b"))
mm = mm[mm.eod.abs() < mm.eod_b.abs() - 1e-9].copy()
low0 = mm.tpr0_b < mm.tpr1_b
se = lambda p, n: np.sqrt(np.clip(p * (1 - p), 1e-4, None) * 2 / np.maximum(n, 1))
w_b, w_a, nw = np.where(low0, mm.tpr0_b, mm.tpr1_b), np.where(low0, mm.tpr0, mm.tpr1), np.where(low0, mm.npos0, mm.npos1)
b_b, b_a, nb = np.where(low0, mm.tpr1_b, mm.tpr0_b), np.where(low0, mm.tpr1, mm.tpr0), np.where(low0, mm.npos1, mm.npos0)
up, down = (w_a - w_b) > 1.96 * se(w_b, nw), (b_b - b_a) > 1.96 * se(b_b, nb)
kind = np.select([up & ~down, down & ~up, up & down], ["up only", "down only", "both"], "neither")
out["item7_levelling"] = {"runs": int((r3.method != "Unmitigated").sum()), "improvements": int(len(mm)),
                          **pd.Series(kind).value_counts().to_dict(),
                          "lower_better_off_share": round(float(down.mean()), 3),
                          "without_minimum_any_fall_share": round(float(((b_b - b_a) > 0).mean()), 3),
                          "threshold_optimiser": pd.Series(kind[mm.method.values == "Threshold"]).value_counts().to_dict()}
# ---------------- item 8: uniform inputs (first run, one split)
e3 = pd.read_csv(os.path.join(FIRST, "e3_individual.csv"))
real8 = e3[e3.inputs == "Real test"].groupby(["setting", "sut"]).cdr.mean().rename("cdr_real").reset_index()
uni = e3[e3.inputs == "Uniform (Themis)"].merge(real8, on=["setting", "sut"])
uni["flip"] = (uni.cdr > .05) != (uni.cdr_real > .05); uni["decided"] = (uni.setting + "/" + uni.sut).isin(decided)
rates["item8 uniform inputs"] = {"all": round(float(uni.flip.mean()), 3), "decided": round(float(uni.flip[uni.decided].mean()), 3)}
r5 = load("r5")
out["item8_gower_unrealistic_median"] = r5.groupby("inputs").unrealistic_gower.median().round(3).to_dict()
out["rates"] = rates
# ---------------- RQ3 audit table
lit = os.path.join(HERE, "..", "literature", "coding", "rq1_study_profile_60.csv")
p = pd.read_csv(lit, keep_default_na=False)
items = [f"i{k}" for k in range(1, 9)]
aud = {}
for k, i in enumerate(items, 1):
    v = p[i].astype(str).str.strip(); a = v[v.isin(["R", "P", "N"])]
    aud[f"item{k}"] = {"applicable": int(len(a)), "full": int((a == "R").sum()), "part": int((a == "P").sum()),
                       "not": int((a == "N").sum()), "pct_full": round(100 * float((a == "R").mean()))}
full = p.apply(lambda r: sum(str(r[i]).strip() == "R" for i in items), axis=1)
out["audit"] = {"studies": int(len(p)), "items": aud, "median_full": float(full.median()),
                "range": [int(full.min()), int(full.max())], "three_or_fewer": int((full <= 3).sum()),
                "four": int((full == 4).sum()), "five_or_six": int((full >= 5).sum())}
print(json.dumps(out, indent=1))
with open(os.path.join(BASE, "..", "paper_numbers.json"), "w") as f:
    json.dump(out, f, indent=1)
