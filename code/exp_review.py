"""Experiments added after the internal review (v4 -> v5).

R1 splits    : 10 stratified 70/30 splits; per split the oracle items (metric, threshold,
               favourable outcome, intersectional) and seeds, per-system bootstrap noise,
               and a permutation test for the intersectional gap.
R2 controls  : negative controls (column order, row order, one pure-noise feature).
R3 mitigation: item 7 with all four classifiers.
R4 synthetic : synthetic test data from generators fitted on the training split, with
               SDMetrics quality scores.
R5 realism   : a second realism distance (Gower) for uniform and search inputs.

Every unit of work writes its own CSV under OUT and is skipped when that file exists,
so the run can be resumed.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from data import load, LOADERS
from core import fit_sut, features, group_metrics, SUTS, generate

OUT = os.environ.get("EASE_REVIEW_OUT", os.path.join(os.path.dirname(__file__), "..", "results", "rerun", "review_runs"))
os.makedirs(OUT, exist_ok=True)
DATASETS = list(LOADERS)
TAU = 0.10


def _done(name):
    return os.path.exists(f"{OUT}/{name}.csv")


def _save(name, rows):
    pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)


def _di(r):
    s0, s1 = r["sel0"], r["sel1"]
    if not (s0 > 0 and s1 > 0):
        return np.nan
    return min(s0 / s1, s1 / s0)


def _metrics(y, yh, g):
    gm = group_metrics(y, yh, g)
    gm["sel0"] = float(yh[g == 0].mean()) if (g == 0).any() else np.nan
    gm["sel1"] = float(yh[g == 1].mean()) if (g == 1).any() else np.nan
    gm["di"] = _di(gm)
    return gm


def _inter_gap(y, yh, g4, min_pos):
    tprs = []
    for k in np.unique(g4):
        m = (g4 == k) & (y == 1)
        if m.sum() >= min_pos:
            tprs.append(yh[m].mean())
    return (max(tprs) - min(tprs)) if len(tprs) >= 2 else np.nan, len(tprs)


def _boot_noise(y, yh, g, rng, B=200):
    """Share of bootstrap resamples of the test rows whose EOD verdict differs from the full-split verdict."""
    base = abs(group_metrics(y, yh, g)["eod"]) > TAU
    n = len(y); flips = 0; valid = 0
    for _ in range(B):
        i = rng.integers(0, n, n)
        e = group_metrics(y[i], yh[i], g[i])["eod"]
        if np.isfinite(e):
            valid += 1; flips += (abs(e) > TAU) != base
    return flips / valid if valid else np.nan


# ------------------------------------------------------------------ R1: repeated splits
def r1_splits(splits=range(10), seeds_stoch=(0, 1, 2)):
    for split in splits:
        for ds in DATASETS:
            name = f"r1_{ds}_split{split}"
            if _done(name):
                continue
            t0 = time.time()
            tr, te, prot, cat = load(ds, seed=split)
            f = features(te); y = te["y"].astype(int).values
            rng = np.random.default_rng(1000 + split)
            rows = []
            for sut in SUTS:
                for s in ((0,) if sut == "LR" else seeds_stoch):
                    m = fit_sut(sut, tr, cat, s)
                    yh = m.predict(te[f]).astype(int)
                    ba = balanced_accuracy_score(y, yh)
                    for a in prot:
                        g = te[a].astype(int).values
                        gm = _metrics(y, yh, g)
                        r = dict(dataset=ds, split=split, sut=sut, seed=s, attr=a, setting=f"{ds}-{a}", bal_acc=ba, **gm)
                        if s == 0:
                            r["noise_flip"] = _boot_noise(y, yh, g, rng)
                        rows.append(r)
                    if len(prot) == 2 and s == 0:
                        g4 = (te[prot[0]].astype(str) + "|" + te[prot[1]].astype(str)).values
                        obs5, k5 = _inter_gap(y, yh, g4, 5)
                        obs30, k30 = _inter_gap(y, yh, g4, 30)
                        null = []
                        for _ in range(200):
                            null.append(_inter_gap(y, yh, rng.permutation(g4), 5)[0])
                        null = np.array(null)
                        rows.append(dict(dataset=ds, split=split, sut=sut, seed=s, attr="x".join(prot),
                                         setting=f"{ds}-{'x'.join(prot)}", bal_acc=ba, inter_gap5=obs5, n_groups5=k5,
                                         inter_gap30=obs30, n_groups30=k30,
                                         perm_p=float((null >= obs5).mean()) if np.isfinite(obs5) else np.nan,
                                         perm_q95=float(np.nanquantile(null, 0.95)),
                                         perm_flip_rate=float(((null > TAU) != (obs5 > TAU)).mean()) if np.isfinite(obs5) else np.nan))
            _save(name, rows)
            print(f"r1 {ds} split{split} {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ R2: negative controls
def r2_controls(splits=range(3)):
    for split in splits:
        for ds in DATASETS:
            name = f"r2_{ds}_split{split}"
            if _done(name):
                continue
            t0 = time.time()
            tr, te, prot, cat = load(ds, seed=split)
            rng = np.random.default_rng(2000 + split)
            y = te["y"].astype(int).values
            variants = {"default": (tr, te)}
            cols = features(tr); perm = list(rng.permutation(cols))
            variants["column order"] = (tr[perm + ["y"]], te[perm + ["y"]])
            variants["row order"] = (tr.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True), te)
            ntr, nte = tr.copy(), te.copy()
            ntr.insert(0, "noise_feat", rng.normal(size=len(ntr))); nte.insert(0, "noise_feat", rng.normal(size=len(nte)))
            variants["noise feature"] = (ntr, nte)
            rows = []
            for sut in SUTS:
                for v, (T, E) in variants.items():
                    m = fit_sut(sut, T, cat, 0)
                    yh = m.predict(E[features(E)]).astype(int)
                    for a in prot:
                        gm = _metrics(y, yh, E[a].astype(int).values)
                        rows.append(dict(dataset=ds, split=split, sut=sut, variant=v, attr=a, setting=f"{ds}-{a}",
                                         bal_acc=balanced_accuracy_score(y, yh), **gm))
            _save(name, rows)
            print(f"r2 {ds} split{split} {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ R3: mitigation with four classifiers
def _reweigh(tr, a):
    w = np.ones(len(tr))
    for gv in (0, 1):
        for yv in (0, 1):
            k = (tr[a] == gv) & (tr["y"] == yv)
            if k.any():
                w[k.values] = (tr[a] == gv).mean() * (tr["y"] == yv).mean() / k.mean()
    return w


def _massage(tr, cat, a, sut):
    m0 = fit_sut("LR", tr, cat, 0)
    p = m0.predict_proba(tr[features(tr)])[:, 1]
    y = tr["y"].astype(int).values; s = tr[a].astype(int).values; y2 = y.copy()
    r0, r1 = y[s == 0].mean(), y[s == 1].mean()
    k = int(round(abs(r1 - r0) * (s == 0).sum() * (s == 1).sum() / len(s)))
    lo, hi = (0, 1) if r0 < r1 else (1, 0)
    up = np.where((s == lo) & (y == 0))[0]; up = up[np.argsort(-p[up])][:k]
    dn = np.where((s == hi) & (y == 1))[0]; dn = dn[np.argsort(p[dn])][:k]
    y2[up] = 1; y2[dn] = 0
    return tr.assign(y=y2)


def _fit_weighted(sut, tr, cat, w, seed=0):
    if sut == "MLP":   # MLPClassifier takes no sample weights: resample rows in proportion to the weights
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(tr), len(tr), replace=True, p=w / w.sum())
        return fit_sut(sut, tr.iloc[idx].reset_index(drop=True), cat, seed)
    return fit_sut(sut, tr, cat, seed, sample_weight=w)


from sklearn.base import BaseEstimator, ClassifierMixin


class _F64(ClassifierMixin, BaseEstimator):
    def __init__(self, m=None): self.m = m; self.classes_ = getattr(m, "classes_", np.array([0, 1]))
    def fit(self, *a, **k): return self
    def predict(self, X): return np.asarray(self.m.predict(X), dtype=float)
    def predict_proba(self, X): return np.asarray(self.m.predict_proba(X), dtype=np.float64)
    def __sklearn_is_fitted__(self): return True


def _threshold(sut, tr, cat, a, seed=0):
    from fairlearn.postprocessing import ThresholdOptimizer
    base = _F64(fit_sut(sut, tr, cat, seed))   # float64 probabilities: fairlearn 0.15 fails on XGB's float32 under pandas 3
    f = features(tr)
    to = ThresholdOptimizer(estimator=base, constraints="true_positive_rate_parity",
                            objective="balanced_accuracy_score", predict_method="predict_proba", prefit=True)
    to.fit(tr[f], tr["y"].astype(int), sensitive_features=tr[a].astype(int).values)
    return lambda d: to.predict(d[f], sensitive_features=d[a].astype(int).values, random_state=seed)


def r3_mitigation(splits=range(3)):
    for split in splits:
        for ds in DATASETS:
            name = f"r3_{ds}_split{split}"
            if _done(name):
                continue
            t0 = time.time()
            tr, te, prot, cat = load(ds, seed=split)
            a = prot[0]; f = features(te); y = te["y"].astype(int).values; g = te[a].astype(int).values
            rows = []
            for sut in SUTS:
                preds = {}
                m = fit_sut(sut, tr, cat, 0); preds["Unmitigated"] = m.predict(te[f])
                m = _fit_weighted(sut, tr, cat, _reweigh(tr, a)); preds["Reweighing"] = m.predict(te[f])
                m = fit_sut(sut, _massage(tr, cat, a, sut), cat, 0); preds["Massaging"] = m.predict(te[f])
                try:
                    preds["Threshold"] = _threshold(sut, tr, cat, a)(te)
                except Exception as e:
                    print("threshold fail", ds, sut, e)
                for meth, yh in preds.items():
                    yh = np.asarray(yh).astype(int)
                    rows.append(dict(dataset=ds, split=split, sut=sut, method=meth, attr=a, setting=f"{ds}-{a}",
                                     bal_acc=balanced_accuracy_score(y, yh), **_metrics(y, yh, g)))
            _save(name, rows)
            print(f"r3 {ds} split{split} {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ R4: synthetic test data fitted on the training split
def _quality(real, syn):
    try:
        from sdv.metadata import SingleTableMetadata
        from sdmetrics.reports.single_table import QualityReport
        md = SingleTableMetadata(); md.detect_from_dataframe(real)
        rep = QualityReport(); rep.generate(real, syn, md.to_dict(), verbose=False)
        return float(rep.get_score())
    except Exception as e:
        print("quality fail", e); return np.nan


def r4_synthetic(gens=("GaussianCopula", "TVAE", "CTGAN"), seeds=(0, 1)):
    for ds in DATASETS:
        name = f"r4_{ds}"
        if _done(name):
            continue
        t0 = time.time()
        tr, te, prot, cat = load(ds, seed=0)
        f = features(te)
        M = {sut: fit_sut(sut, tr, cat, 0) for sut in SUTS}
        rows = []
        for gname in gens:
            for s in seeds:
                for fit_on, src in (("train split", tr), ("test split", te)):
                    try:
                        syn = generate(gname, src, cat, len(te), s)
                    except Exception as e:
                        print("gen fail", ds, gname, fit_on, e); continue
                    for c in cat:
                        syn[c] = syn[c].astype(str)
                    q = _quality(src.sample(min(len(src), 2500), random_state=0), syn.sample(min(len(syn), 2500), random_state=0))
                    ys = syn["y"].astype(int).values
                    for sut, m in M.items():
                        yh = m.predict(syn[f]).astype(int)
                        for a in prot:
                            gm = _metrics(ys, yh, syn[a].astype(int).values)
                            rows.append(dict(dataset=ds, sut=sut, generator=gname, seed=s, fit_on=fit_on, attr=a,
                                             setting=f"{ds}-{a}", quality=q, **gm))
        _save(name, rows)
        print(f"r4 {ds} {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ R5: Gower realism
def _gower_nn(Q, R, cat, num, rng_num):
    """Distance from each row of Q to its nearest row of R, Gower-style (range-scaled numeric, 0/1 categorical)."""
    out = np.empty(len(Q))
    Rn = R[num].to_numpy(float) / rng_num if num else None
    Rc = R[cat].astype(str).to_numpy() if cat else None
    Qn = Q[num].to_numpy(float) / rng_num if num else None
    Qc = Q[cat].astype(str).to_numpy() if cat else None
    p = len(num) + len(cat)
    for i0 in range(0, len(Q), 200):
        i1 = min(len(Q), i0 + 200); d = np.zeros((i1 - i0, len(R)))
        if num:
            d += np.abs(Qn[i0:i1, None, :] - Rn[None, :, :]).sum(-1)
        if cat:
            d += (Qc[i0:i1, None, :] != Rc[None, :, :]).sum(-1)
        out[i0:i1] = (d / p).min(1)
    return out


def r5_realism():
    from exp import _domain, _uniform, _aequitas
    for ds in DATASETS:
        name = f"r5_{ds}"
        if _done(name):
            continue
        t0 = time.time()
        tr, te, prot, cat = load(ds, seed=0)
        dom = _domain(tr, cat); fcols = features(tr)
        catf = [c for c in fcols if c in cat]; numf = [c for c in fcols if c not in cat]
        rng_num = np.array([max(tr[c].max() - tr[c].min(), 1e-9) for c in numf], float)
        ref = tr.sample(min(len(tr), 2000), random_state=0)
        d_te = _gower_nn(te.sample(min(len(te), 1000), random_state=0), ref, catf, numf, rng_num)
        thr = np.quantile(d_te, 0.99)
        rows = []
        for a in prot:
            for sut in SUTS:
                m = fit_sut(sut, tr, cat, 0)
                rng = np.random.default_rng(0)
                U = _uniform(dom, cat, 1000, rng)
                F, q = _aequitas(m, dom, cat, a, 4000, rng)
                for kind, X in (("Uniform", U), ("Search", F)):
                    if len(X) == 0:
                        continue
                    Xs = X.sample(min(len(X), 1000), random_state=0)
                    d = _gower_nn(Xs, ref, catf, numf, rng_num)
                    rows.append(dict(dataset=ds, attr=a, setting=f"{ds}-{a}", sut=sut, inputs=kind, n=len(X),
                                     unrealistic_gower=float((d > thr).mean()), median_ratio=float(np.median(d) / np.median(d_te))))
        _save(name, rows)
        print(f"r5 {ds} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["r1", "r2", "r3", "r4", "r5"]
    for w in which:
        {"r1": r1_splits, "r2": r2_controls, "r3": r3_mitigation, "r4": r4_synthetic, "r5": r5_realism}[w]()
