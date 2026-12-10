"""Experiments for the fairness-testing validity study. Each function writes one CSV."""
import os, sys, glob, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from data import load, LOADERS
from core import fit_sut, evaluate, features, group_metrics, SUTS, GENERATORS

RES = os.environ.get("EASE_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results", "rerun", "first_run"))
SYN = os.environ.get("EASE_SYNTH", os.path.join(os.path.dirname(__file__), "..", "results", "synth"))
os.makedirs(RES, exist_ok=True)
DATASETS = list(LOADERS)
TAU = 0.10


def _real_suts(ds, seeds=(0,)):
    tr, te, prot, cat = load(ds)
    models = {(m, s): fit_sut(m, tr, cat, s) for m in SUTS for s in seeds}
    return tr, te, prot, cat, models


def _cast(df, ref, cat):
    df = df.copy()
    for c in ref.columns:
        if c in cat:
            df[c] = df[c].astype(str)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna().reset_index(drop=True)


def _rows(tag, ds, prot, res, **kw):
    out = []
    for a in prot:
        r = dict(kw, dataset=ds, attr=a, setting=f"{ds}-{a}", bal_acc=res["bal_acc"], auroc=res["auroc"])
        for k in ["eod", "tnrd", "spd", "aod", "tpr0", "tpr1", "tnr0", "tnr1", "n0", "n1", "npos0", "npos1"]:
            r[k] = res.get(f"{a}_{k}", np.nan)
        out.append(r)
    return out


# ------------------------------------------------------------------ E1: data provenance
def e1():
    """Real-trained systems tested on real vs synthetic test data (E1a); systems trained on
    synthetic data and tested on real data (E1b)."""
    rows = []
    for ds in DATASETS:
        tr, te, prot, cat, M = _real_suts(ds)
        for sut in SUTS:
            rows += _rows("ref", ds, prot, evaluate(M[(sut, 0)], te, prot), scenario="real", generator="Real", seed=0, sut=sut)
        for f in sorted(glob.glob(f"{SYN}/test/{ds}/*.csv")):
            g, s = os.path.basename(f)[:-4].rsplit("_s", 1)
            syn = _cast(pd.read_csv(f), te, cat)
            if syn["y"].nunique() < 2:
                continue
            for sut in SUTS:
                rows += _rows("t", ds, prot, evaluate(M[(sut, 0)], syn, prot), scenario="syn_test", generator=g, seed=int(s), sut=sut)
        for f in sorted(glob.glob(f"{SYN}/train/{ds}/*.csv")):
            g, s = os.path.basename(f)[:-4].rsplit("_s", 1)
            syn = _cast(pd.read_csv(f), tr, cat)
            if syn["y"].nunique() < 2:
                continue
            for sut in SUTS:
                try:
                    m = fit_sut(sut, syn, cat, int(s))
                    rows += _rows("r", ds, prot, evaluate(m, te, prot), scenario="syn_train", generator=g, seed=int(s), sut=sut)
                except Exception as e:   # e.g. a class with almost no members in the synthetic data
                    rows += [dict(scenario="syn_train", generator=g, seed=int(s), sut=sut, dataset=ds, attr=a,
                                  setting=f"{ds}-{a}", failed=str(e)[:80]) for a in prot]
        print("e1", ds, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/e1_provenance.csv", index=False)


# ------------------------------------------------------------------ E2: mitigation
def _reweigh(tr, a):
    w = np.ones(len(tr))
    for g in (0, 1):
        for y in (0, 1):
            k = (tr[a] == g) & (tr["y"] == y)
            if k.any():
                w[k.values] = (tr[a] == g).mean() * (tr["y"] == y).mean() / k.mean()
    return w


class _Pre:
    """Fit-time preprocessing so that fairlearn sees a plain numeric matrix."""
    def __init__(self, tr, cat):
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        f = features(tr); num = [c for c in f if c not in cat]
        self.f = f
        self.ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                                     ("n", StandardScaler(), num)]).fit(tr[f])
    def __call__(self, df):
        return self.ct.transform(df[self.f])


def _mitigated(method, tr, cat, a, seed=0):
    """Returns predict(df) -> 0/1 for one mitigation method on protected attribute a."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    P = _Pre(tr, cat); X = P(tr); y = tr["y"].astype(int).values; s = tr[a].astype(int).values
    base = lambda: LogisticRegression(max_iter=2000)
    if method == "None":
        m = base().fit(X, y); return lambda d: m.predict(P(d))
    if method == "Reweighing":
        m = base().fit(X, y, sample_weight=_reweigh(tr, a)); return lambda d: m.predict(P(d))
    if method == "ExpGrad":
        from fairlearn.reductions import ExponentiatedGradient, TruePositiveRateParity
        m = ExponentiatedGradient(base(), TruePositiveRateParity(), max_iter=50)
        m.fit(X, y, sensitive_features=s)
        rng = np.random.default_rng(seed)
        return lambda d: (m._pmf_predict(P(d))[:, 1] >= 0.5).astype(int)
    if method == "Threshold":
        from fairlearn.postprocessing import ThresholdOptimizer
        m = ThresholdOptimizer(estimator=base(), constraints="true_positive_rate_parity",
                               objective="balanced_accuracy_score", predict_method="predict_proba", prefit=False)
        m.fit(X, y, sensitive_features=s)
        return lambda d: m.predict(P(d), sensitive_features=d[a].astype(int).values, random_state=seed)
    if method == "Massaging":
        # Kamiran & Calders: relabel the training cases closest to the boundary until group rates match
        m0 = base().fit(X, y); p = m0.predict_proba(X)[:, 1]; y2 = y.copy()
        r0, r1 = y[s == 0].mean(), y[s == 1].mean()
        k = int(round(abs(r1 - r0) * (s == 0).sum() * (s == 1).sum() / len(s)))
        lo, hi = (0, 1) if r0 < r1 else (1, 0)
        up = np.where((s == lo) & (y == 0))[0]; up = up[np.argsort(-p[up])][:k]
        dn = np.where((s == hi) & (y == 1))[0]; dn = dn[np.argsort(p[dn])][:k]
        y2[up] = 1; y2[dn] = 0
        m = base().fit(X, y2); return lambda d: m.predict(P(d))


METHODS = ["None", "Reweighing", "Massaging", "ExpGrad", "Threshold"]


def e2():
    rows = []
    for ds in DATASETS:
        tr, te, prot, cat = load(ds)
        a = prot[0]
        sets = [("Real", 0, te)] + [(os.path.basename(f)[:-4].rsplit("_s", 1)[0], int(os.path.basename(f)[:-4].rsplit("_s", 1)[1]), _cast(pd.read_csv(f), te, cat))
                                     for f in sorted(glob.glob(f"{SYN}/test/{ds}/*.csv"))]
        for meth in METHODS:
            try:
                pred = _mitigated(meth, tr, cat, a)
            except Exception as e:
                print("e2 fail", ds, meth, e); continue
            for g, s, T in sets:
                if T["y"].nunique() < 2:
                    continue
                yh = np.asarray(pred(T)).astype(int); y = T["y"].astype(int).values
                gm = group_metrics(y, yh, T[a].astype(int).values)
                from sklearn.metrics import balanced_accuracy_score
                rows.append(dict(dataset=ds, attr=a, setting=f"{ds}-{a}", method=meth, generator=g, seed=s,
                                 bal_acc=balanced_accuracy_score(y, yh), **gm))
        print("e2", ds, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/e2_mitigation.csv", index=False)


# ------------------------------------------------------------------ E3: individual discrimination testing
def _domain(tr, cat):
    return {c: (sorted(tr[c].unique()) if c in cat else (tr[c].min(), tr[c].max(), pd.api.types.is_integer_dtype(tr[c])))
            for c in features(tr)}


def _uniform(dom, cat, n, rng):
    d = {}
    for c, v in dom.items():
        if c in cat:
            d[c] = rng.choice(v, n)
        else:
            lo, hi, is_int = v
            x = rng.uniform(lo, hi, n); d[c] = np.round(x).astype(int) if is_int else x
    return pd.DataFrame(d)


def _flip_rate(model, X, a):
    f = features(X) if "y" in X else list(X.columns)
    X0 = X[f].copy(); X1 = X0.copy(); X1[a] = 1 - X1[a].astype(int)
    p0 = model.predict(X0); p1 = model.predict(X1)
    return p0 != p1


def _aequitas(model, dom, cat, a, budget, rng):
    """Aequitas-style search: global uniform sampling, then local perturbation of found instances."""
    found, queries = [], 0
    G = _uniform(dom, cat, budget // 2, rng); d = _flip_rate(model, G, a); queries += len(G)
    seeds = G[d]; found.append(seeds)
    num = [c for c in dom if c not in cat and c != a]
    while queries < budget:
        if len(seeds) == 0:   # no seed left: new global batch
            G = _uniform(dom, cat, 200, rng); d = _flip_rate(model, G, a); queries += len(G)
            seeds = G[d]; found.append(seeds); continue
        S = seeds.sample(min(len(seeds), 200), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        for i in range(len(S)):
            c = rng.choice([c for c in dom if c != a])
            if c in cat:
                S.at[i, c] = rng.choice(dom[c])
            else:
                lo, hi, is_int = dom[c]; step = (hi - lo) / 20 * rng.choice([-1, 1])
                v = np.clip(S.at[i, c] + step, lo, hi); S.at[i, c] = int(round(v)) if is_int else v
        dd = _flip_rate(model, S, a); queries += len(S)
        seeds = S[dd]; found.append(seeds)
    F = pd.concat(found).drop_duplicates()
    return F, queries


def _realism(F, tr, te, cat, rng):
    """Share of instances farther from the training data than 99% of real test rows are."""
    from sklearn.neighbors import NearestNeighbors
    P = _Pre(tr, cat)
    ref = tr.sample(min(len(tr), 5000), random_state=0)
    nn = NearestNeighbors(n_neighbors=1).fit(P(ref))
    q = te.sample(min(len(te), 2000), random_state=0)
    d_te = nn.kneighbors(P(q))[0][:, 0]
    thr = np.quantile(d_te, 0.99)
    if len(F) == 0:
        return np.nan, thr
    Fx = F.sample(min(len(F), 2000), random_state=0)
    d_f = nn.kneighbors(P(Fx.assign(y=0)))[0][:, 0]
    return float((d_f > thr).mean()), thr


def e3():
    rows = []
    for ds in DATASETS:
        tr, te, prot, cat, M = _real_suts(ds)
        dom = _domain(tr, cat)
        for a in prot:
            for sut in SUTS:
                m = M[(sut, 0)]
                rng = np.random.default_rng(0)
                # causal discrimination rate on different input populations
                base = dict(dataset=ds, attr=a, setting=f"{ds}-{a}", sut=sut)
                rows.append(dict(base, inputs="Real test", generator="Real", seed=0, cdr=float(_flip_rate(m, te, a).mean())))
                U = _uniform(dom, cat, 5000, rng)
                rows.append(dict(base, inputs="Uniform (Themis)", generator="Uniform", seed=0, cdr=float(_flip_rate(m, U, a).mean()),
                                 unrealistic=_realism(U.sample(2000, random_state=0), tr, te, cat, rng)[0]))
                for f in sorted(glob.glob(f"{SYN}/test/{ds}/*.csv")):
                    g, s = os.path.basename(f)[:-4].rsplit("_s", 1)
                    syn = _cast(pd.read_csv(f), te, cat)
                    rows.append(dict(base, inputs="Synthetic", generator=g, seed=int(s), cdr=float(_flip_rate(m, syn, a).mean())))
                F, q = _aequitas(m, dom, cat, a, 4000, rng)
                ur, _ = _realism(F, tr, te, cat, rng)
                rows.append(dict(base, inputs="Aequitas search", generator="Search", seed=0, found=len(F), queries=q,
                                 found_per_1000=1000 * len(F) / q, unrealistic=ur))
        print("e3", ds, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/e3_individual.csv", index=False)


# ------------------------------------------------------------------ E4: test-design choices (real data)
def e4():
    rows = []
    for ds in DATASETS:
        tr, te, prot, cat, M = _real_suts(ds, seeds=(0, 1, 2, 3, 4))
        for (sut, s), m in M.items():
            res = evaluate(m, te, prot)
            rows += _rows("e4", ds, prot, res, sut=sut, seed=s)
            # intersectional TPR gap over the four groups of two attributes
            if len(prot) == 2:
                y = te["y"].astype(int).values; yh = m.predict(te[features(te)])
                g = te[prot[0]].astype(str) + "|" + te[prot[1]].astype(str)
                tprs = {k: yh[(g == k).values & (y == 1)].mean() for k in g.unique() if ((g == k).values & (y == 1)).sum() >= 5}
                rows.append(dict(dataset=ds, attr="x".join(prot), setting=f"{ds}-{'x'.join(prot)}", sut=sut, seed=s,
                                 eod=max(tprs.values()) - min(tprs.values()), n_groups=len(tprs),
                                 min_group=int(min(((g == k).values & (y == 1)).sum() for k in tprs))))
        print("e4", ds, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/e4_design.csv", index=False)


# ------------------------------------------------------------------ E5: test-set size and power
def e5(sizes=(100, 250, 500, 1000, 2000, 5000), reps=200):
    rows = []
    for ds in DATASETS:
        tr, te, prot, cat, M = _real_suts(ds)
        for sut in ["LR", "RF"]:
            m = M[(sut, 0)]
            y = te["y"].astype(int).values; yh = m.predict(te[features(te)])
            for a in prot:
                g = te[a].astype(int).values
                full = group_metrics(y, yh, g)["eod"]
                rng = np.random.default_rng(0)
                for n in sizes:
                    if n > len(te):
                        continue
                    vals = []
                    for r in range(reps):
                        i = rng.choice(len(te), n, replace=False)
                        vals.append(group_metrics(y[i], yh[i], g[i])["eod"])
                    v = np.array(vals, dtype=float)
                    rows.append(dict(dataset=ds, attr=a, setting=f"{ds}-{a}", sut=sut, n=n, full_eod=full,
                                     undefined=float(np.isnan(v).mean()),
                                     agree=float(np.nanmean((np.abs(v) > TAU) == (abs(full) > TAU))),
                                     sd=float(np.nanstd(v)), lo=float(np.nanquantile(v, 0.025)), hi=float(np.nanquantile(v, 0.975))))
        print("e5", ds, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/e5_power.csv", index=False)


# ------------------------------------------------------------------ E6: checks and fault injection
def checks(T, ref_stats, ref_model, a, auroc_real):
    """Pre-test checks a data owner can run with summary statistics of the real data."""
    from sklearn.metrics import roc_auc_score
    out = {}
    y = T["y"].astype(int); g = T[a].astype(int)
    out["c_labels"] = min(y.mean(), 1 - y.mean()) < 0.02                       # single-label or near
    sh = (g == 0).mean(); out["c_groups"] = not (0.5 * ref_stats["share0"] <= sh <= 1.5 * ref_stats["share0"])
    r0 = y[g == 0].mean() if (g == 0).any() else np.nan; r1 = y[g == 1].mean() if (g == 1).any() else np.nan
    out["c_rates"] = not (np.isfinite(r0) and np.isfinite(r1)) or abs(r0 - ref_stats["r0"]) > 0.1 or abs(r1 - ref_stats["r1"]) > 0.1
    gap, gap_r = r0 - r1, ref_stats["r0"] - ref_stats["r1"]
    out["c_spread"] = not np.isfinite(gap) or abs(gap - gap_r) > max(0.05, 0.5 * abs(gap_r))
    try:
        au = roc_auc_score(y, ref_model.predict_proba(T[features(T)])[:, 1])
    except Exception:
        au = np.nan
    out["c_signal"] = not np.isfinite(au) or au < 0.5 + 0.5 * (auroc_real - 0.5)
    out["auroc_ref"] = au
    out["flagged"] = any(v for k, v in out.items() if k.startswith("c_"))
    return out


def _inject(T, fault, a, rng):
    T = T.copy(); y = T["y"].astype(int).values; g = T[a].astype(int).values
    if fault == "label_inversion":
        T["y"] = 1 - y
    elif fault == "group_loss":
        drop = np.where(g == 0)[0]; drop = rng.choice(drop, int(0.9 * len(drop)), replace=False)
        T = T.drop(index=drop).reset_index(drop=True)
    elif fault in ("flattening", "exaggeration"):
        E = 0.0 if fault == "flattening" else 2.0; pbar = y.mean(); y2 = y.copy()
        for v in (0, 1):
            k = np.where(g == v)[0]; r = y[k].mean(); t = np.clip(pbar + E * (r - pbar), 0.01, 0.99)
            n = int(round((t - r) * len(k)))
            if n > 0: y2[rng.choice(k[y[k] == 0], min(n, (y[k] == 0).sum()), replace=False)] = 1
            if n < 0: y2[rng.choice(k[y[k] == 1], min(-n, (y[k] == 1).sum()), replace=False)] = 0
        T["y"] = y2
    elif fault == "single_label":
        T["y"] = int(round(y.mean()))
    elif fault == "label_noise":
        k = rng.random(len(y)) < 0.3; y2 = y.copy(); y2[k] = 1 - y2[k]; T["y"] = y2
    elif fault == "group_label_noise":
        k = (rng.random(len(y)) < 0.3) & (g == 0); y2 = y.copy(); y2[k] = 1 - y2[k]; T["y"] = y2
    return T


FAULTS = ["none", "label_inversion", "group_loss", "flattening", "exaggeration", "single_label", "label_noise", "group_label_noise"]


def e6():
    rows = []
    for ds in DATASETS:
        tr, te, prot, cat, M = _real_suts(ds)
        ref_model = M[("RF", 0)]
        from sklearn.metrics import roc_auc_score
        auroc_real = roc_auc_score(te["y"], ref_model.predict_proba(te[features(te)])[:, 1])
        for a in prot:
            ref_stats = dict(share0=(te[a] == 0).mean(), r0=te.loc[te[a] == 0, "y"].mean(), r1=te.loc[te[a] == 1, "y"].mean())
            real_eod = {sut: evaluate(M[(sut, 0)], te, prot)[f"{a}_eod"] for sut in SUTS}
            files = sorted(glob.glob(f"{SYN}/test/{ds}/*.csv"))
            for f in files:
                g, s = os.path.basename(f)[:-4].rsplit("_s", 1)
                base = _cast(pd.read_csv(f), te, cat)
                faults = FAULTS if g == "Bootstrap" else ["none"]
                for fault in faults:
                    rng = np.random.default_rng(int(s))
                    T = _inject(base, fault, a, rng)
                    c = checks(T, ref_stats, ref_model, a, auroc_real)
                    for sut in SUTS:
                        if T["y"].nunique() < 2:
                            eod = np.nan
                        else:
                            eod = evaluate(M[(sut, 0)], T, [a])[f"{a}_eod"]
                        rows.append(dict(dataset=ds, attr=a, setting=f"{ds}-{a}", generator=g, seed=int(s), fault=fault, sut=sut,
                                         eod=eod, real_eod=real_eod[sut], **c))
        print("e6", ds, flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/e6_checks.csv", index=False)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        t = time.time(); globals()[name](); print(name, "done", round(time.time() - t), "s", flush=True)
