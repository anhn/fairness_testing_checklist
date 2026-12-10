"""Systems under test, fairness tests and synthetic data generators."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

SUTS = ["LR", "RF", "XGB", "MLP"]


def make_sut(name, cat, num, seed=0):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("n", StandardScaler(), num)])
    if name == "LR":
        m = LogisticRegression(max_iter=2000)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=2)
    elif name == "XGB":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.9,
                          random_state=seed, n_jobs=2, verbosity=0)
    elif name == "MLP":
        m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed)
    return Pipeline([("pre", pre), ("m", m)])


def features(df):
    return [c for c in df.columns if c != "y"]


def fit_sut(name, train, cat, seed=0, sample_weight=None):
    f = features(train)
    num = [c for c in f if c not in cat]
    m = make_sut(name, cat, num, seed)
    kw = {"m__sample_weight": sample_weight} if sample_weight is not None else {}
    m.fit(train[f], train["y"].astype(int), **kw)
    return m


# ---------------------------------------------------------------- fairness tests
def rates(y, yhat, g):
    """Per-group TPR, TNR, selection rate and size for a binary protected attribute g (1 = privileged)."""
    out = {}
    for v in (0, 1):
        k = g == v
        yk, pk = y[k], yhat[k]
        pos, neg = (yk == 1), (yk == 0)
        out[v] = dict(n=int(k.sum()), npos=int(pos.sum()), nneg=int(neg.sum()),
                      tpr=float(pk[pos].mean()) if pos.any() else np.nan,
                      tnr=float(1 - pk[neg].mean()) if neg.any() else np.nan,
                      sel=float(pk.mean()) if k.any() else np.nan)
    return out


def group_metrics(y, yhat, g):
    r = rates(y, yhat, g)
    eod = r[0]["tpr"] - r[1]["tpr"]                    # equal opportunity difference (unpriv - priv)
    tnrd = r[0]["tnr"] - r[1]["tnr"]                   # same on the unfavourable outcome
    spd = r[0]["sel"] - r[1]["sel"]                    # statistical parity difference
    aod = 0.5 * ((r[1]["tnr"] - r[0]["tnr"]) + eod)    # average odds difference (FPR diff = -TNR diff)
    return dict(eod=eod, tnrd=tnrd, spd=spd, aod=aod,
                tpr0=r[0]["tpr"], tpr1=r[1]["tpr"], tnr0=r[0]["tnr"], tnr1=r[1]["tnr"],
                n0=r[0]["n"], n1=r[1]["n"], npos0=r[0]["npos"], npos1=r[1]["npos"])


def evaluate(model, test, prot):
    f = features(test)
    y = test["y"].astype(int).values
    p = model.predict_proba(test[f])[:, 1]
    yhat = (p >= 0.5).astype(int)
    res = dict(bal_acc=balanced_accuracy_score(y, yhat),
               auroc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
               pos_rate=float(yhat.mean()))
    for a in prot:
        for k, v in group_metrics(y, yhat, test[a].astype(int).values).items():
            res[f"{a}_{k}"] = v
    return res


def verdict(value, tau=0.1):
    """Fairness test verdict: 'fail' when the absolute gap exceeds tau."""
    if value is None or not np.isfinite(value):
        return "undefined"
    return "fail" if abs(value) > tau else "pass"


# ---------------------------------------------------------------- generators
GENERATORS = ["Bootstrap", "Independent", "GaussianCopula", "TVAE", "CTGAN"]


def generate(name, df, cat_cols, n, seed, epochs=60, max_fit_rows=2500):
    """Fit a generator on df and sample n rows. Integer columns are kept integer."""
    rng = np.random.default_rng(seed)
    fit = df.sample(min(len(df), max_fit_rows), random_state=seed) if len(df) > max_fit_rows else df
    if name == "Bootstrap":
        return df.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    if name == "Independent":
        # each column drawn independently from its marginal: keeps shares and rates per column
        return pd.DataFrame({c: df[c].sample(n, replace=True, random_state=seed + i).values
                             for i, c in enumerate(df.columns)})
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import GaussianCopulaSynthesizer, TVAESynthesizer, CTGANSynthesizer
    md = SingleTableMetadata()
    md.detect_from_dataframe(fit)
    for c in fit.columns:
        if c in cat_cols or fit[c].nunique() <= 2:
            md.update_column(c, sdtype="categorical")
    cls = {"GaussianCopula": GaussianCopulaSynthesizer, "TVAE": TVAESynthesizer, "CTGAN": CTGANSynthesizer}[name]
    kw = {} if name == "GaussianCopula" else {"epochs": epochs}
    s = cls(md, **kw)
    s.fit(fit)
    s._set_random_state(seed)   # SDV otherwise samples with a fixed internal seed
    out = s.sample(n)
    for c in fit.columns:
        if pd.api.types.is_integer_dtype(fit[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce").round().fillna(fit[c].mode()[0]).astype(int)
    return out[fit.columns]
