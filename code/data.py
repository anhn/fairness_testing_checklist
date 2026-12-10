"""Datasets for the fairness-testing validity study.

Six tabular benchmarks used in software-engineering fairness research. The positive
class is the favourable outcome; each dataset has one or two binary protected
attributes coded 1 = privileged, 0 = unprivileged, as in most SE fairness studies.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = os.environ.get("EASE_RAW", os.path.join(os.path.dirname(__file__), "..", "data", "raw"))


def _adult():
    d = pd.read_csv(f"{RAW}/adult-clean.csv").drop(columns=["fnlwgt", "education"])
    d["y"] = d.pop("Class-label").astype(int)                       # 1 = income > 50K
    d["sex"] = (d.pop("gender") == "Male").astype(int)
    d["race"] = (d["race"] == "White").astype(int)
    return d, ["sex", "race"]


def _compas():
    d = pd.read_csv(f"{RAW}/compas-scores-two-years_clean.csv")
    d = d[["sex", "age", "race", "juv_fel_count", "juv_misd_count", "juv_other_count",
           "priors_count", "c_charge_degree", "two_year_recid"]].copy()
    d = d[d["race"].isin(["African-American", "Caucasian"])]
    d["y"] = (1 - d.pop("two_year_recid")).astype(int)               # 1 = no reoffence
    d["sex"] = (d["sex"] == "Female").astype(int)                    # privileged as in AIF360
    d["race"] = (d["race"] == "Caucasian").astype(int)
    return d, ["sex", "race"]


def _german():
    d = pd.read_csv(f"{RAW}/GermanData.csv")
    d.columns = [f"a{c}" if c.isdigit() else c for c in d.columns]
    d["y"] = (d.pop("Probability") == 1).astype(int)                 # 1 = good credit
    d["sex"] = (~d["sex"].isin(["A92", "A95"])).astype(int)          # 1 = male
    d["age"] = (d["age"] > 25).astype(int)                           # 1 = older than 25
    return d, ["sex", "age"]


def _bank():
    d = pd.read_csv(f"{RAW}/bank.csv")
    d["y"] = (d.pop("Probability") == "yes").astype(int)             # 1 = subscribes
    d["age"] = (d["age"] >= 25).astype(int)                          # 1 = 25 or older
    return d, ["age"]


def _default():
    d = pd.read_csv(f"{RAW}/default_of_credit_card_clients.csv", header=1)
    d = d.drop(columns=["ID"])
    d["y"] = (d.pop("default payment next month") == 0).astype(int)  # 1 = no default
    d["sex"] = (d.pop("SEX") == 1).astype(int)                       # 1 = male
    d = d.rename(columns={"AGE": "age_years"})
    return d, ["sex"]


def _law():
    d = pd.read_csv(f"{RAW}/law_school_clean.csv")
    d["y"] = d.pop("pass_bar").astype(int)                           # 1 = passed the bar
    d["race"] = (d["race"] == "White").astype(int)
    d["sex"] = d.pop("male").astype(int)                             # 1 = male
    return d, ["race", "sex"]


LOADERS = {"adult": _adult, "compas": _compas, "german": _german,
           "bank": _bank, "default": _default, "law": _law}


def load(name, seed=0, test_size=0.3):
    """Fixed 70/30 split stratified by label and protected attributes."""
    d, prot = LOADERS[name]()
    d = d.dropna().reset_index(drop=True)
    cat = [c for c in d.columns if c not in ["y"] + prot and not pd.api.types.is_numeric_dtype(d[c])]
    for c in cat:
        d[c] = d[c].astype(str)
    strat = d["y"].astype(str) + "|" + d[prot].astype(str).agg("|".join, axis=1)
    tr, te = train_test_split(d, test_size=test_size, random_state=seed, stratify=strat)
    return tr.reset_index(drop=True), te.reset_index(drop=True), prot, cat
