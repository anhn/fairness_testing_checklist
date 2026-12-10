"""Generate synthetic test sets (scenario T: generator fitted on the real test split) and
synthetic training sets (scenario R: generator fitted on the real training split)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from data import load, LOADERS
from core import generate, GENERATORS

OUT = os.environ.get("EASE_SYNTH", os.path.join(os.path.dirname(__file__), "..", "results", "synth"))
SEEDS = [0, 1, 2, 3, 4]
TRAIN_SEEDS = [0, 1, 2]
MAX_ROWS = 6000   # rows sampled per synthetic set (capped for compute)


def run(scenarios=("test", "train"), datasets=tuple(LOADERS), gens=tuple(GENERATORS)):
    t0 = time.time()
    for ds in datasets:
        tr, te, prot, cat = load(ds)
        catc = cat + prot + ["y"]
        for sc in scenarios:
            src = te if sc == "test" else tr
            n = min(len(src), MAX_ROWS)
            for g in gens:
                for s in (SEEDS if sc == 'test' else TRAIN_SEEDS):
                    p = f"{OUT}/{sc}/{ds}/{g}_s{s}.csv"
                    if os.path.exists(p):
                        continue
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    t = time.time()
                    try:
                        df = generate(g, src, catc, n, s)
                        df.to_csv(p, index=False)
                        print(f"{ds:8s} {sc:5s} {g:15s} s{s} ok {time.time()-t:6.1f}s total {time.time()-t0:7.0f}s", flush=True)
                    except Exception as e:
                        print(f"{ds:8s} {sc:5s} {g:15s} s{s} ERROR {e}", flush=True)


if __name__ == "__main__":
    run(scenarios=(sys.argv[1],))
