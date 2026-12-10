#!/usr/bin/env bash
# Re-runs every experiment of the paper. Results are written to results/rerun/ (the stored results in results/experiments/ are not overwritten);
# compare them with results/experiments/ to check the reproduction.
# Expected time on 2 CPU cores: the first run takes several hours (mostly the generators); the review runs about 35 min.
set -euo pipefail
cd "$(dirname "$0")/code"
python gen.py test          # synthetic test data (generators fitted on the test split)
python gen.py train         # synthetic training data
python exp.py e1 e2 e3 e4 e5 e6
python exp_review.py r1 r2 r3 r4 r5
