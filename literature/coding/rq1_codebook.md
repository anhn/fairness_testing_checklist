# RQ1 codebook: reporting audit of fairness-testing studies

Version 0.1, 8 December 2026. Pilot on 5 studies, then freeze as version 1.0.

## How to code

- Code each study from its full text, including appendices and the replication package that the paper links to.
- Code what the paper **reports**, not what it probably did.
- One row per study. Fill all eight items.
- Values:
  - **R** (reported)
  - **P** (partly reported)
  - **N** (not reported)
  - **NA** (not applicable)
- For each item, copy the shortest quote or section number that supports the code into the `evidence_k` column.
- Code alone. Do not look at the other coder's sheet until both are done.

## Study fields

| Field | Values |
|---|---|
| `family` | G (group-metric testing), I (discrimination-input generation), M (mitigation benchmarking). A study can have more than one family; list all of them. |
| `datasets` | Names of the tabular datasets used |
| `suts` | Classifier types used (LR, RF, SVM, DT, XGB, MLP/DNN, other) |
| `artefact` | Y if code or data is linked, N if not |

## The eight items

### 1. Favourable outcome and privileged group
- **R:** the paper names the favourable label for every dataset (for example "income >50K is favourable") **and** names the privileged group for each protected attribute.
- **P:** it names one of the two, or names them for only some datasets. Also P if it states them only through a tool's default, such as "as in AIF360".
- **N:** it names neither.

### 2. Metric and threshold, with a reason
- **R:** the paper names each fairness metric, the threshold or decision rule used to call a result fair or unfair (or to call one method better), **and** gives a reason for the choice. A citation used as justification counts as a reason.
- **P:** it names the metric and threshold but gives no reason, or gives a reason without a threshold.
- **N:** the metric is named only by name, with no threshold and no rule.
- **Example of R:** "We use EOD because the task's harm is missed approvals [cite]; a gap above 0.1 counts as a violation [cite]."

### 3. Group sizes or intervals
- **R:** for each group in the test data, the paper reports the group sizes (or positive counts), **or** reports intervals, standard deviations or significance tests for the fairness values.
- **P:** it gives dataset sizes only, or intervals only for accuracy.
- **N:** it reports neither.

### 4. More than one seed
- **R:** results come from more than one training run (seeds, splits or repetitions), **and** the paper states how many.
- **P:** it says that runs were repeated but not how many, or repeats only some experiments.
- **N:** there is one run, or the paper does not say.
- **NA:** never. A deterministic SUT with one split is coded N.

### 5. Single or intersectional groups stated
- **R:** the paper states whether groups are defined by one attribute or by combinations of attributes, and which ones.
- **P:** this can be inferred from tables but is not stated.
- **N:** it cannot be determined.

### 6. Data provenance and checks
- **R:** the paper states where training and test data come from (the source, version or copy) **and** reports at least one check of the data (for example missing values, class balance per group, or for generated data a fidelity check).
- **P:** it gives the source only.
- **N:** it gives neither.

### 7. Per-group rates (mitigation only)
- **R:** for mitigation results, the paper reports each group's rates (TPR, TNR or positive rate), not only the gap, so that a reader can see whether a gap closed by lowering the better-off group.
- **P:** it reports per-group rates for some methods or datasets only.
- **N:** it reports gaps only.
- **NA:** the study evaluates no mitigation.

### 8. Realism of generated inputs (generation only)
- **R:** for generated test inputs, the paper reports a measure of how realistic or natural they are (for example distance to real data, validity constraints, or a check that values fall within the data's ranges).
- **P:** it restricts inputs to valid ranges but measures nothing.
- **N:** it reports counts of discriminatory inputs only.
- **NA:** the study generates no test inputs.

## Hard cases

- **Several experiments in one paper:** code the main evaluation, the one that answers the paper's main RQ.
- **Defaults stated only in a linked repository:** code P, unless the paper itself points the reader to the exact file.
- **Intervals shown only in a figure:** code R.
- **The same group named differently across datasets:** code R if each dataset's group is identifiable.
- **Unsure between two codes:** take the lower one and write the reason in `notes`.

## Agreement

- Compute Cohen's κ per item over all studies, using the four values.
- Report κ per item in the paper or the replication package.
- Settle every disagreement by discussion and keep a log: item, both codes, final code, reason.

---

# Part B: coding threats for the catalogue

This part comes before Part A in the coding of each study. It produces the threat catalogue (Table 3 in the paper). The catalogue is a result of this coding, not an input to it.

## What to extract

From each included study, extract every statement that a reported verdict could depend on a choice other than the SUT. A verdict here means:
- a fairness result,
- a ranking of techniques, or
- a count of discriminatory inputs.

Look in these places:
- the threats-to-validity or limitations section;
- sensitivity analyses, such as results that differ with another metric, seed, split or dataset;
- stated assumptions, such as "we assume the test data is representative";
- discussion sentences that explain a surprising result by a design choice.

Make one row per statement, with these columns:

| Column | Content |
|---|---|
| `study_id` | Record ID (R…) |
| `quote` | The shortest quote that carries the claim, with the section or page |
| `kind` | `ack` = the study names it as a threat to its own results. `evidence` = the study shows it with a result, such as a sensitivity analysis. `assumption` = a stated assumption. |
| `code` | A start-list code below, or `NEW: <short name>` |
| `families` | G, I or M |
| `notes` | Anything that helps the merge |

## Start list (deductive codes)

These are candidates, not the final catalogue. Each can be dropped if it gets too little evidence.

| Code | Name | Code when the statement says… |
|---|---|---|
| T1 | Data provenance | results depend on where the training or test data comes from (generated, synthetic, assembled) |
| T2 | Levelling down | a fairness gain comes from lowering the better-off group |
| T3 | Positive class | results depend on which outcome is called favourable, or on the direction of a gap |
| T4 | Group definition | results depend on how groups are formed (single or intersectional, binarisation, which attribute) |
| T5 | Small groups or low power | groups or test sets are too small to estimate gaps reliably |
| T6 | Uninformative SUT | a fair result may come from a weak or trivial model |
| T7 | Base-rate mismatch | test base rates may differ from the population's |
| T8 | Seed or run variance | results vary across seeds, runs or splits |
| T9 | Metric and threshold | results depend on the fairness metric or the threshold |
| T10 | Proxies | removing or flipping the attribute misses correlated features |
| T11 | Input realism | generated inputs may be invalid or unnatural |
| T12 | Pipeline artefacts | preprocessing, encoding or label errors may change results |

Also use these generic codes, which catch statements that are not about the test design:
- `X-dataset`: results may not generalise to other datasets.
- `X-impl`: the authors reimplemented a baseline.
- `X-hyper`: results depend on the hyperparameters of the technique.

Keep these codes. They are not threats to the verdict's validity, but they show what studies acknowledge.

## Rules

- A statement can carry more than one code. Make one row per code.
- Code `NEW` when no start-list code fits. Do not stretch a code to make it fit.
- After both coders finish, merge the `NEW` codes by discussion. Give each merged code a name and a definition, and add it to the start list with a new T number.
- A code enters the catalogue if:
  - (a) at least **two** included studies give `evidence` or `ack` for it, and
  - (b) it can change a verdict.
- Report every candidate that failed (a) or (b) in the replication package, with its counts.

## Counts for Table 3

For each threat:
- **Ev.**: the number of distinct studies with at least one `evidence` or `ack` row.
- **Ack.**: the number of distinct studies with at least one `ack` row.

## Agreement

- Each coder extracts statements alone.
- To compute κ, both coders code the union of all extracted statements to codes. Compute κ on the code of each statement.
- Statements that only one coder found count as a recall difference. Report it separately: the number of statements each coder found that the other missed.
