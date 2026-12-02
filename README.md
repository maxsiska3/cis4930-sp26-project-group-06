# cis4930-sp26-project-group-06
CIS 4930 Data Mining Project: Investigating whether fixing class imbalance improves rare and unseen attack detection in network intrusion systems.

Team: Max Siska, Mateo Linares, Chloe Brady, Sam Shields (Group 06, Fall 2026).

## How to run everything (one command)

### 1. Requirements

- Python 3.11 or newer (tested with Python 3.14 on macOS and Windows 11)
- Libraries: numpy, pandas, scikit-learn (1.7+), imbalanced-learn (0.14+), XGBoost, SciPy (1.13+), matplotlib

```bash
python3 -m pip install -r requirements.txt -r requirements-e6.txt
```

On macOS, XGBoost also needs the OpenMP runtime: install [Homebrew](https://brew.sh), then run `brew install libomp`.

### 2. Data

Download the two official UNSW-NB15 partition files from the
[UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
and put them in a `data/` folder in the project root:

```
data/UNSW_NB15_training-set.csv   (175,341 rows)
data/UNSW_NB15_testing-set.csv    (82,332 rows)
```

The `data/` and `results/` folders are not in the repository (see `.gitignore`).

### 3. Run

```bash
python3 run_all.py           # full run with the settings used in the report, about 6-7 hours
python3 run_all.py --list    # show the steps and time estimates without running anything
```

`run_all.py` checks that the data and libraries are present, prints an estimated
total time, then runs every step in order: preprocessing, E1, E6, E2, E3, E4,
E5, and finally `make_report_figures.py`, which builds the summary tables and
figures used in the report from the saved results. Each experiment prints its own progress lines (for example
`[26/130] multiclass decision_tree / smote_enn fold 1: ok`), and after each step
`run_all.py` prints how long it took and an updated estimate for the rest.

All experiment scripts save results as they go and skip finished
configurations, so if the full run is interrupted, running the same command
again continues where it stopped. Time estimates are from a 10-12 core laptop
(Apple M2 Pro, 16 GB RAM); expect different times on other machines.

### 4. Outputs

| Step | Results | Figures |
|---|---|---|
| Preprocessing | `processed/` (cleaned train/test CSVs, `preprocess_report.txt`) | |
| E1 imbalance benchmark | `results/e1/summary.csv`, `family_summary.csv`, `fold_results.csv` | `results/e1/figures/` |
| E6 significance tests | `results/e6/comparisons.csv`, `E6_SUMMARY.md` | |
| E2 rare-family thresholds | `results/e2_raw.csv`, `results/e2_rest*.csv` | `results/e2_rest_random_forest.png` |
| E3 leave-one-attack-out | `results/e3_leave_one_out.csv` | `figures/e3_unseen_recall.png`, `figures/e3_tradeoff.png` |
| E4 transfer matrix | `results/e4_transfer.csv`, `results/e4_transfer_coverage.csv` | `results/e4_transfer_*.png` |
| E5 rule extraction | `results/e5_*.csv`, `results/e5_rules/` | `figures/e5_*.png` |
| Report tables and figures | `results/report_tables/` (Table 2, E2 test results, E6 consistency) | `figures/report_e1_tradeoff.png` (Fig. 1), `figures/report_e2_counts.png` (Fig. 2) |

Report figure map: Fig. 1 and 2 come from `make_report_figures.py`, Fig. 3 is
`figures/e3_tradeoff.png`, Fig. 4 is `results/e4_transfer_random_forest_none.png`
and Fig. 5 is `figures/e5_synthetic_leaves.png`. Tables 4 and 5 are printed by
E3 and E5 and saved in their results CSVs.

### Notes on the full run

- E1 and E6 use multiclass (family-label) training, which is what the report analyzes.
- E2 uses the random forest with one subsampling seed. SMOTE on family labels
  needs a lot of memory, and on a 16 GB laptop the run was killed by the
  operating system during Backdoor, so SMOTE is applied to Worms and Shellcode
  only and Backdoor and Analysis run without it (as described in the report).
- E6 never overwrites existing output. If `results/e6/` already exists, `run_all.py`
  skips E6; delete that folder to rerun it.
- `E2_WRITEUP.md` reports a larger E2 grid (all four classifiers and six methods,
  seed 0). The report's E2 section uses the random-forest run that `run_all.py`
  reproduces. Both runs reach the same conclusion: detection holds up with very
  few examples, but naming the family collapses by 5% retention.

### Tests

```bash
python3 -m unittest -v test_config test_evaluate test_e1 test_e2 test_e4 test_e5 test_e6
```

### Code sources

The experiment code was written by the team. It uses the public APIs of
scikit-learn, imbalanced-learn, XGBoost, SciPy and matplotlib. The focal loss follows Lin et al. (2017), and the XGBoost custom-objective interface follows the XGBoost documentation; both are cited in the E1 section below.

We used an AI assistant (Claude) to help draft parts of the code and documentation. All AI-assisted code was reviewed, run and tested by the team.

### Experiment write-ups

| Experiment | Details |
|---|---|
| E1 imbalance benchmark | "E1" section below |
| E2 rare-family thresholds | `E2_WRITEUP.md` |
| E3 leave-one-attack-out | `E3_WRITEUP.md` |
| E4 transfer matrix | `E4_WRITEUP.md` |
| E5 rule extraction | `E5_WRITEUP.md` |
| E6 significance tests | "E6" section below |

---

Each experiment can also be run on its own. The sections below describe each script's options, protocol and outputs.

## E2: rare-family thresholds

Run `python e2_rare_family.py` with the official raw CSVs in `data/`.
Use `--processed` only for exploratory runs with E3 processed CSVs. See
[E2_WRITEUP.md](E2_WRITEUP.md) for the sampling policy, tiny-class limitations,
validation protocol, commands, and result files. Install `requirements.txt` and
run `python -m unittest -v test_e2 test_evaluate` to verify the implementation.

## E6: significance tests

E6 compares each balancing treatment with `none` on matching E1 CV folds using
two-sided Wilcoxon signed-rank tests with Holm adjustment. It reads saved
training-side results, performs no training, and never opens the official test
partition.

```bash
python -m pip install -r requirements-e6.txt
python run_e6.py --input-dir results/e1_final --out-dir results/e6
```

Replace `results/e1_final` with your completed E1 output directory. It must
contain `manifest.json`, `split_plan.json`, `fold_results.csv`, and
`checkpoints/*.json`. E6 checks experiment metadata, outer split memberships,
and exported metrics against checkpoint records. It does not recompute metrics
from predictions. The dependency file includes E1 requirements and SciPy 1.13+
for permutation-backed Wilcoxon tests.

By default, E6 analyzes both binary and multiclass tasks, all four classifiers,
and every valid treatment against `none`, including focal loss for MLP and
XGBoost. The three default metrics produce 132 planned hypotheses:

- `rare_family_macro_recall`: mean detection recall across the four rare families.
- `macro_f1`: binary macro-F1 for binary training; family-classification macro-F1
  for multiclass training. Tasks are analyzed separately.
- `false_positives_per_100k_normal`: false-alarm cost in its original units.

Use `--tasks`, `--classifiers`, `--methods`, and `--metrics` to specify a
preselected analysis. The baseline is included automatically. For example:

```bash
python run_e6.py --input-dir results/e1_final --out-dir results/e6_rare \
  --tasks multiclass --classifiers decision_tree random_forest \
  --methods class_weights smote \
  --metrics recall_Worms recall_Shellcode recall_Backdoor recall_Analysis \
  detection_macro_f1 false_positives_per_100k_normal
```

Each comparison requires every expected baseline/treatment fold to succeed,
with matching fold IDs and split sizes and finite metric values. Missing,
failed, misaligned, or undefined pairs make the comparison unavailable; folds
are never silently dropped. Mixed datasets/protocols and duplicate observations
are rejected. Older E1 tables can obtain missing `inner_splits` metadata from
their matching manifest; archived source hashes remain part of the provenance.
E2 seeds and E3 held-out families are not treated as E1 fold replicates.

Differences are **treatment minus baseline**: positive recall/F1 deltas are gains,
while positive false-alarm deltas are costs. A recall delta of 0.01 means one
percentage point. Differences are rounded to 12 decimals before ranking; zeros
are excluded from the test but retained in descriptive results. All-zero
differences receive p=1. Sign permutations are exhaustive for up to 16 nonzero
pairs; larger inputs use 65,535 permutations with the experiment seed. Holm
adjustment covers all selected task/classifier/treatment/metric combinations,
including unavailable planned comparisons. Choose the analysis and alpha before
inspecting p-values.

**Statistical limits:** with five nonzero pairs, the minimum exact two-sided
Wilcoxon p-value is **0.0625**, so five-fold results cannot reach alpha 0.05 even
before Holm adjustment. CV training sets also overlap, violating the independent
paired-differences assumption; inference is exploratory. Report effect sizes and
consistency, and do not interpret nonsignificance as equivalence or pool other
experiments to obtain significance. See the
[SciPy Wilcoxon documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)
for assumptions and tie/zero handling.

Outputs in the selected directory:

- `comparisons.csv`: available/unavailable hypotheses, effect sizes, raw and
  Holm-adjusted p-values, and significance flags.
- `paired_differences.csv`: matched fold values and differences used in tests.
- `E6_SUMMARY.md`: comparison counts, interpretation, and limitations.
- `manifest.json`: analysis plan, E1 provenance, input/source hashes, and versions.

E6 refuses to overwrite a nonempty output directory. Exit code 0 means every
planned comparison was available, regardless of significance; 1 means some were
unavailable; 2 means invalid inputs or conflicting outputs. Baseline-only E1
results cannot support comparisons—complete treatment runs first. E6 never
launches that sweep.

Run the synthetic checks, including native E1-to-E6 integration, with:

```bash
python -m unittest -v test_e6
```

## Shared scoring

`evaluate.py` requires NumPy, pandas, and scikit-learn. It also requires
imbalanced-learn and XGBoost because it imports shared constants from `config.py`,
which loads those training libraries. Scoring does not require the dataset.

```python
from evaluate import evaluate_predictions

result = evaluate_predictions(
    y_true=[0, 0, 1, 1],
    y_pred=[0, 1, 0, 1],
    task="binary",
    y_score=[0.1, 0.8, 0.4, 0.9],  # probability of attack (class 1)
    family_true=["Normal", "Normal", "Worms", "Shellcode"],
)

print(result.summary)
print(result.per_class)
print(result.per_family)
print(result.confusion_matrix)
```

Pass aligned, one-dimensional arrays. For pandas Series, indices must also
match. For a fitted model, select the `predict_proba` column corresponding to
class `1`; do not pass the whole probability matrix. Set any decision threshold
using training-side validation data before calling the scorer.

- `summary` includes macro-F1 over both binary classes, PR-AUC (trapezoidal),
  average precision (AP), ROC-AUC, confusion counts, and false positives per
  100,000 true normal connections. The example has one false alarm among two
  normal records, so its scaled false-alarm count is 50,000.
- `per_class` provides precision, recall, F1, true support, and predicted counts
  for labels `0` (normal) and `1` (attack), using zero for undefined class ratios.
- `per_family` provides support, detected attack counts, and detection recall for
  all nine attack families. A binary model cannot report family-specific
  classification precision. An absent family's detection recall is `NaN`.
- `y_score` and `family_true` are optional. Missing scores or a single true class
  produce `NaN` AUCs. Missing family labels produce unavailable family counts and
  recalls. With no true normal records, the false-alarm metric is `NaN`.
  `result.metadata["unavailable_metrics"]` explains unavailable results.

For multiclass family classification, pass family names and identify every
probability column explicitly:

```python
result = evaluate_predictions(
    y_true=["Normal", "Worms", "Shellcode"],
    y_pred=["Normal", "Shellcode", "Shellcode"],
    task="multiclass",
    y_score=[
        [0.8, 0.1, 0.1],
        [0.1, 0.3, 0.6],
        [0.1, 0.2, 0.7],
    ],
    score_labels=["Normal", "Worms", "Shellcode"],
    labels=["Normal", "Worms", "Shellcode"],  # this example's target universe
)

print(result.summary)
print(result.per_family[["classification_precision", "classification_recall", "detection_recall"]])
```

For fitted models, `score_labels` must match `predict_proba` column order,
usually `model.classes_`. Decode integer-encoded family names in `y_true`,
`y_pred`, and `score_labels` first, for example with a fitted label encoder's
`inverse_transform`. Each probability row must sum to one. A probability
DataFrame must also have columns matching `score_labels` and aligned row indices.

- Multiclass defaults to all ten project classes: `Normal` followed by
  `config.ATTACK_FAMILIES`. Set `labels` only to declare a smaller complete
  target universe; keep it identical across comparisons. It must include all
  observed true/predicted classes and all supplied score columns.
- Macro-F1 uses the declared class list, assigning absent classes zero F1.
  Consequently, perfect predictions on just three observed classes give 0.3
  macro-F1 under the default ten-class universe, or 1.0 with those three classes
  explicitly declared as the complete universe.
- Multiclass PR-AUC, AP, and ROC-AUC are unweighted macro averages of each
  declared class versus all the other records, including `Normal`. Each class's
  scores appear in `per_class` (and attack-family scores in `per_family`). If any
  declared class lacks positive/negative records or a probability column, its
  AUCs and the corresponding summary AUCs are `NaN`, with reasons in metadata.
  Missing classes are never silently removed from the average or given invented
  probabilities. Other classes' valid AUCs remain available.
- Multiclass `per_family` adds `classification_precision`,
  `classification_recall`, `classification_f1`, `predicted_count`, and AUCs.
  `detection_recall` measures any attack alert: a Worms record predicted as
  Shellcode counts as detected, but incorrectly classified.
- Summary confusion counts and false alarms always describe binary detection:
  `Normal` versus any attack. The returned `confusion_matrix` instead describes
  the requested classification task. In the example, Worms has detection recall
  1.0 and classification recall 0.0. No normal record produces a false alarm.

Run the binary and multiclass scoring checks without training models:

```bash
python -m unittest -v test_evaluate
```

## E1: imbalance benchmark

E1 has two implementation/entry-point files:

- `e1.py`: preprocessing, treatment pipelines, focal-loss classifiers,
  cross-validation, threshold selection, checkpointing, tables and figures.
  Other experiments can import `fit_detector()` or `run_cv()` from this module.
- `run_e1.py`: launches the experiment with command-line options.

`test_e1.py` contains the tests, and `requirements-e1.txt` lists dependencies.
Shared settings and scoring remain in `config.py` and `evaluate.py`.

E1 reads the **raw official training CSV**, not `processed/train_processed.csv`.
`preprocess.py` does not download data, and it does not need to be run before E1.
Obtain `UNSW_NB15_training-set.csv` from the
[official UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
(the linked SharePoint download may require sign-in), or use the same original
CSV as your teammates. Put it at `data/UNSW_NB15_training-set.csv`, or provide
`--train-path /path/to/UNSW_NB15_training-set.csv`. E1 never opens the official
testing CSV. Do not concatenate the two partitions.

Install E1 dependencies in your project environment:

```bash
python3 -m pip install -r requirements-e1.txt
```

Start with one classifier, one method and one training target:

```bash
python3 run_e1.py --classifiers decision_tree --methods none --tasks multiclass
```

For a smaller pilot, use a stratified training subset and a separate output
directory. The subset size is recorded, so sampled results cannot be silently
mixed with full-data results:

```bash
python3 run_e1.py --sample-size 20000 --classifiers decision_tree --methods none smote --tasks multiclass --out-dir results/e1_pilot
```

Run the complete benchmark or resume interrupted work:

```bash
python3 run_e1.py
python3 run_e1.py --resume
```

The full sweep has 26 valid classifier/method pairs for each training task:
four classifiers times six ordinary treatments, plus focal loss for MLP and
XGBoost. Decision Tree and Random Forest never receive focal loss. Both binary
and multiclass training are enabled by default. Five outer folds and two fits
per fold give 520 fits in total. Runtime is hardware-dependent; the command
prints progress and updates its remaining-time estimate after each outer fold.
Run a pilot before the full sweep. Models use the settings in `config.py`;
optional `--model-params overrides.json` accepts a mapping such as
`{"random_forest": {"n_estimators": 20, "n_jobs": 1}}`, recorded in the manifest.

Protocol:

- Only training data is deduplicated (exact rows, matching the shared default).
  Five folds are stratified by family. `StratifiedGroupKFold` keeps identical raw
  feature vectors in the same partition even if their family labels conflict.
  All methods reuse the same fold memberships and seed 42. A split missing a
  family fails explicitly instead of changing the evaluation population.
- An inner grouped validation fold (approximately 20% of each outer training
  partition) selects the attack threshold maximizing **binary macro-F1**, with
  ties favoring fewer alerts. Its provisional model sees only the inner training
  data. A fresh pipeline is then fitted on the whole outer training partition
  and evaluated on the untouched outer validation fold.
- Medians, protocol grouping, numeric scaling, encoders, class weights and
  resampling are fitted separately for each fit. IDs and both target columns
  are excluded from features. E1 has its own factory in `e1.py` because
  the shared pipeline cannot preserve categorical values for SMOTENC.
- Binary training balances the normal/attack target; multiclass training
  balances individual families. Report these as separate experiments rather
  than pooling their results. Multiclass detection uses `1 - P(Normal)` and the
  selected threshold, then chooses the highest-probability attack family when
  an alert is raised. Default argmax decisions are also scored and saved.
- Every result uses `evaluate.py`. Fold metrics are the primary estimates;
  PR/ROC figures pool out-of-fold scores and therefore need not equal the mean
  fold AUC. No threshold is chosen using an outer validation fold or final test
  labels. Hyperparameter selection using these CV results requires separate
  final evaluation on the still-reserved test partition.

Treatment details that must be reported:

- `smote` is **SMOTENC**, applied to scaled numerics plus original categorical
  fields before final one-hot encoding. `smote_enn` runs SMOTENC, encoding, then
  edited-nearest-neighbor cleaning. Sampling/cleaning that removes an entire
  training class is recorded as a failed fold, not repaired silently.
- `adasyn` runs imbalanced-learn's numerical ADASYN on encoded features and then
  projects each categorical dummy block to its largest component. This is an
  explicitly documented adaptation, not native categorical ADASYN. If the
  library's integer allocation produces zero synthetic records, that no-op is
  recorded. Other sampling failures remain errors. Definitions and mixed-data
  limitations: [imbalanced-learn documentation](https://imbalanced-learn.org/stable/over_sampling.html).
- `focal_loss` uses balanced class weights as alpha and gamma 2. XGBoost uses
  analytic gradients with diagonal Hessians clipped positive. The custom MLP
  uses ReLU, Adam, the configured hidden sizes, a softmax output (including binary
  training), and validation focal loss for early stopping. Its output and
  stopping criterion differ from sklearn's MLP and must be disclosed. Loss:
  [Lin et al., 2017](https://arxiv.org/abs/1708.02002); objective API:
  [XGBoost documentation](https://xgboost.readthedocs.io/en/stable/tutorials/custom_metric_obj.html).

Outputs under `results/e1/`:

- `manifest.json`: dataset fingerprint, source hashes, package versions,
  sampling choices, seeds, model overrides and protocol.
- `split_plan.json`: exact outer and threshold-selection row memberships.
- `fold_results.csv`: one row per training task/classifier/method/outer fold,
  selected threshold, tuned/default metrics, family detection recalls, runtime,
  warnings, sampling counts and explicit success/error status.
- `family_results.csv`: family metrics for tuned and default decisions.
- `family_summary.csv`: per-family mean/std, pooled recall, total support and
  paired recall differences against `none`, identifying the four rare families.
- `summary.csv`: mean/std across complete folds and paired differences against
  `none` for the same classifier, training task and fold IDs. Incomplete or
  undefined comparisons remain unavailable, not silently averaged over fewer
  folds. This is descriptive; E6 significance testing is a separate step.
- `checkpoints/`: immediate per-fold records, family tables and compressed
  out-of-fold predictions, with checksums. Resume validates the manifest and
  artifacts; it reruns failed/missing/corrupt folds. Changed data/code/settings
  require a new output directory. Additional classifier/method selections can
  be added with `--resume` when the core protocol is unchanged.
- `figures/`: pooled out-of-fold detection PR/ROC curves and rare-recall versus
  false-alarm plots for complete runs.

Reuse one method in another experiment (for example E3):

```python
from e1 import fit_detector, run_cv
from preprocess import load_raw
from evaluate import evaluate_predictions

train = load_raw("data/UNSW_NB15_training-set.csv").drop_duplicates()
cv = run_cv(train, classifier="random_forest", method="smote", task="multiclass")
print(cv.folds)

# E3 should filter the training family BEFORE any fitting or threshold selection.
seen_train = train[train.attack_cat != "Worms"]
detector = fit_detector(seen_train, classifier="random_forest", method="smote")
# For a separate E3 test evaluation: prediction = detector.predict(test_frame)
# result = evaluate_predictions(test_frame.label.to_numpy(), prediction.binary,
#     y_score=prediction.attack_score, family_true=test_frame.attack_cat.to_numpy())
```

Meaningful E1 tests use synthetic raw-format data, including all valid treatment
pairs, numerical checks of focal gradients/Hessians, preprocessing isolation,
group separation, threshold selection, paired folds, CLI outputs and resume:

```bash
python3 -m unittest -v test_evaluate test_e1
```
