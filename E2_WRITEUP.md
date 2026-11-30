# E2: Rare-family thresholds (O2)

E2 measures how attack detection changes as training examples of Worms,
Shellcode, Backdoor, or Analysis are removed. `e2_rare_family.py` reduces one
family at a time, leaves all other families unchanged, and compares a full-data
baseline with 5%, 1%, 0.5%, and 0.1% retention. The default grid includes all four
shared classifiers, six implemented imbalance methods, and subsampling seed 0. Focal 
loss is excluded because the shared configuration does not implement it.

## Sampling and tiny families

Counts are rounded to the nearest integer (half upward), with a minimum of one
record. Zero examples would be the E3 experiment instead. The code deliberately
does not use `MIN_RARE_RECORDS=6`: that would collapse all Worms levels into the
same experiment. Requested fraction, original count, and actual retained count
are saved in every row. Subsets are nested across levels within the seed and
are identical across classifiers and balancing methods.

With E3's deduplicated training data, the final-fit counts are:

| Family | Full | 5% | 1% | 0.5% | 0.1% |
|---|---:|---:|---:|---:|---:|
| Worms | 127 | 6 | 1 | 1 | 1 |
| Shellcode | 1,091 | 55 | 11 | 5 | 1 |
| Backdoor | 1,535 | 77 | 15 | 8 | 2 |
| Analysis | 1,594 | 80 | 16 | 8 | 2 |

Fold training counts are smaller. Fixed-neighbor SMOTE/ADASYN/SMOTE-ENN require
at least six examples of each class **within every training fold**; configurations
that cannot satisfy that requirement are recorded as `unsupported`. Other
estimator/resampler ValueErrors are recorded as `failed`, with the exception
message. Neither status is turned into zero recall or included in averages.
Adaptive neighbor counts would introduce a second experimental variable, so
the shared setting is preserved. MLP early stopping may also fail at tiny counts.

## Validation and scoring

Five stratified folds are generated from the unreduced official training
partition. Reduction happens only on each fold's training rows, so validation
retains its original family distribution. A family classifier is fitted, making
resampling act on family imbalance. Attack score is `1 - P(Normal)`.

The threshold maximizes attack F1 over pooled out-of-fold predictions; ties
choose the highest threshold. A fresh model is then fitted on the reduced full
training partition and evaluated on the unchanged test set at this threshold.
Test labels never choose thresholds or configurations. CV rows use the pooled
threshold and are diagnostic, not an independent estimate of threshold-selection
performance or inputs for an unbiased significance claim.

Shared `evaluate.py` supplies binary macro-F1, PR-AUC, average precision, ROC-AUC,
and false positives per 100,000 normal connections. `family_detection_recall`
means the tuned detector alerted on the family, regardless of predicted family.
`family_classification_recall` instead measures correct multiclass argmax labels;
it is independent of the tuned attack cutoff.

## Data modes and limitations

Default: `--raw` reads the configured official CSV paths, removes exact
within-partition duplicates, and fits preprocessing separately on each reduced
training fold. The final preprocessor is fitted only on reduced full training.
As in E3, train/test feature overlap is retained; see the preprocessing report
and E3 caveat when interpreting generalization.

Explicit exploratory mode: `--processed --processed-dir processed` reuses E3's processed data without requiring
its PR to merge. This is compatible with E3, but its encoder, medians, and protocol
grouping were fitted on the entire training partition. Consequently preprocessing
is not strictly isolated from validation, and it includes records later removed
by E2. This limitation is recorded in the experiment manifest. Scaling and
resampling still fit only on each reduced training fold. Use raw mode for the
strict validation protocol.

At the smallest levels, multiple requested fractions represent the same actual
sample count. They do not supply independent evidence of a finer detection
floor. The baseline is deterministic and repeated for paired comparisons; those
repeats do not measure model-seed uncertainty. Plot error bars are sample standard
deviations across the subsampling seed, not confidence intervals. Worms has only 44
test records in E3's data, so a single changed prediction changes recall by about
2.27 percentage points. A breakdown should be judged together with paired recall
changes and false alarms; the proposal does not specify a universal recall cutoff.
The generated `_floors.csv` makes an explicit operational choice: a mean
attack-detection recall decrease of at least 0.10 from the paired full baseline
is a breakdown (`--breakdown-drop` changes that criterion). It reports the first
tested fraction meeting that criterion as retention falls, the minimum actual
count tested, and the success of the seed. Missing configurations do not
establish successful detection below that floor. This brackets observed behavior
on the tested grid and does not establish a precise minimum sample requirement.

## Reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_e2 test_evaluate
# Exploratory grid using E3-compatible processed data:
.\.venv\Scripts\python.exe e2_rare_family.py --processed
# Strict fold-local preprocessing, with official CSVs in data/:
.\.venv\Scripts\python.exe e2_rare_family.py --raw --out results/e2_raw.csv
# Small real-data verification:
.\.venv\Scripts\python.exe e2_rare_family.py --processed --families Worms --classifiers decision_tree --methods none --levels 0.05 --seeds 0 --out results/e2_check.csv
```

Each completed configuration is appended to the results CSV; rerunning skips
saved configuration keys. CV rows are deduplicated during resume. A manifest
fingerprints data, shared configuration, and runner source to prevent mixing
incompatible experiments; use a new output path after changing them. Unsupported
and failed configurations are also skipped on resume; choose a new output path
to retry after resolving their cause.

Outputs next to the requested CSV are `_summary.csv` (mean, sample SD, count),
`_paired.csv` (seed-matched changes from the full baseline), `_unavailable.csv`,
`_floors.csv` (observed breakdowns under the explicit recall-loss criterion),
and one recall-versus-actual-count PNG per classifier. All experiment results
remain in the ignored `results/` directory. The full grid requires 1,440
configurations, up to 8,640 model fits before unsupported cases are excluded.

## Verification

The implementation passes 44 tests covering shared scoring, all four classifier
interfaces, all six implemented methods on synthetic data, family-preserving
subsampling, raw preprocessing with unseen categories, validation threshold
selection, unavailable configurations, CSV outputs, and resume deduplication.

A real-data check using E3's processed data ran the unbalanced Decision Tree on
Worms with seed 0, at full size and 5% retention (threshold 0.5 in both):

| Retention | Actual Worms training examples | Detection recall | Correct-family recall | False alarms per 100k normal |
|---|---:|---:|---:|---:|
| Full | 127 | 0.9545 | 0.5227 | 24,229.7 |
| 5% | 6 | 0.9545 | 0.0455 | 24,434.3 |

This illustrates why detecting an attack and naming its family are reported
separately. It is a pipeline check, not an E2 finding.

## Results (seed 0)

These results use strict raw mode (fold-local preprocessing) and subsampling
seed 0. They cover all six implemented methods: 4 families × 4
classifiers × 6 methods × 5 retention levels, or 480 configurations. Of these,
378 succeeded, 96 were unsupported by design, and 6 failed.

The run is equivalent to `run_e2.py --raw --seeds 0 --out results/e2_raw.csv`.
For speed, it was split into one parallel job per classifier and method, then
merged. The full-data baseline was fitted once per classifier and method, then
reused for every family and seed. Its six fits are identical in each case, and
all 16 baseline false-alarm rates match across families.

![Correct-family recall and false alarms against rare-family retention, by balancing method](figures/e2_rare_family_tradeoff.png)

Means over 4 classifiers and 4 families at each retention level. FA is false
alarms per 100,000 normal test connections. Actual retained counts are in the
table under "Sampling and tiny families".

| Method | Kept | Detection recall | Correct-family recall | FA | Binary macro-F1 |
|---|---|---:|---:|---:|---:|
| None | All | 0.985 | 0.362 | 26,484 | 0.820 |
| | 5% | 0.978 | 0.029 | 26,350 | 0.821 |
| | 1% | 0.979 | 0.004 | 27,033 | 0.818 |
| | 0.5% | 0.976 | 0.002 | 26,698 | 0.819 |
| | 0.1% | 0.978 | 0.000 | 26,873 | 0.818 |
| Class weights | All | 0.983 | 0.604 | 28,716 | 0.807 |
| | 5% | 0.980 | 0.159 | 28,800 | 0.806 |
| | 1% | 0.978 | 0.023 | 27,670 | 0.812 |
| | 0.5% | 0.979 | 0.018 | 28,368 | 0.809 |
| | 0.1% | 0.979 | 0.007 | 27,939 | 0.811 |
| Undersampling | All | 0.988 | 0.624 | 37,233 | 0.762 |
| | 5% | 0.993 | 0.555 | 49,190 | 0.684 |
| | 1% | 0.987 | 0.391 | 64,727 | 0.564 |
| | 0.5% | 0.988 | 0.380 | 65,269 | 0.560 |
| | 0.1% | 0.896 | 0.201 | 70,391 | 0.514 |

At 0.1%, undersampling averages 12 runs, not 16. MLP also lacks the 1% and
0.5% Worms runs (see Coverage below).

**Detection does not need many examples.** With no balancing or class weights,
the tuned detector still flagged 0.976–0.985 of the reduced family's test
records at every level. That held even with one Worms or Shellcode training
example, and false alarms stayed flat. Most of these records were flagged
under another attack family's label. Under the runner's operational breakdown
rule (mean detection-recall drop ≥ 0.10 from the paired full baseline), only
four of 48 classifier–method–family curves broke down:

- Decision Tree, no balancing, Shellcode: at 1% (11 examples), a drop of 0.103.
- Undersampling, Analysis, at 0.1% (2 examples): Decision Tree, Random Forest,
  and XGBoost, with drops of 0.27–0.35.

**Naming the family needs many examples.** Correct-family recall fell sharply
from the first reduction, as the next table shows.

| Family | None: all → 5% | Class weights: all → 5% | Undersampling: all → 5% |
|---|---|---|---|
| Worms (127 → 6) | 0.307 → 0.011 | 0.733 → 0.165 | 0.858 → 0.540 |
| Shellcode (1,091 → 55) | 0.682 → 0.085 | 0.814 → 0.269 | 0.853 → 0.739 |
| Backdoor (1,535 → 77) | 0.219 → 0.015 | 0.605 → 0.118 | 0.510 → 0.423 |
| Analysis (1,594 → 80) | 0.241 → 0.004 | 0.266 → 0.086 | 0.276 → 0.518 |

At 1% and below, no balancing and class weights named almost none of the
family (≤ 0.06 per family). Class weights helped most at full size, as in E1.
At 5% it helped mainly with the MLP (0.441, against 0.042–0.095 for the three
tree models).

**Undersampling keeps names, but at a large cost.** `RandomUnderSampler`
reduces every class to the size of the smallest. When a rare family keeps only
1–16 examples, the entire resampled training set is roughly 10–160 records. Such
a model names the rare family more often (0.38 at 0.5%), but it labels much
more traffic as attacks. False alarms rose from 37,233 to 64,727 at 1% and
70,391 at 0.1%, and binary macro-F1 fell from 0.762 to 0.514. The tuned
thresholds rose with them, from 0.77 to 0.91, against about 0.47 for no
balancing and 0.72 for class weights. Detection also fell at 0.1% (0.896),
which produced the three Analysis breakdowns.

**SMOTE and ADASYN behave like class weights.** Fixed `k=5` neighbors require
at least six examples of every class in each training fold. As a result, these
methods are `unsupported` for every reduced Worms level, for Shellcode at
0.5% and 0.1%, and for Backdoor and Analysis at 0.1%. Each method has 48
successful and 32 unsupported configurations. To avoid comparing different
cells, the next table pairs each run with class weights on the same family,
classifier, and level.

| Kept | Cells | Named: SMOTE / ADASYN / class weights | FA: SMOTE / ADASYN / class weights | Detection: SMOTE / ADASYN / class weights |
|---|---:|---|---|---|
| All | 16 | 0.554 / 0.503 / 0.604 | 28,570 / 30,217 / 28,716 | 0.985 / 0.986 / 0.983 |
| 5% | 12 | 0.102 / 0.091 / 0.158 | 28,390 / 28,650 / 28,545 | 0.981 / 0.985 / 0.973 |
| 1% | 12 | 0.017 / 0.020 / 0.027 | 28,273 / 28,473 / 27,415 | 0.978 / 0.986 / 0.976 |
| 0.5% | 8 | 0.002 / 0.003 / 0.012 | 27,917 / 28,345 / 27,810 | 0.983 / 0.987 / 0.986 |

Oversampling did not keep the family name any better than reweighting.
Correct-family recall collapsed just as quickly as with class weights, and false
alarms stayed near the unbalanced level (about 28–30k). Detection never broke
down: none of the 24 SMOTE or ADASYN classifier–family curves met the 0.10 rule.

Class weights have a higher average because of the MLP. At 5%, MLP with
class weights named 0.441, against 0.134 with SMOTE and 0.117 with ADASYN. For
the three tree models, SMOTE and ADASYN were slightly ahead of class weights at
5%:

- Decision Tree: 0.108 (SMOTE) and 0.096 (ADASYN), against 0.095.
- Random Forest: 0.088 and 0.074, against 0.042.
- XGBoost: 0.077 and 0.078, against 0.059.

Across all reduced cells, SMOTE named better than class weights in 15 of 32 and
worse in 12; ADASYN did so in 15 and 13. Neither method is consistently better
than class weights. Because oversampling builds the class from its few remaining
examples, it cannot recover information that the subsampled family no longer
contains. With full data, both were behind class weights, and ADASYN raised
false alarms the most (30,217).

**SMOTE-ENN names slightly more, but costs more false alarms.** SMOTE-ENN has
the same fixed-`k` limits as SMOTE: 48 successful and 32 unsupported
configurations. The next table makes the same matched-cell comparison with class
weights.

| Kept | Cells | Named: SMOTE-ENN / class weights | FA: SMOTE-ENN / class weights | Binary macro-F1: SMOTE-ENN / class weights |
|---|---:|---|---|---|
| All | 16 | 0.570 / 0.604 | 33,835 / 28,716 | 0.781 / 0.807 |
| 5% | 12 | 0.133 / 0.158 | 33,088 / 28,545 | 0.785 / 0.807 |
| 1% | 12 | 0.049 / 0.027 | 33,313 / 27,415 | 0.784 / 0.813 |
| 0.5% | 8 | 0.010 / 0.012 | 32,620 / 27,810 | 0.789 / 0.813 |

SMOTE-ENN named better than class weights in 19 of 32 reduced cells, but by
small margins, and it still collapsed below 1%. It was the only oversampler
ahead of class weights on average at any level: 0.049 against 0.027 at 1%. It
paid about 5,000 extra false alarms per 100,000 normal connections at every
level and had the lowest binary macro-F1 among the non-undersampling methods.
Detection stayed between 0.972 and 0.987, and none of its 12 classifier–family
curves met the breakdown rule; the largest mean loss was 0.066.

Overall, removing rare-family training data barely affects whether those
attacks are detected. It strongly affects whether they are correctly
identified. No balancing method kept identification at small sizes without a
large cost. Class weights, SMOTE, ADASYN, and SMOTE-ENN followed the same
collapsing curve, and SMOTE-ENN's small gains cost extra false alarms.
Undersampling kept more names, but its false alarms nearly doubled. This matches E1 (balancing changes naming, not flagging)
and E3 (undersampling trades false alarms for recall).

**Coverage** (from `results/e2_raw_coverage.csv`):

| Method | OK | Unsupported | Failed |
|---|---:|---:|---:|
| None | 80 | 0 | 0 |
| Class weights | 80 | 0 | 0 |
| Undersampling | 74 | 0 | 6 |
| SMOTE | 48 | 32 | 0 |
| ADASYN | 48 | 32 | 0 |
| SMOTE-ENN | 48 | 32 | 0 |

All six failures are MLP with undersampling, at the smallest sizes: MLP early
stopping could not form a validation split from so few resampled rows.
Unsupported configurations are fixed-k resampling with too few examples per
fold, as designed. The 32 unsupported configurations per oversampler are every
reduced Worms level, Shellcode at 0.5% and 0.1%, and Backdoor and Analysis at
0.1%.

## Status and scope

- The official raw CSVs (175,341 training and 82,332 test rows, no missing
  values, no binary/family label inconsistencies) are expected at
  `data/UNSW_NB15_training-set.csv` and `data/UNSW_NB15_testing-set.csv`.
  The `data/` directory is gitignored.
- The runner and reporting pipeline are complete. Seed-0 results are
  complete for all six implemented methods (see Results).
- Focal loss is excluded. The proposal limits it to XGBoost and the shared
  configuration does not implement it.
- Fixed-k resampling cannot run on the tiniest samples; these cases are reported
  as `unsupported` rather than changing the experiment's sample sizes.
- CV metrics are threshold-selection diagnostics, not independent evidence for
  E6, which needs its own nested validation design.
- `--processed` mode reuses E3's processed CSVs and is exploratory only; it does
  not require E3's branch to be merged.
- `run_e2.py` wraps the runner with bounded native-library threading.
