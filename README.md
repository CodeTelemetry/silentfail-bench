# SilentFail-Bench reproduction

Does disagreement among four critics help catch a coding agent's failures after a selector has chosen its best attempt?

This is CodeTelemetry's independent statistical reproduction of Joseph Morante's [*Auditing the Winner*](https://arxiv.org/abs/2612.22849) (December 2026). It uses the [author's released observations](https://github.com/morantejr/silentfail-bench/tree/26ec8ff5059dde62295ed876fbd28b036764493f/silentfail_bench/data) and fresh analysis code. It does not rerun agents, reward models, or SWE-bench tests.

**On Verified, adding disagreement changed failure detection AUROC by −0.076** (95% repository bootstrap interval −0.157 to +0.077). This reproduces the paper's primary Verified estimate. The interval includes both zero and the paper's +0.05 threshold for a useful gain. The public inputs support only a partial reproduction on Multilingual.

## CodeTelemetry extension

[Read the Grader backtest](BACKTEST.md) or [inspect the 13 checks](grader.json). In a separate exploratory analysis of 436 DeepSeek attempts, low Grader scores predicted failure with AUROC **0.366**. The primary 111 selections lack paired command inputs. Run `python backtest.py` after the setup below to reproduce the analysis from exported grades.

## Run it

Use Python 3.12 with an internet connection for the first run. No API keys, GPU or Docker required.

```sh
git clone https://github.com/CodeTelemetry/silentfail-bench.git
cd silentfail-bench
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output computed.json
python -m unittest -v
```

[fetch.py](fetch.py) downloads about 79 MiB of JSON and JSONL to the ignored `inputs/` directory. Every run verifies the [SHA-256 manifest](inputs.json). After the initial download, use `python reproduce.py --offline`. Compare with [results.json](results.json), the recorded run. Tests compare against published values at the reported precision. The analysis never reads the recorded results or imports upstream code.

## Recomputed findings

| Quantity | Verified | Multilingual |
|---|---:|---:|
| Selected, submitted, gradable attempts | 34 | 77 |
| Repositories | 9 | 37 |
| Silent failures | 12 (35.3%) | 35 (45.5%) |
| Lines added AUROC | 0.665 | 0.508 |
| Single judge AUROC (gpt-6-sol) | 0.826 | 0.776 |
| Two-judge disagreement AUROC (sol and luna) | 0.415 | 0.409 |
| Selector AUROC (negated score) | 0.621 | unavailable |
| Four-critic disagreement AUROC | 0.508 | unavailable |

A silent failure is a selected attempt that passed the submission filter but failed the recorded project tests. The Verified file contains 41 selections, of which 34 qualify. For Multilingual we recover the selected index from each group of four attempts, exclude 30 empty patches from 114 selections, then remove seven test infrastructure errors. The combined population has 47 failures in 111 attempts across 46 repositories.

### Table 5 on Verified

| Estimator | Selector | With panel | Change | 95% interval |
|---|---:|---:|---:|---:|
| Leave one repository out | 0.527 | 0.451 | −0.076 | [−0.157, +0.077] |
| Five repository folds | 0.644 | 0.455 | −0.189 | [−0.283, +0.067] |
| Fixed unit weights | 0.614 | 0.583 | −0.030 | [−0.165, +0.245] |

The within-repository estimate is −0.152 over 22 rows in the three repositories with both outcomes. We report its point estimate only. Changes are computed before rounding.

### Other checks

- **Selection control (§4.1).** On the same 31 Verified instances, the selector ranked failures at 0.810 among randomly chosen alternatives and 0.611 among selected attempts. Random candidate indices come from the model labels in the test report.
- **Post hoc judge comparison (Table 9).** On Verified, adding the strong judge to the selector with fixed weights changed AUROC by +0.144. Adding the four-critic spread to that judge changed it by −0.129. The judge alone reached 0.788 pooled.
- **Agent comparison (Amendments 13–14).** DeepSeek had 20 empty patches and 71 failed tests in 456 attempts (20.0%). The gpt-5-mini comparison had 66 failures in 114 attempts (57.9%). The attempt counts per task differ. Among 436 graded DeepSeek attempts, the strongest of eight critics reached 0.619 AUROC, below the 0.65 selector threshold. This comparison is descriptive.

## Missing observations

The [upstream Multilingual directory](https://github.com/morantejr/silentfail-bench/tree/26ec8ff5059dde62295ed876fbd28b036764493f/silentfail_bench/data/replication_multilingual) lacks `replication_scored.jsonl`, referenced by the [author's estimator](https://github.com/morantejr/silentfail-bench/blob/26ec8ff5059dde62295ed876fbd28b036764493f/silentfail_bench/scripts/verify_and_robustify.py). The bundle records the winner but omits its selector and four audit scores. Multilingual and pooled `table5` and `table9` therefore return `null`. **The paper's pooled +0.12 upper bound remains unverified here.**

With the original scored rows in the same schema as Verified, run

```sh
python reproduce.py --multilingual-scores /path/to/replication_scored.jsonl --output supplemented.json
```

The loader checks the population, selected indices, repositories, split, labels and recomputed disagreement, and records the supplemental file hash. The supplement path has been tested with Verified rows as a fixture. Other experiments such as context-window sweeps, failure taxonomies and the full selector sweep are outside this analysis.

## Statistical conventions

[reproduce.py](reproduce.py) joins observations by instance and candidate. [metrics.py](metrics.py) treats failure as positive and gives half credit for ties. The primary panel uses the sample standard deviation of four empirical percentile ranks. Each reference distribution uses the original training split for that benchmark. For the separate two-judge analysis, rank failure probabilities before taking the spread.

Each held-out model standardizes features on its training folds. Logistic fits minimize summed log loss with an L2 penalty of 0.01 including the intercept. Fixed weights sum standardized failure-oriented scores. Five-fold assignment shuffles sorted repositories with seed 0 and deals them round-robin. The paired percentile bootstrap resamples whole repositories with replacement, holds predictions fixed and skips single-class draws. Table 5 uses 4,000 draws (seed 11 for logistic and 12 for fixed weights). Table 9 uses 2,000 draws (seed 0) and compares against the raw baseline score. Nine Verified clusters limit interval precision.
