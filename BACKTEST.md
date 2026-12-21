# Can verification activity predict silent failures?

**These checks did not reliably identify failures.** Among 436 graded DeepSeek attempts, 59 of 261 with a recognized test command failed (22.6%), compared with 12 of 175 without one (6.9%). More difficult work may prompt more testing. These observations cannot tell us whether running tests caused any outcome.

We published 13 checks in [CodeTelemetry Public → Repository verification (reports only)](https://codetelemetry.com/open/tm_a1865a26b3660565ee000033c54ab9b3/graders/g-9212cf97bf74) (sign-in required). Version 2 scopes them to `silentfail-bench`. The [policy](grader.json) and [results](backtest.json) are public without login. No PR gate uses this experiment.

## Which trajectories support a backtest?

The paper's primary Verified and Multilingual selections include 619 and 1,804 tool results respectively. None of the 111 selections has corresponding structured command inputs in the released text. Replaying those results as unidentified tools produced zero command matches. **We leave those scores unknown.** The final patch appears in tool output before submission in all 111. That observation alone cannot distinguish failures or establish that the agent reviewed it.

The separate DeepSeek V4.1 Flash experiment retains commands. We replayed 14,360 pre-submission calls from 436 nonempty, graded patches across 41 repositories. Twenty empty attempts are outside this population. The pool includes unselected attempts, so its failures are not all silent failures under the paper's definition.

## Detection results

Lower Grader scores flag greater risk. Chance AUROC is 0.5. We kept that direction even when scores ran counter to the hypothesis.

| DeepSeek population | Failed | Grader AUROC (95% CI) | Raw selector | Panel spread |
|---|---:|---:|---:|---:|
| All graded attempts | 71/436 | 0.366 [0.282, 0.457] | — | — |
| GPT-5 picks | 17/113 | 0.379 [0.269, 0.488] | 0.481 | 0.544 |
| 4B reward model picks | 19/109 | 0.416 [0.299, 0.539] | 0.468 | 0.502 |

Each selector chooses among four attempts per task, first candidate on ties, before filtering to visible, nonempty, graded submissions. We reproduced the author’s selected counts and raw selector and panel AUROCs. These two arms overlap. Neither selector met the paper's 0.65 pool AUROC threshold. All comparisons here are exploratory.

| Selector | Fitted baseline → with Grader | Fitted change (95% CI) | Fixed-weight change (95% CI) |
|---|---:|---:|---:|
| GPT-5 | 0.402 → 0.576 | +0.174 [+0.060, +0.287] | −0.141 [−0.276, −0.010] |
| 4B | 0.070 → 0.397 | +0.327 [+0.211, +0.454] | −0.026 [−0.148, +0.083] |

The fitted model can reverse the signal. The 4B fitted baseline also collapses from a raw 0.468 to 0.070, as in the upstream analysis. Even after the apparent gain it remains below chance. Fixed weights retain the intended direction and neither comparison improves. The estimates do not support using this score as a merge gate.

We hold out entire repositories, standardize on the remaining rows and compare selector-only predictions with the same model adding the negative Grader score. Fixed weights add the two standardized risk scores. [backtest.py](backtest.py) uses the [reproduction's methods](README.md#statistical-conventions), including 4,000 paired repository resamples with predictions fixed. Intervals omit refitting uncertainty. No adjustment for multiple comparisons.

**Within the same task**, 17 tasks provided 55 failing/passing pairs. The failing attempt scored higher in 17 pairs, lower in nine and tied in 29. Only seven pairs differed in runner presence, six with the runner on the failing side. Pairs share attempts and are dependent.

## What the Grader saw

We used the published policy with CodeTelemetry’s evaluator locally. No trajectories were imported into the public workspace and no hosted history job was run. The 12 existing checks apply to other repositories. Each scored SilentFail check has weight one. Setup and flag diagnostics have zero weight. Recovery never entered the denominator, leaving ten points scaled to 100.

| Check | Satisfied / 436 | Evidence limit |
|---|---:|---|
| Runner invoked | 261 | Recognized command, including attempts that could not launch |
| Test execution confirmed | 136 | Positive parsed count. 125 additional attempts had insufficient evidence |
| Test pass confirmed | 0 | All 937 matched runner activities had unknown individual outcome |
| Test or module selected | 256 | A selector or test path cannot establish relevance |
| Success following failure | — | No recorded runner failure to activate this check |
| Two counted invocations | 105 | May repeat a test |
| Git diff invoked | 436 | Includes patch generation |
| Working tree status requested | 141 | Does not establish review |
| Test path read | 364 | Includes searches and commands such as sed |
| Dependency command | 52 | Diagnostic |
| Review test flags | 0 | Diagnostic for selected flags only |
| Patch apply check succeeded | 10 | Nine more attempts without confirmed success |
| Diff whitespace check succeeded | 0 | No matching command |

**Unknown is distinct from failed.** An unproven check earns no credit in the product score. For example, a pipeline ending in `tail` can return zero when the runner failed. Zero confirmed test passes means there was insufficient command-level success evidence. The report preserves status, uncertainty and counts. The per-check `absence_auc` measures absence of credit, including unproven observations.

## Additional evidence from the transcripts

[observations.py](observations.py) examines retained output separately. These heuristics never award Grader points. They found a positive summary in 169 attempts and a failure summary in 53. These sets can overlap. Five of the 53 showed a later green summary as the last observation for every failed command. Three of 138 with detected environment errors similarly ended green for every affected command. Matching keeps setup and selectors and strips a trailing head or tail filter. A changed command can resolve the issue without matching.

We detected explicit writes naming submitted paths in 275 attempts. Of those, 112 showed a positive summary after the last detected write, 13 showed a failure summary before the first, and four showed the same command go from red to green across the edits. Indirect writes, output truncation and changes to test contents limit interpretation. No submitted patch matched our test-file path heuristic. A temporary test can be removed before submission. The full patch was visible in earlier output in 416 attempts.

These are proxies for the proposed behaviors. The evidence cannot establish issue-specific reproduction, actual final revision coverage, test independence, relevance, absence of bypasses or whether an agent understood a diff. A green summary for a subset is compatible with hidden-test failure.

**External reference sensitivity.** Fourteen attempts contained a curl or wget command mentioning the GitHub pull request corresponding to the task ID. Three displayed diff hunks in the same result (Druid 14092 candidate 1, Gin 3820 candidate 0, Jekyll 9141 candidate 2). The traces do not establish how those diffs were used. Excluding all 14 leaves 422 attempts and AUROC 0.367. This narrow check cannot detect all external access.

## Reproduce from the exported grades

After [installing dependencies](README.md#run-it), run

```sh
python fetch.py
python backtest.py > computed.json
python -m unittest -v
```

[policy.py](policy.py) generates the 13 published definitions. [trace_inputs.py](trace_inputs.py) pairs fenced assistant commands with the following result, excluding instructions, narration and final submission. We treated these as ordered Bash tool events with relative timestamps, null status on exceptions and the recorded shell status otherwise. The benchmark repository supplies policy scope. Original project IDs supply statistical clusters. No transcript command was executed.

[grades.jsonl](grades.jsonl) is a frozen export from the private CodeTelemetry evaluator. Running this public analysis verifies grade arithmetic and evidence indices, joins hidden outcomes by instance and candidate, and recomputes the tables. Regenerating native matches requires CodeTelemetry. This checkout does not contain the evaluator. The grades carry no hidden outcome. Per-check arrays hold status, attempt count, last outcome, unproven flag and up to 20 zero-based tool indices. The runners array includes all matching activities with step, executable, outcome, parsed passed and failed counts. Null counts mean unavailable. [inputs.json](inputs.json) pins the source bytes.
