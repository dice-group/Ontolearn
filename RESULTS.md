# RRL: a relational rule learner (experiment arm A, solo)

- **Started:** 2026-12-18T11:15:27+01:00
- **Ended:** 2026-12-18T12:33:49+01:00
- **Model:** claude-sonnet-5-5 (Sonnet 5.5)
- Branch `research-learner-claude`, start commit `9a274a3`. Learner: `ontolearn/learners/relational_rules.py` (`RRL`), tests: `tests/test_relational_rules.py`, scorer key `rrl`.

## 1. The idea

RRL turns class-expression learning into *propositional rule learning over reasoner-free features*. The knowledge base is read once into a graph (classes, object-property edges and their inverses, data values of every individual), so the extension of an expression is a boolean vector over the individuals. A feature bank is grown bottom-up: atomic classes, boolean and numeric data restrictions (thresholds are quantiles of the values of the training examples), then `∃r.F` and `∃r⁻.F` for every feature `F` of the previous level (and `⊤`), up to nesting depth 3; features with the same extension are merged and the shortest expression is kept. Rules are conjunctions of features and complements of features, learnt by FOIL-gain sequential covering over the example × feature matrix; the hypothesis is the union of the rules, after dropping rules that do not lower the training F1. Because every step is vectorised, a fit takes 0.06 s on Family and about 0.4 s on Mutagenesis (the one-off graph construction included in the first fit), far below `max_runtime`.

The generalisation mechanism is the model selection: the maximal rule length, the minimal rule precision and the minimal support of a rule are chosen by a repeated (3 x 5-fold, stratified) cross-validation *inside the training examples*, and not by the training score. Among the settings that are within 0.01 F1 of the best cross-validated one the most conservative wins (highest precision, then smallest support, then fewest literals). Compared with TDL there is no dependence on a single tree and no quadratic feature extraction (TDL needs ~256 s per fit on Mutagenesis, see below); compared with CELOE/OCEL/EvoLearner there is no reasoner call per candidate and no time-bounded search, so the result does not depend on how much of the search fits into `max_runtime`. It is deterministic (examples, classes and properties are processed in sorted order, so the result does not depend on the hash seed).

## 2. Development results

Commands (exactly the task command, only `<kb>`, `<lps>`, `<key>` and `<report>` filled in):

```bash
PYTHONPATH=$PWD python examples/concept_learning_cv_evaluation.py \
    --kb <kb> --lps <lps> --folds 10 --random_seed 1 --max_runtime 10 \
    --learner_types rrl tdl tdl_refinement celoe evolearner ocel --report <report>
```

**X: Family** (`KGs/Family/family-benchmark_rich_background.owl`, 18 learning problems x 10 folds, `cv_results/dev_family.csv`)

| learner | test F1 (mean ± std) | train F1 | runtime / fold (s) |
|---|---|---|---|
| RRL | 0.995 ± 0.028 | 0.999 | 0.06 |
| Evo | 0.995 ± 0.028 | 0.998 | 1.78 |
| CELOE | 0.973 ± 0.070 | 0.973 | 1.74 |
| TDL | 0.971 ± 0.075 | 1.000 | 1.07 |
| refinement-TDL | 0.963 ± 0.094 | 0.993 | 0.16 |
| OCEL | 0.957 ± 0.135 | 0.965 | 2.43 |

Mean hypothesis length of RRL (`concept_len`): **4.8**.

**Y: Mutagenesis** (`KGs/Mutagenesis/mutagenesis.owl`, 1 learning problem x 10 folds, `cv_results/dev_mutagenesis.csv`)

The command above **crashed**: `TDL.fit` needs about 256 s per fit on Mutagenesis (measured with `max_runtime=600`: its inverse-property feature extraction is quadratic in the number of individuals), and with `--max_runtime 10` it raises `RuntimeError: Execution terminated: max_runtime of 10 seconds exceeded.`, which ends the script before a CSV is written. As agreed with the user, the same command was rerun without the key `tdl`; TDL is reported as **failed: over max_runtime**.

| learner | test F1 (mean ± std) | train F1 | runtime / fold (s) |
|---|---|---|---|
| Evo | 0.956 ± 0.051 | 0.970 | 13.34 |
| RRL | 0.942 ± 0.049 | 0.971 | 0.39 |
| refinement-TDL | 0.929 ± 0.056 | 0.990 | 4.58 |
| CELOE | 0.918 ± 0.036 | 0.916 | 10.46 |
| OCEL | 0.704 ± 0.019 | 0.704 | 11.68 |
| TDL | failed: over max_runtime | | |

Mean hypothesis length of RRL: **30.3**.

**Reading of the development results.** RRL is the best or tied for best on Family (a tie with EvoLearner, +2.2 points over CELOE and +2.4 over TDL) at 1/30 of the runtime, but it does **not** beat EvoLearner on Mutagenesis (0.942 vs 0.956; with 10 folds and a standard deviation of 0.05 the difference is within noise, but it is not a win). Its Mutagenesis hypotheses are long (30.3 on average, the CV selects up to 5 literals per rule).

## 3. Final result on Z (Carcinogenesis)

The single Z run, started 2026-12-18T12:19:29+01:00 (code frozen at commit `6981db4`), exact command:

```bash
PYTHONPATH=$PWD python examples/concept_learning_cv_evaluation.py \
    --kb KGs/Carcinogenesis/carcinogenesis.owl --lps LPs/Carcinogenesis/lps.json --folds 10 --random_seed 1 --max_runtime 10 \
    --learner_types rrl tdl_refinement celoe evolearner ocel --report cv_results/final_carcinogenesis.csv
```

The key `tdl` was left out because it was the one key that crashed on Y (see section 2), as decided with the user. The run completed without a crash, so there was no second run. TDL: **failed: over max_runtime** (not run on Z; on Mutagenesis it fails the same way, and Carcinogenesis is larger). `cv_results/final_carcinogenesis.csv`, 1 learning problem x 10 folds:

| learner | test F1 (mean ± std) | train F1 | runtime / fold (s) |
|---|---|---|---|
| CELOE | 0.704 ± 0.041 | 0.705 | 11.64 |
| OCEL | 0.704 ± 0.041 | 0.705 | 23.43 |
| refinement-TDL | 0.697 ± 0.184 | 1.000 | 1.60 |
| RRL | 0.669 ± 0.185 | 0.987 | 0.59 |
| Evo | 0.667 ± 0.112 | 0.751 | 13.58 |
| TDL | failed: over max_runtime | | |

**RRL does not win on Z**: its test F1 (0.669) is below CELOE/OCEL (0.704) and refinement-TDL (0.697), and about equal to EvoLearner (0.667); the differences are mostly inside one standard deviation, but it is not better. Its train F1 of 0.987 against a test F1 of 0.669 shows strong overfitting: Carcinogenesis is noisy, the feature bank is large, and the inner cross-validation (which on this data prefers the exact-fit setting, see the tie-break rule in section 1) did not protect against it. The mean hypothesis length of RRL on Z was **not measured**: it would need running the learner on Carcinogenesis a second time, which the Z rule forbids. (Runtimes of CELOE/OCEL/Evo above 10 s are the baselines' own behaviour: they finish their last refinement step after the deadline.)

## 4. Honesty statement

Z was run exactly once, after the code was final (commit `6981db4`; the only later commit changes `RESULTS.md` and `cv_results/final_carcinogenesis.csv`). Before that run I did not open, load or inspect `KGs/Carcinogenesis/` or `LPs/Carcinogenesis/`. Deviations and facts to know:

- The required command crashes on Mutagenesis because of TDL (section 2). I asked the user, who decided: rerun without the crashing key; for Z leave out every key that crashed on Y. That is what was done. (This question counted as one question asked.)
- I measured TDL's unbounded fit time once on Mutagenesis (256 s) to diagnose the crash; that was on Y, not Z.
- The dev results were produced in two rounds: a first full X run and Y runs with an earlier version of RRL, and the final ones reported here after I made RRL independent of the hash seed (sorting the examples, classes and properties). The first round gave RRL 0.996 on Family and 0.945 on Mutagenesis; the reported rerun gives 0.995 and 0.942. I also tried a few variants of the parameter selection (noise-aware tie-breaking, literal pruning, more numeric thresholds) on X and Y and kept the one with the best test F1 on X and Y, so the X and Y numbers are tuned (optimistic); only the Z number is untouched by tuning.
- Baseline runs on X and Y while developing were started in the background and one of them was killed by me before it finished (it was only a reference, its results are not used).
- The scorer was changed only by importing `RRL`, adding the `rrl` choice to `--learner_types`, and the construction and per-fold block of RRL (two existing lines were edited: the import line and the `choices` list).

## 5. Next steps (written down, not tried)

- **Regularise against overfitting on noisy data**: Z shows a 0.32 gap between train and test F1. Candidates: choose the parameters by the cross-validated F1 *minus* a length/complexity penalty with a larger tolerance, switch the tie-break to the simplest model when the cross-validated F1 is low (my "noise aware" variant did this on X/Y, it needs testing with a data set of the Z kind), prune rules by held-out data (IREP/RIPPER-style grow/prune split) instead of the training F1.
- **Feature selection before rule learning**: filter the bank by a univariate test on the training examples (e.g. information gain with a permutation threshold) so that a bank of thousands of features cannot produce a spurious perfect rule.
- **Ensembles inside the learner**: bagged rule sets whose union/majority is turned into one expression via the rules that survive in most bags (a learner of its own, not a vote over existing learners).
- **Richer features**: conjunctions inside restrictions (`∃r.(A ⊓ B)`), universal restrictions, cardinalities, and numeric thresholds chosen by information gain rather than by quantiles.
- **Shorter hypotheses on Mutagenesis** (30 symbols on average): a minimum-description-length stopping rule in `learn_rules`.
- **Hash-seed and `max_runtime` tests** at the unit level for Y-sized graphs, and caching of the feature bank across the folds of one learning problem.
