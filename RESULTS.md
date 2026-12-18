# RRL: a relational rule learner (experiment arm A, solo)

- **Started:** 2026-12-18T11:15:27+01:00
- **Ended:** (filled in at the end)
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
