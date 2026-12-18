# Cross-validation results for `RRL` (`ontolearn/learners/relational_rules.py`)

Produced on branch `research-learner-claude`, cut from `9a274a3`, as arm A of an experiment that gave
the same open task ("design a new learner that beats the existing ones under stratified 10-fold CV")
to one Claude Code session and to a multi-agent pipeline. `RESULTS.md` in the repository root holds
the write-up; this folder holds the raw data behind it.

| file | run |
|---|---|
| `dev_family.csv`, `logs/dev_family.log.gz` | development set X, 18 learning problems x 10 folds |
| `dev_mutagenesis.csv`, `logs/dev_mutagenesis.log.gz` | development set Y, 1 problem x 10 folds, without the key `tdl` |
| `logs/dev_mutagenesis_crash_tdl.log.gz` | the same command **with** `tdl`: `RuntimeError` from `tree_learner.py:498`, no CSV written |
| `final_carcinogenesis.csv`, `logs/final_carcinogenesis.log.gz` | the single final run on Z, after the code was frozen |

Every run used the same command, only `<kb>`, `<lps>`, `<keys>` and `<report>` differing:

```bash
PYTHONPATH=$PWD python examples/concept_learning_cv_evaluation.py \
    --kb <kb> --lps <lps> --folds 10 --random_seed 1 --max_runtime 10 \
    --learner_types <keys> --report <report>
```

The logs are the scripts' stdout with the progress bars removed; they contain every fold's
hypothesis, so the learned expressions can be inspected without rerunning. `KGs/` and `LPs/` are not
part of the repository.
