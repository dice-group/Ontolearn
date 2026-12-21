"""torch and transformers are optional: pip install "ontolearn[neural]".

Without them, everything but the neural learners (NCES, NCES2, ROCES, CLIP, Drill, NERO)
must import and work, and using a neural learner must raise an ImportError that says what
to install. "Not installed" is simulated in a subprocess by an import hook that refuses
torch, transformers and tokenizers; doing that in this process would break the other tests,
which have torch loaded. (``sys.modules["torch"] = None`` would not do: scipy treats any
"torch" key in sys.modules as torch being loaded, and fails on the None.)
"""
import subprocess
import sys
import textwrap

import pytest

NEURAL_LEARNERS = ["NCES", "NCES2", "ROCES", "CLIP", "Drill", "NERO"]

_HIDE_NEURAL_DEPS = """
import sys

class _RefuseNeuralDeps:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "transformers", "tokenizers"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _RefuseNeuralDeps())
"""


def run_without_neural_deps(code: str) -> subprocess.CompletedProcess:
    script = _HIDE_NEURAL_DEPS + textwrap.dedent(code)
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)


def assert_ok(result: subprocess.CompletedProcess) -> None:
    assert result.returncode == 0, result.stderr[-3000:]


def test_non_neural_learners_import_without_torch():
    assert_ok(run_without_neural_deps("""
        from ontolearn.learners import (ALCSAT, CELOE, EvoLearner, OCEL, SPARQLQueryLearner, SPELL,
                                        TDL, TDL_refinement)
        from ontolearn.knowledge_base import KnowledgeBase
        assert "torch" not in sys.modules
    """))


def test_executor_and_webservice_import_without_torch():
    assert_ok(run_without_neural_deps("""
        import ontolearn.executor
        import ontolearn.scripts.run
    """))


@pytest.mark.parametrize("learner", NEURAL_LEARNERS)
def test_neural_learner_without_torch_says_what_to_install(learner):
    result = run_without_neural_deps(f"""
        import ontolearn.learners
        try:
            ontolearn.learners.{learner}
        except ImportError as e:
            print(e)
        else:
            raise SystemExit("no ImportError")
    """)
    assert_ok(result)
    message = result.stdout
    assert message.startswith(f"{learner}: "), message
    assert "torch" in message, message
    assert 'pip install "ontolearn[neural]"' in message, message


def test_neural_module_imported_directly_without_torch_says_what_to_install():
    result = run_without_neural_deps("""
        try:
            from ontolearn.learners.nces import NCES
        except ImportError as e:
            print(e)
        else:
            raise SystemExit("no ImportError")
    """)
    assert_ok(result)
    assert 'pip install "ontolearn[neural]"' in result.stdout, result.stdout


def test_unknown_learner_is_attribute_error():
    import ontolearn.learners
    with pytest.raises(AttributeError):
        ontolearn.learners.NoSuchLearner


def test_neural_learners_load_lazily_with_torch():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import importlib
    import ontolearn.learners
    from ontolearn.learners import NCES
    assert NCES is importlib.import_module("ontolearn.learners.nces").NCES
    for learner in NEURAL_LEARNERS:
        assert learner in dir(ontolearn.learners)
        assert getattr(ontolearn.learners, learner).__name__ == learner
