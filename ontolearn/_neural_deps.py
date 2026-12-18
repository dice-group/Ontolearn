# -----------------------------------------------------------------------------
# MIT License
#
# Copyright (c) 2024 Ontolearn Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# -----------------------------------------------------------------------------

"""Check, on import, that the optional neural dependencies are installed.

The neural learners (NCES, NCES2, ROCES, CLIP, Drill, NERO) need torch and transformers.
They are not installed by default (torch from PyPI pulls ~2.5 GB of CUDA libraries);
``pip install "ontolearn[neural]"`` adds them.

Every module that needs them starts with::

    import ontolearn._neural_deps  # noqa: F401

so a missing dependency raises one clear ImportError that says what to install, instead
of a bare ``ModuleNotFoundError: No module named 'torch'``. It is an import, not a function
call, so the module's other imports still count as "at the top of the file" (ruff E402).
"""
import importlib

NEURAL_DEPENDENCIES = ("torch", "transformers")
NEURAL_INSTALL_HINT = 'pip install "ontolearn[neural]"'


def missing_neural_dependencies():
    """The neural dependencies that cannot be imported, in NEURAL_DEPENDENCIES order."""
    missing = []
    for name in NEURAL_DEPENDENCIES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    return missing


_missing = missing_neural_dependencies()
if _missing:
    raise ImportError(
        f"{' and '.join(_missing)} {'is' if len(_missing) == 1 else 'are'} not installed. "
        f"The neural learners (NCES, NCES2, ROCES, CLIP, Drill, NERO) need "
        f"{'it' if len(_missing) == 1 else 'them'}; they are optional. "
        f"Install their dependencies with: {NEURAL_INSTALL_HINT}"
    )
