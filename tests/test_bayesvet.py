"""The package's seam: what `import bayesvet` loads."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.slow
def test_import_bayesvet_leaves_matplotlib_unimported() -> None:
    """The scores run without the extra `bayesvet[plotting]`, so only `bayesvet.plotting` may
    import matplotlib. A fresh interpreter starts without the modules this one has loaded.
    """
    check = "import sys, bayesvet; print('matplotlib' in sys.modules)"
    loaded = subprocess.run([sys.executable, '-c', check], capture_output=True, text=True)
    assert loaded.stdout.strip() == 'False', loaded.stderr
