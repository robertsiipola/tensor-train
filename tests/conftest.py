from __future__ import annotations

import sys
from pathlib import Path

# When running `pytest` via its entrypoint script, Python may not include the
# repository root on `sys.path` (e.g. when `PYTHONSAFEPATH` is enabled). Ensure
# the local `tensor_train/` package is importable for tests.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
