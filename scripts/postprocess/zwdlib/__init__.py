"""Shared helpers for the offline ZWD analysis scripts.

Import as ``from zwdlib import physics, io, plots, stats`` — the scripts in the
parent directory put their own directory on ``sys.path`` automatically when run
as ``python scripts/postprocess/<script>.py``.

That gets us ``zwdlib`` itself, but not the repo root, and the modules below share
their physical constants with the training-side integrator via
``utils.physics_constants``. So put the repo root on ``sys.path`` here, once, rather
than in each module that needs it. ``utils.physics_constants`` imports nothing, so
this does not pull torch into the analysis environment.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
