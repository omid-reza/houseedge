"""Project paths.

PROJECT_ROOT is the environment variable PROJECT_ROOT when it is set and non-empty
(scripts/cluster_env.sh exports it in every job), otherwise the directory that contains
src/, found from this file's location (src/houseedge/paths.py). The other paths are fixed
locations under PROJECT_ROOT (see CLAUDE.md). They are computed once, at import time.
"""

from __future__ import annotations

import os
from pathlib import Path


def _project_root() -> Path:
    env_root = os.environ.get("PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT: Path = _project_root()
DATA_ORIGINAL: Path = PROJECT_ROOT / "data" / "original"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
OUTPUTS: Path = PROJECT_ROOT / "outputs"
MODELS_CACHE: Path = PROJECT_ROOT / "models" / "hf_cache"
CONFIGS: Path = PROJECT_ROOT / "configs"
