"""Where models, caches, logs and outputs live.
BERNINI_HOME, when set, wins. Otherwise: the folder that contains this repo if it already has a `pretrained_models`
directory (the layout this port was developed in), else the repo itself."""
import os, pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
_env = os.environ.get("BERNINI_HOME")
HOME = pathlib.Path(_env) if _env else (REPO.parent if (REPO.parent / "pretrained_models").is_dir() else REPO)
