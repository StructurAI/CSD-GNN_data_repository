"""Resolve all package paths relative to the input JSON."""
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
# The shared models package lives next to computational_sample.
REPOSITORY = HERE.parent
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
SETTINGS = json.loads((HERE / "setting.json").read_text(encoding="utf-8"))
TIMING = json.loads((HERE / "timing_protocol.json").read_text(encoding="utf-8"))


@contextmanager
def staging_directory(parent):
    # Published files inherit the output directory's permissions, including on Windows.
    stage = parent / (".staging-" + uuid4().hex)
    stage.mkdir()
    try:
        yield stage
    finally:
        shutil.rmtree(stage)
