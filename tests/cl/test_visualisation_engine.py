"""Exercise the browser visualiser clock and reconnect lifecycle."""
from pathlib import Path
import shutil
import subprocess

import cl.visualisation
import pytest


def test_visualiser_clock_and_reconnect() -> None:
    """Stream playback keeps its recorded rate and a single rendering loop."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the visualiser engine")

    engine = Path(cl.visualisation.__file__).resolve().parent / "web" / "js" / "engine.mjs"
    test   = Path(__file__).with_name("visualisation_engine_test.cjs")
    result = subprocess.run([node, str(test), str(engine)], capture_output=True, text=True, timeout=10)

    assert result.returncode == 0, result.stdout + result.stderr
