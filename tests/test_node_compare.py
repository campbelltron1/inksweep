"""Node comparison status and report handling without starting a model runtime."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="node scripts need bash")


@pytest.mark.parametrize("exact,fast,status", [
    (None, None, 3), ("pass", None, 0), (None, "pass", 0), ("fail", "pass", 1),
    ("error", "pass", 1), ("stale", "pass", 1), ("partial", "pass", 1),
])
def test_node_compare(tmp_path, exact, fast, status):
    work = tmp_path / "data/pherc0343"
    (work / "reference/maps").mkdir(parents=True)
    for mode, case in (("exact", exact), ("fast", fast)):
        if case:
            run = work / f"run_{mode}"
            run.mkdir()
            (run / "ink.json").write_text("{}")
            if case == "stale":
                (run / "compare_reference.json").write_text('{"stats":{"old_run":{}}}')
                (run / "compare_reference.md").write_text("old")

    venv = tmp_path / "venv-inksweep"
    (venv / "bin").mkdir(parents=True)
    (venv / "READY").touch()
    (venv / "TESTS_OK").touch()
    # A map mismatch writes both reports and exits 1. A CLI error can exit
    # with the very same status before writing either or both of them.
    cli = venv / "bin/inksweep"
    cli.write_text("""#!/bin/bash
set -eu
case=$EXACT
[[ $2 == */run_fast ]] && case=pass
while [[ $1 != --report ]]; do shift; done
[[ $case != error && $case != stale ]] || exit 1
echo '{}' > "$2"
[[ $case != partial ]] || exit 1
echo "$case" > "${2%.json}.md"
[[ $case == pass ]]
""")
    cli.chmod(0o755)
    python = venv / "bin/python"
    python.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n')
    python.chmod(0o755)
    env = dict(os.environ, INKSWEEP_ROOT=str(tmp_path), DURABLE_DIR="", TEST_PYTHON=sys.executable, EXACT=exact or "")
    script = Path(__file__).resolve().parents[1] / "node/run_inksweep_compare.sh"
    result = subprocess.run(["bash", str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert result.returncode == status, result.stdout
    assert "old_run" not in result.stdout
    for mode, case in (("exact", exact), ("fast", fast)):
        run = work / f"run_{mode}"
        if case:
            verdict = "PASS" if case == "pass" else "FAIL"
            assert f"ACCEPTANCE {mode} maps: {verdict}" in result.stdout
        if case in ("pass", "fail"):
            assert (run / "compare_reference.md").read_text().strip() == case
            assert (run / "compare_reference.json").is_file()
        else:
            assert f"no durable copy of {run}" not in result.stdout
