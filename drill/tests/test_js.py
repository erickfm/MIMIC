"""The page's JavaScript tests, run from pytest: the unit tests (drill/tests/js, a second) and the
page driven in a headless Chrome (drill/tests/ui, minutes). They are node:test files; run them
directly for per-test output:
    node --test drill/tests/js/*.test.mjs
    node --test drill/tests/ui/ui.test.mjs
"""
import os, re, shutil, subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")


def node_test(files, timeout, env=None):
    r = subprocess.run([NODE, "--test", *map(str, files)], cwd=HERE.parents[1], capture_output=True, text=True,
                       timeout=timeout, env=dict(os.environ, **(env or {})))
    out = r.stdout + r.stderr
    n = {k: int(v) for k, v in re.findall(r"^ℹ (tests|pass|fail|cancelled|skipped) (\d+)$", out, re.M)}
    return r.returncode, n, out


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_js_unit_tests():
    files = sorted((HERE / "js").glob("*.test.mjs"))
    assert files
    rc, n, out = node_test(files, 120)
    assert rc == 0 and n.get("fail") == 0 and n.get("pass", 0) > 0, out[-4000:]


@pytest.mark.ui
@pytest.mark.slow
@pytest.mark.sim
@pytest.mark.replays
@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_page_in_a_headless_browser(need_sim):
    f = HERE / "ui" / "ui.test.mjs"
    if not f.is_file():
        pytest.skip("no UI tests in this checkout")
    rc, n, out = node_test([f], 3000)
    if n.get("pass", 0) == 0 and n.get("fail") == 0 and n.get("skipped", 0) > 0:
        pytest.skip("the UI tests can't run here: " + " ".join(re.findall(r"can't run here: [^\n]*", out)[:1]))
    assert rc == 0 and n.get("fail") == 0 and n.get("pass", 0) > 0, out[-6000:]
