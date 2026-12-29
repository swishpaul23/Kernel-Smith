import json
import re
import subprocess
import sys

import pytest

from scripts.make_notebook import FILES, NOTEBOOK, ROOT, build
from scripts.make_phase2_notebooks import built, score_notebook, tasks_notebook


def code_cells(notebook):
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_committed_notebooks_match_the_code():
    assert json.loads(NOTEBOOK.read_text()) == build(), "run: python -m scripts.make_notebook"
    for path, content in built().items():
        assert json.loads(path.read_text()) == content, "run: python -m scripts.make_phase2_notebooks"


def test_phase_1_files_only_import_each_other():
    carried = {name.removesuffix(".py").replace("/", ".") for name in FILES}
    for name in FILES:
        for module in re.findall(r"^from (kernelsmith\.\w+) import", (ROOT / name).read_text(), re.M):
            assert module in carried, f"{name} needs {module}"


def test_written_files_match_the_originals():
    written = dict(c.removeprefix("%%writefile ").split("\n", 1) for c in code_cells(build()) if c.startswith("%%writefile"))
    for name in FILES:
        original = (ROOT / name).read_text()
        if original:
            assert written[name] == original


@pytest.mark.parametrize("make, module", [(tasks_notebook, "phase2_tasks"), (score_notebook, "phase2")])
def test_phase_2_notebooks_unpack_into_a_working_copy(tmp_path, make, module):
    unpack = next(c for c in code_cells(make()) if "DATA" in c)
    (tmp_path / "unpack.py").write_text(unpack)
    subprocess.run([sys.executable, "unpack.py"], cwd=tmp_path, check=True)
    check = (f"import kernelsmith.{module}; from kernelsmith.phase2_tasks import load_tasks, controls; "
             "print(len(load_tasks()), len(controls()))")
    done = subprocess.run([sys.executable, "-c", check], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["250", "12"]
