import json

from scripts.make_notebook import FILES, NOTEBOOK, ROOT, build


def test_committed_notebook_matches_the_code():
    assert json.loads(NOTEBOOK.read_text()) == build(), "run: python -m scripts.make_notebook"


def test_notebook_carries_every_file_the_run_needs():
    needed = {p.relative_to(ROOT).as_posix() for d in ("kernelsmith", "kernels") for p in (ROOT / d).rglob("*.py")}
    assert needed == set(FILES)


def test_written_files_match_the_originals():
    cells = ["".join(c["source"]) for c in build()["cells"] if c["cell_type"] == "code"]
    written = dict(c.removeprefix("%%writefile ").split("\n", 1) for c in cells if c.startswith("%%writefile"))
    for name in FILES:
        original = (ROOT / name).read_text()
        if original:
            assert written[name] == original
