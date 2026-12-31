"""Installing the SDK brings httpx and pydantic, and nothing else."""

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_the_runtime_dependencies_are_these_two():
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert "dependencies" not in project.get("dynamic", [])
    names = {re.split(r"[^\w.-]", requirement)[0] for requirement in project["dependencies"]}
    assert names == {"httpx", "pydantic"}
