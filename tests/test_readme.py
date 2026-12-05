"""Run the documented quick start in a separate process."""

import ast
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_readme_quick_start(tmp_path):
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    quick_start = readme.split("## Quick Start", 1)[1]
    code = quick_start.split("```python", 1)[1].split("```", 1)[0]
    script = tmp_path / "quick_start.py"
    script.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = dict(line.split(": ", 1) for line in result.stdout.splitlines())
    boruta_features = ast.literal_eval(output["Boruta selected"])
    retained_features = ast.literal_eval(output["VIF retained"])
    selected_features = ast.literal_eval(output["RFE selected"])
    final_features = ast.literal_eval(output["Final features"])
    assert final_features == selected_features
    assert 0 < len(final_features) <= 2
    assert set(final_features) <= set(retained_features) <= set(boruta_features)
