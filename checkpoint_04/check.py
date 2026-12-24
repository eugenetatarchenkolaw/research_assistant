"""Run one pre-commit tool from the checkpoint directory on Windows or Linux."""

import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    args = sys.argv[1:]
    if args != ["mypy"]:
        args.extend(
            ["app", "tests", "migrations", "init_env.py", "evaluate.py", "check.py", "report.py"]
        )
    sys.exit(subprocess.call([sys.executable, "-m", *args]))
