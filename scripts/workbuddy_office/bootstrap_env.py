"""Create or validate the project-local WorkBuddy Office environment."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from mem_demo.benchmarks.workbuddy_office.environment import REPO_ROOT, require_office_environment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default="3.12", help="Python version for .venv-office")
    parser.add_argument("--check", action="store_true", help="Only validate the environment")
    args = parser.parse_args()
    env = REPO_ROOT / ".venv-office"
    python = env / "bin" / "python"
    if not args.check:
        if not python.is_file():
            subprocess.run(["uv", "venv", str(env), "--python", args.python], cwd=REPO_ROOT, check=True)
        subprocess.run(["uv", "pip", "install", "--python", str(python),
                        "-e", ".[office]", "-e", "upstream/workbuddy-bench"],
                       cwd=REPO_ROOT, check=True)
    if args.check:
        require_office_environment()
    else:
        subprocess.run([str(python), "-m", "scripts.workbuddy_office.bootstrap_env", "--check"],
                       cwd=REPO_ROOT, check=True)
    print(f"Office environment ready: {python}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
