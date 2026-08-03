"""Inspect the local development environment."""

import json
import platform
import sys
from pathlib import Path
from typing import Any


def build_environment_report() -> dict[str, Any]:
    """Return basic information about the current project environment."""
    project_root = Path(__file__).resolve().parents[1]

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "project_root": str(project_root),
        "virtual_environment": str(project_root / ".venv"),
    }


def main() -> None:
    """Print and save the environment report."""
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "artifacts" / "reports" / "environment_report.json"

    report = build_environment_report()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
