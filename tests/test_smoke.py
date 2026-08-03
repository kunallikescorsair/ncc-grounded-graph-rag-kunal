from pathlib import Path

import ncc_grounded_graph_rag


def test_package_imports() -> None:
    """Confirm that the project package can be imported."""
    assert ncc_grounded_graph_rag.__version__ == "0.1.0"


def test_expected_project_directories_exist() -> None:
    """Confirm that the initial project structure exists."""
    project_root = Path(__file__).resolve().parents[1]

    expected_directories = [
        project_root / "src",
        project_root / "tests",
        project_root / "configs",
        project_root / "data",
        project_root / "artifacts",
        project_root / "docs",
        project_root / "evaluation",
        project_root / "notebooks",
        project_root / "scripts",
    ]

    missing_directories = [
        str(directory) for directory in expected_directories if not directory.is_dir()
    ]

    assert not missing_directories, f"Missing project directories: {missing_directories}"
