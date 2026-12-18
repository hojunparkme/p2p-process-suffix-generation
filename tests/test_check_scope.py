from pathlib import Path
import importlib.util


def test_project_file_scan_ignores_local_environment(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "self_check.py"
    spec = importlib.util.spec_from_file_location("repo_self_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for folder in (".venv", "venv", ".git", "build", "package.egg-info", "src"):
        directory = tmp_path / folder
        directory.mkdir()
        (directory / "example.py").write_text("x = 1", encoding="utf-8")
    assert {p.relative_to(tmp_path).as_posix() for p in module.project_files(tmp_path)} == {"src/example.py"}
    assert (tmp_path / ".venv" / "example.py").exists()
