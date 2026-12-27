from __future__ import annotations

import io
import subprocess
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import repository_importer
from app.services.run_manager import RunManager
from app.persistence.db import TraceStore


def _zip_bytes(entries: dict[str, str]) -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, contents in entries.items():
            zipped.writestr(name, contents)
    return archive.getvalue()


def test_zip_import_extracts_repository_root(tmp_path: Path):
    imported = repository_importer.import_zip_archive(
        tmp_path,
        _zip_bytes({"sample-project/README.md": "hello", "sample-project/src/app.py": "pass"}),
    )

    repo = Path(imported["repo_path"])
    assert imported["repo_name"] == "sample-project"
    assert (repo / "README.md").read_text() == "hello"
    assert (repo / "src" / "app.py").read_text() == "pass"


def test_zip_import_rejects_path_traversal_and_cleans_up(tmp_path: Path):
    with pytest.raises(ValueError, match="unsafe file path"):
        repository_importer.import_zip_archive(tmp_path, _zip_bytes({"../outside.txt": "bad"}))

    assert not (tmp_path / "outside.txt").exists()
    assert list((tmp_path / "imports").iterdir()) == []


def test_zip_import_rejects_invalid_archive(tmp_path: Path):
    with pytest.raises(ValueError, match="not a valid ZIP"):
        repository_importer.import_zip_archive(tmp_path, b"not a zip")


def test_github_import_only_accepts_public_github_repo_urls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        target = Path(command[-1])
        target.mkdir(parents=True)
        (target / "README.md").write_text("public repo")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(repository_importer.subprocess, "run", fake_run)
    imported = repository_importer.import_github_repository(
        tmp_path, "https://github.com/example/project.git"
    )

    assert imported["repo_name"] == "project"
    assert (Path(imported["repo_path"]) / "README.md").read_text() == "public repo"


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/example/project",
        "https://example.com/example/project",
        "https://github.com/example/../outside",
        "https://user@github.com/example/project",
        "https://github.com/example/project?token=secret",
    ],
)
def test_github_import_rejects_noncanonical_urls(tmp_path: Path, url: str):
    with pytest.raises(ValueError, match="repository URL"):
        repository_importer.import_github_repository(tmp_path, url)


def test_zip_import_api_returns_backend_visible_repository_path(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "imports.db",
        workspaces_root=tmp_path / "workspaces",
        recover_on_startup=False,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/repositories/import/zip",
            files={"file": ("sample.zip", _zip_bytes({"README.md": "hello"}), "application/zip")},
        )

    assert response.status_code == 200, response.text
    result = response.json()
    assert Path(result["repo_path"]).is_dir()
    assert (Path(result["repo_path"]) / "README.md").read_text() == "hello"


def test_run_workspace_copy_preserves_repository_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HARNESS_WORKSPACE_VOLUME", "test-volume")
    source = tmp_path / "source"
    source.mkdir()
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside")
    outside_file.chmod(0o400)
    (source / "linked-file").symlink_to(outside_file)

    manager = RunManager(TraceStore(db_path=tmp_path / "trace.db"), tmp_path / "workspaces")
    workspace, _ = manager._prepare_workspace("symlink-test", str(source))

    assert (workspace / "linked-file").is_symlink()
    assert outside_file.stat().st_mode & 0o777 == 0o400


def test_run_workspace_copy_preserves_executable_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HARNESS_WORKSPACE_VOLUME", "test-volume")
    source = tmp_path / "source"
    source.mkdir()
    executable = source / "run.sh"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    regular = source / "data.txt"
    regular.write_text("data")

    manager = RunManager(TraceStore(db_path=tmp_path / "trace.db"), tmp_path / "workspaces")
    workspace, _ = manager._prepare_workspace("mode-test", str(source))

    assert (workspace / "run.sh").stat().st_mode & 0o111
    assert (workspace / "data.txt").stat().st_mode & 0o111 == 0


@pytest.mark.asyncio
async def test_invalid_provider_fails_before_workspace_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = RunManager(TraceStore(db_path=tmp_path / "trace.db"), tmp_path / "workspaces")

    def unexpected_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("workspace must not be copied before provider validation")

    monkeypatch.setattr(manager, "_prepare_workspace", unexpected_copy)
    with pytest.raises(ValueError, match="Unsupported provider"):
        await manager.start_run(
            "task",
            str(tmp_path),
            "invalid",
            "model",
        )
