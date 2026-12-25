from __future__ import annotations

import io
import os
import re
import shutil
import stat
import subprocess
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
MAX_EXTRACTED_BYTES = 300 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 10_000
GITHUB_CLONE_TIMEOUT_SECONDS = 120


def _import_directory(workspaces_root: str | Path) -> Path:
    import_root = Path(workspaces_root).resolve() / "imports"
    import_root.mkdir(parents=True, exist_ok=True)
    import_dir = import_root / f"import_{uuid.uuid4().hex}"
    import_dir.mkdir()
    return import_dir


def _repository_root(extracted_root: Path) -> Path:
    children = list(extracted_root.iterdir())
    if len(children) == 1 and children[0].is_dir():
        return children[0]
    return extracted_root


def _extract_archive(archive: bytes, destination: Path) -> Path:
    try:
        zip_file = zipfile.ZipFile(io.BytesIO(archive))
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded file is not a valid ZIP archive.") from exc

    with zip_file:
        entries = zip_file.infolist()
        if not entries:
            raise ValueError("The ZIP archive is empty.")
        if len(entries) > MAX_ARCHIVE_ENTRIES:
            raise ValueError(f"The ZIP archive contains more than {MAX_ARCHIVE_ENTRIES} entries.")
        if sum(entry.file_size for entry in entries) > MAX_EXTRACTED_BYTES:
            raise ValueError("The ZIP archive expands beyond the 300 MB extraction limit.")

        for entry in entries:
            name = entry.filename
            relative = PurePosixPath(name)
            if (
                not name
                or "\x00" in name
                or "\\" in name
                or relative.is_absolute()
                or ".." in relative.parts
                or (relative.parts and ":" in relative.parts[0])
            ):
                raise ValueError("The ZIP archive contains an unsafe file path.")

            mode = (entry.external_attr >> 16) & 0o170000
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError("The ZIP archive contains a link or unsupported file type.")

            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("The ZIP archive contains an unsafe file path.")

            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zip_file.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
            except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
                raise ValueError(f"Could not extract ZIP entry '{name}'.") from exc

    return _repository_root(destination)


def import_zip_archive(workspaces_root: str | Path, archive: bytes) -> dict[str, str]:
    if len(archive) > MAX_ARCHIVE_BYTES:
        raise ValueError("ZIP uploads are limited to 50 MB.")

    import_dir = _import_directory(workspaces_root)
    extracted_root = import_dir / "contents"
    extracted_root.mkdir()
    try:
        try:
            repo_root = _extract_archive(archive, extracted_root)
        except (OSError, RuntimeError, zipfile.BadZipFile, NotImplementedError) as exc:
            raise ValueError("The ZIP archive could not be safely extracted.") from exc
        if not any(repo_root.iterdir()):
            raise ValueError("The ZIP archive does not contain a repository.")
    except Exception:
        shutil.rmtree(import_dir, ignore_errors=True)
        raise

    return {
        "repo_path": str(repo_root),
        "repo_name": repo_root.name,
    }


def _github_clone_url(url: str) -> tuple[str, str]:
    parsed = urlsplit(url.strip())
    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Enter a public GitHub repository URL using https://github.com/owner/repository.")

    parts = parsed.path.strip("/").split("/")
    if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts):
        raise ValueError("Enter a repository URL in the form https://github.com/owner/repository.")

    owner, repository = parts
    repository = repository.removesuffix(".git")
    if not repository or repository in {".", ".."}:
        raise ValueError("Enter a repository URL in the form https://github.com/owner/repository.")
    return f"https://github.com/{owner}/{repository}.git", repository


def import_github_repository(workspaces_root: str | Path, url: str) -> dict[str, str]:
    clone_url, repo_name = _github_clone_url(url)
    import_dir = _import_directory(workspaces_root)
    repo_dir = import_dir / repo_name
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--no-tags", "--", clone_url, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=GITHUB_CLONE_TIMEOUT_SECONDS,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(import_dir, ignore_errors=True)
        raise ValueError("Cloning the GitHub repository exceeded the 120 second limit.") from exc
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(import_dir, ignore_errors=True)
        detail = exc.stderr.strip()[:1000] if exc.stderr else "Git could not clone the repository."
        raise ValueError(f"Could not import public GitHub repository: {detail}") from exc
    except OSError as exc:
        shutil.rmtree(import_dir, ignore_errors=True)
        raise ValueError(f"Could not start Git to import the repository: {exc}") from exc

    return {
        "repo_path": str(repo_dir),
        "repo_name": repo_name,
    }
