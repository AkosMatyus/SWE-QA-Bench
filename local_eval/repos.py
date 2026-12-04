"""Clones the benchmark repositories at the commits the questions were written for."""

import subprocess
from pathlib import Path

import config


def _pinned_commits() -> dict[str, tuple[str, str]]:
    """repo name -> (git url, commit) from repo_commit.txt."""
    pinned = {}
    for line in config.REPO_COMMIT_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            url, commit = parts[0], parts[1]
            name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
            pinned[name] = (url, commit)
    return pinned


def _git(args: list[str], cwd: Path | None = None) -> str:
    try:
        # git writes UTF-8 (e.g. the "Á" in C:\Users\Ákos), but on Windows Python
        # would decode it with the ANSI code page (cp1250) and crash.
        result = subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git is not installed or not on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{exc.stderr.strip()}") from exc
    return result.stdout.strip()


def repo_path(repo: str) -> Path:
    return config.REPOS_DIR / repo


def head_commit(repo: str) -> str:
    return _git(["rev-parse", "HEAD"], cwd=repo_path(repo))


def prepare_repo(repo: str) -> str:
    """Makes sure REPOS_DIR/<repo> is checked out at the pinned commit; returns the full hash."""
    pinned = _pinned_commits()
    if repo not in pinned:
        raise RuntimeError(f"'{repo}' is not listed in {config.REPO_COMMIT_FILE.name}.")
    url, commit = pinned[repo]
    path = repo_path(repo)

    if not (path / ".git").exists():
        print(f"  cloning {url} ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        _git(["clone", "--no-checkout", url, str(path)])

    if not head_commit_matches(path, commit):
        try:
            _git(["checkout", "--detach", "--force", commit], cwd=path)
        except RuntimeError:
            _git(["fetch", "origin"], cwd=path)
            _git(["checkout", "--detach", "--force", commit], cwd=path)

    full = _git(["rev-parse", "HEAD"], cwd=path)
    print(f"  {repo}: {full[:10]} ({path})")
    return full


def head_commit_matches(path: Path, commit: str) -> bool:
    try:
        return _git(["rev-parse", "HEAD"], cwd=path).startswith(commit)
    except RuntimeError:
        return False  # fresh clone without a checkout yet
