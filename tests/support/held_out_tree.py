"""A clone whose remote's main branch can hold the declaration of the held-out reading."""

import subprocess
from pathlib import Path

from scripts.fleet_held_out import NOTE

HEADING = "## 2026-12-20 — declared before the run: one reading of the turbines held unread"
DECLARATION = f"# The reading\n\n{HEADING}\n\n**Question.** Does it lead?\n"


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()


def committed(tree: Path, message: str, files: dict[str, str], *, pushed: bool = True) -> str:
    """A commit of ``files`` on the tree's branch, on the remote's main branch too if pushed."""
    for name, text in files.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
        git(tree, "add", name)
    git(tree, "commit", "-q", "-m", message)
    if pushed:
        git(tree, "push", "-q", "origin", "HEAD:main")
    return git(tree, "rev-parse", "HEAD")


def cloned(root: Path) -> Path:
    """A clone under ``root`` of a remote whose main branch holds two commits, no declaration.

    The clone ignores ``data/``, as the repository does.
    """
    remote = root / "origin.git"
    git(root, "init", "-q", "--bare", "-b", "main", str(remote))
    tree = root / "tree"
    git(root, "clone", "-q", str(remote), str(tree))
    git(tree, "config", "user.email", "test@example.org")
    git(tree, "config", "user.name", "Test")
    git(tree, "config", "commit.gpgsign", "false")
    git(tree, "checkout", "-q", "-b", "main")
    committed(tree, "first", {".gitignore": "data/\n"})
    committed(tree, "second", {"scripts/reader.py": "first\n"})
    return tree


def declared(root: Path) -> tuple[Path, str]:
    """Such a clone with the declaration merged, and the commit that brought it."""
    tree = cloned(root)
    return tree, committed(tree, "the declaration", {NOTE: DECLARATION})
