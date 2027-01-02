"""
Which version of the code is running, for the records.

Layer: app
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def software_version(package: Path = Path(__file__).parents[1]) -> str:
    """The git commit of the checkout that ``package`` is in.

    Returns:
        The short commit, with ``-modified`` if files of the package differ from it (other files
        of the checkout do not matter); ``unknown`` outside a checkout or without git.
    """
    try:
        commit = _git(package, "rev-parse", "--short", "HEAD")
        changed = _git(package, "status", "--porcelain", "--", ".")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{commit}-modified" if changed else commit


def _git(directory: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=True,
    )
    return done.stdout.strip()
