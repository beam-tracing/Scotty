# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
"""The version written into every output (``software_version``).

``scotty/_version.py`` is written when the package is installed, so in a git
checkout that has moved on since then, it names an old commit. When Scotty is
imported from a checkout, this module asks git for the commit instead, once per
process. The version is then ``<release>+g<commit>``, with ``.dirty`` added if
any tracked file in the repository differs from that commit. Untracked files
don't count.

``<release>`` is still the installed version's, so it can be out of date. Its
``.devN`` becomes ``.dev0``, because N counts the commits up to the install.
Without a ``.git`` beside the ``scotty`` folder (an installed package), or if
git fails, the version is the installed one, unchanged.
"""

import os
import re
import subprocess
from pathlib import Path

from ._version import __version__ as installed_version


def _git(root: Path, *args: str) -> str:
    # Without the caller's GIT_* variables, which can name another repository
    # (in a git hook, for example). Without git's optional locks, so that this
    # can't get in the way of a commit. With no stdin: on Windows, git could
    # otherwise wait for a thread that is reading it
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.run(
        ["git", "-C", str(root), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=10,
        env=env,
    ).stdout.strip()


def commit_version(root: Path) -> str:
    """The version of the code in the checkout ``root`` (see the module's
    docstring)"""
    if not (root / ".git").exists():  # a file in a linked worktree or submodule
        return installed_version
    try:
        sha = _git(root, "rev-parse", "--short=12", "HEAD")
        dirty = _git(root, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return installed_version
    release = re.sub(r"\.dev\d+$", ".dev0", installed_version.split("+")[0])
    return f"{release}+g{sha}" + (".dirty" if dirty else "")


software_version = commit_version(Path(__file__).resolve().parent.parent)
