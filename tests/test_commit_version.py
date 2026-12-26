# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
"""`scotty._commit_version`: ``software_version`` names the commit that runs
when Scotty is imported from a git checkout"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import scotty
import scotty._commit_version as V
from scotty import beam_me_up, get_parameters_for_Scotty

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="no git")


def _git(root, *args):
    """git in ``root``, whatever the caller's GIT_* variables say: in a git hook
    they name the developer's own repository, which must not get these commits"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    settings = ("user.name=t", "user.email=t@t", "commit.gpgsign=false")
    options = [x for s in (*settings, "core.hooksPath=") for x in ("-c", s)]
    return subprocess.run(
        ["git", "-C", str(root), *options, *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


def _head(root):
    return _git(root, "rev-parse", "--short=12", "HEAD")


def _repo(root):
    """A repository with one commit, whose content names the repository (so that
    two of them have different commits)"""
    root.mkdir()
    (root / "a.py").write_text(f"x = {root.name!r}\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "one")
    return root


@needs_git
def test_this_checkout_gives_its_head():
    root = Path(V.__file__).resolve().parent.parent
    if not (root / ".git").exists():
        pytest.skip("Scotty not imported from a git checkout")
    assert f"+g{_head(root)}" in V.software_version


def test_written_into_the_output():
    parameters = get_parameters_for_Scotty("DBS_synthetic")
    parameters.update(len_tau=12, write_output=False)
    version = beam_me_up(**parameters).attrs["software_version"]
    assert version == V.software_version == scotty.__version__


@needs_git
@pytest.mark.parametrize(
    "installed, release",
    (
        ("4.0.1", "4.0.1"),
        ("4.0.2.dev12+ga227f45d7", "4.0.2.dev0"),
        ("4.0.0rc2.dev3+g1234abc.d20261204", "4.0.0rc2.dev0"),
    ),
)
def test_commit_and_dirty(tmp_path, monkeypatch, installed, release):
    monkeypatch.setattr(V, "installed_version", installed)
    root = _repo(tmp_path / "repo")
    first = _head(root)
    assert V.commit_version(root) == f"{release}+g{first}"
    (root / "b.py").write_text("")  # untracked: not dirty
    assert V.commit_version(root) == f"{release}+g{first}"
    (root / "a.py").write_text("x = 2\n")
    assert V.commit_version(root) == f"{release}+g{first}.dirty"
    _git(root, "commit", "-qam", "two")
    assert _head(root) != first
    assert V.commit_version(root) == f"{release}+g{_head(root)}"


@needs_git
def test_installed_inside_another_repository(tmp_path):
    """A site-packages folder inside a checkout keeps the installed version"""
    packages = _repo(tmp_path / "repo") / "site-packages"
    packages.mkdir()
    assert V.commit_version(packages) == V.installed_version


@needs_git
def test_callers_git_variables_ignored(tmp_path, monkeypatch):
    root, other = _repo(tmp_path / "repo"), _repo(tmp_path / "other")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert _head(root) != _head(other)
    assert f"+g{_head(root)}" in V.commit_version(root)


@pytest.mark.parametrize(
    "error",
    (
        FileNotFoundError("git"),
        subprocess.CalledProcessError(128, "git"),
        subprocess.TimeoutExpired("git", 10),
    ),
)
def test_installed_version_if_git_fails(tmp_path, monkeypatch, error):
    def fail(*args, **kwargs):
        # Nothing to wait for: git could wait for a reader of stdin on Windows
        assert kwargs["stdin"] == subprocess.DEVNULL
        raise error

    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(V.subprocess, "run", fail)
    assert V.commit_version(tmp_path) == V.installed_version
