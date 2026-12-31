"""Exercise the sync entrypoint using real local remotes and a fake GitHub API."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "sync_upstream.py"
BRANCH = "upstream-sync-candidate/123-1"

pytestmark = pytest.mark.skipif(os.name == "nt" or not shutil.which("git"), reason="Linux sync runner needs git")

FAKE_GH = r"""#!/usr/bin/env python3
import json
import os
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
mode = os.environ.get("FAKE_GH_MODE", "success")
state_path = Path(os.environ["FAKE_GH_STATE"])
origin = os.environ["FAKE_GH_ORIGIN"]
if args[:2] == ["workflow", "run"]:
    assert args[2] == "ci.yml"
    branch = args[args.index("--ref") + 1]
    sha = subprocess.check_output(
        ["git", "--git-dir", origin, "rev-parse", f"refs/heads/{branch}"], text=True
    ).strip()
    run = {"id": 7, "event": "workflow_dispatch", "head_branch": branch, "head_sha": sha,
           "status": "completed", "conclusion": "failure" if mode == "failure" else "success"}
    state_path.write_text(json.dumps(run))
    if mode == "dispatch-error":
        sys.exit(1)
elif args[:3] == ["api", "--method", "GET"]:
    assert args[3].endswith("/workflows/ci.yml/runs")
    run = json.loads(state_path.read_text())
    assert f"branch={run['head_branch']}" in args
    assert f"head_sha={run['head_sha']}" in args
    print(json.dumps({"workflow_runs": [run]}))
elif args[0] == "api" and args[1].endswith("/runs/7"):
    run = json.loads(state_path.read_text())
    if mode == "wrong-sha":
        run["head_sha"] = "0" * 40
    elif mode == "advance":
        subprocess.run(["git", "--git-dir", origin, "update-ref", "refs/heads/main", os.environ["RACE_SHA"]], check=True)
    elif mode == "candidate-changed":
        subprocess.run(["git", "--git-dir", origin, "update-ref", f"refs/heads/{run['head_branch']}", os.environ["RACE_SHA"]], check=True)
    print(json.dumps(run))
else:
    raise SystemExit(f"unexpected gh arguments: {args!r}")
"""


# Intercept only the final main push, after sync's remote-head read, and
# change the real local bare repository before invoking the actual Git push.
FAKE_GIT = r"""#!/usr/bin/env python3
import os
import subprocess
import sys

args = sys.argv[1:]
real = os.environ["REAL_GIT"]
if "push" in args and any(arg.endswith(":refs/heads/main") for arg in args):
    subprocess.run(
        [real, "--git-dir", os.environ["FAKE_GH_ORIGIN"], "update-ref", "refs/heads/main", os.environ["ROLLBACK_SHA"]],
        check=True,
    )
os.execv(real, [real, *args])
"""


class SyncFixture:
    def __init__(self, path: Path):
        self.path = path
        self.env = os.environ.copy()
        self.env.update(
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GITHUB_REPOSITORY="test/fork",
            GITHUB_RUN_ID="123",
            GITHUB_RUN_ATTEMPT="1",
            GITHUB_STEP_SUMMARY=str(path / "summary.md"),
            FAKE_GH_STATE=str(path / "gh-state.json"),
        )
        self.env.pop("GH_TOKEN", None)
        self.env.pop("GITHUB_TOKEN", None)
        self.origin = path / "fork.git"
        self.upstream = path / "upstream.git"
        self.work = path / "work"
        self.upstream_work = path / "upstream-work"
        self.fork_work = path / "fork-work"
        self.env["FAKE_GH_ORIGIN"] = str(self.origin)
        bin_dir = path / "bin"
        bin_dir.mkdir()
        gh = bin_dir / "gh"
        gh.write_text(FAKE_GH, encoding="utf-8")
        gh.chmod(0o755)
        self.env["PATH"] = str(bin_dir) + os.pathsep + self.env.get("PATH", "")
        self.git(path, "init", "--bare", "-b", "main", str(self.origin))
        self.git(path, "init", "--bare", "-b", "main", str(self.upstream))
        self.git(path, "clone", str(self.upstream), str(self.upstream_work))
        self.commit(self.upstream_work, "shared.txt", "base\n")
        self.git(self.upstream_work, "push", "origin", "main")
        self.git(self.upstream_work, "push", str(self.origin), "main")
        self.git(path, "clone", str(self.origin), str(self.fork_work))
        self.commit(self.fork_work, "fork.txt", "fork change\n")
        self.git(self.fork_work, "push", "origin", "main")
        self.base = self.git(self.fork_work, "rev-parse", "HEAD")

    def git(self, cwd: Path, *args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
            cwd=cwd,
            env=self.env,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()

    def commit(self, cwd: Path, path: str, content: str) -> str:
        target = cwd / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        self.git(cwd, "add", path)
        self.git(cwd, "commit", "--no-gpg-sign", "-m", f"edit {path}")
        return self.git(cwd, "rev-parse", "HEAD")

    def upstream_change(self, path: str = "upstream.txt", content: str = "upstream change\n") -> str:
        sha = self.commit(self.upstream_work, path, content)
        self.git(self.upstream_work, "push", "origin", "main")
        return sha

    def start(self) -> None:
        self.git(self.path, "clone", str(self.origin), str(self.work))
        self.git(self.work, "checkout", "--detach", self.base)

    def run(self, mode: str = "success") -> subprocess.CompletedProcess[str]:
        self.env["FAKE_GH_MODE"] = mode
        result = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--upstream-url", str(self.upstream)],
            env=self.env,
            cwd=self.work,
            text=True,
            capture_output=True,
            timeout=30,
        )
        return result

    def main_sha(self) -> str:
        return self.git(self.origin, "rev-parse", "refs/heads/main")

    def candidate_refs(self) -> str:
        return self.git(self.origin, "for-each-ref", "--format=%(refname)", "refs/heads/upstream-sync-candidate/")

    def ci_run(self) -> dict:
        return json.loads((self.path / "gh-state.json").read_text(encoding="utf-8"))


@pytest.fixture
def sync_fixture(tmp_path: Path) -> SyncFixture:
    return SyncFixture(tmp_path)


def test_clean_merge_promotes_only_tested_sha(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    upstream = fixture.upstream_change()
    # The leased update must still succeed against a server that forbids
    # non-fast-forward pushes: the candidate is a descendant of the base.
    fixture.git(fixture.origin, "config", "receive.denyNonFastForwards", "true")
    fixture.start()
    result = fixture.run()
    assert result.returncode == 0, result.stdout + result.stderr
    tested = fixture.ci_run()["head_sha"]
    assert fixture.main_sha() == tested
    assert fixture.git(fixture.origin, "show", "-s", "--format=%P", tested).split() == [fixture.base, upstream]
    assert fixture.git(fixture.origin, "show", "main:fork.txt") == "fork change"
    assert fixture.git(fixture.origin, "show", "main:upstream.txt") == "upstream change"
    assert not fixture.candidate_refs()
    assert "successful CI run 7" in result.stdout


def test_already_includes_upstream_skips_ci(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    fixture.start()
    result = fixture.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no CI run needed" in result.stdout
    assert fixture.main_sha() == fixture.base
    assert not (fixture.path / "gh-state.json").exists()
    assert not fixture.candidate_refs()


def test_merge_conflict_preserves_main_and_skips_ci(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    fixture.base = fixture.commit(fixture.fork_work, "shared.txt", "fork conflict\n")
    fixture.git(fixture.fork_work, "push", "origin", "main")
    fixture.upstream_change("shared.txt", "upstream conflict\n")
    fixture.start()
    result = fixture.run()
    assert result.returncode != 0
    assert "manual conflict resolution" in result.stdout
    assert "shared.txt" in result.stdout
    assert fixture.main_sha() == fixture.base
    assert not (fixture.path / "gh-state.json").exists()
    assert not fixture.candidate_refs()
    assert not fixture.git(fixture.work, "status", "--porcelain")


@pytest.mark.parametrize(
    "path", [".github/workflows/unknown.yml", ".github/actions/test/action.yml", "scripts/sync_upstream.py"]
)
def test_automation_changes_require_review(sync_fixture: SyncFixture, path: str) -> None:
    fixture = sync_fixture
    fixture.upstream_change(path)
    fixture.start()
    result = fixture.run()
    assert result.returncode != 0
    assert "manual review" in result.stdout
    assert path in result.stdout
    assert fixture.main_sha() == fixture.base
    assert not (fixture.path / "gh-state.json").exists()
    assert not fixture.candidate_refs()


@pytest.mark.parametrize("mode", ["failure", "wrong-sha", "dispatch-error"])
def test_ci_failure_or_mismatch_never_promotes(sync_fixture: SyncFixture, mode: str) -> None:
    fixture = sync_fixture
    fixture.upstream_change()
    fixture.start()
    result = fixture.run(mode)
    assert result.returncode != 0
    assert fixture.main_sha() == fixture.base
    assert fixture.ci_run()["head_branch"] == BRANCH
    assert not fixture.candidate_refs()


def test_concurrent_main_advance_is_never_overwritten(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    fixture.upstream_change()
    fixture.start()
    race_sha = fixture.commit(fixture.fork_work, "concurrent.txt", "another change\n")
    fixture.git(fixture.fork_work, "push", "origin", "HEAD:refs/heads/race")
    fixture.env["RACE_SHA"] = race_sha
    result = fixture.run("advance")
    assert result.returncode != 0
    assert "Fork main advanced during candidate CI" in result.stdout
    assert fixture.main_sha() == race_sha
    assert not fixture.candidate_refs()


def test_rollback_between_final_head_read_and_push_is_never_undone(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    fixture.upstream_change()
    fixture.start()
    rollback = fixture.git(fixture.fork_work, "rev-parse", "HEAD^")
    real_git = shutil.which("git")
    assert real_git is not None
    fixture.env["REAL_GIT"] = real_git
    fixture.env["ROLLBACK_SHA"] = rollback
    wrapper = fixture.path / "bin" / "git"
    wrapper.write_text(FAKE_GIT, encoding="utf-8")
    wrapper.chmod(0o755)

    result = fixture.run()

    assert result.returncode != 0, result.stdout + result.stderr
    assert fixture.main_sha() == rollback
    assert fixture.ci_run()["conclusion"] == "success"
    assert not fixture.candidate_refs()


def test_candidate_branch_modified_during_ci_is_not_deleted(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    fixture.upstream_change()
    fixture.start()
    fixture.env["RACE_SHA"] = fixture.base
    result = fixture.run("candidate-changed")
    assert result.returncode == 0, result.stdout + result.stderr
    assert fixture.main_sha() == fixture.ci_run()["head_sha"]
    assert fixture.git(fixture.origin, "rev-parse", f"refs/heads/{BRANCH}") == fixture.base
    assert "was changed; leaving it untouched" in result.stdout


def test_existing_candidate_branch_is_not_overwritten(sync_fixture: SyncFixture) -> None:
    fixture = sync_fixture
    fixture.upstream_change()
    fixture.git(fixture.origin, "update-ref", f"refs/heads/{BRANCH}", fixture.base)
    fixture.start()
    result = fixture.run()
    assert result.returncode != 0
    assert "already exists" in result.stdout
    assert fixture.main_sha() == fixture.base
    assert fixture.git(fixture.origin, "rev-parse", f"refs/heads/{BRANCH}") == fixture.base
    assert not (fixture.path / "gh-state.json").exists()


def test_workflow_uses_read_only_full_ci_and_fork_only_trigger() -> None:
    sync = yaml.safe_load((ROOT / ".github" / "workflows" / "upstream-sync.yml").read_text(encoding="utf-8"))
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    # PyYAML's YAML 1.1 parser turns the GitHub Actions 'on' key into True.
    assert set(sync[True]) == {"schedule", "workflow_dispatch"}
    assert "longdang193/anki_miner" in sync["jobs"]["sync"]["if"]
    assert "refs/heads/main" in sync["jobs"]["sync"]["if"]
    assert sync["jobs"]["sync"]["permissions"] == {"contents": "write", "actions": "write"}
    assert "workflow_dispatch" in ci[True]
    assert ci["permissions"] == {"contents": "read"}
    for job in ci["jobs"].values():
        assert all(value == "read" for value in job.get("permissions", {}).values())
        for step in job.get("steps", []):
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
