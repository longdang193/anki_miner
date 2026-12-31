#!/usr/bin/env python3
"""Test a merge of upstream/main before advancing the fork's main branch.

The privileged runner never executes the candidate's code; GitHub dispatches the
existing (unchanged) read-only CI workflow on a temporary branch instead.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from typing import Any

CI_DISCOVERY_SECONDS = 300
CI_TIMEOUT_SECONDS = 3000
POLL_SECONDS = 20
PROTECTED_PATHS = (".github/workflows", ".github/actions", "scripts/sync_upstream.py")


class SyncError(RuntimeError):
    """The safe sync could not complete; leave main untouched."""


def command(*args: str, timeout: int = 120) -> str:
    try:
        result = subprocess.run(args, check=True, text=True, capture_output=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        # Git prints merge conflicts on stdout. Include both streams for diagnosis.
        raise SyncError(f"{args[0]} failed ({exc.returncode}):\n{exc.stdout}{exc.stderr}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SyncError(f"{args[0]} timed out after {timeout} seconds") from exc
    return result.stdout.strip()


def git(*args: str, timeout: int = 120) -> str:
    return command("git", "-c", "core.hooksPath=/dev/null", *args, timeout=timeout)


def remote_ref(ref: str) -> str:
    """Return the exact remote ref SHA, or an empty string if absent."""
    result = git("ls-remote", "--heads", "origin", ref)
    return result.split()[0] if result else ""


def summary(message: str) -> None:
    print(message, flush=True)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{message}\n\n")


def matching_run(run: dict[str, Any], branch: str, sha: str) -> bool:
    return run.get("head_sha") == sha and run.get("head_branch") == branch and run.get("event") == "workflow_dispatch"


def wait_for_ci(repository: str, branch: str, sha: str) -> int:
    endpoint = f"repos/{repository}/actions"
    command("gh", "workflow", "run", "ci.yml", "--repo", repository, "--ref", branch)
    discovery_deadline = time.monotonic() + CI_DISCOVERY_SECONDS
    while True:
        body = json.loads(
            command(
                "gh",
                "api",
                "--method",
                "GET",
                f"{endpoint}/workflows/ci.yml/runs",
                "-f",
                "event=workflow_dispatch",
                "-f",
                f"branch={branch}",
                "-f",
                f"head_sha={sha}",
                "-f",
                "per_page=20",
            )
        )
        matches = [run for run in body["workflow_runs"] if matching_run(run, branch, sha)]
        if len(matches) > 1:
            raise SyncError("More than one CI run matched the unique candidate; refusing an ambiguous gate")
        if matches:
            run_id = matches[0]["id"]
            if not isinstance(run_id, int) or run_id < 1:
                raise SyncError("Invalid CI run ID")
            break
        if time.monotonic() >= discovery_deadline:
            raise SyncError("No CI run appeared for the exact candidate within five minutes")
        time.sleep(POLL_SECONDS)

    summary(f"Waiting for [CI run {run_id}](https://github.com/{repository}/actions/runs/{run_id}) on `{sha}`.")
    deadline = time.monotonic() + CI_TIMEOUT_SECONDS
    while True:
        run = json.loads(command("gh", "api", f"{endpoint}/runs/{run_id}"))
        if not matching_run(run, branch, sha):
            raise SyncError("CI run no longer identifies the exact dispatched candidate")
        if run.get("status") == "completed":
            if run.get("conclusion") != "success":
                raise SyncError(f"Candidate CI concluded {run.get('conclusion')!r}; main was not changed")
            return run_id
        if time.monotonic() >= deadline:
            # This exact run belongs to our candidate. Stop consuming runner
            # resources when possible; cancellation itself never permits merge.
            try:
                command("gh", "run", "cancel", str(run_id), "--repo", repository)
            except SyncError as exc:
                summary(f"Warning: could not cancel candidate CI run {run_id}: {exc}")
            raise SyncError("Timed out waiting for candidate CI; main was not changed")
        time.sleep(POLL_SECONDS)


def sync(upstream_url: str, repository: str, branch: str) -> None:
    base = git("rev-parse", "HEAD")
    main_ref = "refs/heads/main"
    if git("status", "--porcelain"):
        raise SyncError("Expected a clean checkout of fork/main")
    if remote_ref(main_ref) != base:
        raise SyncError("Fork main changed since dispatch; retry on the current main")

    git("fetch", "--no-tags", "--no-recurse-submodules", upstream_url, "refs/heads/main", timeout=600)
    upstream = git("rev-parse", "FETCH_HEAD")
    # Already an ancestor: no merge commit, branch, or CI run is necessary.
    ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", upstream, base], check=False)
    if ancestry.returncode == 0:
        summary(f"Already up to date with upstream `{upstream}`; no CI run needed.")
        return
    if ancestry.returncode != 1:
        raise SyncError("Unable to determine upstream ancestry")
    summary(f"Merging upstream `{upstream}` into fork base `{base}`.")
    try:
        git(
            "-c",
            "user.name=github-actions[bot]",
            "-c",
            "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "merge",
            "--no-ff",
            "--no-edit",
            "--no-gpg-sign",
            upstream,
        )
    except SyncError as exc:
        conflicts = git("diff", "--name-only", "--diff-filter=U")
        if conflicts:
            summary(f"Upstream merge requires manual conflict resolution:\n\n```text\n{conflicts}\n```")
            git("merge", "--abort")
            raise SyncError("Upstream merge did not complete; no candidate was published") from exc
        raise SyncError(f"Upstream merge did not complete; no candidate was published.\n{exc}") from exc

    candidate = git("rev-parse", "HEAD")
    # A new or modified workflow must never run with this fork's credentials
    # merely because upstream supplied it. Review these paths manually first.
    workflow_changes = git("diff", "--name-only", base, candidate, "--", *PROTECTED_PATHS)
    if workflow_changes:
        summary(f"Upstream changes to CI or sync code need manual review:\n\n```text\n{workflow_changes}\n```")
        raise SyncError("Automation definition changed; refusing to publish this candidate")

    candidate_ref = f"refs/heads/{branch}"
    if remote_ref(candidate_ref):
        raise SyncError("Temporary candidate branch already exists; refusing to overwrite it")
    if remote_ref(main_ref) != base:
        raise SyncError("Fork main changed before candidate publication; retry on the current main")
    git("push", "origin", f"{candidate}:{candidate_ref}", timeout=600)
    try:
        run_id = wait_for_ci(repository, branch, candidate)
        if remote_ref(main_ref) != base:
            raise SyncError("Fork main advanced during candidate CI; retry on the current main")
        # A normal push can silently undo a rollback to an ancestor between
        # the check above and the push. Require both fast-forward ancestry
        # and a server-enforced exact-base lease. The lease permits only this
        # tested candidate to advance the original base, never a rewrite.
        git("merge-base", "--is-ancestor", base, candidate)
        git("push", f"--force-with-lease={main_ref}:{base}", "origin", f"{candidate}:{main_ref}", timeout=600)
        summary(f"Merged candidate `{candidate}` to main after successful CI run {run_id}.")
    finally:
        # Delete only this run's own unchanged temporary branch. If runner
        # cancellation prevents cleanup, the unique name cannot block retries.
        try:
            current = remote_ref(candidate_ref)
            if current == candidate:
                # This lease protects deletion of the temporary ref; a
                # concurrent edit cannot be deleted.
                git("push", f"--force-with-lease={candidate_ref}:{candidate}", "origin", "--delete", branch)
            elif current:
                summary(f"Warning: temporary branch `{branch}` was changed; leaving it untouched.")
        except SyncError as exc:
            summary(f"Warning: temporary branch cleanup failed for `{branch}`: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-url", required=True)
    args = parser.parse_args()
    repository = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    if not re.fullmatch(r"[0-9]+-[0-9]+", f"{run}-{attempt}"):
        parser.error("Expected numeric GitHub run ID and attempt")
    branch = f"upstream-sync-candidate/{run}-{attempt}"
    try:
        sync(args.upstream_url, repository, branch)
    except (SyncError, ValueError, KeyError) as exc:
        summary(f"Sync stopped: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
