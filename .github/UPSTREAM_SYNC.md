# Fork upstream sync

`Sync upstream` checks `0xzerolight/anki_miner`'s `main` once a day and can also
be run manually (**Actions → Sync upstream → Run workflow → main**).
It does not create releases, tags, or publishing credentials, and uses the
repository's short-lived `GITHUB_TOKEN` rather than a personal access token.
Enable the workflow and its schedule after reviewing and merging the initial
setup; GitHub may disable schedules on inactive forks.

## What merges automatically

A clean merge of upstream into the exact current fork main is pushed to a
unique temporary branch. The existing read-only `CI` workflow is explicitly
dispatched on that branch (token-generated pushes don't trigger ordinary CI).
Only success on the exact candidate SHA permits advancing main to that same
commit. The script checks fast-forward ancestry and uses an explicit expected-
base SHA lease (`--force-with-lease=refs/heads/main:<base>`). Both are required:
a concurrent main rollback or advance is rejected atomically instead of being
silently undone. The temporary branch is then deleted. If upstream is
already included, the job exits without creating a branch or starting CI.

The workflow never automatically overwrites fork commits, bypasses branch
protection, or resolves conflicts. Changes to workflow definitions, local
Actions, or the sync script itself always require review. The privileged sync
runner does not execute candidate code; the candidate's separate CI has a
read-only token and no explicit secrets. Existing tag-triggered release and
publish workflows are not dispatched.

## When a sync stops

A red run means the sync did not finish normally. Check the current main and
open its job summary for conflicts, automation changes, a candidate CI failure,
or a stale fork main. Existing CI failures on the fork also block automatic
merges; fix them instead of weakening the gate. Branch protections that forbid
the bot's leased fast-forward push also stop the job; do **not** disable checks
to fix this. A manual merge using the fork's normal pull-request and CI process
remains supported. Resolve real
conflicts and review any automation changes before merging, then rerun the
sync. There is no need to change the workflow for content conflicts.

To inspect a conflict locally:

```sh
git fetch origin
git switch -c review-upstream origin/main
git fetch --no-tags https://github.com/0xzerolight/anki_miner.git main
git merge --no-ff FETCH_HEAD
```

Resolve conflicts, review the candidate's CI and publish a normal review PR;
if not proceeding, run `git merge --abort`. Do not force-push main. If a run
is cancelled during candidate CI, the temporary `upstream-sync-candidate/…`
branch may remain, and the separately dispatched CI may continue. Cancel that
CI if it is no longer needed, then delete the temporary branch only after
confirming both runs are finished. Ordinary failures clean their unchanged
candidate branch automatically; its deletion uses an exact-SHA lease so a
concurrently modified candidate branch is preserved. Main never performs a
non-fast-forward update: its exact-base lease is combined with an explicit
ancestry check. If CI times out, the sync attempts to cancel that exact CI run.

Keep fork-specific code in small, isolated modules where possible, and prefer
upstream fix submissions rather than maintaining duplicate implementations.

Fork-specific user documentation lives in [FORK_FEATURES.md](../FORK_FEATURES.md); keep the upstream README and its translated editions synchronized.
