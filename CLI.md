# Anki Miner command line

Other programs can mine with an installed Anki Miner by running it with a `mine` command. The run uses the user's own Anki Miner settings (mining language, deck, note type, filters, dictionaries) and prints one JSON object per line, so a calling tool can follow progress and read the result.

For an API where the calling program names the words to mine, see API.md.

Requirements: Anki is running with the AnkiConnect add-on, and Anki Miner has been set up once (its window has saved settings).

## Where the executable is

| Install | Command |
|---|---|
| pip | `anki-miner` |
| Linux .deb | `/usr/bin/anki-miner` |
| Linux AppImage | `./AnkiMiner-<version>-Linux-x86_64.AppImage` |
| macOS | `/Applications/AnkiMiner.app/Contents/MacOS/AnkiMiner` |
| Windows | `%LOCALAPPDATA%\Programs\AnkiMiner\AnkiMiner.exe` |

Except with pip, the first word must be `mine`, `version` or `--api`; anything else opens the window. Use `mine --help` for help.

On Windows, `AnkiMiner.exe` is a GUI-subsystem program. Its output reaches a caller that captures stdout (for example `subprocess.run(..., capture_output=True)`), but `cmd.exe` shows nothing.

## Commands

```
anki-miner mine batch VIDEO_DIR SUBTITLE_DIR [--deck NAME]
anki-miner mine pairs --pair VIDEO SUBTITLE [--pair VIDEO SUBTITLE ...] [--deck NAME]
anki-miner mine reading PATH_OR_URL [PATH_OR_URL ...] [--deck NAME]
anki-miner mine youtube URL [URL ...] [--deck NAME]
anki-miner discover SUBTITLE [--video VIDEO] [--profile ID] [--output-mode MODE] [--output PATH] [--format FMT] [--fields FIELD ...] [--json-scope SCOPE] [--media-policy POLICY] [--accept-all | --accept-manifest PATH | --accept-id ID ...] [EXTRACTION_OPTIONS]
anki-miner version
```

- `batch` pairs the videos and subtitles in two folders by episode number, the same way Video → Batch does.
  `anki-miner mine batch ~/anime/show ~/subs/show`
- `pairs` mines the video/subtitle pairs you name. One pair is a single episode.
  `anki-miner mine pairs --pair ep01.mkv ep01.ja.srt --pair ep02.mkv ep02.ja.srt`
- `reading` mines subtitle files without video. It also accepts what Reading accepts in the app: `.txt`/`.epub`/`.pdf`/`.md`/`.markdown` books, mokuro manga, and web article addresses (`http://` or `https://`), whose main text is fetched and mined like pasted text.
  `anki-miner mine reading ep01.ja.srt ep02.ja.srt`
  `anki-miner mine reading "https://example.com/article"`
- `youtube` downloads and mines YouTube videos. Playlist links are refused; pass video links.
  `anki-miner mine youtube "https://www.youtube.com/watch?v=VIDEO_ID"`
- `--deck NAME` adds the cards to NAME instead of the deck in the user's settings. The deck must exist.
- `discover` runs automatic native discovery and optional AI sentence enrichment on `SUBTITLE`, defaulting safely to `export_only` (writes all eligible candidates with `pending` review status and never mutates Anki or marks candidates known).
  `anki-miner discover ep01.ja.srt --output ep01.json --format json`
  - **Profile authority & credentials**: `--profile ID` selects the saved profile (defaults to the active profile). The profile is authoritative for AI enabled state, provider, model, and provider settings; command-level extraction overrides (`--target-cefr`, `--explanation-language`, `--sentence-scope`, `--categories`, `--max-items-per-sentence`, `--extraction-settings PATH`, `--subtitle-offset`, `--secondary-subtitle`, `--merge-incomplete-cues`, `--include-known-words`, `--min-frequency-rank`, `--max-frequency-rank`, `--deck`) cannot override AI enablement, provider, model, or credentials. Credentials are resolved only from OS credential storage and are rejected in CLI arguments or run/settings files.
  - **Output modes & mode-specific options**: `--output-mode` is `export_only` (default), `anki_only`, or `anki_and_export`. `--output PATH`, `--format` (`markdown`, `csv`, `json`), and `--fields` are used only when the mode includes file export; `anki_only` does not require file-export options and rejects `--output`. `--video VIDEO` is required only when selected export fields (`audio`, `screenshot`) or Anki field mappings (`audio`, `picture`) need video-derived media.
  - **JSON contents**: `--json-scope full_provenance` (default) keeps the existing schema v2 provenance, including alternate occurrences, even with a small `--fields` list. Use `--json-scope selected_fields` to omit that nested content and include only the selected record fields. The discovery ID remains available for binding acceptance decisions. The app exposes the equivalent choice under **JSON contents**.
  - **File media**: Add `audio` and/or `screenshot` to `--fields` to generate assets for the chosen subtitle occurrence. Keep the adjacent `anki-media-…` folder next to the export. By default, missing requested media stops file publication. With `--media-policy available` (**Export available media; mark missing** in the app), every card is exported and each requested asset gets an `available` or `missing` status. This mode does not require `--video` for file export, but Anki mappings still can. Omit media fields entirely for text-only output. This does not upload media to Anki.
  - **Clip timing**: `start_time` and `end_time` are subtitle cue times. `audio_clip_start` and `audio_clip_end` describe the published audio when the encoder's source seek and the output duration can be verified; the end can be earlier than requested, for example at the end of the source. These fields are output by full-provenance JSON when available, or can be explicitly selected. Unverified or missing assets have no clip bounds.
  - **Non-interactive acceptance for Anki writes**: `anki_only` and `anki_and_export` require `--accept-all`, `--accept-manifest PATH` (`{"discovery_id": "...", "accepted_ids": ["..."]}` or an array of candidate IDs), or repeatable `--accept-id ID`. Unknown/stale candidate IDs or a manifest bound to another discovery result are rejected as `usage_error` (exit `2`) before any destination write.
  - **Duplicate checking & degraded modes**: `export_only` may read Anki for duplicate checks and continues when Anki is unavailable (marking `duplicate_check.status` as `incomplete` and adding `anki_check_incomplete` to candidate `review_flags`). When Anki output is requested, an unavailable Anki or failed duplicate check reports the Anki destination as failed without suppressing a successful file export (`partial`, exit `1`) and never writes around a failed duplicate check.
- `version` prints the app version.

## Output

stdout is JSON Lines: one ASCII-only JSON object per line, each with an `"event"` key. Once the command has started, its last line is exactly one `result` event, including for `--help` and internal errors. The exceptions are a process that is killed, or one interrupted before it installs its signal handlers.

Events:

| event | fields |
|---|---|
| `start` | `schema`, `app_version`, `command` (`batch`, `pairs`, `reading`, `youtube`, `discover`), `items` |
| `item_start` | `item`, `kind` (`episode`, `reading`, `youtube`, `discover`), `input` |
| `stage` | `item`, `index`, `total`, `name` |
| `progress` | `item`, `current`, `total`, `desc` |
| `download` | `item`, `label`, `fraction` (0–1, or `null`) — YouTube only |
| `message` | `item` (or `null`), `level` (`info`, `success`, `warning`, `error`), `text` |
| `item_done` | an item report (`discover` adds `discovery_id`, `output_mode`, `candidate_count`, `candidates`, `ai_status`, `duplicate_check`, `destinations`, `artifacts`) |
| `result` | `schema`, `status`, `error`, `cards_created`, `items` (item reports); `version` adds `app_version`; `discover` adds `output_mode`, `discovery_id`, `ai_status`, `duplicate_check`, `destinations`, `artifacts` |

A run refused before it starts has only `result`. Skipped items have no events of their own; they are in `result`.

An item report:

```json
{"item": 0, "kind": "episode", "input": {"video": "…", "subtitle": "…"},
 "status": "success", "cards_created": 12, "new_words_found": 12,
 "total_words_found": 140, "note_ids": [1726…], "errors": [], "retryable": false}
```

Item `status` is `success`, `failed`, `cancelled` or `skipped` (not reached after a cancel). File paths in `input` are absolute. Symlinks you pass are followed; links inside a batch folder are not. So paths can differ from the ones you passed; match items by `item`, their position in the run. `note_ids` are the Anki note IDs created. `retryable` is true only when the failure was transient and no note was written, so running the item again cannot duplicate cards. It is false for a YouTube rate limit, which can last an hour, and for a download that ran past three hours. A reading item's `input` is `{"path": "…", "title": "…"}`, a YouTube item's `{"url": "…"}`. A folder of manga volumes gives one item per volume, all with that folder's `path`. A web article's `input` is `{"url": "…"}`; a failed fetch is a failed item, `retryable` when the network or the site (HTTP 429/5xx) was at fault.

| `result.status` | exit code | meaning |
|---|---|---|
| `success` | 0 | Every item succeeded. 0 cards is a success when nothing was new. |
| `partial` | 1 | Some items succeeded, some failed (or in `discover`, one requested destination succeeded and another failed). |
| `failed` | 1 | Every item failed. |
| `error` | 1 | Internal error; details are in Anki Miner's log. |
| `usage_error` | 2 | Bad arguments, a missing file or folder, no pairs matched, or an unsupported URL. |
| `busy` | 3 | An Anki Miner window or another command-line or API run is open, or Anki is busy syncing. |
| `setup_error` | 4 | Nothing was mined: Anki Miner was never set up, the mining language's pack is missing, AnkiConnect is unreachable, the deck or note type is wrong, there is no offline dictionary, a dictionary, frequency list, pitch list or audio pack needs re-importing, or yt-dlp is missing. |
| `cancelled` | 130 | Stopped by SIGINT/SIGTERM. |

`schema` is 1. New fields may be added without changing it; a change that breaks existing readers increases it.

## Behaviour

- stderr carries free-form diagnostics and the output of child processes such as ffmpeg. Read it or send it to `DEVNULL`; an unread stderr pipe can fill up and stall the run.
- The word curator never opens. Every word that passes the user's filters is mined, even when "Review words before mining" is on.
- The command runs one at a time and never beside the window: while the Anki Miner window (including one opened past its "already running" warning) is open or another command-line or API run is working, it exits with `busy`, and `error` says which. Only `--api mine` (API.md) runs beside an idle window. Run jobs one after another.
- Nothing is retried automatically. Check `retryable` and run the item again if it is true.
- YouTube needs yt-dlp, which the app installs the first time it is used (Video → YouTube).
- To cancel, send SIGINT or SIGTERM on Linux and macOS; the run stops at its next step and reports `cancelled`. On Windows, terminate the process. Notes already added to Anki stay.
- Runs are written to Anki Miner's log and statistics like runs started in the app.
- With "Sync Anki after mining" on (Settings → Cards & Anki), a run that added cards asks Anki to sync once at the end and waits up to two minutes for the sync to finish, so the next run finds Anki free. A failed or unfinished sync is logged and does not change the run's `status`.

## Example (Python)

```python
import json
import subprocess

cmd = ["anki-miner", "mine", "pairs",
       "--pair", "ep01.mkv", "ep01.ja.srt",
       "--pair", "ep02.mkv", "ep02.ja.srt",
       "--deck", "My Show"]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
result = None
for line in proc.stdout:
    event = json.loads(line)
    if event["event"] == "item_done":
        print(event["input"]["video"], event["status"], event["cards_created"])
    elif event["event"] == "result":
        result = event
code = proc.wait()
if result is None:  # killed before it could report
    print("no result, exit code", code)
elif code != 0:
    print("run ended with", result["status"], result["error"])
```
