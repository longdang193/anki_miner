# Anki Miner fork features

The [upstream README](README.md) remains canonical for shared features and translations. This document describes the fork-specific additions.

- Reading supports Markdown (`.md` and `.markdown`).
- German Novels curation has an optional [Wortfamilien order](RESOURCES.md#german-word-families-in-reading--novels) that uses a local index without changing exports.

**Interactive mining:** Mine the source, optionally run AI sentence enrichment,
then choose **Anki only**, **Export only** (Markdown, CSV, or JSON), or
**Anki + Export**. AI enrichment uses the provider configured in **Settings → AI**,
and can find expressions even when there are no new native words. **Recommend
example** in Novels is separate: it helps choose an example for an existing word.
Before starting AI, Anki Miner checks the configured Anki destination without
writing to it. If the check fails, you can cancel or explicitly run AI for file
export only. Skipping AI and choosing Export only does not require that check.
Unattended Video Batch uses the AI and output defaults in Settings.

In Reading, enrichment defaults to text units containing the selected native words
when there are any. The broader option covers the current reading item. Each pass
is limited to 300 text units; for longer sources, narrow the word selection or
mine a shorter excerpt. The chosen text is sent to the configured provider only
after **Start AI Enrichment**.

When opted-in enrichment supplies a usable study sentence, it becomes the card
sentence by default. Good originals can stay unchanged. For a typo or broken
source block, enrichment asks for the smallest clear repair, without changing
the target words or inventing details. You can compare the suggestion with the
exact original and choose the original instead; there is no need to confirm
every good suggestion. If the result cannot be validated, the original is
kept. Native Reading adjustments are requested in the same enrichment batches,
not in a separate request per word.

The original stays attached as source evidence. When the card sentence differs,
Anki does not play or show the original sentence's audio, image, or translation
as if they belonged to the new text. Rich exports can include **Study sentence**
separately from source text and media.

The separate **Recommend example** control prefers a usable, exact source
sentence containing the selected word. Headings, lists, and incomplete snippets
are not offered as whole originals. If no suitable original exists and
recommendation is enabled, the model can suggest one generated sentence without
replacing the existing selection on its own.

**Optional cloud transcription:** In **Settings → Transcription & Alignment**, choose
**Deepgram (cloud)** as the **Generate Subtitles provider**, then select Nova-3
or Nova-2. Save an API key in **Transcription & Alignment** to use the operating
system credential store, or set `DEEPGRAM_API_KEY` in the environment that launches
Anki Miner. The saved key takes precedence. Clearing it leaves the environment
fallback in effect, if set. The key is never written to app settings or exports.
Starting **Generate Subtitles** uploads
the selected audio track to Deepgram and may incur charges. The request opts
out of Deepgram's model-improvement program. Smart Format and Utterances are
on by default, using Deepgram's 0.8-second utterance split. Cancel closes the
local connection promptly and sends no other file. It cannot undo bytes already
sent, stop server-side work, or reverse billing. A request also has a total time limit.
Alignment, Audiobook Sync, YouTube, and the CLI keep using their existing
local transcription behavior. See [Deepgram's supported languages and models](https://developers.deepgram.com/docs/models-languages-overview/).

**Sentence-timed card audio:** Keep `episode.words.json` beside `episode.srt`
and select the SRT as usual. Generate Subtitles writes the companion file
when the transcription engine provides usable word times. Anki Miner checks
that it matches the subtitle and media, and uses the full spoken sentence for
card audio where it can match the words reliably. The original cue timing is
still used for source positions. Existing SRTs still work without the companion
file. Missing or unverified timings, a nonzero subtitle offset, or a manually
selected audio track use cue timing instead. Manual clip edits take precedence.


## Experimental German offline phrase suggestions

In **Settings → Sentences**, enable **Suggest German phrases offline (experimental)**
and turn on the normal **Review words before mining** preference. Supported
interactive German reading and subtitle mining reuses the already-loaded German
dependency parser. No extra model, external AI request, or bundled phrase lexicon
is involved.

Only expressions with an exact headword and usable meaning in an enabled indexed
offline dictionary appear in the Word Curator. They start **unchecked** and show
the original sentence and its grounded component spans, including discontinuous
expressions. Check a phrase to include it in the chosen Anki/export destination.
Unattended runs never automatically select these candidates. A dictionary without
a matching phrase simply yields no suggestion; support is deliberately limited to
common verbal expression structures, and the intended sense remains for the user
to review.

Offline phrases count toward the output selection but not the AI selected-native-word
scope. With a phrase-only selection, **Continue without AI** keeps the phrases;
any broad AI pass requires explicitly choosing all eligible source text.
