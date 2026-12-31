"""Resume uses local checkpoints; delivery and provider data are not cached here."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from anki_miner.models.processing import NotMinedReason
from anki_miner.models.word import LineLemmas, SentenceEdit, TokenizedWord
from anki_miner.models.youtube import FetchedMedia
from anki_miner.orchestration.episode_processor import EpisodeProcessor, _EpisodeContext
from anki_miner.services.media_mining_sessions import MediaMiningSession, MediaParseCheckpoint
from anki_miner.services.word_timing import word_timing_path


def _stage_key(session: MediaMiningSession, subtitle: Path, *, offset: float = 0.0) -> str:
    key = session.parse_key(subtitle, offset=offset, ranges=(), line_index=True)
    assert key is not None
    return key


def test_reopen_phase_one_uses_saved_tokens_lines_and_front_counts(tmp_path, test_config):
    config = replace(test_config, known_words_db_path=tmp_path / "known.sqlite3")
    subtitle = tmp_path / "episode.srt"
    subtitle.write_text("test data", encoding="utf-8")
    word = TokenizedWord("Hund", "Hund", "", "Der Hund.", 0.0, 1.0, 1.0)
    line = LineLemmas("Der Hund.", frozenset({"Hund"}), 0.0, 1.0, 1.0)
    parser = Mock(
        parse_subtitle_file_with_index=Mock(return_value=([word], [line])),
        parse_raw_entries=Mock(return_value=[(0.0, 1.0, "Der Hund.")]),
        count_lemmas=Mock(return_value=Counter(Hund=2)),
        count_fronts=Mock(return_value=Counter(Hund=2)),
        last_parse_rejects={"filter": NotMinedReason.WORD_TYPE},
    )
    proc = SimpleNamespace(
        config=config,
        cancelled=False,
        presenter=Mock(),
        subtitle_parser=parser,
        _announce_stage=Mock(),
        _wants_line_index=lambda: True,
        _parse_rejects=lambda: parser.last_parse_rejects.copy(),
        _report_ambiguous_readings=Mock(),
    )

    def mine(session):
        ctx = _EpisodeContext(0.0, "", str(subtitle), "episode", "", "episode")
        result = EpisodeProcessor._phase1_parse(proc, ctx, subtitle, saved_session=session)
        return result, ctx

    first, _ = mine(MediaMiningSession(config))
    # A new processor/session would otherwise tokenize the entire episode again.
    parser.parse_subtitle_file_with_index.side_effect = AssertionError("parse must stay cached")
    second, ctx = mine(MediaMiningSession(replace(config, ai_enabled=not config.ai_enabled)))
    assert first == second == ([word], [line])
    assert ctx.saved_front_counts == {"Hund": 2}
    assert ctx.not_mined == {"filter": NotMinedReason.WORD_TYPE}
    assert parser.parse_subtitle_file_with_index.call_count == 1
    assert parser.count_fronts.call_count == 1


def test_subtitle_change_and_fresh_policy_bypass_saved_parse(tmp_path, test_config):
    config = replace(test_config, known_words_db_path=tmp_path / "known.sqlite3")
    subtitle = tmp_path / "track.srt"
    subtitle.write_bytes(b"012345")
    store = MediaMiningSession(config)
    key = _stage_key(store, subtitle)
    assert key != _stage_key(store, subtitle, offset=0.1)
    word = TokenizedWord("Hund", "Hund", "", "Ein Hund.", 0.0, 1.0, 1.0, Path("media.wav"))
    word.sentence_edit = SentenceEdit("Der Hund.", 4, 8)
    word.clip_override = (0.25, 0.75)
    word.sentence_candidates = [replace(word, sentence_edit=None)]
    checkpoint = MediaParseCheckpoint([word], [], Counter(Hund=1), {})
    store.save_parse(key, checkpoint)
    assert MediaMiningSession(config).load_parse(key) == checkpoint
    fresh = MediaMiningSession(config, start_fresh=True)
    assert fresh.load_parse(key) is None
    subtitle.write_bytes(b"543210")
    assert _stage_key(MediaMiningSession(config), subtitle) != key


def test_reuses_online_subtitle_and_word_timings_across_workspaces(tmp_path, test_config):
    config = replace(test_config, known_words_db_path=tmp_path / "known.sqlite3")
    media = tmp_path / "synthetic.mp4"
    source = tmp_path / "generated.srt"
    media.write_bytes(b"fake video")
    source.write_bytes(b"fake subtitle")
    word_timing_path(source).write_bytes(b"fake timings")
    fetched = FetchedMedia(media, None, "generated")
    origin = MediaMiningSession(config)
    key = origin.online_subtitle_key(fetched, stage="transcribe", sub_mode="transcribe")
    assert key is not None
    origin.save_online_subtitle(key, source)
    next_workspace = tmp_path / "next"
    next_workspace.mkdir()
    resumed = MediaMiningSession(replace(config, ai_default_model="different"))
    assert resumed.online_subtitle_key(fetched, stage="transcribe", sub_mode="transcribe") == key
    restored = resumed.load_online_subtitle(key, fetched, next_workspace)
    assert restored is not None and restored.subtitle_file is not None
    assert restored.subtitle_file.parent == next_workspace
    assert restored.subtitle_file.read_bytes() == b"fake subtitle"
    assert word_timing_path(restored.subtitle_file).read_bytes() == b"fake timings"
    media.write_bytes(b"other media")
    assert resumed.online_subtitle_key(fetched, stage="transcribe", sub_mode="transcribe") != key


def test_phase_one_uses_indexed_counts_without_replaying_subtitle(tmp_path, test_config):
    from anki_miner.services.subtitle_parser import SubtitleMiningStats

    subtitle = tmp_path / "example.srt"
    subtitle.write_text("test data", encoding="utf-8")
    config = replace(test_config, known_words_db_path=tmp_path / "known.sqlite3")
    word = TokenizedWord("Hund", "Hund", "", "Hund Hund.", 0.0, 1.0, 1.0)
    line = LineLemmas("Hund Hund.", frozenset({"Hund"}), 0.0, 1.0, 1.0)
    parser = Mock(
        parse_subtitle_file_with_index=Mock(return_value=([word], [line])),
        parse_raw_entries=Mock(side_effect=AssertionError("do not read again for the log")),
        count_lemmas=Mock(side_effect=AssertionError("do not count again for the log")),
        count_fronts=Mock(side_effect=AssertionError("do not count again for the checkpoint")),
        last_subtitle_mining_stats=SubtitleMiningStats(lines=1, tokens=2, fronts=Counter(Hund=2)),
    )
    proc = SimpleNamespace(
        config=config,
        cancelled=False,
        presenter=Mock(),
        subtitle_parser=parser,
        _announce_stage=Mock(),
        _wants_line_index=lambda: True,
        _parse_rejects=dict,
        _report_ambiguous_readings=Mock(),
    )
    session = MediaMiningSession(config)
    ctx = _EpisodeContext(0.0, "", str(subtitle), "episode", "", "episode")

    assert EpisodeProcessor._phase1_parse(proc, ctx, subtitle, saved_session=session) == ([word], [line])
    assert ctx.saved_front_counts == {"Hund": 2}
    saved = session.load_parse(_stage_key(session, subtitle))
    assert saved is not None and saved.front_counts == {"Hund": 2}


def test_cancelled_fresh_phase_one_preserves_checkpoint_and_can_retry(tmp_path, test_config, monkeypatch):
    from anki_miner.services.subtitle_parser import SubtitleParserService

    config = replace(test_config, known_words_db_path=tmp_path / "known.sqlite3")
    subtitle = tmp_path / "example.srt"
    subtitle.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n猫。\n\n2\n00:00:03,000 --> 00:00:04,000\n犬。\n",
        encoding="utf-8",
    )
    prior = MediaMiningSession(config)
    key = _stage_key(prior, subtitle)
    previous = MediaParseCheckpoint(
        [TokenizedWord("prior", "prior", "", "prior", 0.0, 1.0, 1.0)], [], Counter(prior=1), {}
    )
    prior.save_parse(key, previous)

    monkeypatch.setattr("anki_miner.services.subtitle_parser.get_shared_tagger", lambda: lambda _text: ())
    parser = SubtitleParserService(config)
    proc = SimpleNamespace(
        config=config,
        cancelled=False,
        presenter=Mock(),
        subtitle_parser=parser,
        _announce_stage=Mock(),
        _wants_line_index=lambda: True,
        _parse_rejects=lambda: parser.last_parse_rejects.copy(),
        _report_ambiguous_readings=Mock(),
    )
    seen = []

    def interrupted(text, start, end):
        seen.append(text)
        proc.cancelled = True
        return text, [], [], start, end, end - start

    monkeypatch.setattr(parser, "_build_line_state", interrupted)
    ctx = _EpisodeContext(0.0, "", str(subtitle), "episode", "", "episode")
    fresh = MediaMiningSession(config, start_fresh=True)

    assert EpisodeProcessor._phase1_parse(proc, ctx, subtitle, saved_session=fresh) == ([], None)
    assert proc.cancelled and len(seen) == 1
    assert subtitle.resolve() not in parser._line_cache
    assert prior.load_parse(key) == previous
    assert ctx.saved_front_counts is None

    def complete(text, start, end):
        seen.append(text)
        return text, [], [], start, end, end - start

    # A new run can use the same service; the cancellation scope did not leak.
    monkeypatch.setattr(parser, "_build_line_state", complete)
    assert parser.parse_subtitle_file_with_index(subtitle) == ([], [])
    assert len(seen) == 3
    assert len(parser._line_cache[subtitle.resolve()][1]) == 2
