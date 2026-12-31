from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.languages.registry import get_profile
from anki_miner.models import MediaData
from anki_miner.models.curation import CurationDecisions, resolve_candidate
from anki_miner.models.learning_candidate import CandidateOccurrence, from_tokenized_word, representative_occurrence
from anki_miner.models.word import TokenizedWord
from anki_miner.orchestration import episode_processor
from anki_miner.orchestration.episode_processor import EpisodeProcessor, PostCurationHandoffDecision
from anki_miner.presenters import NullPresenter
from anki_miner.services.candidate_matching import DuplicateCheck, DuplicateCheckStatus
from anki_miner.services.enrichment.candidates import learning_candidates
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.schemas import EnrichmentItem, EvidenceRange, SentenceResult, make_sentence
from anki_miner.services.media_extractor import resolve_audio_window
from anki_miner.services.rich_export_media import _candidate_window
from anki_miner.services.sentence_audio import apply_candidate_sentence_audio, apply_sentence_audio
from anki_miner.services.word_timing import (
    build_sentence_timings,
    read_word_timings,
    word_timing_path,
    write_word_timings,
)
from tests.conftest import build_processor

_TEXT = "Guten Morgen. Heute lesen wir ein Buch."
_WORDS = (
    ("guten", 0.05, 0.56),
    ("morgen", 0.56, 1.20),
    ("heute", 1.84, 2.24),
    ("lesen", 2.24, 2.64),
    ("wir", 2.64, 2.8),
    ("ein", 2.8, 3.04),
    ("buch", 3.04, 3.36),
)
_RULES = get_profile("de").sentence_rules


def _ai_phrase(subtitle):
    sentence = make_sentence("s1", _TEXT)
    item = EnrichmentItem(
        expression="ein Buch",
        category="idiom",
        evidence=(EvidenceRange(5, 6, 30, 38, "ein Buch."),),
        meaning="a book",
        grammar_pattern=None,
        example_sentence="Das ist ein Buch von mir.",
        cefr=None,
        learning_reason=None,
        flags=(),
    )
    (candidate,) = learning_candidates(
        [sentence],
        [SentenceResult("s1", "success", (item,), ())],
        source=str(subtitle),
        episode="lesson",
        timings={"s1": (0.0, 4.0)},
    )
    return candidate


def test_ai_phrase_clips_the_selected_occurrence_without_mixing_generated_text(tmp_path):
    media = tmp_path / "lesson.wav"
    media.touch()
    subtitle = tmp_path / "lesson.srt"
    subtitle.touch()
    timings = build_sentence_timings([(0.0, 4.0, _TEXT)], _WORDS, _RULES)
    candidate = _ai_phrase(subtitle)
    alternative = CandidateOccurrence(source_sentence="Das Buch.", cue_start=9.0, cue_end=10.0)
    candidate.occurrences.insert(0, alternative)
    (refined,) = apply_candidate_sentence_audio([candidate], timings, subtitle=subtitle, media=media)
    chosen = representative_occurrence(refined)
    assert chosen is not None
    assert chosen.source_sentence == "Heute lesen wir ein Buch."
    assert chosen.source_spans == ((3, 4),)
    assert chosen is refined.occurrences[1]
    assert refined.occurrences[0] is alternative
    assert refined.source_sentence == chosen.source_sentence and refined.source_spans == chosen.source_spans
    assert refined.example == candidate.example
    assert candidate.source_sentence == _TEXT
    assert chosen.sentence_audio_window == pytest.approx((1.76, 3.44))
    assert _candidate_window(refined, None, include_audio=True) == (
        media.resolve(),
        0.0,
        4.0,
        chosen.sentence_audio_window,
    )


@pytest.mark.parametrize("single_sentence", [False, True])
def test_ai_phrase_keeps_explicit_original_when_preparing_sentence_audio(tmp_path, single_sentence):
    media = tmp_path / "lesson.wav"
    media.touch()
    subtitle = tmp_path / "lesson.srt"
    subtitle.touch()
    candidate = _ai_phrase(subtitle)
    text = _TEXT
    words = _WORDS
    if single_sentence:
        text = "Heute lesen wir ein Buch."
        words = _WORDS[2:]
        (occurrence,) = candidate.occurrences
        candidate = replace(
            candidate,
            source_sentence=text,
            source_spans=((3, 4),),
            occurrences=[replace(occurrence, source_sentence=text, source_spans=((3, 4),))],
        )
    original = resolve_candidate(candidate, study_choice="original")
    assert original.study_sentence_source == "original"
    timings = build_sentence_timings([(0.0, 4.0, text)], words, _RULES)
    (prepared,) = apply_candidate_sentence_audio([original], timings, subtitle=subtitle, media=media)
    chosen = representative_occurrence(prepared)
    assert chosen is not None
    assert (prepared.source_sentence, chosen.source_sentence) == (text, text)
    assert prepared.source_spans == chosen.source_spans == original.source_spans
    assert (prepared.cue_start, prepared.cue_end) == (0.0, 4.0)
    if single_sentence:
        assert chosen.sentence_audio_window == pytest.approx((1.76, 3.44))
    else:
        assert chosen.sentence_audio_window is None


def test_ai_phrase_uses_cue_when_provenance_translation_or_span_does_not_match(tmp_path):
    media = tmp_path / "lesson.wav"
    subtitle = tmp_path / "lesson.srt"
    media.touch()
    subtitle.touch()
    timings = build_sentence_timings([(0.0, 4.0, _TEXT)], _WORDS, _RULES)
    candidate = _ai_phrase(subtitle)
    occurrence = candidate.occurrences[0]
    mismatches = [
        replace(candidate, sentence_translation="A translation for both sentences"),
        replace(candidate, review_flags={"ai_generated_example"}),
        replace(candidate, source_sentence="A manually edited source sentence"),
        replace(candidate, audio_ref="already-chosen.wav"),
        replace(candidate, occurrences=[replace(occurrence, video_file=tmp_path / "other.wav")]),
        replace(
            candidate, source_spans=((0, 1), (5, 6)), occurrences=[replace(occurrence, source_spans=((0, 1), (5, 6)))]
        ),
    ]
    assert apply_candidate_sentence_audio(mismatches, timings, subtitle=subtitle, media=media) == mismatches


def token(text, start=0.0, end=4.0):
    offset = text.index("lesen")
    return TokenizedWord(
        "lesen",
        "lesen",
        "",
        text,
        start,
        end,
        end - start,
        surface_start=offset,
        surface_end=offset + len("lesen"),
    )


@pytest.mark.parametrize("speech", [_WORDS, _WORDS[1:]], ids=["whole-batch", "partial"])
def test_episode_mining_discovers_neighbor_and_cuts_second_sentence(tmp_path, speech):
    media = tmp_path / "lesson.wav"
    media.write_bytes(b"synthetic audio")
    srt = tmp_path / "lesson.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{_TEXT}\n", encoding="utf-8")
    initial = srt.read_bytes()
    write_word_timings(srt, media, speech, track_language="de")

    processor = SimpleNamespace(
        config=SimpleNamespace(subtitle_offset=0.0, mining_language="de", language="de"),
        presenter=Mock(),
        subtitle_parser=Mock(),
        _parse_sentence=lambda text: [token(text)],
    )
    processor.subtitle_parser.parse_raw_entries.return_value = [(0.0, 4.0, _TEXT)]
    prepare = EpisodeProcessor._sentence_audio_preparer(processor, srt, media, None)
    original = token(_TEXT)
    refined, manual = prepare([original, replace(original, clip_override=(0.5, 1.5))])
    assert refined.sentence == "Heute lesen wir ein Buch."
    assert refined.sentence[refined.surface_start : refined.surface_end] == "lesen"
    assert (refined.start_time, refined.end_time) == (0.0, 4.0)
    assert refined.sentence_audio_window == pytest.approx((1.76, 3.44))
    assert resolve_audio_window(refined, 0.3) == pytest.approx((1.76, 1.68))
    assert resolve_audio_window(manual, 0.3) == (0.5, 1.0)
    assert manual.sentence == _TEXT
    assert srt.read_bytes() == initial
    assert original.sentence == _TEXT
    prepare([original])
    processor.subtitle_parser.parse_raw_entries.assert_called_once()
    candidate = from_tokenized_word(refined)
    assert _candidate_window(candidate, media, include_audio=True) == (
        media.resolve(),
        0.0,
        4.0,
        refined.sentence_audio_window,
    )
    assert _candidate_window(candidate, media, include_audio=False) == (media.resolve(), 0.0, 4.0, None)


@pytest.mark.parametrize("study", [None, "Heute lesen wir zusammen."])
def test_timing_does_not_replace_a_source_cue_shown_in_study_comparison(tmp_path, study):
    cue = (0.0, 4.0, _TEXT)
    timings = build_sentence_timings([cue], _WORDS, _RULES)
    original = replace(token(_TEXT), study_sentence=study)
    (prepared,) = apply_sentence_audio(
        [original],
        timings,
        media=tmp_path / "lesson.wav",
        parse_sentence=lambda text: [token(text)],
        preserve_source_cues={cue},
    )

    assert prepared is original
    assert resolve_audio_window(prepared, 0) == (0.0, 4.0)


def test_timing_can_span_a_cue_boundary(tmp_path):
    cues = [(1.8, 2.63, "Heute lesen"), (2.63, 3.65, "wir ein Buch.")]
    matches = build_sentence_timings(cues, _WORDS[2:], _RULES)
    (first,) = apply_sentence_audio(
        [token("Heute lesen", 1.8, 2.63)],
        matches,
        media=tmp_path / "lesson.wav",
        parse_sentence=lambda text: [token(text)],
    )
    assert first.sentence == "Heute lesen wir ein Buch."
    assert first.sentence_audio_window == pytest.approx((1.76, 3.44))
    assert matches[cues[0]][0].audio_window == matches[cues[1]][0].audio_window


@pytest.mark.parametrize(
    ("language", "left", "right", "next_start", "joined"),
    [
        ("de", "Ich fahre nach", "Berlin.", 1.05, True),
        ("de", "Das kenne ich aus", "Deutschland.", 1.0, True),
        ("en", "Ich fahre nach", "Berlin.", 1.05, False),
        ("de", "Ich fahre", "Berlin.", 1.05, False),
        ("de", "Ich fahre nach.", "Berlin.", 1.05, False),
        ("de", "Ich fahre nach", "Mara: Berlin.", 1.05, False),
        ("de", "Ich fahre nach", "mara: Berlin.", 1.05, False),
        ("de", "Ich fahre nach", "- Berlin.", 1.05, False),
        ("de", "Ich fahre nach", "\u2014 Berlin.", 1.05, False),
        ("de", "Ich fahre nach", "Danach sah ich Mareike.", 1.05, False),
        ("de", "Ich fahre nach", "Berlin ist gut besucht.", 1.05, False),
        ("de", "Ich fahre nach", "Mara kommt.", 1.05, False),
        ("de", "Ich fahre nach", "Heute gehen wir ins Kino.", 1.05, False),
        ("de", "Wir warteten noch", "dann ging es weiter.", 1.05, False),
        ("de", "Wir warteten noch", "dann kann Maria gehen.", 1.05, False),
        ("de", "Wir warteten noch", "danach musste Thomas gehen.", 1.05, False),
        ("de", "Wir wollen", "heute bei Maria bleiben.", 1.05, True),
        ("de", "Wenn es regnet,", "dann kann Maria drinnen bleiben.", 1.05, True),
        ("de", "Ich fahre nach", "Speaker 1: Berlin.", 1.05, False),
        ("de", "Ich fahre nach", "speaker 1: Berlin.", 1.05, False),
        ("de", "Wenn wir fertig waren,", "dann ging es weiter.", 1.05, True),
        ("de", "Heute lesen", "wir ein Buch.", 1.05, True),
        ("de", "Wir wollen", "heute nach Mainz fahren.", 1.05, True),
        ("de", "Wir fahren nach", "Frankfurt am Main.", 1.05, True),
        ("en", "We waited", "then he left.", 1.05, True),
        ("de", "Ich fahre nach", "Berlin.", 1.7, False),
        ("de", "Ich fahre nach", "Berlin.", 0.9, False),
    ],
)
def test_uppercase_cue_boundaries_require_german_continuation_evidence(language, left, right, next_start, joined):
    cues = [(0.0, 1.0, left), (next_start, next_start + 1.0, right)]
    words = []
    for start, end, text in cues:
        tokens = [token for token in text.split() if any(char.isalnum() for char in token)]
        step = (end - start) / len(tokens)
        words.extend((text, start + i * step + 0.05, start + (i + 1) * step - 0.05) for i, text in enumerate(tokens))
    matches = build_sentence_timings(cues, words, get_profile(language).sentence_rules)
    both = f"{left} {right}"
    assert (any(timing.text == both for entries in matches.values() for timing in entries)) is joined
    if joined:
        assert matches[cues[0]][0].audio_window == matches[cues[1]][0].audio_window
        assert matches[cues[0]][0].cue_offset == matches[cues[1]][0].cue_offset == 0
        assert matches[cues[1]][0].sentence_offset == len(left) + 1


def _unit_word_timings(text):
    return [(word, float(i), float(i) + 0.8) for i, word in enumerate(text.split())]


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("Falscher Anfang. Sauberer Mittelteil. Genaues Ende.", ["Sauberer Mittelteil.", "Genaues Ende."]),
        ("Richtiger Anfang. Falsche Mitte. Genaues Ende.", ["Richtiger Anfang.", "Genaues Ende."]),
        ("Richtiger Anfang. Sauberer Mittelteil. Falsches Ende.", ["Richtiger Anfang.", "Sauberer Mittelteil."]),
        ("Sauberer Mittelteil. Richtiger Anfang. Genaues Ende.", ["Genaues Ende."]),
        (
            "Richtiger Anfang. Sauberer Mittelteil. Sauberer Mittelteil. Genaues Ende.",
            ["Richtiger Anfang.", "Genaues Ende."],
        ),
    ],
)
def test_mismatched_batch_recovers_only_unique_exact_sentences_in_order(spoken, expected):
    cue = (0.0, 10.0, "Richtiger Anfang. Sauberer Mittelteil. Genaues Ende.")
    timings = build_sentence_timings([cue], _unit_word_timings(spoken), _RULES)
    assert [timing.text for timing in timings[cue]] == expected
    for timing in timings[cue]:
        assert timing.text == cue[2][timing.cue_offset : timing.cue_offset + timing.length]


def test_repeated_subtitle_sentences_are_not_assigned_one_ambiguous_audio_span():
    cue = (0.0, 10.0, "Alles klar. Alles klar. Dritter Satz.")
    timings = build_sentence_timings([cue], _unit_word_timings("Alles klar. Dritter Satz."), _RULES)
    assert [timing.text for timing in timings[cue]] == ["Dritter Satz."]


def test_partial_recovery_requires_word_boundaries_and_disjoint_audio():
    cue = (0.0, 10.0, "Falscher Satz. Hallo Welt. Dritter Satz.")
    words = _unit_word_timings("Anders. Vorhallo Welt. Dritter Satz.")
    timing = build_sentence_timings([cue], words, _RULES)
    assert [part.text for part in timing[cue]] == ["Dritter Satz."]
    overlap_word = ("Anders.", 0.0, 1.1)
    words = [overlap_word, *_unit_word_timings("Anders. Hallo Welt. Dritter Satz.")[1:]]
    timing = build_sentence_timings([cue], words, _RULES)
    assert [part.text for part in timing[cue]] == ["Dritter Satz."]


def test_partial_recovery_keeps_cue_offsets_for_a_split_sentence():
    cues = [(0.0, 2.0, "Falscher Satz. Heute lesen"), (2.05, 4.0, "wir ein Buch.")]
    words = [
        ("Anders", 0.1, 0.6),
        ("Heute", 0.7, 1.25),
        ("lesen", 1.3, 1.8),
        ("wir", 2.1, 2.3),
        ("ein", 2.4, 2.6),
        ("Buch", 2.7, 3.2),
    ]
    timings = build_sentence_timings(cues, words, _RULES)
    (first,) = timings[cues[0]]
    (second,) = timings[cues[1]]
    assert first.text == second.text == "Heute lesen wir ein Buch."
    assert first.audio_window == second.audio_window
    assert (first.cue_offset, first.sentence_offset, first.length) == (15, 0, 11)
    assert (second.cue_offset, second.sentence_offset, second.length) == (0, 12, 13)


def test_partial_recovery_limits_and_reports_mismatch_without_logging_speech(monkeypatch, caplog):
    from anki_miner.services import word_timing

    cue = (0.0, 10.0, "Vertraulicher Satz. Dritter Satz.")
    words = _unit_word_timings("Anders. Dritter Satz.")
    monkeypatch.setattr(word_timing, "_MAX_PARTIAL_SPOKEN_CHARS", 8)
    with caplog.at_level("INFO", logger=word_timing.__name__):
        assert not build_sentence_timings([cue], words, _RULES)
    assert "1 cue batches had mismatched speech" in caplog.text
    assert "verified 0 individual sentences" in caplog.text
    assert "Vertraulicher" not in caplog.text and "Dritter" not in caplog.text


def test_unmatched_speech_and_unanchored_selection_do_not_change_cards(tmp_path):
    cues = [(0.0, 4.0, _TEXT)]
    assert not build_sentence_timings(cues, _WORDS[1:-1], _RULES)
    matches = build_sentence_timings(cues, _WORDS, _RULES)
    original = token(_TEXT)
    words = [
        replace(original, sentence_translation="A translation for both sentences"),
        replace(original, example_is_generated=True),
        replace(original, video_file=tmp_path / "other.wav"),
        replace(original, surface_start=-1, surface_end=-1),
    ]
    assert (
        apply_sentence_audio(
            words, matches, media=tmp_path / "lesson.wav", parse_sentence=Mock(side_effect=AssertionError)
        )
        == words
    )


def test_sidecar_is_optional_and_bound_to_both_files(tmp_path):
    media = tmp_path / "episode.mp4"
    media.write_bytes(b"first")
    srt = tmp_path / "episode.srt"
    srt.write_bytes(b"subtitles")
    assert not read_word_timings(srt, media, track_language="de")
    write_word_timings(srt, media, _WORDS, track_language="de")
    assert read_word_timings(srt, media, track_language="de") == _WORDS
    assert not read_word_timings(srt, media, track_language="en")
    media.write_bytes(b"wrong")
    assert not read_word_timings(srt, media, track_language="de")
    media.write_bytes(b"first")
    srt.write_bytes(b"edited subtitles")
    assert not read_word_timings(srt, media, track_language="de")
    word_timing_path(srt).write_text("{invalid", encoding="utf-8")
    assert not read_word_timings(srt, media, track_language="de")


@pytest.mark.parametrize("changed", [None, "media", "subtitle", "unstamped"])
def test_anki_restores_original_phrase_after_prepared_timing_becomes_stale(
    test_config,
    mock_services,
    tmp_path,
    changed,
):
    media = tmp_path / "lesson.wav"
    media.write_bytes(b"synthetic audio")
    subtitle = tmp_path / "lesson.srt"
    subtitle.write_text(_TEXT, encoding="utf-8")
    candidate = _ai_phrase(subtitle)
    candidate.curation_state = "accepted"
    timings = build_sentence_timings([(0.0, 4.0, _TEXT)], _WORDS, _RULES)
    (prepared,) = apply_candidate_sentence_audio([candidate], timings, subtitle=subtitle, media=media)
    occurrence = representative_occurrence(prepared)
    assert occurrence.sentence_audio_window == pytest.approx((1.76, 3.44))
    if changed == "media":
        media.write_bytes(b"replacement audio")
    elif changed == "subtitle":
        subtitle.write_text("Replacement subtitles", encoding="utf-8")
    elif changed == "unstamped":
        prepared.occurrences = [replace(occurrence, sentence_audio_sources=())]

    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    anki = mock_services["anki_service"]
    anki.match_existing_candidates.return_value = [DuplicateCheck(DuplicateCheckStatus.NO_MATCH)]
    anki.create_cards_batch.return_value = [99]
    extracted = mock_services["media_extractor"].extract_media_batch
    extracted.return_value = []
    result = processor.deliver_candidates_for_handoff(
        [prepared],
        PostCurationHandoffDecision(output_mode="anki_only"),
        subtitle_file=subtitle,
        video_file=media,
        audio_only=True,
    )
    assert result.card_ids == [99], result.errors
    (extraction_word,) = extracted.call_args.args[1]
    delivered = anki.create_cards_batch.call_args.args[0][0].word
    assert (extraction_word.start_time, extraction_word.end_time) == (0.0, 4.0)
    assert prepared.source_sentence == "Heute lesen wir ein Buch."
    if changed is None:
        assert extraction_word.sentence_audio_window == pytest.approx((1.76, 3.44))
        assert delivered.source_sentence == "Heute lesen wir ein Buch."
        assert delivered.source_spans == ((3, 4),)
    else:
        assert extraction_word.sentence_audio_window is None
        assert extraction_word.sentence == delivered.source_sentence == _TEXT
        assert delivered.source_spans == ((5, 6),)


@pytest.mark.parametrize(
    ("audio_only", "fallback"),
    [(False, None), (True, None), (True, "invalid"), (True, "offset"), (False, "track")],
)
@pytest.mark.parametrize("resumed", [False, True])
def test_ai_handoff_and_retry_use_the_same_verified_audio_as_native(
    test_config, mock_services, tmp_path, monkeypatch, audio_only, fallback, resumed
):
    media = tmp_path / ("lesson.wav" if audio_only else "lesson.mkv")
    media.write_bytes(b"synthetic audio")
    subtitle = tmp_path / "lesson.srt"
    subtitle.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{_TEXT}\n", encoding="utf-8")
    write_word_timings(subtitle, media, _WORDS, track_language="de")
    if fallback == "invalid":
        media.write_bytes(b"changed media")
    options = {
        "subtitle_offset": 1.0 if fallback == "offset" else 0.0,
        "audio_track_override": 2 if fallback == "track" else None,
    }
    config = replace(
        test_config,
        language="de",
        ai_enabled=True,
        output_mode="anki_and_export",
        rich_export_path=tmp_path / "lesson.md",
    )
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    processor.subtitle_parser.parse_raw_entries.return_value = [(0.0, 4.0, _TEXT)]
    processor._parse_sentence = lambda text: [token(text)]
    (prepared_native,) = processor._sentence_audio_preparer(subtitle, media, **options)([token(_TEXT)])
    candidate = _ai_phrase(subtitle)
    candidate.curation_state = "accepted"
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]
    mock_services["anki_service"].create_cards_batch.return_value = [99]
    extracted = []

    def extract(_video, words, *_args, **_kwargs):
        extracted.extend(words)
        audio = _kwargs["temp_folder"] / "clip.mp3"
        audio.write_bytes(b"fake audio")
        return [(word, MediaData(audio_path=audio, audio_filename=audio.name)) for word in words]

    mock_services["media_extractor"].extract_media_batch.side_effect = extract
    if resumed:
        result = processor.deliver_candidates_for_handoff(
            [candidate],
            PostCurationHandoffDecision(output_mode="anki_and_export", rich_export_path=tmp_path / "lesson.md"),
            subtitle_file=subtitle,
            video_file=media,
            audio_only=audio_only,
            **options,
        )
    else:
        processor.subtitle_parser.parse_subtitle_file.return_value = []
        processor.subtitle_parser.parse_subtitle_file_with_index.return_value = ([], [])
        processor.subtitle_parser.parse_raw_entries_with_source.return_value = [(0.0, 4.0, _TEXT, _TEXT)]
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        monkeypatch.setattr(
            episode_processor, "enrich_subtitle_entries", lambda *_a, **_kw: (EpisodeEnrichment(candidates=[candidate]))
        )

        def handoff(context):
            if context.stage == "post_native":
                return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
            return PostCurationHandoffDecision(output_mode="anki_and_export", rich_export_path=tmp_path / "lesson.md")

        result = processor.process_episode(media, subtitle, audio_only=audio_only, handoff_callback=handoff, **options)
    assert result.card_ids == [99], result.errors
    (anki_word,) = extracted
    assert anki_word.sentence_audio_window == prepared_native.sentence_audio_window
    assert (anki_word.start_time, anki_word.end_time) == (0.0, 4.0)
    assert anki_word.sentence == prepared_native.sentence
    if fallback is None:
        assert anki_word.sentence_audio_window == pytest.approx((1.76, 3.44))
    else:
        assert anki_word.sentence_audio_window is None

    # A retry consumes the same frozen prepared candidates, without AI or
    # re-reading subtitle text. Exercise the actual rich-media export funnel.
    retry = processor.retry_rich_export(
        result.prepared_export_candidates,
        path=tmp_path / "retry.md",
        format="markdown",
        fields=("expression", "audio"),
    )
    assert retry.status == "succeeded", retry.error_message
    assert extracted[-1].sentence_audio_window == anki_word.sentence_audio_window
    if fallback is None:
        # A retry cannot use the projected text and old timing against newly
        # replaced media. Leave no partial export and never call extraction.
        media.write_bytes(b"edited media")
        stale = processor.retry_rich_export(
            result.prepared_export_candidates,
            path=tmp_path / "stale.md",
            format="markdown",
            fields=("expression", "audio"),
        )
        assert stale.error_code == "export_required_media_missing"
        assert len(extracted) == 2
        assert not (tmp_path / "stale.md").exists()


def test_reviewed_media_cue_survives_anki_collision_selection(
    test_config,
    mock_services,
    tmp_path,
    monkeypatch,
):
    media = tmp_path / "lesson.wav"
    media.write_bytes(b"synthetic audio")
    subtitle = tmp_path / "lesson.srt"
    subtitle.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{_TEXT}\n", encoding="utf-8")
    write_word_timings(subtitle, media, _WORDS, track_language="de")

    config = replace(test_config, language="de", ai_enabled=True, merge_incomplete_cues=False)
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    native_word = token(_TEXT)
    processor.subtitle_parser.parse_subtitle_file.return_value = [native_word]
    processor.subtitle_parser.parse_subtitle_file_with_index.return_value = ([native_word], [])
    processor.subtitle_parser.parse_raw_entries.return_value = [(0.0, 4.0, _TEXT)]
    processor.subtitle_parser.parse_raw_entries_with_source.return_value = [(0.0, 4.0, _TEXT, _TEXT)]
    mock_services["anki_service"].get_existing_vocabulary.return_value = set()
    mock_services["word_filter"].filter_unknown.return_value = [native_word]
    mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("no live Anki")

    candidate = replace(_ai_phrase(subtitle), study_sentence=None, study_sentence_source=None)
    monkeypatch.setattr(
        episode_processor,
        "enrich_subtitle_entries",
        lambda *_args, **_kwargs: EpisodeEnrichment(candidates=[candidate]),
    )

    class Curator:
        curates_learning_candidates = True

        def curate(self, _words, *, candidates):
            (item,) = candidates
            self.accepted = replace(item, curation_state="accepted")
            return [self.accepted]

        def last_curation_decisions(self):
            return CurationDecisions(
                accepted=[self.accepted],
                rejected=[],
                candidates=[self.accepted],
                anki_accepted=[replace(self.accepted)],
            )

    def handoff(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
        assert not context.native_study_examples
        return PostCurationHandoffDecision(
            output_mode="anki_and_export",
            rich_export_path=tmp_path / "lesson.md",
        )

    exported = []
    delivered = []
    monkeypatch.setattr(
        processor,
        "_write_learning_export",
        lambda ctx, *_args, **_kwargs: exported.extend(ctx.learning_candidates),
    )
    monkeypatch.setattr(processor, "_phase3_extract", lambda *_args, **_kwargs: [])

    def create(*_args, candidates, **_kwargs):
        delivered.extend(candidates)
        return 1, [99], []

    monkeypatch.setattr(processor, "_phase5_create", create)
    result = processor.process_episode(
        media,
        subtitle,
        curation_callback=lambda words: words,
        post_curation_callback=Curator().curate,
        handoff_callback=handoff,
        audio_only=True,
    )
    assert result.card_ids == [99], result.errors
    assert len(exported) == len(delivered) == 1
    for item in (*exported, *delivered):
        assert item.source_sentence == _TEXT
        assert item.source_spans == candidate.source_spans
        assert (item.cue_start, item.cue_end) == (0.0, 4.0)
        assert item.study_sentence is None


def test_reviewed_exact_cue_does_not_shift_to_late_alignment(tmp_path):
    original = token("Heute lesen wir ein Buch.", 1.8, 3.65)
    cue = (original.start_time, original.end_time, original.sentence)
    timings = build_sentence_timings([cue], _WORDS[2:], _RULES)
    assert timings[cue]
    (result,) = apply_sentence_audio(
        [original],
        timings,
        media=tmp_path / "lesson.wav",
        parse_sentence=lambda text: [token(text)],
        preserve_source_cues={cue},
    )
    assert result is original


def test_retained_review_exports_original_window_to_file_and_anki(
    test_config,
    mock_services,
    tmp_path,
    monkeypatch,
):
    media = tmp_path / "lesson.wav"
    media.write_bytes(b"synthetic audio")
    subtitle = tmp_path / "lesson.srt"
    subtitle.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{_TEXT}\n", encoding="utf-8")
    write_word_timings(subtitle, media, _WORDS, track_language="de")
    processor = build_processor(
        config=replace(test_config, language="de"),
        **mock_services,
        presenter=NullPresenter(),
    )
    original_cue = (0.0, 4.0, _TEXT)
    processor.subtitle_parser.parse_raw_entries.return_value = [original_cue]
    candidate = _ai_phrase(subtitle)
    candidate.curation_state = "accepted"
    anki = mock_services["anki_service"]
    anki.match_existing_candidates.return_value = [DuplicateCheck(DuplicateCheckStatus.NO_MATCH)]
    anki.create_cards_batch.return_value = [99]
    extracted = mock_services["media_extractor"].extract_media_batch
    extracted.return_value = []
    written = []
    monkeypatch.setattr(
        processor, "_write_learning_export", lambda ctx, *_args, **_kw: written.extend(ctx.learning_candidates)
    )
    result = processor.deliver_candidates_for_handoff(
        [candidate],
        PostCurationHandoffDecision(output_mode="anki_and_export", rich_export_path=tmp_path / "lesson.md"),
        subtitle_file=subtitle,
        video_file=media,
        audio_only=True,
        preserve_reviewed_cues=True,
    )
    assert result.card_ids == [99], result.errors
    (written_candidate,) = written
    (extracted_word,) = extracted.call_args.args[1]
    assert (written_candidate.cue_start, written_candidate.cue_end, written_candidate.source_sentence) == original_cue
    assert representative_occurrence(written_candidate).sentence_audio_window is None
    assert (extracted_word.start_time, extracted_word.end_time, extracted_word.sentence) == original_cue
    assert extracted_word.sentence_audio_window is None
