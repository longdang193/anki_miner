from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.languages.registry import get_profile
from anki_miner.models.learning_candidate import from_tokenized_word
from anki_miner.models.word import TokenizedWord
from anki_miner.orchestration.episode_processor import EpisodeProcessor
from anki_miner.services.media_extractor import resolve_audio_window
from anki_miner.services.rich_export_media import _candidate_window
from anki_miner.services.sentence_audio import apply_sentence_audio
from anki_miner.services.word_timing import (
    build_sentence_timings,
    read_word_timings,
    word_timing_path,
    write_word_timings,
)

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


def test_episode_mining_discovers_neighbor_and_cuts_second_sentence(tmp_path):
    media = tmp_path / "lesson.wav"
    media.write_bytes(b"synthetic audio")
    srt = tmp_path / "lesson.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{_TEXT}\n", encoding="utf-8")
    initial = srt.read_bytes()
    write_word_timings(srt, media, _WORDS, track_language="de")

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


def test_unmatched_speech_and_unanchored_selection_do_not_change_cards(tmp_path):
    cues = [(0.0, 4.0, _TEXT)]
    assert not build_sentence_timings(cues, _WORDS[1:], _RULES)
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
