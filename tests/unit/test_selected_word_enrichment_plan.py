from dataclasses import replace

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment.selected_words import build_selected_word_plan


def _word(text: str, surface: str, start: float = 0, end: float = 0, *, at: int = 0) -> TokenizedWord:
    index = text.index(surface, at)
    return TokenizedWord(
        surface,
        surface.lower(),
        "",
        text,
        start,
        end,
        end - start,
        surface_start=index,
        surface_end=index + len(surface),
    )


@pytest.mark.parametrize(("start", "end"), [(7.0, 7.0), (12.2, 14.8), (1080.0, 1082.0)])
def test_source_and_repair_are_disjoint_for_reading_video_and_audiobook(start, end):
    original = "Das Fahrrad hat einen Bordcomputer, der Fahrdaten anzeigt."
    ragged = "eine eingebaute Lupe für die genaue Arbeit"
    extra = "Nicht ausgewählte Wörter werden nicht verarbeitet."
    words = [
        _word(original, "Fahrrad", start, end),
        _word(original, "Bordcomputer", start, end),
        _word(ragged, "Lupe", start + 5, end + 5),
    ]
    plan = build_selected_word_plan(
        words,
        [(start, end, original), (start + 5, end + 5, ragged), (start + 8, end + 8, extra)],
        "de",
    )
    assert [row.state for row in plan.rows] == ["source", "source", "repair"]
    [example] = plan.pattern_examples
    assert example.text == original
    assert example.word_indices == (0, 1)
    assert tuple(example.text[a:b] for a, b in example.target_spans) == ("Fahrrad", "Bordcomputer")
    [request] = plan.repair_inputs
    assert request.text == ragged
    assert request.study_sentence_forms == ("Lupe",)

    repaired = "Es gibt eine eingebaute Lupe für die genaue Arbeit."
    updated = plan.apply(words, {request.sentence_id: repaired})
    assert updated[:2] == words[:2]
    assert updated[2].study_sentence == repaired
    assert updated[2].study_sentence_source == "ai"
    assert updated[2].sentence == ragged
    assert plan.pattern_examples == (example,)
    assert plan.apply(words, {request.sentence_id: "Heute fährt ein Zug."}) == words
    original_choice = plan.apply(words, {request.sentence_id: repaired}, originals={2})
    assert original_choice[2].study_sentence is None
    assert original_choice[2].study_sentence_source == "original"


def test_title_hint_takes_exact_excerpt_and_keeps_same_source():
    title = "DIE LESELAMPE - MIT LICHT"
    body = "Die Lampe spendet Licht."
    text = f"{title} {body}"
    entry = (7.0, 7.0, text)
    words = [_word(text, "LICHT", 7, 7), _word(text, "Licht", 7, 7)]
    plan = build_selected_word_plan(words, [entry], "de", body_starts={entry: len(title) + 1})
    assert [row.state for row in plan.rows] == ["repair", "source"]
    [repair] = plan.repair_inputs
    assert repair.text == title
    [example] = plan.pattern_examples
    assert example.entry == (7, 7, body)
    assert example.source == entry
    assert example.word_indices == (1,)
    assert plan.apply(words, {})[1].study_sentence == body
    assert plan.apply(words, {})[1].sentence == text


def test_repeated_target_evidence_is_not_collapsed_but_output_work_is():
    text = "Mit Licht sieht man auch anderes Licht."
    words = [_word(text, "Licht"), _word(text, "Licht", at=text.index("anderes"))]
    plan = build_selected_word_plan(words, [(0, 0, text)], "de")
    [example] = plan.pattern_examples
    assert example.targets == ("Licht",)
    assert example.word_indices == (0, 1)
    assert example.target_spans == tuple((word.surface_start, word.surface_end) for word in words)


def test_pattern_evidence_uses_only_bound_merged_cue_and_exact_anchor():
    prior, text = "Wenn das Licht ausgeht,", "wird es auf der Bühne dunkel."
    cue = (2.0, 4.0, text)
    merged = (0.0, 4.0, f"{prior} {text}")
    words = [_word(text, "Bühne", 2, 4)]
    plan = build_selected_word_plan(words, [cue], "de", bindings={cue: (merged, len(prior) + 1)})
    [example] = plan.pattern_examples
    assert example.source == merged
    assert example.text == merged[2]
    assert plan.rows[0].source_example == merged[2]
    [updated] = plan.apply(words, {})
    assert updated == replace(words[0], study_sentence=merged[2], study_sentence_source="source_excerpt")
    expanded = [replace(words[0], line_expansion=(1, 0))]
    assert build_selected_word_plan(expanded, [cue], "de", bindings={cue: (merged, len(prior) + 1)}).pattern_examples
    assert example.target_spans[0][0] == merged[2].index("Bühne")
    bad = build_selected_word_plan(words, [cue], "de", bindings={cue: (merged, len(prior))})
    assert not bad.pattern_examples and not bad.repair_inputs


def test_unproven_and_authored_words_are_kept_without_provider_work():
    word = _word("Die Lampe spendet Licht.", "Lampe")
    unbound = replace(word, start_time=4, end_time=4)
    bad_anchor = replace(word, surface_start=0)
    authored = replace(word, example_is_generated=True)
    words = [unbound, bad_anchor, authored]
    plan = build_selected_word_plan(words, [(0, 0, word.sentence)], "de")
    assert [row.state for row in plan.rows] == ["unresolved", "unresolved", "preserved"]
    assert not plan.pattern_examples and not plan.repair_inputs
    assert plan.apply(words, {}) == words


def test_attempt_deduplication_does_not_remove_rows_or_replace_curated_example():
    words = [_word("eine gute Beleuchtung für die ganze Wohnung", "Beleuchtung", t, t) for t in (1, 2, 3)]
    before = replace(words[2], study_sentence="Das Zimmer hat gute Beleuchtung.", study_sentence_source="ai")
    words[2] = before
    plan = build_selected_word_plan(words, [(w.start_time, w.end_time, w.sentence) for w in words], "de")
    assert [row.state for row in plan.rows] == ["repair", "repair", "preserved"]
    [repair] = plan.repair_inputs
    repaired = "Es gibt eine gute Beleuchtung für die ganze Wohnung."
    assert [word.study_sentence for word in plan.apply(words, {repair.sentence_id: repaired})] == [
        repaired,
        repaired,
        before.study_sentence,
    ]
