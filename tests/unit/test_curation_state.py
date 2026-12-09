"""Focused pure-Python tests for shared candidate curation state and immutability."""

from __future__ import annotations

from pathlib import Path

from anki_miner.models.curation import (
    CandidateEdit,
    CollisionResolution,
    build_curation_decisions,
    candidate_supports_known,
    find_anki_target_collisions,
    format_cue_timestamp,
    resolve_candidate,
)
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.models.word import SentenceEdit, TokenizedWord


def _native_word(surface: str = "食べた", lemma: str = "食べる") -> TokenizedWord:
    return TokenizedWord(
        surface=surface,
        lemma=lemma,
        reading="タベタ",
        sentence="ご飯を食べた。",
        start_time=10.0,
        end_time=12.0,
        duration=2.0,
        video_file=Path("ep01.mkv"),
        pos="動詞",
        frequency_rank=120,
    )


def _phrase_candidate() -> LearningCandidate:
    occ1 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Du musst gut aufpassen.",
        source_spans=((3, 3),),
        cue_start=5.0,
        cue_end=7.5,
    )
    occ2 = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="s9",
        source_sentence="Pass bitte auf dich auf!",
        source_spans=((0, 0), (4, 4)),
        cue_start=42.0,
        cue_end=45.0,
    )
    return LearningCandidate(
        kind="phrase",
        canonical_expression="aufpassen",
        surface="aufpassen",
        category="separable_verb",
        definition="to pay attention",
        source_sentence=occ1.source_sentence,
        grammar_pattern="auf + Akk aufpassen",
        example="Pass gut auf!",
        cefr="A2",
        reason="High-frequency separable verb.",
        source=occ1.source,
        episode=occ1.episode,
        sentence_id=occ1.sentence_id,
        source_spans=occ1.source_spans,
        cue_start=occ1.cue_start,
        cue_end=occ1.cue_end,
        extraction_method="ai",
        review_flags={"needs_review"},
        occurrences=[occ1, occ2],
    )


def test_candidate_edit_keeps_source_evidence_immutable() -> None:
    original = _phrase_candidate()
    edit = CandidateEdit(
        canonical_expression="  aufpassen (auf)  ",
        definition="  to watch out; pay attention  ",
        grammar_pattern="",
        example="Pass auf dich auf!",
        cefr="B1",
        reason="Common conversational expression.",
    )

    resolved = resolve_candidate(original, edit=edit, curation_state="accepted")

    assert resolved is not original
    assert resolved.candidate_id == original.candidate_id
    assert resolved.canonical_expression == "aufpassen (auf)"
    assert resolved.definition == "to watch out; pay attention"
    assert resolved.grammar_pattern is None
    assert resolved.example == "Pass auf dich auf!"
    assert resolved.cefr == "B1"
    assert resolved.reason == "Common conversational expression."
    assert resolved.curation_state == "accepted"

    # Source evidence and provenance remain completely immutable.
    assert resolved.surface == original.surface
    assert resolved.source_sentence == "Du musst gut aufpassen."
    assert resolved.source_spans == ((3, 3),)
    assert resolved.source == "ep01.srt"
    assert resolved.episode == "ep01"
    assert resolved.sentence_id == "s1"
    assert (resolved.cue_start, resolved.cue_end) == (5.0, 7.5)
    assert resolved.occurrences == original.occurrences

    # Caller-owned original candidate is untouched.
    assert original.canonical_expression == "aufpassen"
    assert original.curation_state == "pending"


def test_blank_expression_edit_keeps_original_expression() -> None:
    original = _phrase_candidate()
    edit = CandidateEdit(canonical_expression="   ", definition="to be careful")
    resolved = resolve_candidate(original, edit=edit)
    assert resolved.canonical_expression == "aufpassen"
    assert resolved.definition == "to be careful"


def test_representative_occurrence_selection_preserves_edits_and_all_occurrences() -> None:
    original = _phrase_candidate()
    edit = CandidateEdit(canonical_expression="aufpassen (auf)", definition="to watch out")

    resolved = resolve_candidate(original, edit=edit, occurrence_index=1, curation_state="accepted")

    assert resolved.canonical_expression == "aufpassen (auf)"
    assert resolved.definition == "to watch out"
    assert resolved.source == "ep02.srt"
    assert resolved.episode == "ep02"
    assert resolved.sentence_id == "s9"
    assert resolved.source_sentence == "Pass bitte auf dich auf!"
    assert resolved.source_spans == ((0, 0), (4, 4))
    assert (resolved.cue_start, resolved.cue_end) == (42.0, 45.0)
    assert len(resolved.occurrences) == 2


def test_build_curation_decisions_handles_mixed_sorted_items_and_rejection() -> None:
    word = _native_word()
    edited_word = TokenizedWord(
        surface=word.surface,
        lemma=word.lemma,
        reading=word.reading,
        sentence=word.sentence,
        start_time=word.start_time,
        end_time=word.end_time,
        duration=word.duration,
        sentence_edit=SentenceEdit("ご飯を食べた。", 3, 6),
    )
    phrase = _phrase_candidate()
    grammar = LearningCandidate(
        kind="grammar",
        canonical_expression="je ... desto",
        surface="je … desto",
        category="grammar_pattern",
        source_sentence="Je mehr man übt, desto besser wird man.",
        source_spans=((0, 0), (4, 4)),
        extraction_method="ai",
    )

    # Simulate visual order reversed by table sorting, with original indices (2, 1, 0).
    decisions = build_curation_decisions(
        [
            (2, grammar, False),
            (1, phrase, True),
            (0, edited_word, True),
        ],
        candidate_edits={1: CandidateEdit(definition="edited meaning")},
        chosen_occurrences={1: 1},
    )

    assert len(decisions.accepted) == 2
    assert decisions.accepted[0] is phrase or isinstance(decisions.accepted[0], LearningCandidate)
    accepted_phrase = decisions.accepted[0]
    assert isinstance(accepted_phrase, LearningCandidate)
    assert accepted_phrase.curation_state == "accepted"
    assert accepted_phrase.definition == "edited meaning"
    assert accepted_phrase.source_sentence == "Pass bitte auf dich auf!"
    assert decisions.accepted[1] is edited_word

    assert len(decisions.rejected) == 1
    rejected_grammar = decisions.rejected[0]
    assert isinstance(rejected_grammar, LearningCandidate)
    assert rejected_grammar.curation_state == "rejected"
    assert decisions.pending_known_forms == frozenset()

    assert [c.curation_state for c in decisions.candidates] == ["rejected", "accepted"]


def test_build_curation_decisions_can_project_native_words_to_candidates() -> None:
    word = _native_word()
    decisions = build_curation_decisions([(0, word, False)], include_native_words_in_candidates=True)
    assert decisions.accepted == []
    assert decisions.rejected == [word]
    assert len(decisions.candidates) == 1
    assert decisions.candidates[0].kind == "word"
    assert decisions.candidates[0].curation_state == "rejected"
    assert decisions.candidates[0].canonical_expression == "食べる"


def test_candidate_supports_known_blocks_phrases_grammar_and_ai_items() -> None:
    native_word = _native_word()
    native_candidate = LearningCandidate(
        kind="word",
        canonical_expression="食べる",
        surface="食べた",
        category="word",
        extraction_method="native",
    )
    ai_word = LearningCandidate(
        kind="word",
        canonical_expression="食べる",
        surface="食べた",
        category="word",
        extraction_method="ai",
    )
    phrase = _phrase_candidate()
    grammar = LearningCandidate(
        kind="grammar",
        canonical_expression="um ... zu",
        surface="um … zu",
        category="grammar_pattern",
        extraction_method="ai",
    )

    assert candidate_supports_known(native_word) is True
    assert candidate_supports_known(native_candidate) is True
    assert candidate_supports_known(ai_word) is False
    assert candidate_supports_known(phrase) is False
    assert candidate_supports_known(grammar) is False


def test_candidate_edit_is_empty_for_unchanged_fields() -> None:
    phrase = _phrase_candidate()
    same = CandidateEdit(
        canonical_expression="aufpassen",
        definition="to pay attention",
        grammar_pattern="auf + Akk aufpassen",
        example="Pass gut auf!",
        cefr="A2",
        reason="High-frequency separable verb.",
    )
    assert same.is_empty_for(phrase) is True
    changed = CandidateEdit(canonical_expression="aufpassen", definition="changed")
    assert changed.is_empty_for(phrase) is False


def test_format_cue_timestamp() -> None:
    assert format_cue_timestamp(None) == ""
    assert format_cue_timestamp(-1.0) == ""
    assert format_cue_timestamp(0.0) == "00:00:00"
    assert format_cue_timestamp(1867.9) == "00:31:07"
    assert format_cue_timestamp(3661.0) == "01:01:01"


def test_cross_kind_anki_target_collision_unresolved_choose_and_merge() -> None:
    native = _native_word(surface="aufpassen", lemma="aufpassen")
    phrase = _phrase_candidate()  # kind="phrase", canonical_expression="aufpassen"
    items: list[TokenizedWord | LearningCandidate] = [native, phrase]

    groups = find_anki_target_collisions(items)
    assert len(groups) == 1
    assert groups[0].target_key == "aufpassen"
    assert groups[0].indices == (0, 1)

    indexed_accepted = [(0, native, True), (1, phrase, True)]

    # Unresolved collision excludes colliding target from Anki without arbitrary winner,
    # while keeping every distinct accepted candidate for rich export.
    unresolved = build_curation_decisions(indexed_accepted)
    assert len(unresolved.accepted) == 2
    assert unresolved.accepted[0] == native
    assert isinstance(unresolved.accepted[1], LearningCandidate)
    assert unresolved.accepted[1].candidate_id == phrase.candidate_id
    assert unresolved.items_for_anki == []
    assert unresolved.anki_conflict_targets == frozenset({"aufpassen"})

    # Choosing one member sends only that chosen member to Anki, leaving both in rich export.
    choose_native = build_curation_decisions(
        indexed_accepted,
        collision_resolutions={"aufpassen": CollisionResolution(mode="choose", chosen_index=0)},
    )
    assert len(choose_native.accepted) == 2
    assert choose_native.items_for_anki == [native]
    assert choose_native.anki_conflict_targets == frozenset()

    # Merging combines native + AI fields onto one Anki item while keeping distinct export records.
    merged = build_curation_decisions(
        indexed_accepted,
        collision_resolutions={"aufpassen": CollisionResolution(mode="merge")},
    )
    assert len(merged.accepted) == 2
    assert len(merged.items_for_anki) == 1
    assert isinstance(merged.items_for_anki[0], LearningCandidate)
    assert merged.items_for_anki[0].extraction_method == "both"
    assert merged.items_for_anki[0].definition == "to pay attention"
    assert merged.anki_conflict_targets == frozenset()
