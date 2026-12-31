"""Opted-in AI defaults use checked suggestions, never overwrite evidence."""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.languages.registry import get_profile
from anki_miner.models.card_payload import CardPayload
from anki_miner.models.curation import CandidateEdit, resolve_candidate, study_suggestion
from anki_miner.models.media import MediaData
from anki_miner.services.anki_note_builder import build_note
from anki_miner.services.candidate_matching import merge_occurrences
from anki_miner.services.enrichment.candidates import learning_candidates, repair_missing_phrase_examples
from anki_miner.services.enrichment.schemas import EnrichmentItem, EvidenceRange, SentenceResult, make_sentence
from anki_miner.services.reading.example_sentence import usable_source_sentence_span
from anki_miner.services.rich_export import write_rich_export
from tests.unit._curation_harness import choose_study, current_study, study_keys

_TARGET = "zu günstigen Preisen"
_SOURCE = f"Der Händler verkauft gebrauchte Laptops {_TARGET}."
_SUGGESTION = f"Der Händler verkauft Laptops {_TARGET}."
_MANUAL = f"Wir suchen gebrauchte Laptops {_TARGET}."


def _candidate(
    source: str = _SOURCE, suggested: str | None = _SUGGESTION, *, opted_in=True, episode="a", target: str = _TARGET
):
    sentence = make_sentence(episode, source)
    start = source.index(target)
    end = start + len(target) - 1
    first = next(i for i, t in enumerate(sentence.tokens) if t.start == start)
    last = next(i for i, t in enumerate(sentence.tokens) if t.start <= end <= t.end)
    evidence = EvidenceRange(first, last, start, end, target)
    item = EnrichmentItem(
        target, "fixed_expression", (evidence,), "at affordable prices", None, suggested, None, None, ()
    )
    result = SentenceResult(episode, "success", (item,), ())
    [candidate] = learning_candidates(
        [sentence],
        [result],
        source=episode + ".srt",
        episode=episode,
        timings={episode: (20.0, 24.0)},
        source_language="de",
        prefer_ai_study_examples=opted_in,
    )
    return candidate


def test_candidate_default_and_legacy_opt_out_keep_provider_example_and_source():
    candidate = _candidate()
    assert candidate.study_sentence == _SUGGESTION
    assert candidate.study_sentence_source == "ai"
    assert candidate.example == _SUGGESTION
    assert candidate.source_sentence == _SOURCE
    assert candidate.occurrences[0].source_sentence == _SOURCE

    legacy = _candidate(opted_in=False)
    assert legacy.study_sentence is None
    assert legacy.example == _SUGGESTION

    invalid = _candidate(
        source=f"Wir verkaufen 20 gebrauchte Laptops {_TARGET}.",
        suggested=f"Wir verkaufen 200 gebrauchte Laptops {_TARGET}.",
    )
    assert invalid.study_sentence is None
    assert "200" in (invalid.example or "")


def test_missing_bad_provider_example_uses_clean_source_or_flags_noisy_original():
    source = "Engagement für Jugendliche Wie soll es nach dem Schulabschluss weitergehen?"
    target = "nach dem Schulabschluss"
    candidate = _candidate(source, "Strom aus Solarenergie ist wichtig.", target=target)
    assert candidate.study_sentence == "Wie soll es nach dem Schulabschluss weitergehen?"
    assert candidate.study_sentence_source == "source_excerpt"
    assert candidate.source_sentence == source

    noisy = _candidate(f"PCs und Laptops {_TARGET}", None)
    assert noisy.study_sentence is None
    assert noisy.source_sentence == f"PCs und Laptops {_TARGET}"
    assert "study_example_needs_review" in noisy.review_flags
    good = _candidate(_SOURCE, None)
    assert good.study_sentence is None
    assert "study_example_needs_review" not in good.review_flags


def test_suggestion_follows_occurrence_but_explicit_original_and_manual_survive():
    first = _candidate()
    second_source = f"Die Firma verkauft neue Smartphones {_TARGET}."
    second_example = f"Die Firma verkauft Smartphones {_TARGET}."
    second = _candidate(second_source, second_example, episode="b")

    merged = merge_occurrences(first, second)
    assert study_suggestion(merged, 0)[0] == _SUGGESTION
    assert study_suggestion(merged, 1)[0] == second_example
    assert resolve_candidate(merged, occurrence_index=1).study_sentence == second_example

    original = resolve_candidate(merged, study_choice="original")
    assert original.study_sentence is None
    assert resolve_candidate(original, occurrence_index=1).study_sentence is None

    manual = resolve_candidate(merged, edit=CandidateEdit(study_sentence=_MANUAL))
    assert resolve_candidate(manual, occurrence_index=1).study_sentence == _MANUAL
    assert merge_occurrences(manual, second).study_sentence == _MANUAL
    compared = resolve_candidate(manual, occurrence_index=1, study_choice="suggested")
    assert compared.study_sentence == second_example
    assert compared.manual_study_sentence == _MANUAL
    assert resolve_candidate(compared, study_choice="manual").study_sentence == _MANUAL


def test_flat_study_value_is_reused_only_for_exact_source_and_interpretation():
    first = _candidate()
    occ = first.occurrences[0]
    assert occ.learning is not None
    plain = replace(occ.learning, study_example=None, study_example_source=None)
    other_sense = replace(plain, definition="a different use")
    first = replace(first, occurrences=[replace(occ, learning=plain, learning_alternatives=(other_sense,))])
    other_source = f"Die Firma verkauft neue Smartphones {_TARGET}."
    second = _candidate(other_source, None, episode="b")

    merged = merge_occurrences(first, second)
    assert resolve_candidate(merged, occurrence_index=(0, 0)).study_sentence == _SUGGESTION
    assert resolve_candidate(merged, occurrence_index=(0, 1)).study_sentence is None
    other = resolve_candidate(merged, occurrence_index=1)
    assert other.source_sentence == other_source
    assert other.study_sentence is None
    # Picking another source is not an edit to the earlier occurrence.
    assert study_suggestion(merged, (0, 0))[0] == _SUGGESTION
    # The model's first-occurrence fallback authorizes neither a stale flat
    # value nor the different occurrence's fresh suggestion.
    assert study_suggestion(replace(first, occurrences=second.occurrences))[0] is None
    other_example = f"Die Firma verkauft Smartphones {_TARGET}."
    with_other_suggestion = _candidate(other_source, other_example, episode="b")
    missing_representative = replace(first, occurrences=with_other_suggestion.occurrences)
    assert resolve_candidate(missing_representative).study_sentence is None
    assert resolve_candidate(missing_representative, occurrence_index=0).study_sentence == other_example
    ambiguous = replace(first, occurrences=[replace(occ, learning=plain, learning_alternatives=(plain,))])
    assert study_suggestion(ambiguous, (0, 0))[0] is None


def test_reopening_a_selected_interpretation_keeps_its_own_suggestion():
    first = _candidate()
    occ = first.occurrences[0]
    assert occ.learning is not None
    different = f"Frische Äpfel gibt es {_TARGET}."
    alternative = replace(occ.learning, definition="a different use", study_example=different)
    candidate = replace(first, occurrences=[replace(occ, learning_alternatives=(alternative,))])
    chosen = resolve_candidate(candidate, occurrence_index=(0, 1))
    assert chosen.study_sentence == different
    assert resolve_candidate(chosen).study_sentence == different


def test_merge_keeps_study_review_status_on_the_retained_interpretation(qtbot):
    first = _candidate(_SOURCE, None)
    incoming = _candidate()
    occ = incoming.occurrences[0]
    assert occ.learning is not None
    incoming = replace(
        incoming,
        occurrences=[
            replace(
                occ,
                learning=replace(occ.learning, study_example_needs_review=True),
            )
        ],
    )
    merged = merge_occurrences(first, incoming)
    assert study_suggestion(merged) == (_SUGGESTION, "ai", True)
    assert "study_example_needs_review" in resolve_candidate(merged).review_flags
    assert "study_example_needs_review" in resolve_candidate(merged, study_choice="original").review_flags
    dialog = WordCurationDialog([merged], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()
    assert dialog.study_review_label.isVisible()
    assert "verify this study example" in dialog.study_review_label.text()
    choose_study(dialog, "original")
    assert "verify the original" in dialog.study_review_label.text()

    first_occ = first.occurrences[0]
    assert first_occ.learning is not None
    previously_unresolved = replace(
        first,
        occurrences=[
            replace(
                first_occ,
                learning=replace(first_occ.learning, study_example_needs_review=True),
            )
        ],
        review_flags={"study_example_needs_review"},
    )
    made_safe = merge_occurrences(previously_unresolved, _candidate())
    assert study_suggestion(made_safe) == (_SUGGESTION, "ai", False)
    assert "study_example_needs_review" not in resolve_candidate(made_safe).review_flags


def test_switch_to_occurrence_without_suggestion_explains_original_and_can_switch_back(qtbot):
    original = _candidate()
    other_source = f"Die Firma verkauft neue Smartphones {_TARGET}."
    other = _candidate(other_source, None, episode="b")
    dialog = WordCurationDialog([merge_occurrences(original, other)], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()

    assert current_study(dialog) == "suggested"
    dialog.sentence_list.setCurrentRow(1)
    effective = dialog.get_curation_decisions().candidates[0]
    assert effective.source_sentence == other_source
    assert effective.study_sentence is None
    assert dialog.study_review_label.isVisible()
    assert "This occurrence" in dialog.study_review_label.text()

    dialog.sentence_list.setCurrentRow(0)
    assert dialog.get_curation_decisions().candidates[0].study_sentence == _SUGGESTION
    assert current_study(dialog) == "suggested"
    assert not dialog.study_review_label.isVisible()


def test_word_curator_global_and_per_row_study_choice_keep_provider_and_manual_fields(qtbot):
    candidate = _candidate()
    dialog = WordCurationDialog([candidate], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()

    def accepted():
        return dialog.get_curation_decisions().candidates[0]

    assert accepted().study_sentence == _SUGGESTION
    assert current_study(dialog) == "suggested"
    assert "original" in study_keys(dialog)

    dialog.prefer_study_examples_checkbox.setChecked(False)
    assert accepted().study_sentence is None
    assert current_study(dialog) == "original"
    assert _SOURCE in dialog.chosen_sentence_label.text()
    dialog.prefer_study_examples_checkbox.setChecked(True)
    assert accepted().study_sentence == _SUGGESTION
    assert current_study(dialog) == "suggested"

    choose_study(dialog, "original")
    assert accepted().study_sentence is None
    dialog._edit_word(0, focus_example=True)
    editor = dialog._candidate_editor
    assert editor is not None
    editor.study_sentence_edit.setPlainText(_MANUAL)
    editor.use_example_checkbox.setChecked(True)
    editor.accept()
    assert (accepted().example, accepted().study_sentence) == (_SUGGESTION, _MANUAL)

    choose_study(dialog, "suggested")
    assert accepted().study_sentence == _SUGGESTION
    dialog.prefer_study_examples_checkbox.setChecked(False)
    choose_study(dialog, "manual")
    assert accepted().study_sentence == _MANUAL
    assert accepted().source_sentence == _SOURCE


def test_study_media_mapping_and_rich_export_remain_source_scoped(tmp_path):
    candidate = _candidate()
    candidate = replace(candidate, sentence_translation="A source translation.")
    settings = AnkiMinerConfig(
        anki_fields={
            "sentence": "Sentence",
            "definition": "Definition",
            "audio": "Audio",
            "picture": "Picture",
            "sentence_translation": "Translation",
        }
    )
    media = MediaData(audio_filename="source.mp3", screenshot_filename="source.jpg")
    note = build_note(
        CardPayload(word=candidate, media=media, definition=""),
        settings,
        {"source.mp3", "source.jpg"},
    ).note["fields"]
    assert note["Sentence"] == _SUGGESTION
    assert note["Translation"] == note["Audio"] == note["Picture"] == ""
    assert _SOURCE in note["Definition"]

    output = tmp_path / "study.json"
    write_rich_export(output, [candidate], "json", ("study_sentence", "source_sentence"))
    item = json.loads(output.read_text(encoding="utf-8"))["records"][0]
    assert (item["study_sentence"], item["study_sentence_source"], item["source_sentence"]) == (
        _SUGGESTION,
        "ai",
        _SOURCE,
    )


def test_default_markdown_csv_and_explicit_field_selection(tmp_path):
    candidate = _candidate()
    csv_path = tmp_path / "study.csv"
    markdown = tmp_path / "study.md"
    write_rich_export(csv_path, [candidate], "csv")
    write_rich_export(markdown, [candidate], "markdown")

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["study_sentence"] == _SUGGESTION
    assert row["source_sentence"] == _SOURCE
    markdown_text = markdown.read_text(encoding="utf-8")
    assert "- **Study sentence:** " + _SUGGESTION[:-1] in markdown_text
    assert "- **Source sentence:** " + _SOURCE[:-1] in markdown_text

    write_rich_export(csv_path, [candidate], "csv", ("source_sentence",))
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"source_sentence": _SOURCE}]


@pytest.mark.parametrize("discontinuous", [False, True])
def test_flattened_rental_listing_uses_exact_service_clause_without_editing_source(discontinuous):
    excerpt = "Zusatzleistungen können hinzugebucht werden, z. B. Fahrradstellplatz und Reinigung."
    source = (
        "Möblierte Zimmer Handtücher inklusive für Firmen Mietdauer ab 2 Wochen "
        "Einzelzimmer ab 680 € im Monat " + excerpt
    )
    sentence = make_sentence("rental", source)

    def cite(form):
        start = source.index(form)
        end = start + len(form) - 1
        left = next(i for i, t in enumerate(sentence.tokens) if t.start == start)
        right = next(i for i, t in enumerate(sentence.tokens) if t.start <= end <= t.end)
        return EvidenceRange(left, right, start, end, form)

    evidence = (
        (cite("Zusatzleistungen können"), cite("werden, z."))
        if discontinuous
        else (cite("können hinzugebucht werden, z."),)
    )
    item = EnrichmentItem(
        "Zusatzleistungen können hinzugebucht werden",
        "grammar_pattern",
        evidence,
        "An optional service can be booked.",
        "subject + können + past participle + werden",
        None,
        None,
        None,
        (),
    )
    [candidate] = learning_candidates(
        [sentence],
        [SentenceResult("rental", "success", (item,), ())],
        source="exercise",
        episode="rental",
        timings={"rental": (None, None)},
        source_language="de",
        prefer_ai_study_examples=True,
    )

    assert candidate.kind == "grammar"
    assert candidate.study_sentence == excerpt
    assert candidate.study_sentence_source == "source_excerpt"
    assert candidate.example is None
    assert candidate.source_sentence == candidate.occurrences[0].source_sentence == source
    assert candidate.source_spans == tuple((cite.start, cite.end) for cite in evidence)
    original = resolve_candidate(candidate, study_choice="original")
    assert original.study_sentence is None and original.source_sentence == source


def test_rental_boundary_does_not_move_existing_evidence_or_split_an_unlabeled_price():
    clause = "Zusatzleistungen können hinzugebucht werden."
    listing = "Möblierte Zimmer Mietdauer ab 2 Wochen Einzelzimmer ab 680 € im Monat " + clause
    price_evidence = listing.index("680")
    assert usable_source_sentence_span(listing, price_evidence, price_evidence + 3, "de") is None
    ordinary = "Für Preise ab 680 € im Monat " + clause
    target = ordinary.index("hinzugebucht")
    assert usable_source_sentence_span(ordinary, target, target + len("hinzugebucht"), "de") == (0, len(ordinary))


@pytest.mark.parametrize(
    ("category", "should_repair"),
    [
        ("grammar_pattern", True),
        ("sentence_structure", True),
        ("modal_particle_usage", False),
    ],
)
def test_grounded_study_repair_is_not_blocked_by_grammar_classification(category, should_repair):
    surface = "mit uns unzufrieden sind"
    source = (
        "Kompaktes Gerät Leichte Bedienung Vollständige Rückerstattung des Kaufpreises, "
        f"wenn Sie {surface} Mein Preis: 99 Euro."
    )
    candidate = _candidate(source, None, target=surface)
    occurrence = candidate.occurrences[0]
    assert occurrence.learning is not None
    candidate = replace(
        candidate,
        kind="grammar",
        category=category,
        occurrences=[
            replace(occurrence, learning=replace(occurrence.learning, category=category)),
        ],
    )
    assert "study_example_needs_review" in candidate.review_flags
    requests = []
    example = f"Sie erhalten eine Rückerstattung des Kaufpreises, wenn Sie {surface}."

    def provide(inputs):
        requests.extend(inputs)
        return {entry.sentence_id: example for entry in inputs}

    sentence = make_sentence("a", source)
    repair_missing_phrase_examples([candidate], [sentence], "de", provide)
    assert bool(requests) is should_repair
    if should_repair:
        assert requests[0].study_sentence_forms == (surface,)
        assert "Mein Preis" not in requests[0].text
        assert candidate.study_sentence == example
        assert "study_example_needs_review" not in candidate.review_flags
    else:
        assert candidate.study_sentence is None
    assert candidate.source_sentence == source
    assert candidate.source_spans == occurrence.source_spans
    assert resolve_candidate(candidate, study_choice="original").study_sentence is None
