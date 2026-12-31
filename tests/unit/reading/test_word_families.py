from __future__ import annotations

import json
from pathlib import Path

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.reading import word_families
from anki_miner.services.reading.word_families import group_word_families, load_word_family_index


def _word(lemma, pos="NOUN"):
    return TokenizedWord(
        surface=lemma, lemma=lemma, reading="", sentence="", start_time=0, end_time=0, duration=0, pos=pos
    )


def _entry(lemma="Arbeiter", base="arbeiten", pos="NOUN", base_pos="VERB", kind="relative", *, sources=None, **extra):
    return {
        "lemma": lemma,
        "pos": pos,
        "base": base,
        "base_pos": base_pos,
        "kind": kind,
        "sources": ["german_dictionary"] if sources is None else sources,
        **extra,
    }


def _index(tmp_path, *links):
    index = tmp_path / "families.json"
    index.write_text(json.dumps({"version": 1, "entries": links}, ensure_ascii=False), encoding="utf-8")
    return load_word_family_index(index)


def test_open_and_group_all_original_rows_without_modifying_selection(tmp_path):
    index = _index(
        tmp_path,
        _entry(),
        _entry("Arbeit", "arbeiten"),
        _entry("Arbeitsverhältnis", "Arbeit", base_pos="NOUN", kind="compound", parts=["Arbeit", "-s-", "Verhältnis"]),
        _entry("bearbeiten", "arbeiten", pos="VERB", kind="form_related"),
    )
    words = [
        (4, _word("Fisch")),
        (6, _word("Arbeiter")),
        (2, _word("Arbeitsverhältnis")),
        (1, _word("Arbeit")),
        (8, _word("arbeiten", "VERB")),
        (9, _word("BEARBEITEN", "verb")),
        (33, _word("Arbeiter", "VERB")),
    ]
    result = group_word_families(words, index)
    assert [(row.row_index, row.kind, row.family_key) for row in result] == [
        (8, "base", ("arbeiten", "VERB")),
        (6, "relative", ("arbeiten", "VERB")),
        (1, "relative", ("arbeiten", "VERB")),
        (2, "compound", ("arbeiten", "VERB")),
        (4, "ungrouped", None),
        (9, "form_related", None),
        (33, "ungrouped", None),
    ]
    assert result[3].explanation == "Arbeit + -s- + Verhältnis"
    assert result[1].sources == ("german_dictionary",)
    assert result[-1].explanation is None
    assert [row_id for row_id, _ in words] == [4, 6, 2, 1, 8, 9, 33]


def test_groups_follow_first_core_encounter_and_preserve_sibling_order(tmp_path):
    index = _index(
        tmp_path,
        _entry("Arbeitsamt", "Arbeit", base_pos="NOUN", kind="compound", parts=["Arbeit", "-s-", "Amt"]),
        _entry("Arbeiter", "Arbeit", base_pos="NOUN"),
        _entry("Leser", "lesen"),
        _entry("Leserin", "lesen"),
    )
    rows = [
        (0, _word("Arbeitsamt")),
        (1, _word("Leserin")),
        (2, _word("Arbeiter")),
        (3, _word("Leser")),
        (4, _word("lesen", "VERB")),
        (5, _word("Arbeit")),
    ]
    grouped = group_word_families(rows, index)
    assert [row.row_index for row in grouped] == [4, 1, 3, 5, 2, 0]


def test_separate_dataset_claims_must_agree_on_exact_direct_edge(tmp_path):
    index = _index(
        tmp_path,
        _entry("Arbeiter", sources=["derivbase_v2"]),
        _entry("Arbeiter", sources=["derivcelex_v1"]),
        _entry("Arbeiterin", sources=["derivbase_v2"]),
        _entry("Arbeiterin", base_pos="NOUN", sources=["derivcelex_v1"]),
        _entry("Bearbeiter", sources=["derivbase_v2"]),
        _entry("aufarbeiten", pos="VERB", sources=["derivbase_v2", "derivcelex_v1"]),
    )
    rows = [
        (i, _word(word, pos))
        for i, (word, pos) in enumerate(
            [("Arbeiter", "NOUN"), ("Arbeiterin", "NOUN"), ("Bearbeiter", "NOUN"), ("aufarbeiten", "VERB")]
        )
    ]
    by_id = {row.row_index: row for row in group_word_families(rows, index)}
    assert by_id[0].kind == "relative"
    assert by_id[0].sources == ("derivbase_v2", "derivcelex_v1")
    assert all(by_id[i].kind == "form_related" for i in (1, 2, 3))
    assert by_id[1].family_key is None


def test_a_unique_explicit_dictionary_edge_can_settle_conflicting_dataset_anchors(tmp_path):
    another = _entry(base="Arbeit", base_pos="NOUN", sources=["derivbase_v2", "derivcelex_v1"])
    rows = [(4, _word("Arbeiter")), (9, _word("arbeiten", "VERB")), (10, _word("Arbeit"))]
    index = _index(tmp_path, _entry(), another)
    grouped = group_word_families(rows, index)
    assert [(row.row_index, row.kind) for row in grouped] == [(9, "base"), (4, "relative"), (10, "ungrouped")]
    index = _index(tmp_path, _entry(), _entry(base="Arbeit", base_pos="NOUN"))
    grouped = group_word_families(rows, index)
    assert grouped[0].kind == "form_related"
    assert grouped[0].family_key is None
    assert "Arbeit, arbeiten" in grouped[0].explanation


def test_shared_compound_does_not_merge_otherwise_separate_families(tmp_path):
    index = _index(
        tmp_path,
        _entry("Nachtschicht", "Nacht", base_pos="NOUN", kind="compound", parts=["Nacht", "Schicht"]),
        _entry("Nachtschicht", "Schicht", base_pos="NOUN", kind="compound", parts=["Nacht", "Schicht"]),
        _entry("nächtlich", "Nacht", pos="ADJ", base_pos="NOUN"),
        _entry("Schichtung", "Schicht", base_pos="NOUN"),
    )
    words = ["Nacht", "Schichtung", "Schicht", "nächtlich", "Nachtschicht"]
    rows = [(i, _word(word, "ADJ" if i == 3 else "NOUN")) for i, word in enumerate(words)]
    grouped = group_word_families(rows, index)
    assert [(row.row_index, row.kind, row.family_key) for row in grouped] == [
        (0, "base", ("nacht", "NOUN")),
        (3, "relative", ("nacht", "NOUN")),
        (2, "base", ("schicht", "NOUN")),
        (1, "relative", ("schicht", "NOUN")),
        (4, "compound", None),
    ]
    assert grouped[4].explanation == "Nacht + Schicht"


def test_chain_orders_the_intermediate_before_child_without_inventing_a_link(tmp_path):
    index = _index(tmp_path, _entry(), _entry("Arbeiterin", "Arbeiter", base_pos="NOUN"))
    rows = [(2, _word("Arbeiterin")), (1, _word("arbeiten", "VERB")), (3, _word("Arbeiter"))]
    grouped = group_word_families(rows, index)
    assert [row.row_index for row in grouped] == [1, 3, 2]
    assert all(row.family_key == ("arbeiten", "VERB") for row in grouped)
    assert grouped[-1].explanation == "Direct word-family link to Arbeiter."

    hidden_bridge = group_word_families(rows[:2], index)
    assert [row.row_index for row in hidden_bridge] == [1, 2]
    assert all(row.family_key == ("arbeiten", "VERB") for row in hidden_bridge)
    assert hidden_bridge[-1].explanation == "Verified word-family path to arbeiten via Arbeiter."


@pytest.mark.parametrize("kind", ["compound", "form_related", "ambiguous", "different_pos"])
def test_hidden_bridge_must_have_one_verified_relative_link_with_matching_pos(tmp_path, kind):
    child = _entry("Nachtarbeitstraining", "Nachtarbeit", base_pos="NOUN")
    if kind == "compound":
        middle = [_entry("Nachtarbeit", "Nacht", base_pos="NOUN", kind=kind, parts=["Nacht", "Arbeit"])]
    elif kind == "form_related":
        middle = [_entry("Nachtarbeit", "Nacht", base_pos="NOUN", kind=kind)]
    elif kind == "ambiguous":
        middle = [
            _entry("Nachtarbeit", "Nacht", base_pos="NOUN"),
            _entry("Nachtarbeit", "Arbeit", base_pos="NOUN"),
        ]
    else:
        middle = [_entry("Nachtarbeit", "Nacht", pos="ADJ", base_pos="NOUN")]
    rows = [(0, _word("Nachtarbeitstraining")), (1, _word("Nacht"))]
    grouped = group_word_families(rows, _index(tmp_path, child, *middle))
    assert [row.row_index for row in grouped] == [0, 1]
    assert all(row.family_key is None for row in grouped)


def test_hidden_bridge_is_bounded_and_stops_without_a_visible_endpoint(tmp_path):
    index = _index(
        tmp_path,
        _entry("Stammkind", "Stamm", base_pos="NOUN"),
        _entry("Stammenkel", "Stammkind", base_pos="NOUN"),
        _entry("Stammurenkel", "Stammenkel", base_pos="NOUN"),
        _entry("Stammururenkel", "Stammurenkel", base_pos="NOUN"),
    )
    base = (1, _word("Stamm"))
    two_hidden = group_word_families([(0, _word("Stammurenkel")), base], index)
    assert [row.row_index for row in two_hidden] == [1, 0]
    assert two_hidden[-1].explanation == "Verified word-family path to Stamm via Stammkind → Stammenkel."
    too_far = group_word_families([(0, _word("Stammururenkel")), base], index)
    assert [row.row_index for row in too_far] == [0, 1]
    assert all(row.family_key is None for row in too_far)


def test_form_only_link_cannot_promote_a_row_or_bridge_families(tmp_path):
    index = _index(
        tmp_path,
        _entry("Einstellung", "einstellen", kind="form_related"),
        _entry("Einstellungsfrage", "Einstellung", base_pos="NOUN"),
    )
    words = [(0, _word("Buch")), (1, _word("einstellen", "VERB")), (2, _word("Einstellung"))]
    grouped = group_word_families(words, index)
    assert [row.row_index for row in grouped] == [0, 1, 2]
    assert grouped[-1].kind == "form_related" and grouped[-1].family_key is None

    with_child = group_word_families([*words, (3, _word("Einstellungsfrage"))], index)
    assert [row.row_index for row in with_child] == [2, 3, 0, 1]
    assert with_child[0].family_key == ("einstellung", "NOUN")
    assert with_child[-1].family_key is None


def test_cycle_is_a_hint_and_does_not_order_its_descendants(tmp_path):
    index = _index(
        tmp_path,
        _entry("Lauf", "Laufen", base_pos="NOUN"),
        _entry("Laufen", "Lauf", base_pos="NOUN"),
        _entry("Laufer", "Lauf", base_pos="NOUN"),
    )
    words = [(0, _word("Buch")), (1, _word("Laufer")), (2, _word("Lauf")), (3, _word("Laufen"))]
    grouped = group_word_families(words, index)
    assert [row.row_index for row in grouped] == [0, 1, 2, 3]
    assert all(row.family_key is None for row in grouped)
    assert all(row.kind == "form_related" for row in grouped[1:])

    hidden_cycle = group_word_families(words[:3], index)
    assert [row.row_index for row in hidden_cycle] == [0, 1, 2]
    assert all(row.family_key is None for row in hidden_cycle)
    assert all(row.kind == "form_related" for row in hidden_cycle[1:])


def test_single_link_or_unrelated_compound_does_not_override_curator_order(tmp_path):
    index = _index(
        tmp_path,
        _entry(),
        _entry("Hausaufgabe", "Arbeit", base_pos="NOUN", kind="compound", parts=["Haus", "Aufgabe"]),
    )
    rows = [(0, _word("Buch")), (1, _word("Arbeiter")), (2, _word("Arbeit")), (3, _word("Hausaufgabe"))]
    grouped = group_word_families(rows, index)
    assert [row.row_index for row in grouped] == [0, 1, 2, 3]
    assert all(row.family_key is None for row in grouped)
    assert grouped[-1].explanation == "Haus + Aufgabe"


def test_bundled_pack_orders_lesen_chain_and_keeps_work_compounds_separate():
    root = Path(__file__).resolve().parents[3]
    index = load_word_family_index(root / "anki_miner" / "resources" / "word_families" / "de-v1.json")
    words = [
        ("Lesbarkeit", "NOUN"),
        ("Arbeiter", "NOUN"),
        ("einstellen", "VERB"),
        ("Arbeitgeber", "NOUN"),
        ("Arbeit", "NOUN"),
        ("lesen", "VERB"),
        ("Leser", "NOUN"),
        ("lesbar", "ADJ"),
        ("Einstellung", "NOUN"),
        ("Arbeitsverh\u00e4ltnis", "NOUN"),
        ("arbeiten", "VERB"),
    ]
    grouped = group_word_families([(i, _word(word, pos)) for i, (word, pos) in enumerate(words)], index)
    assert [r.row_index for r in grouped] == [5, 6, 7, 0, 4, 10, 1, 3, 9, 2, 8]
    assert grouped[3].explanation == "Direct word-family link to lesbar."
    assert grouped[7].kind == grouped[8].kind == "compound"
    assert grouped[7].explanation == "Arbeit + Geber"
    assert grouped[-1].kind == "form_related"

    without_intermediate = group_word_families([(0, _word("Lesbarkeit")), (1, _word("lesen", "VERB"))], index)
    assert [(row.row_index, row.family_key) for row in without_intermediate] == [
        (1, ("lesen", "VERB")),
        (0, ("lesen", "VERB")),
    ]
    assert without_intermediate[-1].explanation == "Verified word-family path to lesen via lesbar."


def test_homographs_require_pos_and_spelling_not_folded_to_sharp_s(tmp_path):
    index = _index(tmp_path, _entry("Maße", "Maß", base_pos="NOUN"), _entry("Änderung", "ändern"))
    rows = [(1, _word("Masse")), (2, _word("Maße", None)), (3, _word("A\u0308nderung")), (4, _word("Maße"))]
    grouped = {row.row_index: row for row in group_word_families(rows, index)}
    assert grouped[1].kind == grouped[2].kind == "ungrouped"
    assert grouped[3].kind == grouped[4].kind == "relative"
    assert grouped[3].family_key is grouped[4].family_key is None


def test_empty_index_does_not_modify_row_order_and_rejects_duplicate_indexes(tmp_path):
    index = _index(tmp_path)
    assert [row.row_index for row in group_word_families([(4, _word("Arbeit")), (1, _word("Fisch"))], index)] == [4, 1]
    with pytest.raises(ValueError, match="duplicate curator row"):
        group_word_families([(4, _word("Arbeit")), (4, _word("Fisch"))], index)


@pytest.mark.parametrize(
    "value",
    [
        '{"version": 1, "version": 1, "entries":[]}',
        '{"version": 2, "entries":[]}',
        '{"version": true, "entries":[]}',
        '{"version": 1, "entries":{}}',
        '{"version": 1, "entries":[',
        "[" * 10000,
    ],
)
def test_unknown_version_or_malformed_index_fails_closed(tmp_path, value):
    path = tmp_path / "bad.json"
    path.write_text(value, encoding="utf-8")
    with pytest.raises(ValueError):
        load_word_family_index(path)


@pytest.mark.parametrize(
    "entry",
    [
        _entry("<b>Arbeiter</b>"),
        _entry(pos="N"),
        _entry(kind="friend"),
        _entry(sources=["untrusted"]),
        _entry(sources=["derivbase_v2", "derivbase_v2"]),
        _entry(sources=[[]]),
        _entry("arbeiten", pos="VERB"),
        _entry(parts=["Arbeit", "er"]),
        _entry("Arbeitsamt", "Arbeit", base_pos="NOUN", kind="compound", parts=["Arbeit", "-es-", "Amt"]),
    ],
)
def test_valid_entry_followed_by_invalid_entry_does_not_create_partial_index(tmp_path, entry):
    with pytest.raises(ValueError, match="entry 2"):
        _index(tmp_path, _entry(), entry)


def test_limits_and_io_failures(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        load_word_family_index(tmp_path / "missing.json")
    with monkeypatch.context() as patch:
        patch.setattr(word_families, "_MAX_INDEX_BYTES", 10)
        with pytest.raises(ValueError, match="allowed size"):
            _index(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(word_families, "_MAX_ENTRIES", 0)
        with pytest.raises(ValueError, match="entry count"):
            _index(tmp_path, _entry())
    monkeypatch.setattr(word_families, "_MAX_LINKS_PER_WORD", 1)
    with pytest.raises(ValueError, match="Too many direct claims"):
        _index(tmp_path, _entry(), _entry(base="Arbeit", base_pos="NOUN"))


def test_compounds_follow_derivatives_and_use_attested_frequency_with_stable_ties(tmp_path):
    compounds = [
        ("Arbeitsamt", "Amt", 1),
        ("Arbeitsvertrag", "Vertrag", 5),
        ("Arbeitszeit", "Zeit", 5),
        ("Arbeitsplan", "Plan", 5),
    ]
    index = _index(
        tmp_path,
        _entry("Arbeiter", "Arbeit", base_pos="NOUN"),
        *(
            _entry(lemma, "Arbeit", base_pos="NOUN", kind="compound", parts=["Arbeit", "-s-", part])
            for lemma, part, _ in compounds
        ),
    )
    words = [_word(lemma) for lemma, _, _ in compounds]
    for word, (_, _, occurrences) in zip(words, compounds, strict=True):
        word.occurrence_count = occurrences
    rows = [(0, _word("Arbeit")), *enumerate(words, start=1), (5, _word("Arbeiter"))]
    grouped = group_word_families(rows, index)
    assert [row.row_index for row in grouped] == [0, 5, 3, 4, 2, 1]
    assert [row.kind for row in grouped] == ["base", "relative"] + ["compound"] * 4
    assert [word.occurrence_count for word in words] == [1, 5, 5, 5]


def test_source_example_is_attested_bounded_and_not_a_new_family_link(tmp_path):
    index = _index(tmp_path, _entry("Arbeiter", "Arbeit", base_pos="NOUN"))
    worker = _word("Arbeiter")
    worker.sentence = "Irrelevant introduction " * 12 + "Der Arbeiter kam am Morgen. " + "Weiter " * 20
    worker.surface_start = worker.sentence.index(worker.surface)
    worker.surface_end = worker.surface_start + len(worker.surface)
    base = _word("Arbeit")
    base.sentence = "Die Arbeit beginnt."
    base.surface_start = 4
    base.surface_end = 10
    unrelated = _word("Buch")
    unrelated.sentence = "Das Buch ist interessant."
    unrelated.surface_start = 4
    unrelated.surface_end = 8

    rows = [(0, base), (1, worker), (2, unrelated)]
    result = group_word_families(rows, index)
    assert result[0].source_example == "Die Arbeit beginnt."
    example = result[1].source_example
    assert example is not None and example in worker.sentence
    assert "Der Arbeiter kam am Morgen." in example and len(example) <= 120
    assert result[1].sources == ("german_dictionary",)
    assert result[2].source_example is None and result[2].family_key is None

    worker.example_is_generated = True
    assert group_word_families(rows, index)[1].source_example is None
    worker.example_is_generated = False
    worker.surface_start += 1
    assert group_word_families(rows, index)[1].source_example is None
