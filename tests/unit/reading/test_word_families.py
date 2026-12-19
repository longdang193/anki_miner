from __future__ import annotations

import json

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
        (9, "form_related", ("arbeiten", "VERB")),
        (2, "compound", ("arbeit", "NOUN")),
        (4, "ungrouped", None),
        (33, "ungrouped", None),
    ]
    assert result[4].explanation == "Arbeit + -s- + Verhältnis"
    assert result[1].sources == ("german_dictionary",)
    assert result[-1].explanation is None
    assert [row_id for row_id, _ in words] == [4, 6, 2, 1, 8, 9, 33]


def test_groups_follow_first_encounter_and_preserve_order_within_roles(tmp_path):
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
    assert [row.row_index for row in grouped] == [5, 2, 0, 4, 1, 3]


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


def test_even_confirmed_direct_links_do_not_create_indirect_members(tmp_path):
    index = _index(tmp_path, _entry(), _entry("Arbeiterin", "Arbeiter", base_pos="NOUN"))
    rows = [(1, _word("arbeiten", "VERB")), (2, _word("Arbeiterin")), (3, _word("Arbeiter"))]
    grouped = {row.row_index: row for row in group_word_families(rows, index)}
    assert grouped[3].family_key == ("arbeiten", "VERB")
    assert grouped[2].family_key == ("arbeiter", "NOUN")


def test_homographs_require_pos_and_spelling_not_folded_to_sharp_s(tmp_path):
    index = _index(tmp_path, _entry("Maße", "Maß", base_pos="NOUN"), _entry("Änderung", "ändern"))
    rows = [(1, _word("Masse")), (2, _word("Maße", None)), (3, _word("A\u0308nderung")), (4, _word("Maße"))]
    grouped = {row.row_index: row for row in group_word_families(rows, index)}
    assert grouped[1].kind == grouped[2].kind == "ungrouped"
    assert grouped[3].family_key == ("ändern", "VERB")
    assert grouped[4].family_key == ("maß", "NOUN")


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
