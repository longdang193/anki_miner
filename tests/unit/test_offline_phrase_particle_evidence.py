"""Preserve the exact selected separable particle through German phrase mining."""

from __future__ import annotations

from dataclasses import replace

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.languages._spaced.morphology import SeparableVerbPass
from anki_miner.languages._spaced.tokens import to_duck_tokens
from anki_miner.languages.de.morphology import german_particle_candidates, german_unattested_particle_candidates
from anki_miner.languages.de.phrase_suggestions import propose_phrases
from anki_miner.models import LineLemmas
from anki_miner.services.offline_phrases import collect_offline_phrases
from tests.unit.languages.test_spaced_tokens import fake_doc

TEXT = "Ich stelle mich morgen vor."
BASE_ROWS = [
    ("Ich", "PRON", "PPER", "ich", "sb", 1),
    ("stelle", "VERB", "VVFIN", "stellen", "ROOT", 1),
    ("mich", "PRON", "PRF", "ich", "oa", 1),
]
PARTICLE = ("vor", "ADP", "PTKVZ", "vor", "svp", 1)
ROWS = [
    *BASE_ROWS,
    ("morgen", "ADV", "ADV", "morgen", "mo", 1),
    PARTICLE,
    (".", "PUNCT", "$.", "--", "punct", 1),
]
TERM = "sich vorstellen"


def _post_pass(text, rows, *, capture=True, headwords=("vorstellen",)):
    tokens = to_duck_tokens(
        fake_doc(text, rows),
        text,
        capture_dependencies=capture,
        particle_deps=frozenset({"svp"}),
        title_case_pos=frozenset({"NOUN"}),
    )
    return SeparableVerbPass(
        candidates=german_particle_candidates,
        unattested_candidates=german_unattested_particle_candidates,
    )(tokens, lambda terms: set(terms) & set(headwords), None)


def _collect(text, proposals):
    line = LineLemmas(text, frozenset({"vorstellen"}), 2, 4, 2, phrase_proposals=proposals)
    return collect_offline_phrases(
        [line],
        terms_exist=lambda keys: set(keys) & {TERM},
        term_rows=lambda keys: {TERM: [("introduce oneself", "")]},
        source_label="Chapter",
        episode="Book",
    )


def test_joined_particle_is_part_of_dictionary_attested_evidence():
    tokens = _post_pass(TEXT, ROWS)
    assert tokens[1].feature.lemma == "vorstellen"
    assert tokens[4].feature.pos1 == "PART"
    proposals = propose_phrases(TEXT, tokens)
    assert [TEXT[a:b] for a, b in dict(proposals)[TERM]] == ["stelle", "mich", "vor"]
    (candidate,) = _collect(TEXT, proposals)
    assert candidate.canonical_expression == TERM
    assert candidate.surface == "stelle mich … vor"
    assert candidate.source_spans == ((1, 1), (2, 2), (4, 4))
    assert candidate.occurrences[0].source_spans == candidate.source_spans


def test_competing_particles_only_the_attested_join_contributes_evidence():
    text = "Ich stelle mich an morgen vor."
    rows = [*BASE_ROWS, ("an", "ADV", "PTKVZ", "an", "svp", 1), *ROWS[3:]]
    tokens = _post_pass(text, rows)
    # First particle is not selected by dictionary; it must not be a component
    # or generate a spurious modifier + normalized verb proposal.
    assert tokens[3].feature.pos1 == "ADV" and tokens[5].feature.pos1 == "PART"
    proposals = propose_phrases(text, tokens)
    assert [text[a:b] for a, b in dict(proposals)[TERM]] == ["stelle", "mich", "vor"]
    assert all(text[a:b] != "an" for _, spans in proposals for a, b in spans)


def test_same_particle_text_elsewhere_is_not_substituted():
    text = "Ich stelle mich vor der Tür vor."
    rows = [
        *BASE_ROWS,
        ("vor", "ADP", "APPR", "vor", "mo", 1),
        ("der", "DET", "ART", "der", "nk", 5),
        ("Tür", "NOUN", "NN", "Tür", "nk", 3),
        PARTICLE,
        ROWS[-1],
    ]
    tokens = _post_pass(text, rows)
    spans = dict(propose_phrases(text, tokens))[TERM]
    assert [text[a:b] for a, b in spans] == ["stelle", "mich", "vor"]
    assert spans[-1][0] == text.rindex("vor")


@pytest.mark.parametrize("damage", ["missing_token", "missing_metadata", "invalid_span", "wrong_head"])
def test_joined_verb_with_missing_or_invalid_particle_evidence_fails_closed(damage):
    tokens = _post_pass(TEXT, ROWS)
    if damage == "missing_token":
        tokens.pop(4)
    elif damage == "missing_metadata":
        del tokens[4].feature.dependency
    else:
        i, head, dep, start, end = tokens[4].feature.dependency
        tokens[4].feature.dependency = (
            i,
            0 if damage == "wrong_head" else head,
            dep,
            start - 1 if damage == "invalid_span" else start,
            end,
        )
    proposals = propose_phrases(TEXT, tokens)
    assert all("vorstellen" not in phrase for phrase, _ in proposals)
    assert not _collect(TEXT, proposals)


def test_no_dictionary_join_and_disabled_path_are_unchanged():
    unjoined = _post_pass(TEXT, ROWS, headwords=())
    assert unjoined[1].feature.lemma == "stellen"
    assert TERM not in dict(propose_phrases(TEXT, unjoined))
    disabled = _post_pass(TEXT, ROWS, capture=False)
    assert disabled[1].feature.lemma == "vorstellen"
    assert not hasattr(disabled[1].feature, "joined_particle")
    assert not propose_phrases(TEXT, disabled)


def test_real_model_parser_and_dictionary_attestation(tmp_path, monkeypatch):
    pytest.importorskip("de_dep_news_trf")
    from anki_miner.languages import tagger_provider
    from anki_miner.languages.de.tokenizer import build_tagger
    from anki_miner.languages.registry import get_profile
    from anki_miner.languages.switching import switch_language
    from anki_miner.models.reading import ReadingUnit
    from anki_miner.services.dictionary import storage
    from anki_miner.services.dictionary.storage import DictRow

    tagger = build_tagger()
    monkeypatch.setitem(tagger_provider._TAGGERS, "de", tagger)
    profile = get_profile("de")
    config = replace(switch_language(AnkiMinerConfig(), "de"), german_offline_phrase_suggestions=True)
    database = tmp_path / "index.sqlite"
    storage.create_index(database)
    storage.bulk_insert(
        database,
        [
            DictRow(term="vorstellen", reading="", content="introduce", tags="", score=0, sequence=None),
            DictRow(term=TERM, reading="", content="introduce oneself", tags="", score=0, sequence=None),
        ],
        keys=profile.dict_keys,
    )
    conn = storage.open_dictionary(database)
    try:

        def exists(terms):
            return storage.terms_exist(conn, terms, keys=profile.dict_keys)

        def rows(terms):
            return storage.term_rows(conn, terms, keys=profile.dict_keys)

        parser = profile.create_parser(config, term_lookup=exists, form_lookup=rows)
        _, lines, _ = parser.parse_text_units([ReadingUnit(TEXT, 0, "p.1")], True)
        assert [TEXT[a:b] for a, b in dict(lines[0].phrase_proposals)[TERM]] == ["stelle", "mich", "vor"]
        candidates = collect_offline_phrases(
            lines, terms_exist=exists, term_rows=rows, source_label="Book", episode="Chapter"
        )
        assert [(candidate.canonical_expression, candidate.surface) for candidate in candidates] == [
            (TERM, "stelle mich … vor")
        ]
        assert candidates[0].source_spans == ((1, 1), (2, 2), (4, 4))
    finally:
        conn.close()
