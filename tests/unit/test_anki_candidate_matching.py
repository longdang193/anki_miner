from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.services.anki_service import AnkiService
from anki_miner.services.candidate_matching import DuplicateCheckStatus


def _candidate(kind="phrase", expression="take care"):
    return LearningCandidate(kind=kind, canonical_expression=expression, surface=expression, category=kind)


def test_candidate_lookup_uses_only_kind_mapping_and_whole_field(test_config, monkeypatch):
    config = test_config
    service = AnkiService(config)
    calls = []
    monkeypatch.setattr(service, "note_type_field_names", lambda _name: {"Phrase", "Word"})
    monkeypatch.setattr(service, "_find_note_ids", lambda query: calls.append(query) or [1, 2])
    monkeypatch.setattr(
        service,
        "_notes_fields",
        lambda ids: iter(
            [
                ("test_note_type", {"Phrase": {"value": "<b>Take care!</b>"}, "Word": {"value": "take"}}),
                ("Other", {"Phrase": {"value": "take care"}}),
            ]
        ),
    )

    result = service.match_existing_candidate(_candidate(), {"phrase": "Phrase", "word": "Word"})

    assert result.status is DuplicateCheckStatus.MATCH
    assert calls == ['note:"test\\_note\\_type"']


def test_candidate_lookup_returns_incomplete_when_anki_unreadable(test_config, monkeypatch):
    from anki_miner.exceptions import AnkiConnectionError

    config = test_config
    service = AnkiService(config)
    monkeypatch.setattr(service, "note_type_field_names", lambda _name: {"Phrase"})

    def fail(_query):
        raise AnkiConnectionError("offline")

    monkeypatch.setattr(service, "_find_note_ids", fail)

    result = service.match_existing_candidate(_candidate(), {"phrase": "Phrase"})

    assert result.status is DuplicateCheckStatus.INCOMPLETE


def test_candidate_lookup_requires_explicit_kind_mapping(test_config):
    config = test_config
    result = AnkiService(config).match_existing_candidate(_candidate("grammar"), {"word": "Word"})
    assert result.status is DuplicateCheckStatus.INCOMPLETE


def test_bulk_candidate_lookup_indexes_each_note_field_once(test_config, monkeypatch):
    from anki_miner.services import candidate_matching

    service = AnkiService(test_config)
    calls = []
    monkeypatch.setattr(service, "note_type_field_names", lambda _name: {"Phrase", "Word"})
    monkeypatch.setattr(service, "_find_note_ids", lambda query: calls.append(query) or [1, 2])
    rows = [
        ("test_note_type", {"Phrase": {"value": f"unrelated {i}"}}) for i in range(500)
    ] + [
        ("test_note_type", {"Phrase": {"value": "<b>Take care!</b>"}, "Word": {"value": "Straße"}}),
        ("test_note_type", {"Phrase": {"value": "(take care)"}, "Word": {"value": "Strasse"}}),
        ("test_note_type", {"Phrase": {"value": "take care of"}, "Word": {"value": "take care"}}),
        ("Other", {"Phrase": {"value": "take care"}}),
    ]
    monkeypatch.setattr(service, "_notes_fields", lambda _ids: iter(rows))
    real_normalize = candidate_matching.normalize_expression
    normalized = []

    def normalize(text):
        normalized.append(text)
        return real_normalize(text)

    monkeypatch.setattr(candidate_matching, "normalize_expression", normalize)
    candidates = [
        _candidate("phrase", "take care"),
        _candidate("grammar", "take care"),
        _candidate("word", "Straße"),
        _candidate("word", "take care"),
        _candidate("phrase", "take"),
        _candidate("phrase", "!?"),
    ] + [_candidate("phrase", f"absent {i}") for i in range(50)]
    results = service.match_existing_candidates(candidates, {"phrase": "Phrase", "word": "Word", "grammar": "Missing"})

    assert [row.status for row in results[:6]] == [
        DuplicateCheckStatus.AMBIGUOUS,
        DuplicateCheckStatus.INCOMPLETE,
        DuplicateCheckStatus.MATCH,
        DuplicateCheckStatus.MATCH,
        DuplicateCheckStatus.NO_MATCH,
        DuplicateCheckStatus.AMBIGUOUS,
    ]
    assert results[0].matches == ("Take care!", "(take care)")
    assert results[2].matches == ("Straße",)
    assert results[5].review_flags == frozenset({"empty_expression"})
    assert all(row.status is DuplicateCheckStatus.NO_MATCH for row in results[6:])
    assert len(calls) == 1
    assert len(normalized) <= 506 + 2 * len(candidates)
