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
