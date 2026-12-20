
"""Keep selected-word repair near its source before applying it as a study default."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
@pytest.mark.parametrize(
    ("source", "term", "good", "bad"),
    [
        (
            "Rückerstattung: Der Verkäufer erstattet dem Kunden den Kaufpreis",
            "Kaufpreis",
            "Der Verkäufer erstattet dem Kunden den Kaufpreis.",
            "Der Kunde erstattet dem Verkäufer den Kaufpreis.",
        ),
        (
            "Der Reiniger für stark verschmutzte Flächen ist gut geeignet",
            "Flächen",
            "Der Reiniger ist für stark verschmutzte Flächen gut geeignet.",
            "Der Reiniger ist für verschmutzte Flächen stark geeignet.",
        ),
        (
            "Der Rabatt beträgt 50 Prozent",
            "Rabatt",
            "Der Rabatt beträgt 50 %.",
            "Der Rabatt beträgt 50 Euro.",
        ),
    ],
)
def test_selected_repair_leaves_original_when_shared_meaning_anchors_move(
    mode, source, term, good, bad, tmp_path, monkeypatch,
):
    end = 0.0 if mode == "reading" else 4.0
    entry = (0.0, end, source)
    offset = source.index(term)
    word = TokenizedWord(
        term, term.lower(), "", source, 0.0, end, end,
        surface_start=offset, surface_end=offset + len(term),
    )
    plan = build_selected_word_plan([word], [entry], "de")
    [repair] = plan.repair_inputs
    assert not plan.pattern_examples
    # The independent application boundary also rejects a proposal not
    # passed through the transport validator, such as a saved result.
    assert plan.apply([word], {repair.sentence_id: bad}) == [word]
    requests = []
    replies = iter([bad, good])

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            requests.append(record)
            assert record["text"] == source
            assert "pattern_target_ranges" not in record
            return SimpleNamespace(text=json.dumps({"sentences": [{
                "sentence_id": record["sentence_id"], "items": [], "study_sentence": next(replies),
            }]}))

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)

    def enrich():
        return pipeline.enrich_subtitle_entries(
            cfg, source_key=mode, episode=mode, source_language="de", entries=[entry],
            merge_cues=False, reading_units=mode == "reading", selected_word_plan=plan,
            credential_backend=CredentialBackend(), prefer_ai_study_examples=True,
        )

    rejected = enrich()
    assert not rejected.selected_word_repairs
    assert rejected.phrase_repair_counts["no_usable_result"] == 1
    assert not rejected.candidates
    for _ in range(2):
        retried = enrich()
        [reviewed] = plan.apply([word], retried.selected_word_repairs)
        assert reviewed.sentence == source
        assert reviewed.study_sentence == good
        assert reviewed.study_sentence_source == "ai"
        assert not retried.candidates
    assert len(requests) == 2  # Failed attempt, correction, then cached reuse.



def test_repair_does_not_make_fragment_usable_by_adding_a_period():
    from anki_miner.services.enrichment.study_sentence import validated_selected_study_sentence

    assert validated_selected_study_sentence(
        "Mit eingebauter Lupe.", "de", ("Lupe",), source_text="mit eingebauter Lupe",
    ) is None
    assert validated_selected_study_sentence(
        "Mit eingebauter Lupe klappt es.", "de", ("Lupe",), source_text="mit eingebauter Lupe",
    )
