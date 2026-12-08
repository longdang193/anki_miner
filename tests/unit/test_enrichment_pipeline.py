from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from anki_miner.config import AnkiMinerConfig
from anki_miner.services.enrichment import pipeline
from anki_miner.services.enrichment.schemas import validate_enrichment_response


class CredentialBackend:
    def get_api_key(self, _provider: str) -> str:
        return ""


def configured(tmp_path: Path, **changes) -> AnkiMinerConfig:
    config = AnkiMinerConfig()
    return replace(
        config,
        ai_provider="custom",
        ai_provider_base_urls={"custom": "http://localhost:20128/v1"},
        ai_default_model="combo-normal",
        ai_cache_enabled=False,
        known_words_db_path=tmp_path / "known_words.db",
        **changes,
    )


def test_episode_enrichment_binds_candidates_to_cleaned_cues_and_times(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    inputs_seen = []

    def enrich(sentences, options, cache, *, cancelled):
        inputs_seen.extend(sentences)
        assert options.connection.model == "combo-normal"
        assert options.source_language == "ja"
        assert cache is None
        assert cancelled() is False
        item = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "sich Mühe geben",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 0, "end": 2}],
                                "meaning": "to make an effort",
                            }
                        ],
                    }
                ]
            },
            sentences,
        ).sentences[0]
        return SimpleNamespace(
            sentences=[SimpleNamespace(sentence_id=sentences[0].sentence_id, result=item, cache_state="succeeded")],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path),
        subtitle_file=source,
        episode="S01E01",
        source_language="ja",
        entries=[(1.25, 2.5, "sich große Mühe geben.")],
        credential_backend=CredentialBackend(),
    )

    assert len(inputs_seen) == 1
    assert result.sentence_counts == {"succeeded": 1}
    [candidate] = result.candidates
    assert candidate.source_sentence == "sich große Mühe geben."
    assert candidate.source_spans == ((0, 2),)
    assert (candidate.cue_start, candidate.cue_end) == (1.25, 2.5)
    assert candidate.source == str(source)


def test_hosted_provider_without_key_is_skipped_with_safe_warning(tmp_path, monkeypatch):
    config = replace(
        configured(tmp_path),
        ai_provider="openai",
        ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
    )
    monkeypatch.setattr(pipeline, "enrich_sentences", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))

    result = pipeline.enrich_subtitle_entries(
        config,
        subtitle_file=tmp_path / "episode.srt",
        episode="S01E01",
        source_language="de",
        entries=[(0.0, 1.0, "Wie bitte?")],
        credential_backend=CredentialBackend(),
    )

    assert result.candidates == []
    assert result.warning_codes == ["ai_credential_unavailable"]


def test_remote_custom_gateway_requires_a_credential(tmp_path, monkeypatch):
    config = replace(
        configured(tmp_path),
        ai_provider_base_urls={"custom": "https://gateway.example/v1"},
    )
    monkeypatch.setattr(pipeline, "enrich_sentences", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))

    result = pipeline.enrich_subtitle_entries(
        config,
        subtitle_file=tmp_path / "episode.srt",
        episode="S01E01",
        source_language="de",
        entries=[(0.0, 1.0, "Wie bitte?")],
        credential_backend=CredentialBackend(),
    )

    assert result.warning_codes == ["ai_credential_unavailable"]


def test_sentence_scope_filters_by_unknown_word_cue_windows():
    entries = [(0.0, 1.0, "Known."), (1.0, 2.0, "Unknown."), (2.0, 3.0, "Also known.")]

    assert pipeline.select_sentence_entries(entries, [(1.25, 1.75)], "all") == entries
    assert pipeline.select_sentence_entries(entries, [(1.25, 1.75)], "with_unknown") == [entries[1]]
    assert pipeline.select_sentence_entries(entries, [(1.25, 1.75)], "without_unknown") == [entries[0], entries[2]]
