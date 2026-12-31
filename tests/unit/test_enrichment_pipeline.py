from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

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
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=item,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
            ],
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


def test_episode_enrichment_maps_cleaned_ranges_to_original_markup_and_spacing(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")

    def enrich(sentences, *_args, **_kwargs):
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "Wie bitte",
                                "category": "conversational_chunk",
                                "evidence_ranges": [{"start": 0, "end": 1}],
                            }
                        ],
                    }
                ]
            },
            sentences,
        ).sentences
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=validated[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
            ],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[(1.25, 2.5, "Wie bitte?", "<i>Wie   bitte?</i>")],
        credential_backend=CredentialBackend(),
    )

    [candidate] = result.candidates
    assert candidate.source_sentence == "<i>Wie   bitte?</i>"
    assert candidate.surface == "Wie   bitte?"
    assert candidate.source_spans == ((0, 1),)
    assert candidate.occurrences[0].source_sentence == candidate.source_sentence
    assert candidate.occurrences[0].source_spans == candidate.source_spans
    assert (candidate.cue_start, candidate.cue_end) == (1.25, 2.5)
    assert candidate.source == str(source)


def test_unmappable_evidence_rejects_only_its_candidate(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")

    def enrich(sentences, *_args, **_kwargs):
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "alpha beta",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 0, "end": 1}],
                            },
                            {
                                "expression": "beta gamma",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 1, "end": 2}],
                            },
                            {
                                "expression": "invalid range",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 3, "end": 3}],
                            },
                        ],
                    }
                ]
            },
            sentences,
        ).sentences
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=validated[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
            ],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path),
        subtitle_file=source,
        episode="S01E01",
        source_language="en",
        entries=[(0.0, 1.0, "alpha beta gamma", "alpha beta Ω")],
        credential_backend=CredentialBackend(),
    )

    [candidate] = result.candidates
    assert candidate.canonical_expression == "alpha beta"
    assert candidate.source_sentence == "alpha beta Ω"
    assert candidate.surface == "alpha beta"
    assert candidate.source_spans == ((0, 1),)
    assert result.warning_codes == ["source_mapping_unavailable"]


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


def test_ai_sentence_translation_fallback_is_shared_by_sentence_candidates(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    requested = []

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        requested.extend(s.translation_requested for s in sentences)
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "sich Mühe geben",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 0, "end": 2}],
                            },
                            {
                                "expression": "große Mühe",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 1, "end": 2}],
                            },
                        ],
                        "sentence_translation": "to make a great effort",
                    }
                ]
            },
            sentences,
        )
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=validated.sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_sentence_translation_enabled=True),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[(1.0, 3.0, "Ich gebe mir große Mühe.")],
        credential_backend=CredentialBackend(),
    )

    assert requested == [True]
    assert len(result.candidates) == 2
    assert {candidate.sentence_translation for candidate in result.candidates} == {"to make a great effort"}
    assert {value[3] for value in result.sentence_translations.values()} == {"ai"}


def test_secondary_subtitle_translation_suppresses_ai_fallback(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    requested = []

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        requested.extend(s.translation_requested for s in sentences)
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "Wie bitte",
                                "category": "conversational_chunk",
                                "evidence_ranges": [{"start": 0, "end": 1}],
                            }
                        ],
                    }
                ]
            },
            sentences,
        )
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=validated.sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_sentence_translation_enabled=True),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[(0.0, 2.0, "Wie bitte?")],
        secondary_entries=[(0.0, 2.0, "Pardon?")],
        credential_backend=CredentialBackend(),
    )

    assert requested == [False]
    assert result.candidates[0].sentence_translation == "Pardon?"
    assert next(iter(result.sentence_translations.values()))[3] == "subtitle"


def test_merged_secondary_translation_uses_original_cue_windows_without_gap_text(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "Zeit haben",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 1, "end": 3}],
                            }
                        ],
                    }
                ]
            },
            sentences,
        )
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=validated.sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, merge_incomplete_cues=True, ai_sentence_translation_enabled=True),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[
            (0.5, 1.5, "Wenn du", "Wenn du"),
            (1.7, 3.0, "Zeit hast.", "Zeit hast."),
        ],
        secondary_entries=[
            (0.5, 1.5, "When you"),
            (1.55, 1.65, "gap text"),
            (1.7, 3.0, "have time."),
        ],
        credential_backend=CredentialBackend(),
    )

    [candidate] = result.candidates
    assert candidate.sentence_translation == "When you have time."
    assert next(iter(result.sentence_translations.values()))[2:] == ("When you have time.", "subtitle")


def test_merge_incomplete_cues_merges_dialogue_and_preserves_source_and_timing(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    inputs_seen = []

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        inputs_seen.extend(sentences)
        first = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "Zeit haben",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 1, "end": 3}],
                            }
                        ],
                    }
                ]
            },
            [sentences[0]],
        ).sentences[0]
        second = validate_enrichment_response(
            {"sentences": [{"sentence_id": sentences[1].sentence_id, "items": []}]},
            [sentences[1]],
        ).sentences[0]
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=first,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                ),
                SimpleNamespace(
                    sentence_id=sentences[1].sentence_id,
                    result=second,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                ),
            ],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, merge_incomplete_cues=True),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[
            (0.5, 1.5, "Wenn du", "<i>Wenn   du</i>"),
            (1.7, 3.0, "Zeit hast.", "<i>Zeit hast.</i>"),
            (3.5, 4.5, "Bis bald.", "Bis bald."),
        ],
        credential_backend=CredentialBackend(),
    )

    assert [sentence.text for sentence in inputs_seen] == ["Wenn du Zeit hast.", "Bis bald."]
    [candidate] = result.candidates
    assert candidate.source_sentence == "<i>Wenn   du</i> <i>Zeit hast.</i>"
    assert candidate.surface == "du</i> <i>Zeit hast."
    assert candidate.source_spans == ((1, 3),)
    assert (candidate.cue_start, candidate.cue_end) == (0.5, 3.0)
    assert candidate.occurrences[0].source_sentence == candidate.source_sentence
    assert candidate.occurrences[0].source_spans == candidate.source_spans
    assert (candidate.occurrences[0].cue_start, candidate.occurrences[0].cue_end) == (0.5, 3.0)


def test_merge_incomplete_cues_deduplicates_overlapping_analyses_without_losing_occurrences(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    inputs_seen = []

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        inputs_seen.extend(sentences)
        # Sentences[0] covers cues 0..4, sentences[1] covers cues 1..5 (overlap on cue 2 "auf der Hand"),
        # and sentences[2] is a distinct later cue with a second real occurrence.
        sentence_results = []
        payloads = []
        for idx, sentence in enumerate(sentences):
            if idx == 0:
                ranges = [{"start": 2, "end": 4}]
            elif idx == 1:
                ranges = [{"start": 1, "end": 3}]
            else:
                ranges = [{"start": 1, "end": 3}]
            payloads.append(
                {
                    "sentence_id": sentence.sentence_id,
                    "items": [
                        {
                            "expression": "auf der Hand",
                            "category": "idiom",
                            "evidence_ranges": ranges,
                        }
                    ],
                }
            )
        validated = validate_enrichment_response({"sentences": payloads}, sentences).sentences
        for sentence, item_result in zip(sentences, validated, strict=True):
            sentence_results.append(
                SimpleNamespace(
                    sentence_id=sentence.sentence_id,
                    result=item_result,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
            )
        return SimpleNamespace(sentences=sentence_results, warning_codes=[])

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, merge_incomplete_cues=True),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[
            (0.0, 1.0, "eins", "eins"),
            (1.1, 2.0, "zwei", "zwei"),
            (2.1, 3.0, "auf der Hand", "auf der Hand"),
            (3.1, 4.0, "vier", "vier"),
            (4.1, 5.0, "fünf", "fünf"),
            (5.1, 6.0, "sechs.", "sechs."),
            (20.0, 21.5, "Das auf der Hand liegt.", "Das auf der Hand liegt."),
        ],
        credential_backend=CredentialBackend(),
    )

    assert len(inputs_seen) == 3
    assert [sentence.text for sentence in inputs_seen] == [
        "eins zwei auf der Hand vier fünf",
        "zwei auf der Hand vier fünf sechs.",
        "Das auf der Hand liegt.",
    ]
    [candidate] = result.candidates
    assert candidate.canonical_expression == "auf der Hand"
    assert len(candidate.occurrences) == 2
    assert (candidate.occurrences[0].cue_start, candidate.occurrences[0].cue_end) == (0.0, 5.0)
    assert (candidate.occurrences[1].cue_start, candidate.occurrences[1].cue_end) == (20.0, 21.5)


def test_merge_incomplete_cues_disabled_keeps_cues_unmerged(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    inputs_seen = []

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        inputs_seen.extend(sentences)
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=s.sentence_id,
                    result=validate_enrichment_response(
                        {"sentences": [{"sentence_id": s.sentence_id, "items": []}]}, [s]
                    ).sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
                for s in sentences
            ],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    pipeline.enrich_subtitle_entries(
        configured(tmp_path, merge_incomplete_cues=False),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[
            (0.5, 1.5, "Wenn du"),
            (1.7, 3.0, "Zeit hast."),
        ],
        credential_backend=CredentialBackend(),
    )

    assert [sentence.text for sentence in inputs_seen] == ["Wenn du", "Zeit hast."]


@pytest.mark.parametrize(
    ("configured_cefr", "expected_target_cefr"),
    [
        ("", "any level"),
        ("B2-C1", "B2-C1"),
        ("C1", "C1"),
        ("A1,B1,C2", "A1,B1,C2"),
    ],
)
def test_episode_enrichment_preserves_target_cefr_selection(
    tmp_path, monkeypatch, configured_cefr: str, expected_target_cefr: str
):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    seen_options = []

    def enrich(sentences, options, _cache, *, cancelled):
        del cancelled
        seen_options.append(options)
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=s.sentence_id,
                    result=validate_enrichment_response(
                        {"sentences": [{"sentence_id": s.sentence_id, "items": []}]}, [s]
                    ).sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
                for s in sentences
            ],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_target_cefr=configured_cefr),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[(0.5, 1.5, "Wie bitte?")],
        credential_backend=CredentialBackend(),
    )

    assert result.state == "completed"
    assert result.warning_codes == []
    assert len(seen_options) == 1
    assert seen_options[0].target_cefr == expected_target_cefr


def test_multi_occurrence_candidate_preserves_per_occurrence_translation_and_provenance(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")

    def enrich(sentences, _options, _cache, *, cancelled):
        del cancelled
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "auf der Hand",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 1, "end": 3}],
                            }
                        ],
                    },
                    {
                        "sentence_id": sentences[1].sentence_id,
                        "items": [
                            {
                                "expression": "auf der Hand",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 1, "end": 3}],
                            }
                        ],
                        "sentence_translation": "That is obvious too.",
                    },
                    {
                        "sentence_id": sentences[2].sentence_id,
                        "items": [
                            {
                                "expression": "auf der Hand",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 1, "end": 3}],
                            }
                        ],
                    },
                ]
            },
            sentences,
        ).sentences
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=s.sentence_id,
                    result=item_res,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
                for s, item_res in zip(sentences, validated, strict=True)
            ],
            warning_codes=(),
        )

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_sentence_translation_enabled=True, merge_incomplete_cues=False),
        subtitle_file=source,
        episode="S01E01",
        source_language="de",
        entries=[
            (0.0, 2.0, "Es auf der Hand liegt."),
            (5.0, 7.0, "Das auf der Hand liegt!"),
            (10.0, 12.0, "Noch auf der Hand."),
        ],
        secondary_entries=[(0.0, 2.0, "It is obvious.")],
        credential_backend=CredentialBackend(),
    )

    [candidate] = result.candidates
    assert candidate.sentence_translation == "It is obvious."
    assert candidate.sentence_translation_source == "subtitle"
    assert len(candidate.occurrences) == 3
    assert [
        (occ.source_sentence, occ.sentence_translation, occ.sentence_translation_source)
        for occ in candidate.occurrences
    ] == [
        ("Es auf der Hand liegt.", "It is obvious.", "subtitle"),
        ("Das auf der Hand liegt!", "That is obvious too.", "ai"),
        ("Noch auf der Hand.", None, None),
    ]


@pytest.mark.parametrize("language, kind", [("de", "subtitle"), ("en", "subtitle"), ("de", "reading")])
def test_german_context_uses_only_selected_nearby_cleaned_subtitle_turns(tmp_path, monkeypatch, language, kind):
    source = tmp_path / "episode.srt"
    source.write_text("unselected private text", encoding="utf-8")
    inputs = []

    def enrich(sentences, *_args, **_kwargs):
        inputs.extend(sentences)
        return SimpleNamespace(sentences=[], warning_codes=[])

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    pipeline.enrich_subtitle_entries(
        configured(tmp_path),
        **({"subtitle_file": source} if kind == "subtitle" else {"source_key": "reading:test"}),
        episode="S01E01",
        source_language=language,
        merge_cues=False,
        entries=[
            (0.0, 1.0, "Remote scene.", "raw text"),
            (30.0, 31.0, "X" * 250 + " Das war knapp!", "raw text"),
            (32.0, 33.0, "Das bricht ihm das Genick.", "raw text"),
            (34.0, 35.0, "Ruf schnell Hilfe! " + "Y" * 250, "raw text"),
            (34.5, 35.0, "Overlapping subtitle.", "raw text"),
        ],
        credential_backend=CredentialBackend(),
    )

    assert inputs[2].text == "Das bricht ihm das Genick."
    if (language, kind) == ("de", "subtitle"):
        before, after = inputs[2].dialogue_context
        assert before.endswith(" Das war knapp!") and len(before) == 240
        assert after.startswith("Ruf schnell Hilfe! ") and len(after) == 240
        assert inputs[1].dialogue_context[0] == ""  # distant scene
        assert inputs[3].dialogue_context[1] == ""  # overlapping cue
        assert "unselected private text" not in repr(inputs)
        assert "raw text" not in repr(inputs)
    else:
        assert all(not any(sentence.dialogue_context) for sentence in inputs)


def test_reading_cache_hits_are_independent_of_window_and_distinguish_repeated_text(tmp_path, monkeypatch):
    import json

    from anki_miner.services.enrichment import service

    requests = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _connection, messages):
            records = json.loads(messages[-1]["content"])["sentences"]
            assert all("cache_scope" not in record for record in records)
            requests.extend(record["sentence_id"] for record in records)
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [{"sentence_id": record["sentence_id"], "items": []} for record in records],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)
    repeated_text = "Ein identischer Satz."
    first = (0.0, 0.0, repeated_text)
    second = (9.0, 9.0, repeated_text)

    def run(entries, source_key="reading-unit/v1:document"):
        return pipeline.enrich_subtitle_entries(
            cfg,
            entries=entries,
            source_key=source_key,
            episode="book",
            source_language="de",
            reading_units=True,
            merge_cues=False,
            credential_backend=CredentialBackend(),
        )

    [initial] = run([second]).sentences
    assert len(requests) == 1
    a, b = run([first, second]).sentences
    assert a.sentence_id != b.sentence_id == initial.sentence_id
    assert requests == [b.sentence_id, a.sentence_id]
    assert b.cache_state == "succeeded"
    run([second], source_key="reading-unit/v1:another-document")
    assert len(requests) == 3


def test_maximal_windows_preserve_order_and_exact_containment():
    import random

    rng = random.Random(4837)
    for _ in range(500):
        windows = [(lo := rng.randrange(20), lo + rng.randrange(10)) for _ in range(rng.randrange(50))]
        expected = [
            (lo, hi)
            for lo, hi in windows
            if not any(
                other_lo <= lo and hi <= other_hi and (other_lo, other_hi) != (lo, hi) for other_lo, other_hi in windows
            )
        ]
        assert pipeline._maximal_windows(windows) == expected


def test_source_alignment_is_reused_per_cue_without_changing_citations(tmp_path, monkeypatch):
    source = tmp_path / "episode.srt"
    source.write_text("placeholder", encoding="utf-8")
    original_alignment = pipeline._source_character_mapping
    alignments = []

    def align(cleaned, original):
        alignments.append((cleaned, original))
        return original_alignment(cleaned, original)

    def enrich(sentences, *_args, **_kwargs):
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "alpha beta",
                                "category": "idiom",
                                "evidence_ranges": [{"start": 0, "end": 1}],
                            },
                            {
                                "expression": "beta gamma",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 1, "end": 2}],
                            },
                        ],
                    }
                ]
            },
            sentences,
        ).sentences
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=validated[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
            ],
            warning_codes=[],
        )

    monkeypatch.setattr(pipeline, "_source_character_mapping", align)
    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path),
        subtitle_file=source,
        episode="S01E01",
        source_language="en",
        entries=[(0.0, 1.0, "alpha beta gamma", "<i>alpha  beta gamma</i>")],
        credential_backend=CredentialBackend(),
    )
    assert len(alignments) == 1
    assert [
        (candidate.canonical_expression, candidate.surface, candidate.source_spans) for candidate in result.candidates
    ] == [
        ("alpha beta", "alpha  beta", ((0, 1),)),
        ("beta gamma", "beta gamma", ((1, 2),)),
    ]
