from __future__ import annotations

import json
import signal
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from anki_miner.cli import discover, entry
from anki_miner.config import paths as config_paths
from anki_miner.exceptions import AnkiBusyError, AnkiConnectionError
from anki_miner.gui.utils.config_manager import GUIConfigManager
from anki_miner.gui.utils.profile_store import ProfileStore
from anki_miner.models import MediaData, TokenizedWord
from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.orchestration import episode_processor as ep_module
from anki_miner.services.candidate_matching import DuplicateCheck, DuplicateCheckStatus
from anki_miner.services.enrichment import pipeline as enrichment_pipeline
from anki_miner.services.enrichment.schemas import validate_enrichment_response
from anki_miner.services.known_word_db import KnownWordDB
from anki_miner.services.word_filter import WordFilterService


@pytest.fixture
def out(capfd):
    def read() -> list[dict]:
        return [json.loads(line) for line in capfd.readouterr().out.splitlines()]

    return read


@pytest.fixture
def booted(monkeypatch, test_config, tmp_path: Path):
    cfg = replace(
        test_config,
        known_words_db_path=tmp_path / "known_words.db",
        stats_db_path=tmp_path / "stats.db",
        anki_fields={**test_config.anki_fields, "audio": "", "picture": ""},
    )
    monkeypatch.setattr(entry, "_prepare_process", lambda: None)
    monkeypatch.setattr(entry, "_start_log", lambda _log_path: None)
    monkeypatch.setattr(entry, "_settings_exist", lambda: True)
    monkeypatch.setattr(GUIConfigManager, "load_config", classmethod(lambda cls: cfg))
    return cfg


def _word(surface: str = "猫", sentence: str = "猫がいる。", start: float = 1.0, end: float = 2.0) -> TokenizedWord:
    return TokenizedWord(
        surface=surface,
        lemma=surface,
        reading="ネコ",
        sentence=sentence,
        start_time=start,
        end_time=end,
        duration=end - start,
        pos="名詞",
    )


def _setup_pipeline(
    monkeypatch,
    *,
    words: list[TokenizedWord] | None = None,
    anki_service: MagicMock | None = None,
    definitions: list[str | None] | None = None,
    media_extractor: MagicMock | None = None,
    known_word_db: KnownWordDB | None = None,
):
    words = [_word()] if words is None else words
    parser = MagicMock()
    parser.last_parse_rejects = {}
    parser.ambiguous_reading_count = 0
    parser.parse_subtitle_file.return_value = list(words)
    parser.parse_subtitle_file_with_index.return_value = (list(words), [])
    parser.parse_raw_entries.return_value = [(1.0, 2.0, "猫がいる。")]
    parser.parse_raw_entries_with_source.return_value = [(1.0, 2.0, "猫がいる。", "猫がいる。")]
    parser.count_lemmas.return_value = {w.lemma: 1 for w in words}

    defs = MagicMock()
    defs.has_usable_offline_provider.return_value = True
    defs.has_offline_definitions.return_value = {w.mined_form: True for w in words}
    defs.offline_term_identities.return_value = {}
    defs.offline_term_readings.return_value = {}
    defs.get_definitions_batch.side_effect = lambda pairs, *_a, **_k: (
        definitions if definitions is not None else [f"def:{p[0]}" for p in pairs]
    )
    defs.get_glossaries_batch.side_effect = lambda pairs, *_a, **_k: (
        definitions if definitions is not None else [f"def:{p[0]}" for p in pairs]
    )

    anki = anki_service or MagicMock()
    if anki_service is None:
        anki.verify_card_target.return_value = None
        anki.get_existing_vocabulary.return_value = set()
        anki.match_existing_candidates.side_effect = lambda candidates, _fields: [
            DuplicateCheck(DuplicateCheckStatus.NO_MATCH) for _ in candidates
        ]
        anki.create_cards_batch.side_effect = lambda payloads, *_a, **_k: list(range(101, 101 + len(payloads)))
        anki.last_created_note_ids = []
        anki.last_created_mined_forms = []
        anki.last_created_lemmas = []
        anki.last_not_created = {}
        anki.last_media_store_failures = 0
        anki.last_skipped_duplicates = 0

    extractor = media_extractor or MagicMock()
    extractor.extract_media_batch.side_effect = lambda _video, ws, *_a, **_k: [(w, MediaData()) for w in ws]

    shared = MagicMock()
    shared.definition_service = defs
    shared.load_result.info = []
    shared.load_result.warnings = []

    def _build_processor(config, presenter, stats_service, *, anki_service, shared_lookup, with_known_words_db=True):
        del shared_lookup
        kw_db = known_word_db
        if kw_db is None and with_known_words_db:
            kw_db = KnownWordDB(config.known_words_db_path, language=config.language)
            if config.use_known_words_db:
                kw_db.initialize()
        return ep_module.EpisodeProcessor(
            config=config,
            subtitle_parser=parser,
            word_filter=WordFilterService(config),
            media_extractor=extractor,
            definition_service=defs,
            anki_service=anki_service,
            presenter=presenter,
            stats_service=stats_service,
            known_word_db=kw_db,
        )

    monkeypatch.setattr(discover, "stale_resource_reimport_error", lambda _cfg: None, raising=False)
    monkeypatch.setattr("anki_miner.cli.runner.stale_resource_reimport_error", lambda _cfg: None)
    monkeypatch.setattr(discover, "AnkiService", lambda _cfg: anki)
    monkeypatch.setattr(discover, "create_shared_lookup_services", lambda _cfg: shared)
    monkeypatch.setattr(discover, "create_episode_processor", _build_processor)
    return SimpleNamespace(parser=parser, defs=defs, anki=anki, extractor=extractor, shared=shared)


def _sub(tmp_path: Path, name: str = "ep01.srt") -> Path:
    path = tmp_path / name
    path.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫がいる。\n", encoding="utf-8")
    return path


def test_discover_is_in_launch_and_entry_commands() -> None:
    from anki_miner.gui import launch

    assert "discover" in entry.COMMANDS
    assert launch.CLI_COMMANDS == entry.COMMANDS


def test_export_only_default_writes_pending_candidates_with_zero_anki_mutations(
    booted, monkeypatch, out, tmp_path: Path
) -> None:
    sub = _sub(tmp_path)
    export_file = tmp_path / "discover.json"
    env = _setup_pipeline(monkeypatch)
    monkeypatch.setattr(
        enrichment_pipeline,
        "enrich_sentences",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("AI must not run when disabled")),
    )

    rc = entry.main(["discover", str(sub), "--output", str(export_file)])

    assert rc == 0
    events = out()
    assert events[0]["event"] == "start" and events[0]["command"] == "discover"
    result = events[-1]
    assert result["event"] == "result" and result["status"] == "success"
    assert result["output_mode"] == "export_only"
    assert result["cards_created"] == 0
    assert result["ai_status"]["enabled"] is False
    assert result["ai_status"]["status"] == "disabled"
    assert result["duplicate_check"] == {"status": "complete", "incomplete": False, "anki_available": True}
    assert result["destinations"]["export"]["status"] == "succeeded"
    assert result["destinations"]["anki"] == {
        "requested": False,
        "status": "not_requested",
        "cards_created": 0,
        "note_ids": [],
        "error": None,
    }
    assert result["artifacts"] == {"export": str(export_file.resolve())}

    doc = json.loads(export_file.read_text(encoding="utf-8"))
    assert doc["discovery_id"] == result["discovery_id"]
    assert len(doc["records"]) == 1
    assert doc["records"][0]["expression"] == "猫"
    assert doc["records"][0]["curation_state"] == "pending"
    assert doc["records"][0]["source"] == str(sub.resolve())
    assert doc["records"][0]["cue_start"] == 1.0
    env.anki.verify_card_target.assert_not_called()
    env.anki.create_cards_batch.assert_not_called()
    assert not booted.stats_db_path.exists()


def test_available_media_and_selected_fields_can_export_without_video(booted, monkeypatch, out, tmp_path):
    sub = _sub(tmp_path)
    path = tmp_path / "strict-selection.json"
    env = _setup_pipeline(monkeypatch)
    code = entry.main(
        [
            "discover",
            str(sub),
            "--output",
            str(path),
            "--fields",
            "expression,audio",
            "--json-scope",
            "selected_fields",
            "--media-policy",
            "available",
        ]
    )
    assert code == 0
    result = out()[-1]
    assert result["destinations"]["export"]["missing_media_count"] == 1
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["records"] == [{"expression": "\u732b", "audio": None, "audio_status": "missing"}]
    assert document["discovery_id"] == result["discovery_id"]
    env.extractor.extract_media_batch.assert_not_called()
    env.anki.create_cards_batch.assert_not_called()


def test_profile_authority_and_ai_enrichment_expression_filtering(booted, monkeypatch, out, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    export_file = tmp_path / "ai.json"
    ai_profile = replace(
        booted,
        language="de",
        ai_enabled=True,
        ai_provider="openai",
        ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        ai_default_model="gpt-4o-mini",
        ai_cache_enabled=False,
    )
    ProfileStore.write_profile("german-ai", ai_profile, name="German AI")
    before_profile_bytes = (ProfileStore.profiles_dir() / "german-ai.json").read_bytes()

    word = _word("Katze", "Die Katze hat sich Mühe gegeben.", 1.0, 2.0)
    env = _setup_pipeline(monkeypatch, words=[word])
    env.parser.parse_raw_entries.return_value = [(1.0, 2.0, "Die Katze hat sich Mühe gegeben.")]
    env.parser.parse_raw_entries_with_source.return_value = [
        (1.0, 2.0, "Die Katze hat sich Mühe gegeben.", "<i>Die Katze hat sich Mühe gegeben.</i>")
    ]
    env.anki.match_existing_candidates.side_effect = None
    env.anki.match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.MATCH, matches=("sich Mühe geben",))
    ]

    class _Creds:
        def get_api_key(self, provider: str) -> str | None:
            assert provider == "openai"
            return "sk-secret-from-keyring"

    seen_options = []
    seen_translation_requests = []

    def _fake_enrich(sentences, options, _cache, *, cancelled):
        del cancelled
        seen_options.append(options)
        seen_translation_requests.extend(sentence.translation_requested for sentence in sentences)
        validated = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "sich Mühe geben",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 3, "end": 5}],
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
                    result=validated,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    monkeypatch.setattr(enrichment_pipeline, "OSKeyringCredentialBackend", _Creds)
    monkeypatch.setattr(enrichment_pipeline, "enrich_sentences", _fake_enrich)
    monkeypatch.setattr(
        "anki_miner.cli.runner.get_profile",
        lambda _lang: SimpleNamespace(unavailable_reason=None),
    )

    rc = entry.main(
        [
            "discover",
            str(sub),
            "--profile",
            "german-ai",
            "--target-cefr",
            "C1",
            "--explanation-language",
            "de",
            "--sentence-scope",
            "with_unknown",
            "--sentence-translation",
            "--output",
            str(export_file),
        ]
    )

    assert rc == 0
    assert seen_options[0].connection.model == "gpt-4o-mini"
    assert seen_options[0].connection.provider.value == "openai"
    assert seen_options[0].target_cefr == "C1"
    assert seen_options[0].explanation_language == "de"
    assert seen_translation_requests == [True]
    # Profile on disk was never mutated by command-level overrides.
    assert (ProfileStore.profiles_dir() / "german-ai.json").read_bytes() == before_profile_bytes

    raw_output = json.dumps(out())
    raw_export = export_file.read_text(encoding="utf-8")
    assert "sk-secret-from-keyring" not in raw_output
    assert "sk-secret-from-keyring" not in raw_export

    records = json.loads(raw_export)["records"]
    by_expr = {r["expression"]: r for r in records}
    assert set(by_expr) == {"sich Mühe geben", "Katze"}
    assert "anki_expression_match" in by_expr["sich Mühe geben"]["review_flags"]
    assert by_expr["sich Mühe geben"]["curation_state"] == "pending"
    assert by_expr["sich Mühe geben"]["source_sentence"] == "<i>Die Katze hat sich Mühe gegeben.</i>"


def test_unavailable_os_credential_sends_no_ai_request_and_keeps_native_export(
    booted, monkeypatch, out, tmp_path: Path
) -> None:
    sub = _sub(tmp_path)
    export_file = tmp_path / "native_only.json"
    ai_cfg = replace(
        booted,
        ai_enabled=True,
        ai_provider="openai",
        ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        ai_default_model="gpt-4o-mini",
    )
    monkeypatch.setattr(GUIConfigManager, "load_config", classmethod(lambda cls: ai_cfg))
    _setup_pipeline(monkeypatch)

    class _UnavailableCreds:
        def get_api_key(self, _provider: str) -> None:
            return None

    monkeypatch.setattr(enrichment_pipeline, "OSKeyringCredentialBackend", _UnavailableCreds)
    monkeypatch.setattr(
        enrichment_pipeline,
        "enrich_sentences",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not call provider without credential")),
    )

    rc = entry.main(["discover", str(sub), "--output", str(export_file)])

    assert rc == 0
    result = out()[-1]
    assert result["status"] == "success"
    assert result["ai_status"]["enabled"] is True
    assert result["ai_status"]["status"] == "unavailable"
    assert "ai_credential_unavailable" in result["ai_status"]["warning_codes"]
    records = json.loads(export_file.read_text(encoding="utf-8"))["records"]
    assert [r["expression"] for r in records] == ["猫"]


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--api-key", "sk-leak-999"],
        ["--token=tok-leak-888"],
        ["--provider", "claude"],
        ["--model", "claude-3-5-sonnet"],
        ["--ai-enabled"],
    ],
)
def test_rejects_raw_credentials_and_profile_overrides_without_leaking(
    booted, capfd, tmp_path: Path, bad_args: list[str]
) -> None:
    sub = _sub(tmp_path)
    rc = entry.main(["discover", str(sub), "--output", str(tmp_path / "out.json"), *bad_args])

    assert rc == 2
    captured = capfd.readouterr()
    [result] = [json.loads(line) for line in captured.out.splitlines()]
    assert result["status"] == "usage_error"
    assert "sk-leak-999" not in captured.out + captured.err
    assert "tok-leak-888" not in captured.out + captured.err


def test_rejects_credentials_and_ai_routing_in_extraction_settings_file(booted, capfd, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    secret_file = tmp_path / "extract.json"
    secret_file.write_text(json.dumps({"api_key": "sk-file-secret"}), encoding="utf-8")

    rc = entry.main(
        ["discover", str(sub), "--output", str(tmp_path / "out.json"), "--extraction-settings", str(secret_file)]
    )
    assert rc == 2
    captured = capfd.readouterr()
    assert json.loads(captured.out.splitlines()[-1])["status"] == "usage_error"
    assert "sk-file-secret" not in captured.out + captured.err

    override_file = tmp_path / "override.json"
    override_file.write_text(json.dumps({"ai_provider": "claude"}), encoding="utf-8")
    rc2 = entry.main(
        ["discover", str(sub), "--output", str(tmp_path / "out.json"), "--extraction-settings", str(override_file)]
    )
    assert rc2 == 2
    assert json.loads(capfd.readouterr().out.splitlines()[-1])["status"] == "usage_error"


def test_mode_specific_arguments_and_video_requirements(booted, monkeypatch, out, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    _setup_pipeline(monkeypatch)

    # export_only missing --output -> usage_error (2)
    assert entry.main(["discover", str(sub)]) == 2
    assert out()[-1]["status"] == "usage_error"

    # anki_only requires no file-export options and no video when Anki media fields are unmapped
    assert entry.main(["discover", str(sub), "--output-mode", "anki_only", "--accept-all"]) == 0
    res = out()[-1]
    assert res["status"] == "success" and res["cards_created"] == 1
    assert res["destinations"]["export"]["status"] == "not_requested"

    # anki_only rejects --output
    assert (
        entry.main(
            ["discover", str(sub), "--output-mode", "anki_only", "--accept-all", "--output", str(tmp_path / "x.json")]
        )
        == 2
    )
    assert out()[-1]["status"] == "usage_error"

    # export_only with audio/screenshot field requires --video
    assert (
        entry.main(
            ["discover", str(sub), "--output", str(tmp_path / "media.json"), "--fields", "expression,screenshot"]
        )
        == 2
    )
    assert out()[-1]["status"] == "usage_error"

    # anki_only when Anki audio/picture mapping is active requires --video
    media_cfg = replace(booted, anki_fields={**booted.anki_fields, "audio": "Audio"})
    monkeypatch.setattr(GUIConfigManager, "load_config", classmethod(lambda cls: media_cfg))
    assert entry.main(["discover", str(sub), "--output-mode", "anki_only", "--accept-all"]) == 2
    assert out()[-1]["status"] == "usage_error"


def test_acceptance_validation_rejects_missing_unknown_and_stale_manifest_before_writes(
    booted, monkeypatch, out, tmp_path: Path
) -> None:
    sub1 = _sub(tmp_path, "ep01.srt")
    sub2 = _sub(tmp_path, "ep02.srt")
    export_ep1 = tmp_path / "ep01.json"
    export_combined = tmp_path / "combined.json"
    env = _setup_pipeline(monkeypatch)

    # Missing acceptance in Anki mode -> usage_error (2), no writes
    assert entry.main(["discover", str(sub1), "--output-mode", "anki_only"]) == 2
    assert out()[-1]["status"] == "usage_error"
    env.anki.create_cards_batch.assert_not_called()

    # Run export_only first to get a valid candidate_id and discovery_id
    assert entry.main(["discover", str(sub1), "--output", str(export_ep1)]) == 0
    first_res = out()[-1]
    cid = json.loads(export_ep1.read_text(encoding="utf-8"))["records"][0]["candidate_id"]

    # Unedited export file cannot be passed as acceptance manifest
    assert entry.main(["discover", str(sub1), "--output-mode", "anki_only", "--accept-manifest", str(export_ep1)]) == 2
    assert out()[-1]["status"] == "usage_error"
    env.anki.create_cards_batch.assert_not_called()

    # Unknown candidate ID in anki_and_export rejects BEFORE export or Anki writes
    assert (
        entry.main(
            [
                "discover",
                str(sub1),
                "--output-mode",
                "anki_and_export",
                "--output",
                str(export_combined),
                "--accept-id",
                "deadbeef" * 8,
            ]
        )
        == 2
    )
    assert out()[-1]["status"] == "usage_error"
    assert not export_combined.exists()
    env.anki.create_cards_batch.assert_not_called()

    # Manifest bound to ep01's discovery_id is rejected when run against ep02
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"discovery_id": first_res["discovery_id"], "accepted_ids": [cid]}),
        encoding="utf-8",
    )
    assert (
        entry.main(
            [
                "discover",
                str(sub2),
                "--output-mode",
                "anki_and_export",
                "--output",
                str(export_combined),
                "--accept-manifest",
                str(manifest),
            ]
        )
        == 2
    )
    assert out()[-1]["status"] == "usage_error"
    assert not export_combined.exists()
    env.anki.create_cards_batch.assert_not_called()


def test_explicit_subset_acceptance_writes_only_accepted_to_anki_and_keeps_pending_in_export(
    booted, monkeypatch, out, tmp_path: Path
) -> None:
    sub = _sub(tmp_path)
    export_file = tmp_path / "subset.json"
    w1 = _word("猫", "猫がいる。", 1.0, 2.0)
    w2 = _word("犬", "犬がいる。", 2.5, 3.5)
    env = _setup_pipeline(monkeypatch, words=[w1, w2])
    ai_cfg = replace(
        booted,
        use_known_words_db=True,
        ai_enabled=True,
        ai_provider="custom",
        ai_provider_base_urls={"custom": "http://localhost:20128/v1"},
        ai_default_model="local-model",
    )
    monkeypatch.setattr(GUIConfigManager, "load_config", classmethod(lambda cls: ai_cfg))
    ai_cand = LearningCandidate(
        kind="phrase",
        canonical_expression="sich Mühe geben",
        surface="sich Mühe geben",
        category="collocation",
        source=str(sub.resolve()),
        episode="ep01",
        cue_start=1.0,
        cue_end=2.0,
    )
    monkeypatch.setattr(
        ep_module,
        "enrich_subtitle_entries",
        lambda *_a, **_k: enrichment_pipeline.EpisodeEnrichment(candidates=[ai_cand], sentence_counts={"succeeded": 1}),
    )

    from anki_miner.models.learning_candidate import candidate_identity

    w1_id = candidate_identity("word", "猫")
    manifest = tmp_path / "accept_subset.json"
    manifest.write_text(json.dumps({"accepted_ids": [w1_id, ai_cand.candidate_id]}), encoding="utf-8")

    rc = entry.main(
        [
            "discover",
            str(sub),
            "--output-mode",
            "anki_and_export",
            "--output",
            str(export_file),
            "--accept-manifest",
            str(manifest),
        ]
    )

    assert rc == 0
    res = out()[-1]
    assert res["status"] == "success"
    assert res["cards_created"] == 2
    submitted = env.anki.create_cards_batch.call_args.args[0]
    submitted_exprs = [
        p.word.canonical_expression if isinstance(p.word, LearningCandidate) else p.word.mined_form for p in submitted
    ]
    assert submitted_exprs == ["猫", "sich Mühe geben"]

    records = {r["expression"]: r for r in json.loads(export_file.read_text(encoding="utf-8"))["records"]}
    assert records["猫"]["curation_state"] == "accepted"
    assert records["sich Mühe geben"]["curation_state"] == "accepted"
    assert records["犬"]["curation_state"] == "pending"


def test_duplicate_check_unavailable_in_export_only_vs_anki_modes(booted, monkeypatch, out, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    export_ok = tmp_path / "offline_export.json"
    export_combined = tmp_path / "offline_combined.json"
    env = _setup_pipeline(monkeypatch)
    env.anki.verify_card_target.side_effect = AnkiConnectionError("Anki offline")
    env.anki.get_existing_vocabulary.side_effect = AnkiConnectionError("Anki offline")

    # export_only continues, marks duplicate_check incomplete, exits 0
    assert entry.main(["discover", str(sub), "--output", str(export_ok)]) == 0
    res1 = out()[-1]
    assert res1["status"] == "success"
    assert res1["duplicate_check"] == {"status": "incomplete", "incomplete": True, "anki_available": False}
    records = json.loads(export_ok.read_text(encoding="utf-8"))["records"]
    assert "anki_check_incomplete" in records[0]["review_flags"]
    env.anki.create_cards_batch.assert_not_called()

    # anki_and_export writes export, reports Anki failed, terminal partial (exit 1), no blind Anki write
    assert (
        entry.main(
            [
                "discover",
                str(sub),
                "--output-mode",
                "anki_and_export",
                "--output",
                str(export_combined),
                "--accept-all",
            ]
        )
        == 1
    )
    res2 = out()[-1]
    assert res2["status"] == "partial"
    assert res2["destinations"]["export"]["status"] == "succeeded"
    assert res2["destinations"]["anki"]["status"] == "failed"
    assert res2["artifacts"] == {"export": str(export_combined.resolve())}
    env.anki.create_cards_batch.assert_not_called()

    # anki_only refuses when duplicate check turns incomplete mid-run after preflight
    env.anki.verify_card_target.side_effect = None
    assert entry.main(["discover", str(sub), "--output-mode", "anki_only", "--accept-all"]) == 1
    res3 = out()[-1]
    assert res3["status"] == "failed"
    assert res3["destinations"]["anki"]["status"] == "failed"
    env.anki.create_cards_batch.assert_not_called()


def test_combined_export_failure_with_anki_success_is_partial(booted, monkeypatch, out, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    missing_dir_export = tmp_path / "nonexistent_dir" / "out.json"
    _setup_pipeline(monkeypatch)

    rc = entry.main(
        [
            "discover",
            str(sub),
            "--output-mode",
            "anki_and_export",
            "--output",
            str(missing_dir_export),
            "--accept-all",
        ]
    )

    assert rc == 1
    res = out()[-1]
    assert res["status"] == "partial"
    assert res["destinations"]["export"]["status"] == "failed"
    assert res["destinations"]["anki"]["status"] == "succeeded"
    assert res["cards_created"] == 1
    assert res["artifacts"] == {}


def test_ai_enrichment_failure_preserves_native_discovery_and_export(booted, monkeypatch, out, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    export_file = tmp_path / "fallback.json"
    ai_cfg = replace(
        booted,
        use_known_words_db=True,
        ai_enabled=True,
        ai_provider="custom",
        ai_provider_base_urls={"custom": "http://localhost:20128/v1"},
        ai_default_model="local-model",
    )
    monkeypatch.setattr(GUIConfigManager, "load_config", classmethod(lambda cls: ai_cfg))
    _setup_pipeline(monkeypatch)
    monkeypatch.setattr(
        enrichment_pipeline,
        "enrich_sentences",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("provider crashed")),
    )

    rc = entry.main(["discover", str(sub), "--output", str(export_file)])

    assert rc == 0
    res = out()[-1]
    assert res["status"] == "success"
    assert res["ai_status"]["status"] == "failed"
    assert "ai_enrichment_failed" in res["ai_status"]["warning_codes"]
    records = json.loads(export_file.read_text(encoding="utf-8"))["records"]
    assert [r["expression"] for r in records] == ["猫"]


def test_cancellation_retains_completed_export_artifact_and_exits_130(booted, monkeypatch, out, tmp_path: Path) -> None:
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers can only be installed from the main thread")
    sub = _sub(tmp_path)
    export_file = tmp_path / "cancelled.json"
    env = _setup_pipeline(monkeypatch)

    # Cancel during Anki lookup AFTER export file was written
    def _lookup_first_export_then_cancel(pairs, *_a, **_k):
        if len(env.defs.get_definitions_batch.call_args_list) >= 2:
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
        return [f"def:{p[0]}" for p in pairs]

    env.defs.get_definitions_batch.side_effect = _lookup_first_export_then_cancel

    rc = entry.main(
        [
            "discover",
            str(sub),
            "--output-mode",
            "anki_and_export",
            "--output",
            str(export_file),
            "--accept-all",
        ]
    )

    assert rc == 130
    res = out()[-1]
    assert res["status"] == "cancelled"
    assert res["destinations"]["export"]["status"] == "succeeded"
    assert res["destinations"]["anki"]["status"] == "cancelled"
    assert res["artifacts"] == {"export": str(export_file.resolve())}
    assert export_file.exists()


def test_busy_and_setup_error_exit_codes(booted, monkeypatch, out, tmp_path: Path) -> None:
    from PyQt6.QtCore import QLockFile

    sub = _sub(tmp_path)
    export_file = tmp_path / "out.json"
    env = _setup_pipeline(monkeypatch)

    # Lock held -> busy (3)
    config_paths.ANKI_MINER_HOME.mkdir(parents=True, exist_ok=True)
    held = QLockFile(str(config_paths.ANKI_MINER_HOME / "instance.lock"))
    assert held.tryLock(0)
    try:
        assert entry.main(["discover", str(sub), "--output", str(export_file)]) == 3
    finally:
        held.unlock()
    assert out()[-1]["status"] == "busy"

    # AnkiBusyError -> busy (3)
    env.anki.verify_card_target.side_effect = AnkiBusyError("Anki syncing")
    assert entry.main(["discover", str(sub), "--output-mode", "anki_only", "--accept-all"]) == 3
    assert out()[-1]["status"] == "busy"

    # Not set up -> setup_error (4)
    monkeypatch.setattr(entry, "_settings_exist", lambda: False)
    assert entry.main(["discover", str(sub), "--output", str(export_file)]) == 4
    assert out()[-1]["status"] == "setup_error"

    # Missing named profile -> setup_error (4); invalid profile id -> usage_error (2)
    monkeypatch.setattr(entry, "_settings_exist", lambda: True)
    assert entry.main(["discover", str(sub), "--profile", "does-not-exist", "--output", str(export_file)]) == 4
    assert out()[-1]["status"] == "setup_error"
    assert entry.main(["discover", str(sub), "--profile", "../bad", "--output", str(export_file)]) == 2
    assert out()[-1]["status"] == "usage_error"


def test_accept_all_with_ai_and_native_keeps_ai_out_of_known_words_db(booted, monkeypatch, out, tmp_path: Path) -> None:
    sub = _sub(tmp_path)
    export_file = tmp_path / "all.csv"
    w1 = _word("猫", "猫がいる。", 1.0, 2.0)
    env = _setup_pipeline(monkeypatch, words=[w1])
    ai_cfg = replace(
        booted,
        use_known_words_db=True,
        ai_enabled=True,
        ai_provider="custom",
        ai_provider_base_urls={"custom": "http://localhost:20128/v1"},
        ai_default_model="local-model",
    )
    monkeypatch.setattr(GUIConfigManager, "load_config", classmethod(lambda cls: ai_cfg))
    ai_cand = LearningCandidate(
        kind="phrase",
        canonical_expression="on the house",
        surface="on the house",
        category="idiom",
        source=str(sub.resolve()),
        episode="ep01",
        cue_start=1.0,
        cue_end=2.0,
    )
    monkeypatch.setattr(
        ep_module,
        "enrich_subtitle_entries",
        lambda *_a, **_k: enrichment_pipeline.EpisodeEnrichment(candidates=[ai_cand], sentence_counts={"succeeded": 1}),
    )

    def _create_cards(payloads, *_a, **_k):
        # Simulate AnkiService settling both native and AI notes, while only native enters last_created_mined_forms.
        env.anki.last_created_note_ids = [201, 202]
        env.anki.last_created_mined_forms = ["猫"]
        env.anki.last_created_lemmas = ["猫"]
        return [201, 202]

    env.anki.create_cards_batch.side_effect = _create_cards

    extract_file = tmp_path / "extract.json"
    extract_file.write_text(json.dumps({"ai_target_cefr": "B2", "merge_incomplete_cues": False}), encoding="utf-8")

    rc = entry.main(
        [
            "discover",
            str(sub),
            "--output-mode",
            "anki_and_export",
            "--output",
            str(export_file),
            "--format",
            "csv",
            "--fields",
            "expression,kind,extraction_method",
            "--extraction-settings",
            str(extract_file),
            "--accept-all",
        ]
    )

    assert rc == 0
    res = out()[-1]
    assert res["status"] == "success"
    assert res["cards_created"] == 2
    assert res["destinations"]["anki"]["note_ids"] == [201, 202]
    assert res["destinations"]["export"]["format"] == "csv"
    assert "on the house" in export_file.read_text(encoding="utf-8-sig")

    db = KnownWordDB(booted.known_words_db_path, language=booted.language)
    known = db.get_known_words()
    assert "猫" in known
    assert "on the house" not in known


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("B2-C1", "B2-C1"),
        (" b2-c1 ", "B2-C1"),
        ("B2", "B2"),
        ("A1,B1,C2", "A1,B1,C2"),
        (" c2 , b1 , a1 ", "A1,B1,C2"),
        ("B2,C1", "B2,C1"),
    ],
)
def test_validate_target_cefr_accepts_and_normalizes_valid_values(
    booted, monkeypatch, out, tmp_path: Path, raw: str, expected: str
) -> None:
    assert discover._validate_extraction_value("ai_target_cefr", raw) == expected

    sub = _sub(tmp_path)
    export_file = tmp_path / "cefr.json"
    _setup_pipeline(monkeypatch)
    extract_file = tmp_path / "extract.json"
    extract_file.write_text(json.dumps({"ai_target_cefr": raw}), encoding="utf-8")

    parser = entry.build_parser()
    flag_args = parser.parse_args(["discover", str(sub), "--output", str(export_file), "--target-cefr", raw])
    flag_spec = discover.build_discover_spec(discover.validate_discover_inputs(flag_args), booted)
    assert flag_spec.config.ai_target_cefr == expected

    file_args = parser.parse_args(
        ["discover", str(sub), "--output", str(export_file), "--extraction-settings", str(extract_file)]
    )
    file_spec = discover.build_discover_spec(discover.validate_discover_inputs(file_args), booted)
    assert file_spec.config.ai_target_cefr == expected

    rc_flag = entry.main(["discover", str(sub), "--output", str(export_file), "--target-cefr", raw])
    assert rc_flag == 0
    assert out()[-1]["status"] == "success"

    rc_file = entry.main(
        ["discover", str(sub), "--output", str(export_file), "--extraction-settings", str(extract_file)]
    )
    assert rc_file == 0
    assert out()[-1]["status"] == "success"


@pytest.mark.parametrize(
    "bad",
    [
        "   ",
        ",",
        "A1,",
        ",A1",
        "A1,,B2",
        "A1, ,B2",
        "A1,A1",
        "B2,a1,b2",
        "A1 B2",
        "A1-B2",
        "B2-C1,A1",
        "Z9",
        "A1,Z9",
        None,
        123,
        ["A1", "B2"],
    ],
)
def test_validate_target_cefr_rejects_malformed_duplicate_and_unsupported_values(
    booted, capfd, tmp_path: Path, bad: object
) -> None:
    with pytest.raises(discover.DiscoverUsageError):
        discover._validate_extraction_value("ai_target_cefr", bad)

    sub = _sub(tmp_path)
    extract_file = tmp_path / "bad_cefr.json"
    extract_file.write_text(json.dumps({"ai_target_cefr": bad}), encoding="utf-8")
    rc = entry.main(
        ["discover", str(sub), "--output", str(tmp_path / "out.json"), "--extraction-settings", str(extract_file)]
    )
    assert rc == 2
    assert json.loads(capfd.readouterr().out.splitlines()[-1])["status"] == "usage_error"

    if isinstance(bad, str):
        rc_flag = entry.main(["discover", str(sub), "--output", str(tmp_path / "out2.json"), "--target-cefr", bad])
        assert rc_flag == 2
        assert json.loads(capfd.readouterr().out.splitlines()[-1])["status"] == "usage_error"
