"""Exhausted study repairs keep a draft without replacing source evidence."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from anki_miner.models import CardPayload, MediaData, TokenizedWord
from anki_miner.models.learning_candidate import STUDY_NEEDS_REVIEW_FLAG, from_tokenized_word
from anki_miner.services.anki_note_builder import build_note
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.cache import EnrichmentCache
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured

_FRAGMENT = "preiswerte Kleinwagen, geräumige Kleinbusse, luxuriöse Cabrios"
_DRAFT = "Wir bieten preiswerte Kleinwagen an."
_FINAL = "Wir vermieten preiswerte Kleinwagen."
_SAFE_FRAGMENT = "eine eingebaute Lupe für die genaue Arbeit"
_SAFE = "Es gibt eine eingebaute Lupe für die genaue Arbeit."


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
@pytest.mark.parametrize("final", [_FINAL, None, "Schauen Sie unser Angebot an.", "<b>Kleinwagen</b>."])
def test_first_repair_is_visible_and_later_runs_keep_latest_readable_draft(tmp_path, monkeypatch, final, mode):
    seen = []
    duration = 0.0 if mode == "reading" else 1.0
    first = (0.0, duration, _FRAGMENT)
    second = (2.0, 2.0 + duration, _SAFE_FRAGMENT)
    third = (4.0, 4.0 + duration, "In dieser Werkstatt lernen wir viel.")
    entries = [first, second, third]
    selected = []
    for (start, end, text), surface in zip(entries, ("Kleinwagen", "Lupe", "Werkstatt"), strict=True):
        offset = text.index(surface)
        selected.append(
            TokenizedWord(
                surface,
                surface,
                "",
                text,
                start,
                end,
                end - start,
                surface_start=offset,
                surface_end=offset + len(surface),
            )
        )
    plan = build_selected_word_plan(selected, entries, "de")
    assert len(plan.pattern_examples) == 1
    assert len(plan.repair_inputs) == 2

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            records = json.loads(messages[-1]["content"])["sentences"]
            response = []
            for item in records:
                text = item["text"]
                seen.append(text)
                answer = {"sentence_id": item["sentence_id"], "items": []}
                if "study_sentence_forms" in item:
                    assert text in {_FRAGMENT, _SAFE_FRAGMENT}
                    answer["study_sentence"] = (
                        _SAFE if text == _SAFE_FRAGMENT else _DRAFT if seen.count(text) == 1 else final
                    )
                else:
                    assert text == third[2]
                response.append(answer)
            return SimpleNamespace(text=json.dumps({"sentences": response}))

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)
    for index in range(3):
        events = []
        result = pipeline.enrich_subtitle_entries(
            cfg,
            source_key="selected",
            episode="selected",
            source_language="de",
            entries=entries,
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
            progress_callback=events.append,
        )
        repairs = [event for event in events if event.stage == "study_repair"]
        assert repairs[0].completed_sentences == 0
        assert repairs[-1].total_sentences == 2
        # A readable draft is not verified; exhausted work is not reported as processed.
        assert repairs[-1].succeeded_sentences == 1
        assert repairs[-1].completed_sentences == (2 if index < 2 else 1)
        assert result.state == "completed"
        assert len(result.sentences) == 1 and result.sentences[0].result.state == "success"
        words = plan.apply(selected, result.selected_word_repairs, review_drafts=result.selected_word_drafts)
        draft, confirmed, unaffected = words
        assert confirmed.study_sentence == _SAFE and not confirmed.study_sentence_needs_review
        assert unaffected == selected[2]
        assert draft.sentence == _FRAGMENT
        assert draft.study_sentence == (_FINAL if index > 0 and final == _FINAL else _DRAFT)
        assert draft.study_sentence_needs_review
        assert STUDY_NEEDS_REVIEW_FLAG in from_tokenized_word(draft).review_flags
    assert seen.count(_FRAGMENT) == 2
    assert seen.count(_SAFE_FRAGMENT) == seen.count(third[2]) == 1


def test_review_draft_cache_is_fenced_and_keeps_prior_draft_on_empty_reply(tmp_path):
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    key = "study"
    assert cache.claim_phrase_study_attempts([key], owner_id="first", lease_seconds=60) == {key}
    cache.finish_phrase_study_attempts([key], owner_id="first", valid={}, observed={}, drafts={key: _DRAFT})
    assert cache.get_phrase_study_drafts([key]) == {key: _DRAFT}
    assert cache.claim_phrase_study_attempts([key], owner_id="second", lease_seconds=60) == {key}
    cache.finish_phrase_study_attempts([key], owner_id="first", valid={}, observed={}, drafts={key: _FINAL})
    assert cache.get_phrase_study_drafts([key]) == {key: _DRAFT}
    cache.finish_phrase_study_attempts([key], owner_id="second", valid={}, observed={}, drafts={})
    assert cache.get_phrase_study_drafts([key]) == {key: _DRAFT}
    assert not cache.get_study_sentences([key])


def test_draft_is_visible_marked_and_original_is_selectable(qtbot):
    from anki_miner.config import AnkiMinerConfig
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview, WordCurationDialog

    word = TokenizedWord(
        "Kleinwagen",
        "Kleinwagen",
        "",
        _FRAGMENT,
        0.0,
        0.0,
        0.0,
        study_sentence=_DRAFT,
        study_sentence_source="ai",
        study_sentence_needs_review=True,
    )
    dialog = WordCurationDialog([word], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    dialog.table.setCurrentCell(0, 1)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert dialog.chosen_sentence_label.text() == _DRAFT
    assert "Needs review" in dialog.study_review_label.text()
    assert dialog.get_selected_words() == [word]
    media = MediaData()
    for item in (word, from_tokenized_word(word)):
        note = build_note(CardPayload(word=item, media=media, definition="Test"), AnkiMinerConfig(), set()).note
        assert "anki_miner::study_example_needs_review" in note["tags"]

    dialog.prefer_study_examples_checkbox.setChecked(False)
    [original] = dialog.get_selected_words()
    assert original.study_sentence is None and not original.study_sentence_needs_review
    assert dialog.chosen_sentence_label.text() == _FRAGMENT


def test_old_verified_repair_reused_without_provider(tmp_path, monkeypatch):
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)
    entry = (0.0, 0.0, _SAFE_FRAGMENT)
    offset = _SAFE_FRAGMENT.index("Lupe")
    word = TokenizedWord(
        "Lupe", "Lupe", "", _SAFE_FRAGMENT, 0.0, 0.0, 0.0, surface_start=offset, surface_end=offset + 4
    )
    plan = build_selected_word_plan([word], [entry], "de")
    [sentence] = plan.repair_inputs
    connection = service.ConnectionData("custom", "http://localhost:20128/v1", "combo-normal", "")
    options = service.EnrichmentRunOptions(
        connection=connection, source_language="de", target_cefr="B2", explanation_language="en"
    )
    key = service._study_sentence_cache_key(
        sentence,
        options,
        service.normalize_base_url(connection.provider, connection.base_url),
        version="selected-word-repair/v2",
    )
    cache = EnrichmentCache(tmp_path / "enrichment_cache.sqlite3")
    cache.put_study_sentences({key: _SAFE})

    def unexpected_client(**_kwargs):
        raise AssertionError("verified cache hit must not request another repair")

    monkeypatch.setattr(service, "AIClient", unexpected_client)
    result = pipeline.enrich_subtitle_entries(
        cfg,
        source_key="selected",
        episode="selected",
        source_language="de",
        entries=[entry],
        reading_units=True,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    assert result.selected_word_repairs == {sentence.sentence_id: _SAFE}
    assert not result.selected_word_drafts


def test_new_readable_draft_wins_if_cache_write_fails(tmp_path, monkeypatch):
    from anki_miner.services.enrichment.cache import EnrichmentCacheError

    cfg = replace(configured(tmp_path), ai_cache_enabled=True)
    entry = (0.0, 0.0, _FRAGMENT)
    offset = _FRAGMENT.index("Kleinwagen")
    word = TokenizedWord(
        "Kleinwagen",
        "Kleinwagen",
        "",
        _FRAGMENT,
        0.0,
        0.0,
        0.0,
        surface_start=offset,
        surface_end=offset + len("Kleinwagen"),
    )
    plan = build_selected_word_plan([word], [entry], "de")
    [sentence] = plan.repair_inputs
    connection = service.ConnectionData("custom", "http://localhost:20128/v1", "combo-normal", "")
    options = service.EnrichmentRunOptions(
        connection=connection, source_language="de", target_cefr="B2", explanation_language="en"
    )
    endpoint = service.normalize_base_url(connection.provider, connection.base_url)
    key = service._study_sentence_cache_key(sentence, options, endpoint, version=service._SELECTED_REPAIR_VERSION)
    cache = EnrichmentCache(tmp_path / "enrichment_cache.sqlite3")
    assert cache.claim_phrase_study_attempts([key], owner_id="previous", lease_seconds=60) == {key}
    cache.finish_phrase_study_attempts([key], owner_id="previous", valid={}, observed={}, drafts={key: _DRAFT})
    assert cache.get_phrase_study_drafts([key]) == {key: _DRAFT}

    def unavailable(*_args, **_kwargs):
        raise EnrichmentCacheError("could not write")

    monkeypatch.setattr(EnrichmentCache, "finish_phrase_study_attempts", unavailable)
    monkeypatch.setattr(service, "_request_study_only", lambda *_args, **_kwargs: {sentence.sentence_id: _FINAL})
    result = pipeline.enrich_subtitle_entries(
        cfg,
        source_key="selected",
        episode="selected",
        source_language="de",
        entries=[entry],
        reading_units=True,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    assert cache.get_phrase_study_drafts([key]) == {key: _DRAFT}  # Read still succeeds.
    assert result.selected_word_drafts == {sentence.sentence_id: _FINAL}
    [reviewed] = plan.apply([word], result.selected_word_repairs, review_drafts=result.selected_word_drafts)
    assert reviewed.sentence == _FRAGMENT
    assert reviewed.study_sentence == _FINAL and reviewed.study_sentence_needs_review


@pytest.mark.parametrize("old_draft", [None, _DRAFT])
@pytest.mark.parametrize("reply", [None, _FINAL])
def test_selected_repair_prompt_reopens_old_budget_and_keeps_old_draft(tmp_path, monkeypatch, old_draft, reply):
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    options = service.EnrichmentRunOptions(
        connection=service.ConnectionData("custom", "http://localhost:20128/v1", "test", ""),
        source_language="de",
        target_cefr="B2",
        explanation_language="en",
    )
    sentence = service.SentenceInput("selected", _FRAGMENT, (), study_sentence_forms=("Kleinwagen",))
    endpoint = service.normalize_base_url(options.connection.provider, options.connection.base_url)
    old_key = service._study_sentence_cache_key(sentence, options, endpoint, version="selected-word-repair/v3")
    for owner in ("one", "two"):
        assert cache.claim_phrase_study_attempts([old_key], owner_id=owner, lease_seconds=60) == {old_key}
        cache.finish_phrase_study_attempts(
            [old_key],
            owner_id=owner,
            valid={},
            observed={},
            drafts={old_key: old_draft} if old_draft else {},
        )
    assert not cache.claim_phrase_study_attempts([old_key], owner_id="exhausted", lease_seconds=60)
    sent = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            prompt = messages[0]["content"]
            assert "closest readable draft" in prompt
            assert "Omit the field for ambiguous or incomplete context" not in prompt
            assert "Keep all original words in order" not in prompt
            [record] = json.loads(messages[-1]["content"])["sentences"]
            assert record["text"] == _FRAGMENT
            assert record["study_sentence_forms"] == ["Kleinwagen"]
            sent.append(record["sentence_id"])
            return SimpleNamespace(
                text=json.dumps(
                    {"sentences": [{"sentence_id": record["sentence_id"], "items": [], "study_sentence": reply}]}
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    drafts = {}
    verified = service.repair_phrase_study_sentences(
        [sentence],
        options,
        cache,
        cancelled=lambda: False,
        selected_words=True,
        review_drafts=drafts,
    )
    assert sent == ["selected"]
    assert verified == {}
    assert drafts == ({"selected": reply or old_draft} if reply or old_draft else {})


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
@pytest.mark.parametrize(
    "enabled,response", [(False, None), (True, None), (True, "You can find top brands here at low prices.")]
)
def test_selected_review_draft_translation_uses_exact_suggestion(tmp_path, monkeypatch, mode, enabled, response):
    source = "Top Marken zu günstigen Preisen"
    draft = "Hier gibt es Top Marken zu günstigen Preisen."
    end = 0.0 if mode == "reading" else 1.0
    entry = (0.0, end, source)
    word = TokenizedWord("Marken", "Marke", "", source, 0.0, end, end, surface_start=4, surface_end=10)
    plan = build_selected_word_plan([word], [entry], "de")
    assert len(plan.repair_inputs) == 1 and not plan.pattern_examples
    calls = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            payload = json.loads(messages[-1]["content"])
            [record] = payload["sentences"]
            if "translation_language" in payload:
                calls.append("translation")
                assert record["study_sentence"] == draft
                assert "text" not in record
                rows = [{"id": record["id"], "translation": response}] if response else []
                return SimpleNamespace(text=json.dumps({"translations": rows}))
            calls.append("repair")
            assert record["text"] == source
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": record["sentence_id"],
                                "items": [],
                                "study_sentence": draft,
                            }
                        ]
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path, ai_sentence_translation_enabled=enabled), ai_cache_enabled=True)
    for index in range(2):
        events = []
        result = pipeline.enrich_subtitle_entries(
            cfg,
            source_key="selected",
            episode="selected",
            source_language="de",
            entries=[entry],
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
            progress_callback=events.append,
        )
        assert getattr(result, "selected_study_translations", {}) == ({draft: response} if response else {})
        assert ("study_translation_unavailable" in result.warning_codes) is (enabled and response is None)
        translation_events = [event for event in events if event.stage == "study_translation"]
        if enabled and (index == 0 or response is None):
            assert [event.completed_sentences for event in translation_events] == [0, 1]
            assert translation_events[-1].succeeded_sentences == bool(response)
        else:
            assert not translation_events
        [resolved] = plan.apply(
            [word],
            result.selected_word_repairs,
            review_drafts=result.selected_word_drafts,
            study_translations=result.selected_study_translations,
        )
        assert resolved.sentence == source and resolved.study_sentence == draft and resolved.study_sentence_needs_review
        assert resolved.study_translation_for(draft) == (response or "")
        assert not result.sentences  # The draft is never input to pattern discovery.
    assert calls.count("repair") == 2
    assert calls.count("translation") == (0 if not enabled else 2 if response is None else 1)


def test_native_draft_translation_follows_choice_and_roundtrips(qtbot):
    from anki_miner.config import AnkiMinerConfig
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
        TRANSLATION_COLUMN,
        EnrichmentReview,
        WordCurationDialog,
    )
    from anki_miner.services.mining_sessions import decode_session_word, encode_session_word

    draft_text = "We offer affordable small cars."
    original_text = "Affordable small cars, spacious minibuses, luxury convertibles."
    word = TokenizedWord(
        "Kleinwagen",
        "Kleinwagen",
        "",
        _FRAGMENT,
        0.0,
        0.0,
        0.0,
        study_sentence=_DRAFT,
        study_sentence_source="ai",
        study_sentence_needs_review=True,
        study_translation_pair=(_DRAFT, draft_text),
    )
    restored = decode_session_word(json.loads(json.dumps(encode_session_word(word))))
    assert restored == word
    dialog = WordCurationDialog([restored], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    assert not dialog.table.isColumnHidden(TRANSLATION_COLUMN)
    assert dialog.table.item(0, TRANSLATION_COLUMN).toolTip() == draft_text
    assert from_tokenized_word(restored).study_translation == draft_text
    dialog.prefer_study_examples_checkbox.setChecked(False)
    assert dialog.table.item(0, TRANSLATION_COLUMN).toolTip() == ""
    [original] = dialog.get_selected_words()
    assert original.study_translation_pair is None

    cfg = AnkiMinerConfig(
        anki_fields={
            "word": "Word",
            "sentence": "Sentence",
            "definition": "Meaning",
            "sentence_translation": "Translation",
        }
    )
    with_source = replace(restored, sentence_translation=original_text)
    fields = build_note(CardPayload(word=with_source, media=MediaData(), definition="Test"), cfg, set()).note["fields"]
    assert fields["Translation"] == draft_text
    assert original_text in fields["Meaning"]
    edited = replace(with_source, study_sentence=_FINAL, study_sentence_source="manual")
    fields = build_note(CardPayload(word=edited, media=MediaData(), definition="Test"), cfg, set()).note["fields"]
    assert fields.get("Translation", "") == ""


@pytest.mark.parametrize("changed", [False, True])
def test_resume_reuses_only_exact_draft_translations_without_cache(tmp_path, monkeypatch, changed):
    entry = (0.0, 0.0, _FRAGMENT)
    offset = _FRAGMENT.index("Kleinwagen")
    word = TokenizedWord(
        "Kleinwagen",
        "Kleinwagen",
        "",
        _FRAGMENT,
        0.0,
        0.0,
        0.0,
        surface_start=offset,
        surface_end=offset + len("Kleinwagen"),
    )
    plan = build_selected_word_plan([word], [entry], "de")
    [sentence] = plan.repair_inputs
    checkpoint = pipeline.EpisodeEnrichment(
        selected_word_plan=plan,
        selected_word_drafts={sentence.sentence_id: _DRAFT},
        selected_study_translations={_DRAFT: "Prior exact translation."},
    )
    next_draft = _FINAL if changed else _DRAFT
    sent = []

    def repair(_inputs, *, review_drafts, **_kwargs):
        review_drafts[sentence.sentence_id] = next_draft
        return {}

    def translate(texts, **_kwargs):
        sent.extend(texts)
        return {_FINAL: "New exact translation."}

    monkeypatch.setattr(pipeline, "repair_phrase_study_sentences", repair)
    monkeypatch.setattr(pipeline, "translate_study_examples", translate)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_sentence_translation_enabled=True),
        source_key="selected",
        episode="selected",
        source_language="de",
        entries=[entry],
        reading_units=True,
        selected_word_plan=plan,
        selected_checkpoint=checkpoint,
        credential_backend=CredentialBackend(),
    )
    assert sent == ([_FINAL] if changed else [])
    assert result.selected_study_translations == (
        {_FINAL: "New exact translation."} if changed else {_DRAFT: "Prior exact translation."}
    )
