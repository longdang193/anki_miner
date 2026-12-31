"""Selected-word provider work is scoped by attested evidence, not repaired text."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured


def _word(entry, surface):
    start, end, text = entry
    offset = text.index(surface)
    return TokenizedWord(
        surface,
        surface.lower(),
        "",
        text,
        start,
        end,
        end - start,
        surface_start=offset,
        surface_end=offset + len(surface),
    )


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
def test_scoped_selected_word_transport_and_cache(mode, tmp_path, monkeypatch):
    end = 0.0 if mode == "reading" else 4.0
    source = (0.0, end, "Ich habe keine Ahnung und er steht unter Druck.")
    fragment = (5.0, 5 + end, "eine eingebaute Lupe für die genaue Arbeit")
    unselected = (10.0, 10 + end, "Ein nicht ausgewählter Satz.")
    selected = [_word(source, "Ahnung"), _word(fragment, "Lupe")]
    entries = [source, fragment, unselected]
    plan = build_selected_word_plan(selected, entries, "de")
    requests = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            requests.append(record)
            sid = record["sentence_id"]
            if "study_sentence_forms" in record:
                assert record["text"] == fragment[2]
                assert "pattern_target_ranges" not in record
                result = {
                    "sentence_id": sid,
                    "items": [],
                    "study_sentence": "Es gibt eine eingebaute Lupe für die genaue Arbeit.",
                }
            else:
                assert record["text"] == source[2]
                assert record["pattern_target_ranges"] == [{"start": 3, "end": 3}]
                result = {
                    "sentence_id": sid,
                    "items": [
                        {
                            "expression": expr,
                            "category": "collocation",
                            "evidence_ranges": [{"start": first, "end": last}],
                            "meaning": "Short meaning.",
                        }
                        for expr, first, last in [("keine Ahnung", 2, 3), ("unter Druck", 7, 8)]
                    ],
                }
            return SimpleNamespace(text=json.dumps({"sentences": [result]}))

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)
    for _ in range(2):
        events = []
        result = pipeline.enrich_subtitle_entries(
            cfg,
            source_key=mode,
            episode=mode,
            source_language="de",
            entries=entries,
            merge_cues=False,
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
            prefer_ai_study_examples=True,
            progress_callback=events.append,
        )
        assert all(event.state in {"queued", "in_progress"} for event in events)
        repairs = [event for event in events if getattr(event, "stage", "") == "study_repair"]
        assert [(event.completed_sentences, event.total_sentences) for event in repairs] == [(0, 1), (1, 1)]
        assert repairs[-1].succeeded_sentences == 1
        assert [c.canonical_expression for c in result.candidates] == ["keine Ahnung"]
        assert result.candidates[0].source_sentence == source[2]
        reviewed = plan.apply(selected, result.selected_word_repairs)
        assert [word.sentence for word in reviewed] == [source[2], fragment[2]]
        assert reviewed[1].study_sentence == "Es gibt eine eingebaute Lupe für die genaue Arbeit."
        assert reviewed[1].study_sentence_source == "ai"
    assert len(requests) == 2  # Pattern and repair were both reused on the second run.
    assert ["pattern_target_ranges" in record for record in requests] == [True, False]


def test_cancelling_repair_keeps_completed_discovery(tmp_path, monkeypatch):
    source = (0.0, 4.0, "Ich habe keine Ahnung.")
    fragment = (5.0, 9.0, "eine eingebaute Lupe für die genaue Arbeit")
    plan = build_selected_word_plan(
        [_word(source, "Ahnung"), _word(fragment, "Lupe")],
        [source, fragment],
        "de",
    )
    was_cancelled = False
    stages = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            nonlocal was_cancelled
            [record] = json.loads(messages[-1]["content"])["sentences"]
            sid = record["sentence_id"]
            if "study_sentence_forms" in record:
                stages.append("repair")
                was_cancelled = True
                raise service.CancelledError()
            stages.append("discovery")
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": sid,
                                "items": [
                                    {
                                        "expression": "keine Ahnung",
                                        "category": "collocation",
                                        "evidence_ranges": [{"start": 2, "end": 3}],
                                        "meaning": "No idea.",
                                    }
                                ],
                            }
                        ]
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False)
    result = pipeline.enrich_subtitle_entries(
        cfg,
        source_key="selected-cancel",
        episode="selected",
        source_language="de",
        entries=[source, fragment],
        merge_cues=False,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
        cancelled=lambda: was_cancelled,
    )
    assert stages == ["discovery", "repair"]
    assert result.state == "cancelled"
    assert [candidate.canonical_expression for candidate in result.candidates] == ["keine Ahnung"]
    assert result.selected_word_repairs == {}


def test_repair_keeps_the_condition_but_not_adjacent_listing_fields():
    source = (
        "Viel Zubehör ob Sand oder Hausstaub, von mir bleibt nichts verschont "
        "Rückerstattung des Kaufpreises, wenn Sie unzufrieden sind Mein Preis: 20 Euro Bestellen Sie online."
    )
    entry = (1.0, 1.0, source)
    words = [_word(entry, "Kaufpreises")]
    plan = build_selected_word_plan(words, [entry], "de")
    [repair] = plan.repair_inputs
    assert not plan.pattern_examples
    assert repair.text == "Rückerstattung des Kaufpreises, wenn Sie unzufrieden sind"
    corrected = plan.apply(
        words, {repair.sentence_id: "Es gibt eine Rückerstattung des Kaufpreises, wenn Sie unzufrieden sind."}
    )
    # The scoped offer has no source determiner. Do not turn it into
    # a default existential statement by inventing the article.
    assert corrected == words
    assert plan.apply(words, {repair.sentence_id: "Es gibt eine Rückerstattung des Kaufpreises."}) == words


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
@pytest.mark.parametrize("interrupt", ["failure", "pause"])
def test_selected_checkpoint_resumes_exact_plan_without_replaying_completed_provider_units(
    mode,
    interrupt,
    tmp_path,
    monkeypatch,
):
    from anki_miner.models.curation import PostCurationHandoffContext, PostCurationHandoffDecision
    from anki_miner.orchestration.episode_processor import EpisodeProcessor

    end = 0.0 if mode == "reading" else 4.0
    sources = [
        (0.0, end, "Ich habe keine Ahnung."),
        (5.0, 5 + end, "Er steht unter Druck."),
    ]
    fragments = [
        (10.0, 10 + end, "eine eingebaute Lupe fuer genaue Arbeit"),
        (15.0, 15 + end, "ein neues Mikroskop fuer genaue Arbeit"),
    ]
    entries = [*sources, *fragments]
    terms = ("Ahnung", "Druck", "Lupe", "Mikroskop")
    words = [_word(entry, term) for entry, term in zip(entries, terms, strict=True)]
    plan = build_selected_word_plan(words, entries, "de")
    assert len(plan.pattern_examples) == len(plan.repair_inputs) == 2

    paused = False
    interruption_injected = False
    wire_texts = []
    observed = []
    presented = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            nonlocal paused, interruption_injected
            [record] = json.loads(messages[-1]["content"])["sentences"]
            text = record["text"]
            wire_texts.append(text)
            if text == fragments[-1][2] and not interruption_injected:
                interruption_injected = True
                if interrupt == "pause":
                    paused = True
                    raise service.CancelledError()
                raise service.AIError("The provider returned HTTP 401; check the credential.")
            reply = {"sentence_id": record["sentence_id"], "items": []}
            if "study_sentence_forms" in record:
                reply["study_sentence"] = "Es gibt " + text + "."
            return SimpleNamespace(text=json.dumps({"sentences": [reply]}))

    class Owner:
        supports_ai_checkpoint_resume = True

        def on_ai_enrichment_started(self, _path, _episode):
            nonlocal paused
            paused = False

        def on_ai_enrichment_finished(self, **payload):
            observed.append(payload["enrichment"])

    class Runner:
        cancelled = False

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False, ai_batch_size=1, ai_concurrency=1)

    def call(checkpoint):
        stage = {"selected_checkpoint": checkpoint, "run_id": checkpoint.run_id} if checkpoint else {}
        return pipeline.enrich_subtitle_entries(
            cfg,
            source_key=mode,
            episode=mode,
            source_language="de",
            entries=entries,
            merge_cues=False,
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
            cancelled=lambda: paused,
            **stage,
        )

    def handoff(context):
        presented.append(context)
        assert context.stage == "ai_interrupted"
        assert context.checkpointed_ai_units == 3
        assert wire_texts == [entry[2] for entry in entries]
        return PostCurationHandoffDecision(resume_ai_enrichment=True, output_selected=False)

    result = EpisodeProcessor._run_selected_ai_with_checkpoint(
        Runner(),
        call,
        owner=Owner(),
        handoff=handoff,
        context=PostCurationHandoffContext(len(words), len(words), mode, None),
    )
    assert len(presented) == 1
    assert len(observed) == 1
    assert result.selected_word_plan is plan
    assert result.run_id == observed[0].run_id
    assert result.state == "completed"
    assert result.selected_word_repairs == {
        item.sentence_id: "Es gibt " + item.text + "." for item in plan.repair_inputs
    }
    assert wire_texts == [entry[2] for entry in entries] + [fragments[-1][2]]


def test_selected_checkpoint_survives_failed_resume_preflight_and_only_reviews_when_requested():
    from anki_miner.models.curation import PostCurationHandoffContext, PostCurationHandoffDecision
    from anki_miner.orchestration.episode_processor import EpisodeProcessor

    class Runner:
        cancelled = False

    original = pipeline.EpisodeEnrichment(
        state="cancelled",
        run_id="held",
        selected_word_repairs={"repair": "Es gibt eine Lupe."},
    )
    failed = pipeline.EpisodeEnrichment(state="failed", run_id="held", warning_codes=["ai_credential_unavailable"])
    invocations = []
    observed = []
    decisions = iter(
        [
            PostCurationHandoffDecision(resume_ai_enrichment=True, output_selected=False),
            PostCurationHandoffDecision(output_selected=False),
        ]
    )

    def call(checkpoint):
        invocations.append(checkpoint)
        return original if checkpoint is None else failed

    def handoff(context):
        assert context.checkpointed_ai_units == 1
        return next(decisions)

    result = EpisodeProcessor._run_selected_ai_with_checkpoint(
        Runner(),
        call,
        owner=SimpleNamespace(
            supports_ai_checkpoint_resume=True,
            on_ai_enrichment_finished=lambda **payload: observed.append(payload["enrichment"]),
        ),
        handoff=handoff,
        context=PostCurationHandoffContext(1, 1, "book", None),
    )
    assert invocations == [None, original]
    assert [row.state for row in observed] == ["cancelled", "failed"]
    assert result.selected_word_repairs == original.selected_word_repairs
    assert result.warning_codes == ["ai_credential_unavailable"]


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
def test_quality_only_partial_run_goes_to_review_without_checkpoint(mode, tmp_path, monkeypatch):
    from anki_miner.models.curation import PostCurationHandoffContext
    from anki_miner.orchestration.episode_processor import EpisodeProcessor

    end = 0.0 if mode == "reading" else 4.0
    sources = [
        (0.0, end, "Er steht unter Druck."),
        (5.0, 5 + end, "Ich habe keine Ahnung, aber er steht unter Druck."),
    ]
    words = [_word(sources[0], "Druck"), _word(sources[1], "Ahnung")]
    plan = build_selected_word_plan(words, sources, "de")
    assert len(plan.pattern_examples) == 2
    calls = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            calls.append(record["text"])
            accepted = record["text"] == sources[0][2]
            # The second sentence cites a grounded word, but ignores the selected target.
            item = {
                "expression": "unter Druck",
                "category": "collocation",
                "meaning": "Under pressure.",
                "evidence_ranges": [{"start": 2 if accepted else 7, "end": 3 if accepted else 8}],
            }
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [{"sentence_id": record["sentence_id"], "items": [item]}],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False, ai_batch_size=1, ai_concurrency=1)

    def call(checkpoint):
        assert checkpoint is None, "validation-only partial results must not replay the provider"
        return pipeline.enrich_subtitle_entries(
            cfg,
            source_key=mode,
            episode=mode,
            source_language="de",
            entries=sources,
            merge_cues=False,
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
        )

    def handoff(_context):
        pytest.fail("validation-only partial results must not open the interruption modal")

    result = EpisodeProcessor._run_selected_ai_with_checkpoint(
        SimpleNamespace(cancelled=False),
        call,
        owner=SimpleNamespace(supports_ai_checkpoint_resume=True),
        handoff=handoff,
        context=PostCurationHandoffContext(len(words), len(words), mode, None),
    )
    assert result.state == "partial"
    assert [candidate.canonical_expression for candidate in result.candidates] == ["unter Druck"]
    assert any(diag.code == "off_target_patterns" for diag in result.diagnostics)
    assert calls.count(sources[0][2]) == 1
    assert calls.count(sources[1][2]) == 2


def test_transport_interruption_can_resume_into_quality_only_review():
    from anki_miner.models.curation import PostCurationHandoffContext, PostCurationHandoffDecision
    from anki_miner.orchestration.episode_processor import EpisodeProcessor

    interrupted = pipeline.EpisodeEnrichment(state="partial", warning_codes=["provider_error", "off_target_patterns"])
    reviewable = pipeline.EpisodeEnrichment(
        state="partial",
        warning_codes=["off_target_patterns", "invalid_response"],
        phrase_repair_counts={"no_usable_result": 1, "not_attempted": 1},
    )
    prior_runs = []
    opened = []

    def call(checkpoint):
        prior_runs.append(checkpoint)
        return interrupted if checkpoint is None else reviewable

    def handoff(context):
        opened.append(context.stage)
        assert len(opened) == 1
        return PostCurationHandoffDecision(resume_ai_enrichment=True, output_selected=False)

    result = EpisodeProcessor._run_selected_ai_with_checkpoint(
        SimpleNamespace(cancelled=False),
        call,
        owner=SimpleNamespace(supports_ai_checkpoint_resume=True),
        handoff=handoff,
        context=PostCurationHandoffContext(1, 1, "book", None),
    )
    assert result is reviewable
    assert prior_runs == [None, interrupted]
    assert opened == ["ai_interrupted"]


@pytest.mark.parametrize(("translation_enabled", "provider_failure"), [(True, False), (False, False), (True, True)])
def test_media_translates_full_verbatim_cue_not_pattern_excerpt(
    tmp_path,
    monkeypatch,
    translation_enabled,
    provider_failure,
):
    text = " ".join(
        ["Meine Freundinnen trafen sich, um zu besprechen, was sie jetzt tun sollten."] * 9
        + ["Wir machen es eben mit Feingefuehl."]
    )
    cue = (251.185, 273.985, text)
    fragment = (280.0, 283.0, "eine eingebaute Lupe fuer genaue Arbeit")
    words = [_word(cue, "Feingefuehl"), _word(fragment, "Lupe")]
    plan = build_selected_word_plan(
        words,
        [cue, fragment],
        "de",
        allow_repairs=False,
        show_source_excerpts=False,
    )
    assert [example.text for example in plan.pattern_examples] == ["Wir machen es eben mit Feingefuehl."]
    assert not plan.repair_inputs
    requests = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            payload = json.loads(messages[-1]["content"])
            requests.append(payload)
            if provider_failure:
                raise service.AIError("The provider returned HTTP 401; check the credential.")
            rows = payload["sentences"]
            if "study_sentence" in rows[0]:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "translations": [
                                {"id": row["id"], "translation": "Translation of: " + row["study_sentence"]}
                                for row in rows
                            ],
                        }
                    )
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": row["sentence_id"],
                                "items": [],
                                "sentence_translation": "Wrong-length excerpt translation.",
                            }
                            for row in rows
                        ],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False, ai_sentence_translation_enabled=translation_enabled)
    result = pipeline.enrich_subtitle_entries(
        cfg,
        source_key="media",
        episode="media",
        source_language="de",
        entries=[cue, fragment],
        merge_cues=False,
        media_verbatim=True,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    assert result.state == ("failed" if provider_failure else "completed")
    assert result.selected_word_drafts == result.selected_word_repairs == {}
    assert plan.apply(words, {}) == words
    assert not result.sentence_translations
    assert requests[0]["sentences"][0]["text"] == "Wir machen es eben mit Feingefuehl."
    assert requests[0]["sentences"][0]["request_sentence_translation"] is False
    if translation_enabled and not provider_failure:
        segments = pipeline._media_translation_parts(text, "de")
        assert len(segments) == 10
        assert {row["study_sentence"] for row in requests[1]["sentences"]} == {*segments, fragment[2]}
        assert len(requests) == 2  # Repeated identical segments were translated once.
        assert result.media_source_translations[cue] == (
            " ".join("Translation of: " + segment for segment in segments),
            "ai",
        )
    else:
        assert len(requests) == 1
        assert not result.media_source_translations


def test_reading_repair_switch_preserves_original_without_touching_pattern_scope():
    source = (0.0, 0.0, "Ich habe keine Ahnung.")
    fragment = (1.0, 1.0, "eine Lupe fuer genaue Arbeit")
    words = [_word(source, "Ahnung"), _word(fragment, "Lupe")]
    enabled = build_selected_word_plan(words, [source, fragment], "de")
    disabled = build_selected_word_plan(
        words,
        [source, fragment],
        "de",
        allow_repairs=False,
        show_source_excerpts=False,
    )
    assert enabled.pattern_examples == disabled.pattern_examples
    assert len(enabled.repair_inputs) == 1
    assert not disabled.repair_inputs
    assert not disabled.show_source_excerpts
    assert disabled.apply(words, {}) == words


@pytest.mark.parametrize("show_recommendations", [True, False])
def test_reading_discovery_uses_excerpt_only_when_recommendations_are_enabled(
    tmp_path,
    monkeypatch,
    show_recommendations,
):
    cue = (0.0, 0.0, "Heute ist Montag. Er steht unter Druck.")
    words = [_word(cue, "Druck")]
    plan = build_selected_word_plan(
        words,
        [cue],
        "de",
        allow_repairs=show_recommendations,
        show_source_excerpts=show_recommendations,
    )
    [excerpt] = plan.pattern_examples
    assert excerpt.text == "Er steht unter Druck."

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [row] = json.loads(messages[-1]["content"])["sentences"]
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": row["sentence_id"],
                                "items": [
                                    {
                                        "expression": "unter Druck",
                                        "category": "collocation",
                                        "meaning": "Under pressure.",
                                        "evidence_ranges": [{"start": 2, "end": 3}],
                                    }
                                ],
                            }
                        ],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False, ai_sentence_translation_enabled=False)
    result = pipeline.enrich_subtitle_entries(
        cfg,
        source_key="reading",
        episode="reading",
        source_language="de",
        entries=[cue],
        merge_cues=False,
        reading_units=True,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    [discovery] = result.candidates
    assert discovery.source_sentence == cue[2]
    assert discovery.study_sentence == (excerpt.text if show_recommendations else None)
    [native] = plan.apply(words, result.selected_word_repairs)
    assert native.sentence == cue[2]
    assert native.study_sentence == (excerpt.text if show_recommendations else None)


@pytest.mark.parametrize("recover", [True, False])
def test_media_translates_anchorless_source_and_never_uses_incomplete_cue(tmp_path, monkeypatch, recover):
    cue = (1.0, 7.0, "aufgenommen. Ich habe keinen Nacht mehr durchgeschlafen.")
    word = replace(_word(cue, "durchgeschlafen"), surface_start=-1, surface_end=-1)
    plan = build_selected_word_plan(
        [word],
        [cue],
        "de",
        allow_repairs=False,
        show_source_excerpts=False,
    )
    assert plan.rows[0].reason == "unverified_target"
    assert not plan.pattern_examples
    calls = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            rows = json.loads(messages[-1]["content"])["sentences"]
            calls.append([row["study_sentence"] for row in rows])
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "translations": [
                            {"id": row["id"], "translation": "EN " + row["study_sentence"]}
                            for row in rows
                            if row["study_sentence"] != "aufgenommen." or (recover and len(calls) == 2)
                        ],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False, ai_sentence_translation_enabled=True)
    result = pipeline.enrich_subtitle_entries(
        cfg,
        source_key="media",
        episode="media",
        source_language="de",
        entries=[cue],
        media_verbatim=True,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    assert calls == [["aufgenommen.", "Ich habe keinen Nacht mehr durchgeschlafen."], ["aufgenommen."]]
    assert (cue in result.media_source_translations) is recover
    assert ("translation_unavailable" in result.warning_codes) is not recover
    if recover:
        assert result.media_source_translations[cue] == (
            "EN aufgenommen. EN Ich habe keinen Nacht mehr durchgeschlafen.",
            "ai",
        )
    assert plan.apply([word], {}) == [word]


def test_media_finding_quality_warns_without_discarding_grounded_evidence():
    from anki_miner.models.learning_candidate import LearningCandidate

    text = "In dem Alter können Sie wirklich dickköpfig sein."
    entry = (1.0, 3.0, text)
    plan = build_selected_word_plan([_word(entry, "dickköpfig")], [entry], "de")
    [example] = plan.pattern_examples
    candidate = LearningCandidate(
        candidate_id="frame",
        kind="grammar",
        category="grammar_pattern",
        canonical_expression="in dem Alter können Sie ... sein",
        source_spans=((0, 7),),
        surface=text,
    )
    assert pipeline._media_finding_review_flags(candidate, example, "de") == {"target_only_in_example"}
    candidate.canonical_expression = "dickköpfig sein"
    assert pipeline._media_finding_review_flags(candidate, example, "de") == set()
    candidate.canonical_expression = "keine Nacht mehr durchschlafen"
    candidate.kind = "phrase"
    candidate.surface = "keinen Nacht mehr durchgeschlafen."
    assert pipeline._media_finding_review_flags(candidate, example, "de") == {"source_determiner_differs"}
