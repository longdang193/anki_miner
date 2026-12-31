from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest

from anki_miner.languages.switching import switch_language
from anki_miner.languages.token import LanguageToken
from anki_miner.models.word import TokenizedWord
from anki_miner.orchestration import episode_processor
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from anki_miner.services.reading.example_sentence import usable_source_sentence_span
from anki_miner.services.word_timing import SentenceTiming
from tests.unit.test_enrichment_pipeline import configured


def _word(entry, target):
    a, b, text = entry
    offset = text.index(target)
    return TokenizedWord(
        target,
        target.lower(),
        "",
        text,
        a,
        b,
        b - a,
        surface_start=offset,
        surface_end=offset + len(target),
    )


def _tagged_english_example(text):
    tags = {
        "The": ("DET", "DT"),
        "the": ("DET", "DT"),
        "team": ("NOUN", "NN"),
        "meets": ("VERB", "VBZ"),
        "meetings": ("NOUN", "NNS"),
        "in": ("ADP", "IN"),
        "Paris": ("PROPN", "NNP"),
        "When": ("SCONJ", "WRB"),
        ".": ("PUNCT", "."),
    }
    words = text.replace(".", " .").split()
    return [LanguageToken(word, *tags[word], lemma=word.casefold()) for word in words]


def test_confirmed_list_line_keeps_only_exact_complete_body_and_original():
    entry = (1.0, 1.0, "Inhaltsangabe\n- Wir verkaufen Papier.\n- Neue Stifte!")
    words = [_word(entry, "Papier"), _word(entry, "Stifte")]
    plan = build_selected_word_plan(words, [entry], "de")
    assert [row.state for row in plan.rows] == ["source", "repair"]
    [ready] = plan.pattern_examples
    assert ready.text == "Wir verkaufen Papier."
    assert ready.source == entry
    assert ready.word_indices == (0,)
    [repair] = plan.repair_inputs
    assert repair.text == "Neue Stifte!"
    projected = plan.apply(words, {})
    assert projected[0] == replace(words[0], study_sentence=ready.text, study_sentence_source="source_excerpt")
    assert projected[1] == words[1]


def test_nominal_comma_list_is_not_a_source_sentence_but_prose_with_comma_is():
    nominal = (1.0, 1.0, "Zimmer verfügbar, zentrale Lage, günstige Preise!")
    sentence = (2.0, 2.0, "Wir vermieten zentral gelegene Zimmer, und Sie können sie morgen besichtigen!")
    plan = build_selected_word_plan([_word(nominal, "Zimmer"), _word(sentence, "Zimmer")], [nominal, sentence], "de")
    assert [row.state for row in plan.rows] == ["repair", "source"]
    assert plan.rows[0].reason == "unusable_source"
    [ready] = plan.pattern_examples
    assert ready.source == sentence and ready.text == sentence[2]
    assert plan.repair_inputs[0].text == nominal[2]


@pytest.mark.parametrize("start,end", [(2.1, 4.0), (50.0, 54.0)])
def test_positive_timed_turn_may_omit_punctuation_but_unverified_or_incomplete_cues_may_not(start, end):
    cue = (start, end, "Wir verkaufen Papier")
    fragment = (start + 5, end + 5, "Wir morgen im Zimmer")
    timed = replace(_word(cue, "Papier"), sentence_audio_window=(start + 0.1, end - 0.1))
    timed_fragment = replace(_word(fragment, "Zimmer"), sentence_audio_window=(start + 5.1, end + 4.9))
    words = [timed, _word(cue, "Papier"), timed_fragment]
    plan = build_selected_word_plan(words, [cue, fragment], "de")
    assert [row.state for row in plan.rows] == ["repair", "repair", "repair"]
    assert not plan.pattern_examples  # A word clip alone is not full-cue evidence.
    assert plan.apply(words, {}) == words
    # GUI planning may receive already verified cues before the individual
    # selected words carry any media window. This must not change cue bounds.
    unprepared = [_word(cue, "Papier"), _word(fragment, "Zimmer")]
    sidecar_plan = build_selected_word_plan(unprepared, [cue, fragment], "de", timed_examples={cue, fragment})
    assert [row.state for row in sidecar_plan.rows] == ["source", "repair"]
    assert sidecar_plan.pattern_examples[0].text == cue[2]
    assert sidecar_plan.apply(unprepared, {}) == unprepared


def test_short_source_excerpt_can_be_retained_from_large_bounded_scan():
    text = "Hier stehen die Beispiele. " * 250 + "Wir bearbeiten das Papier schon heute!"
    assert len(text) > 4000
    entry = (0.0, 0.0, text)
    [only] = build_selected_word_plan([_word(entry, "Papier")], [entry], "de").pattern_examples
    assert only.text == "Wir bearbeiten das Papier schon heute!"
    assert only.source == entry


def test_explicit_paragraph_edges_allow_local_scan_but_not_truncated_clause():
    complete = "Wir bearbeiten das Papier schon heute!"
    hedged_prefix = "Hier wird nichts zugesagt, es sei denn, "
    separated = "x" * 20_000 + "\n\n" + complete + "\n\n" + "x" * 20_000
    glued = "x" * 20_000 + " " + hedged_prefix + complete
    for text, expected in [(separated, complete), (glued, None)]:
        offset = text.index("Papier")
        bounds = usable_source_sentence_span(text, offset, offset + len("Papier"), "de")
        assert (text[bounds[0] : bounds[1]] if bounds is not None else None) == expected
        entry = (1.0, 1.0, text)
        plan = build_selected_word_plan([_word(entry, "Papier")], [entry], "de")
        if expected is None:
            assert plan.rows[0].reason == "source_scope_too_large"
            assert not plan.repair_inputs and not plan.pattern_examples
        else:
            assert plan.pattern_examples[0].text == expected


@pytest.mark.parametrize("full_cue", [True, False])
@pytest.mark.parametrize(
    ("language", "text", "target"),
    [
        ("de", "Wir verkaufen Papier", "Papier"),
        ("en", "John is in Paris", "Paris"),
        ("en", "The team meets in Paris", "Paris"),
    ],
)
def test_media_enrichment_uses_only_exact_complete_sidecar_boundaries(
    full_cue,
    language,
    text,
    target,
    tmp_path,
    monkeypatch,
):
    cue = (2.1, 4.0, text)
    word = _word(cue, target)
    processor = SimpleNamespace(
        config=replace(switch_language(configured(tmp_path), language), merge_incomplete_cues=False),
        subtitle_parser=SimpleNamespace(
            parse_raw_entries_with_source=lambda *_: [cue],
            tagger=_tagged_english_example if text.startswith("The team ") else None,
        ),
        cancelled=False,
        anki_service=None,
        _effective_output_mode=lambda *_: "export_only",
    )
    processor._run_selected_ai_with_checkpoint = MethodType(
        episode_processor.EpisodeProcessor._run_selected_ai_with_checkpoint,
        processor,
    )
    ctx = SimpleNamespace(episode_name="source", ai_warning_codes=[])
    observed = []

    def enrich(_cfg, **kwargs):
        plan = kwargs["selected_word_plan"]
        observed.append(plan)
        return EpisodeEnrichment(selected_word_plan=plan)

    monkeypatch.setattr(episode_processor, "enrich_subtitle_entries", enrich)
    timing = SentenceTiming(
        cue[2],
        (2.2, 3.9),
        0,
        0 if full_cue else 2,
        len(cue[2]),
    )
    outcome, _ = episode_processor.EpisodeProcessor._enrich_episode_sentences(
        processor,
        ctx,
        tmp_path / "source.srt",
        None,
        [word],
        None,
        0.0,
        sentence_scope="with_unknown",
        selected_workflow=True,
        load_sentence_audio=lambda: {cue: (timing,)},
    )
    [plan] = observed
    assert outcome is not None
    assert outcome.state == "completed"
    # Media enrichment is verbatim-only. A partially verified timing must
    # preserve the original cue and must not trigger a study repair or pattern.
    assert plan.rows[0].state == ("source" if full_cue else "preserved")
    if full_cue:
        assert plan.pattern_examples[0].text == text
    else:
        assert not plan.pattern_examples
        assert plan.rows[0].reason == "unusable_source"
    assert not plan.repair_inputs
    assert word.sentence_audio_window is None  # Planning does not retime media.


def test_verified_timing_does_not_promote_a_turn_cut_after_a_preposition():
    cue = (2.1, 4.0, "Wir haben morgen in")
    plan = build_selected_word_plan([_word(cue, "morgen")], [cue], "de", timed_examples={cue})
    assert plan.rows[0].state == "repair"
    assert not plan.pattern_examples


@pytest.mark.parametrize(
    ("body", "target", "complete"),
    [
        ("John is in Paris.", "Paris", True),
        ("Mary Jane was ready.", "ready", True),
        ("\u00c9milie was ready.", "ready", True),
        ("John is 42.", "John", True),
        ("John in Paris.", "Paris", False),
        ("When John is in Paris.", "Paris", False),
        ("John is in.", "John", False),
        ("John has a.", "John", False),
        ("John May at the office.", "office", False),
    ],
)
@pytest.mark.parametrize("shape", ["list", "timed"])
def test_name_like_subject_still_requires_an_independent_clause(body, target, complete, shape):
    text = "- " + body if shape == "list" else body.removesuffix(".")
    entry = (1.0, 3.0, text)
    word = _word(entry, target)
    plan = build_selected_word_plan(
        [word],
        [entry],
        "en",
        timed_examples={entry} if shape == "timed" else (),
    )
    if complete:
        [example] = plan.pattern_examples
        assert example.text == (body if shape == "list" else text)
        assert not plan.repair_inputs
        [reviewed] = plan.apply([word], {})
        assert reviewed.sentence == text and reviewed.sentence_audio_window is None
    else:
        assert not plan.pattern_examples
        assert plan.rows[0].state == "repair"


@pytest.mark.parametrize("shape", ["list", "timed"])
@pytest.mark.parametrize(
    ("body", "complete"),
    [
        ("The team meets in Paris.", True),
        ("The team meetings in Paris.", False),
        ("When the team meets in Paris.", False),
        ("The team meets in.", False),
    ],
)
def test_lexical_predicate_requires_tagged_finite_clause(shape, body, complete):
    text = "- " + body if shape == "list" else body.removesuffix(".")
    entry = (1.0, 3.0, text)
    words = [_word(entry, "team"), _word(entry, body.split()[0])]
    seen = []

    def tagger(example):
        seen.append(example)
        return _tagged_english_example(example)

    plan = build_selected_word_plan(
        words,
        [entry],
        "en",
        timed_examples={entry} if shape == "timed" else (),
        english_tagger=tagger,
    )
    if complete:
        [example] = plan.pattern_examples
        assert example.text == (body if shape == "list" else text)
        assert example.word_indices == (0, 1)
        assert not plan.repair_inputs
        assert seen == [example.text]  # No repeated model calls for multiple selected words.
        assert [word.sentence for word in plan.apply(words, {})] == [text, text]
    else:
        assert not plan.pattern_examples
        assert [row.state for row in plan.rows] == ["repair", "repair"]


def test_lexical_predicate_fails_closed_when_tagger_is_unavailable():
    entry = (1.0, 3.0, "The team meets in Paris")
    word = _word(entry, "Paris")

    def unavailable(_text):
        raise RuntimeError("English tagging unavailable")

    for tagger in (None, unavailable):
        plan = build_selected_word_plan([word], [entry], "en", timed_examples={entry}, english_tagger=tagger)
        assert not plan.pattern_examples
        assert plan.rows[0].state == "repair"
