"""Dictionary evidence, exact spans, opt-in and explicit-review contracts."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt

from anki_miner.config import AnkiMinerConfig
from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.languages._spaced.tokens import to_duck_tokens
from anki_miner.languages.de.phrase_suggestions import propose_phrases
from anki_miner.models import LineLemmas
from anki_miner.models.reading import ReadingUnit
from anki_miner.orchestration.episode_processor import EpisodeProcessor
from anki_miner.services.mining_sessions import decode_session_line, encode_session_line
from anki_miner.services.offline_phrases import OFFLINE_PHRASE_FLAG, collect_offline_phrases
from tests.unit.languages.test_spaced_tokens import fake_doc
from tests.unit.test_episode_processor_reading import _document, _make_processor

TEXT = "Wir treffen heute eine Entscheidung."
ROWS = [
    ("Wir", "PRON", "PPER", "wir", "sb", 1),
    ("treffen", "VERB", "VVFIN", "treffen", "ROOT", 1),
    ("heute", "ADV", "ADV", "heute", "mo", 1),
    ("eine", "DET", "ART", "ein", "nk", 4),
    ("Entscheidung", "NOUN", "NN", "Entscheidung", "oa", 1),
    (".", "PUNCT", "$.", "--", "punct", 1),
]
TERM = "eine Entscheidung treffen"
SHORT = "Entscheidung treffen"


def _line(text=TEXT, rows=ROWS, *, start=2.0):
    tokens = to_duck_tokens(fake_doc(text, rows), text, capture_dependencies=True, title_case_pos=frozenset({"NOUN"}))
    return LineLemmas(
        text, frozenset({"treffen", "Entscheidung"}), start, start, 0, phrase_proposals=propose_phrases(text, tokens)
    )


def _collect(lines, **kwargs):
    row_queries = MagicMock(return_value={TERM: [("<b>to make a decision</b>", "")], SHORT: [("decide", "")]})
    exists = MagicMock(side_effect=lambda keys: set(keys) & {TERM, SHORT})
    candidates = collect_offline_phrases(
        lines,
        terms_exist=exists,
        term_rows=row_queries,
        source_label="Chapter",
        episode="Book",
        unit_labels={2: "p.2"},
        **kwargs,
    )
    return candidates, exists, row_queries


def test_dependency_and_fuller_attested_expression():
    line = _line()
    candidates, exists, row_queries = _collect([line, replace(line, start_time=3, end_time=3)])
    assert exists.call_count == row_queries.call_count == 1
    assert row_queries.call_args.args[0] == [SHORT, TERM]
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.canonical_expression == TERM and candidate.definition == "to make a decision"
    assert candidate.extraction_method == "native" and candidate.curation_state == "pending"
    assert candidate.review_flags == {OFFLINE_PHRASE_FLAG}
    assert candidate.source_spans == ((1, 1), (3, 3), (4, 4))
    assert [TEXT[a:b] for a, b in dict(line.phrase_proposals)[TERM]] == ["treffen", "eine", "Entscheidung"]
    assert candidate.surface == "treffen … eine Entscheidung"
    assert len(candidate.occurrences) == 2 and candidate.cue_start is None
    assert candidate.source == "Chapter @ p.2"


def test_unrelated_dependency_is_not_a_proposal():
    # The same words are present but the object is connected to another verb.
    rows = list(ROWS)
    rows[4] = (*rows[4][:-2], "sb", 4)
    line = _line(rows=rows)
    assert TERM not in dict(line.phrase_proposals)
    assert not _collect([line])[0]


def test_no_dictionary_attestation_no_suggestions():
    line = _line()
    rows = MagicMock(return_value={TERM: [("not actually an exact term", "")]})
    result = collect_offline_phrases(
        [line], terms_exist=lambda keys: set(), term_rows=rows, source_label="book", episode="book"
    )
    assert result == []
    rows.assert_not_called()


def test_session_roundtrip_and_old_session():
    line = _line()
    raw = encode_session_line(line)
    assert decode_session_line(raw) == line
    raw.pop("phrase_proposals")
    assert decode_session_line(raw).phrase_proposals == ()


def test_native_phrase_starts_unchecked_and_requires_explicit_review(qtbot):
    candidate = _collect([_line()])[0][0]
    dlg = WordCurationDialog([], candidates=[candidate])
    qtbot.addWidget(dlg)
    assert dlg.table.item(0, 0).checkState() == Qt.CheckState.Unchecked
    assert dlg.get_selected_words() == []
    assert EpisodeProcessor._accept_pending_candidates([candidate]) == []
    dlg.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    selected = dlg.get_selected_words()
    assert len(selected) == 1 and selected[0].curation_state == "accepted"
    assert selected[0].source_spans == candidate.source_spans


@pytest.mark.parametrize("enabled,select", [(False, False), (True, False), (True, True)])
def test_reading_phrase_only_export(test_config, tmp_path, enabled, select):
    path = tmp_path / "phrases.json"
    cfg = replace(
        test_config,
        language="de",
        german_offline_phrase_suggestions=enabled,
        output_mode="export_only",
        rich_export_format="json",
        rich_export_path=path,
    )
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], [_line()], Counter())
    definitions = MagicMock()
    definitions.offline_terms_exist.side_effect = lambda keys: set(keys) & {TERM, SHORT}
    definitions.offline_term_rows.return_value = {TERM: [("to make a decision", "")], SHORT: [("decide", "")]}
    proc = _make_processor(cfg, subtitle_parser=parser, definition_service=definitions)
    seen = []

    def curate(words, *, candidates=()):
        seen.extend(candidates)
        return [replace(candidate, curation_state="accepted") for candidate in candidates] if select else []

    curate.curates_learning_candidates = True
    result = proc.process_reading(_document([ReadingUnit(TEXT, 2, "p.2")], kind="book"), curation_callback=curate)
    assert result.cards_created == 0
    assert len(seen) == int(enabled)
    assert result.exported_count == int(enabled and select)
    if enabled and select:
        assert TERM in path.read_text()
    else:
        assert not path.exists()
    proc.anki_service.create_cards_batch.assert_not_called()
    if not enabled:
        definitions.offline_terms_exist.assert_not_called()


def test_real_model_uses_existing_dependency_output(monkeypatch, tmp_path):
    pytest.importorskip("de_dep_news_trf")
    from anki_miner.languages import tagger_provider
    from anki_miner.languages.de.tokenizer import build_tagger
    from anki_miner.languages.registry import get_profile
    from anki_miner.languages.switching import switch_language

    tagger = build_tagger()
    monkeypatch.setitem(tagger_provider._TAGGERS, "de", tagger)
    cases = {
        TEXT: TERM,
        "Ich freue mich auf den Urlaub.": "sich auf etwas freuen",
        "Wir nehmen Hilfe in Anspruch.": "in Anspruch nehmen",
        "Er ist heute im Einsatz.": "im Einsatz sein",
        "Sie gibt sich große Mühe.": "sich Mühe geben",
        "Er nimmt die Gefahr ernst.": "ernst nehmen",
    }
    assert all(not hasattr(t.feature, "dependency") for t in tagger(TEXT))
    # The model is called exactly once per sentence. The phrase matcher takes
    # only already-produced tokens.
    for text, expression in cases.items():
        proposals = dict(propose_phrases(text, tagger(text, capture_dependencies=True)))
        assert expression in proposals
        assert all(text[start:end] for start, end in proposals[expression])

    config = replace(switch_language(AnkiMinerConfig(), "de"), german_offline_phrase_suggestions=True)
    parser = get_profile("de").create_parser(config, term_lookup=lambda terms: set(terms) & {TERM})
    words, lines, _ = parser.parse_text_units([ReadingUnit(TEXT, 0, "p.1")], True)
    assert words and lines and TERM in dict(lines[0].phrase_proposals)
    srt = tmp_path / "source.srt"
    srt.write_text(f"1\n00:00:02,000 --> 00:00:04,000\n{TEXT}\n")
    _, video_lines = parser.parse_subtitle_file_with_index(srt)
    assert video_lines and TERM in dict(video_lines[0].phrase_proposals)
    assert video_lines[0].start_time == 2 and video_lines[0].end_time == 4
    disabled = get_profile("de").create_parser(
        replace(config, german_offline_phrase_suggestions=False), term_lookup=lambda terms: set(terms) & {TERM}
    )
    disabled_words, disabled_lines, _ = disabled.parse_text_units([ReadingUnit(TEXT, 0, "p.1")], True)
    assert disabled_words == words and disabled_lines and not disabled_lines[0].phrase_proposals


def test_video_phrase_only_export(test_config, mock_services, tmp_path):
    from anki_miner.models.curation import PostCurationHandoffDecision
    from anki_miner.presenters import NullPresenter
    from tests.conftest import build_processor

    config = replace(test_config, language="de", german_offline_phrase_suggestions=True)
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    line = replace(_line(), end_time=4.0, duration=2.0)
    parser = mock_services["subtitle_parser"]
    parser.parse_subtitle_file.return_value = []
    parser.parse_subtitle_file_with_index.return_value = ([], [line])
    parser.parse_raw_entries.return_value = [(2, 4, TEXT)]
    mock_services["definition_service"].offline_terms_exist.side_effect = lambda keys: set(keys) & {TERM}
    mock_services["definition_service"].offline_term_rows.return_value = {TERM: [("to make a decision", "")]}
    video, subtitle = tmp_path / "episode.mkv", tmp_path / "episode.srt"
    video.touch()
    subtitle.touch()
    export = tmp_path / "phrases.json"

    class Review:
        curates_learning_candidates = True

        def __call__(self, words, *, candidates=()):
            assert not words and len(candidates) == 1
            return [replace(candidates[0], curation_state="accepted")]

        def post_curation_handoff_callback(self, context):
            assert context.native_selected_count == 1 and context.native_total_count == 1
            return PostCurationHandoffDecision("export_only", "json", export)

    review = Review()
    result = processor.process_episode(video, subtitle, curation_callback=review.__call__)
    assert result.exported_count == 1 and result.cards_created == 0
    assert TERM in export.read_text()
    assert result.learning_candidates[0].source_spans == ((1, 1), (3, 3), (4, 4))
    assert result.learning_candidates[0].source == str(subtitle)
    mock_services["anki_service"].create_cards_batch.assert_not_called()


def test_headless_never_looks_up_or_cards_phrases(test_config):
    cfg = replace(test_config, language="de", german_offline_phrase_suggestions=True)
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], [_line()], Counter())
    definitions = MagicMock()
    proc = _make_processor(cfg, subtitle_parser=parser, definition_service=definitions)
    result = proc.process_reading(_document([ReadingUnit(TEXT, 2, "p.2")], kind="book"))
    assert not result.learning_candidates and result.cards_created == 0
    definitions.offline_terms_exist.assert_not_called()
    proc.anki_service.create_cards_batch.assert_not_called()


def test_explicit_phrase_selection_delivers_card(test_config):
    cfg = replace(test_config, language="de", german_offline_phrase_suggestions=True, output_mode="anki_only")
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], [_line()], Counter())
    definitions = MagicMock()
    definitions.offline_terms_exist.side_effect = lambda keys: set(keys) & {TERM}
    definitions.offline_term_rows.return_value = {TERM: [("to make a decision", "")]}
    proc = _make_processor(cfg, subtitle_parser=parser, definition_service=definitions)

    def curate(words, *, candidates=()):
        return [replace(candidate, curation_state="accepted") for candidate in candidates]

    curate.curates_learning_candidates = True
    result = proc.process_reading(_document([ReadingUnit(TEXT, 2, "p.2")], kind="book"), curation_callback=curate)
    assert result.cards_created == 1
    (payload,) = proc.anki_service.last_card_data
    assert payload.word.canonical_expression == TERM
    assert payload.word.source_sentence == TEXT
    assert payload.word.source_spans == ((1, 1), (3, 3), (4, 4))


def test_queue_review_memo_does_not_substitute_offline_selection_for_ai_review():
    from anki_miner.gui.workers._queue_worker_base import _MemoizedCuration

    offline = _collect([_line()])[0][0]
    ai = replace(offline, review_flags=set(), extraction_method="ai", canonical_expression="AI expression")
    callback = MagicMock(side_effect=lambda words, *, candidates=(): list(candidates))
    memo = _MemoizedCuration(callback)
    assert memo([], candidates=[offline]) == [offline]
    assert memo([], candidates=[ai]) == [ai]
    assert memo([], candidates=[offline]) == [offline]
    assert callback.call_count == 2


def test_prepositional_phrase_keeps_attested_article():
    text = "Er bringt es auf den Punkt."
    rows = [
        ("Er", "PRON", "PPER", "er", "sb", 1),
        ("bringt", "VERB", "VVFIN", "bringen", "ROOT", 1),
        ("es", "PRON", "PPER", "es", "oa", 1),
        ("auf", "ADP", "APPR", "auf", "cvc", 1),
        ("den", "DET", "ART", "der", "nk", 5),
        ("Punkt", "NOUN", "NN", "Punkt", "nk", 3),
        (".", "PUNCT", "$.", "--", "punct", 1),
    ]
    proposals = dict(_line(text, rows).phrase_proposals)
    assert [text[a:b] for a, b in proposals["auf den Punkt bringen"]] == ["bringt", "auf", "den", "Punkt"]


def test_real_local_index_requires_headword_not_reading(tmp_path):
    from anki_miner.languages.registry import get_profile
    from anki_miner.services.dictionary import storage
    from anki_miner.services.dictionary.storage import DictRow

    database = tmp_path / "index.sqlite"
    keys = get_profile("de").dict_keys
    storage.create_index(database)
    storage.bulk_insert(
        database,
        [
            DictRow(term=TERM, reading="", content="<li>make a decision</li>", tags="", score=0, sequence=None),
            DictRow(
                term="other word", reading=SHORT, content="<li>incorrect match</li>", tags="", score=0, sequence=None
            ),
        ],
        keys=keys,
    )
    conn = storage.open_dictionary(database)
    try:
        candidates = collect_offline_phrases(
            [_line()],
            terms_exist=lambda keys_to_check: storage.terms_exist(conn, keys_to_check, keys=keys),
            term_rows=lambda keys_to_check: storage.term_rows(conn, keys_to_check, keys=keys),
            source_label="Book",
            episode="Chapter",
        )
    finally:
        conn.close()
    assert [candidate.canonical_expression for candidate in candidates] == [TERM]
    assert candidates[0].definition == "make a decision"


@pytest.mark.parametrize("scope", ["all", "with_unknown", None])
def test_video_ai_review_cannot_overwrite_selected_offline_phrase(
    test_config, mock_services, tmp_path, monkeypatch, scope
):
    from anki_miner.models.curation import PostCurationHandoffDecision
    from anki_miner.models.learning_candidate import LearningCandidate
    from anki_miner.orchestration import episode_processor as ep_mod
    from anki_miner.presenters import NullPresenter
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
    from tests.conftest import build_processor

    config = replace(test_config, language="de", german_offline_phrase_suggestions=True, ai_enabled=True)
    proc = build_processor(config=config, **mock_services, presenter=NullPresenter())
    line = replace(_line(), end_time=4.0, duration=2.0)
    parser = mock_services["subtitle_parser"]
    parser.parse_subtitle_file.return_value = []
    parser.parse_subtitle_file_with_index.return_value = ([], [line])
    parser.parse_raw_entries.return_value = [(2, 4, TEXT)]
    mock_services["definition_service"].offline_terms_exist.side_effect = lambda keys: set(keys) & {TERM}
    mock_services["definition_service"].offline_term_rows.return_value = {TERM: [("offline meaning", "")]}
    video, subtitle = tmp_path / "episode.mkv", tmp_path / "episode.srt"
    video.touch()
    subtitle.touch()
    out = tmp_path / "phrases.json"
    duplicate = LearningCandidate(
        "phrase", TERM, TERM, "collocation", definition="AI duplicate", extraction_method="ai"
    )
    other = LearningCandidate(
        "phrase",
        "heute treffen",
        "treffen heute",
        "collocation",
        definition="another expression",
        extraction_method="ai",
        source_sentence=TEXT,
    )
    provider = MagicMock(
        return_value=EpisodeEnrichment(
            candidates=[duplicate, other], sentence_counts={"succeeded": 1}, state="completed"
        )
    )
    monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", provider)
    reviews = []

    def curate(words, *, candidates=()):
        reviews.append([c.canonical_expression for c in candidates])
        return [replace(c, curation_state="accepted") for c in candidates]

    curate.curates_learning_candidates = True

    def handoff(context):
        if context.stage == "post_native":
            assert context.native_selected_count == 1
            assert context.native_word_selected_count == 0
            assert context.offline_phrase_selected_count == 1
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False, ai_sentence_scope=scope)
        assert context.native_selected_count == 1 and context.ai_selected_count == int(scope == "all")
        return PostCurationHandoffDecision("export_only", "json", out)

    result = proc.process_episode(video, subtitle, curation_callback=curate, handoff_callback=handoff)
    if scope == "all":
        provider.assert_called_once()
        assert reviews == [[TERM], ["heute treffen"]]
        assert result.exported_count == 2
        assert [c.definition for c in result.learning_candidates] == ["offline meaning", "another expression"]
        assert "AI duplicate" not in out.read_text()
    else:
        provider.assert_not_called()
        assert reviews == [[TERM]]
        assert result.exported_count == 1
        assert [c.definition for c in result.learning_candidates] == ["offline meaning"]


def test_phrase_only_dialog_does_not_default_to_broad_ai(qtbot):
    from anki_miner.gui.widgets.dialogs.post_curation_handoff_dialog import PostCurationHandoffDialog
    from anki_miner.models.curation import PostCurationHandoffContext

    context = PostCurationHandoffContext(
        native_selected_count=1,
        native_total_count=1,
        episode_name="Book",
        subtitle_file=None,
        ai_eligible_sentences=2,
        ai_selected_word_sentences=0,
        ai_unit_limit=300,
        offline_phrase_selected_count=1,
    )
    config = AnkiMinerConfig(ai_enabled=True, ai_default_model="test-model")
    dialog = PostCurationHandoffDialog(context, config)
    qtbot.addWidget(dialog)
    assert context.native_word_selected_count == 0
    assert not dialog.selected_words_scope_radio.isEnabled()
    assert not dialog.all_sentences_scope_radio.isChecked()
    assert not dialog.start_ai_button.isEnabled()
    assert "Offline phrases" in dialog.ai_description_label.text()
    assert dialog.continue_without_ai_button.text() == "Continue without AI"
    dialog.all_sentences_scope_radio.click()
    assert dialog.start_ai_button.isEnabled()
    dialog.start_ai_button.click()
    assert dialog.decision().run_ai_enrichment
    assert dialog.decision().ai_sentence_scope == "all"


def test_mixed_dialog_keeps_selected_word_scope(qtbot):
    from anki_miner.gui.widgets.dialogs.post_curation_handoff_dialog import PostCurationHandoffDialog
    from anki_miner.models.curation import PostCurationHandoffContext

    context = PostCurationHandoffContext(
        native_selected_count=2,
        native_total_count=3,
        episode_name="Book",
        subtitle_file=None,
        ai_eligible_sentences=3,
        ai_selected_word_sentences=1,
        ai_unit_limit=300,
        offline_phrase_selected_count=1,
    )
    dialog = PostCurationHandoffDialog(context, AnkiMinerConfig(ai_enabled=True, ai_default_model="test-model"))
    qtbot.addWidget(dialog)
    assert context.native_word_selected_count == 1
    assert dialog.selected_words_scope_radio.isChecked()
    assert dialog.start_ai_button.isEnabled()
    assert "Offline phrase suggestions stay in the output" in dialog.ai_description_label.text()
    assert "1 of 3" in dialog.ai_status_label.text()


@pytest.mark.parametrize("scope", [None, "with_unknown", "all"])
def test_phrase_only_reading_separates_output_from_ai_scope(scope, test_config, tmp_path, monkeypatch):
    from anki_miner.models.curation import PostCurationHandoffDecision
    from anki_miner.orchestration import episode_processor as ep_mod
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    cfg = replace(test_config, language="de", german_offline_phrase_suggestions=True, ai_enabled=True)
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], [_line()], Counter())
    entries = [(2.0, 2.0, TEXT), (3.0, 3.0, "Das ist ein anderes Beispiel.")]
    parser.reading_entries.return_value = entries
    definitions = MagicMock()
    definitions.offline_terms_exist.side_effect = lambda keys: set(keys) & {TERM}
    definitions.offline_term_rows.return_value = {TERM: [("offline meaning", "")]}
    proc = _make_processor(cfg, subtitle_parser=parser, definition_service=definitions)
    provider = MagicMock(return_value=EpisodeEnrichment(candidates=[], sentence_counts={"succeeded": 2}))
    monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", provider)
    preflight = MagicMock()
    monkeypatch.setattr(proc, "_preflight_card_target", preflight)
    out = tmp_path / "phrases.json"
    stages = []

    def curate(words, *, candidates=()):
        return [replace(candidate, curation_state="accepted") for candidate in candidates]

    curate.curates_learning_candidates = True

    def handoff(context):
        stages.append(context.stage)
        assert context.native_selected_count == 1
        assert context.offline_phrase_selected_count == 1
        assert context.native_word_selected_count == 0
        assert context.ai_selected_word_sentences == 0
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False, ai_sentence_scope=scope)
        return PostCurationHandoffDecision("export_only", "json", out)

    result = proc.process_reading(
        _document([ReadingUnit(TEXT, 2, "p.2"), ReadingUnit(entries[1][2], 3, "p.3")], kind="book"),
        curation_callback=curate,
        handoff_callback=handoff,
    )
    assert stages == ["post_native", "output"]
    assert result.exported_count == 1 and result.cards_created == 0
    assert TERM in out.read_text()
    assert "reading_ai_scope_unavailable" not in result.ai_warning_codes
    if scope == "all":
        provider.assert_called_once()
        assert provider.call_args.kwargs["entries"] == entries
        preflight.assert_called_once()
    else:
        provider.assert_not_called()
        preflight.assert_not_called()


def test_mixed_reading_scope_only_sends_selected_word_example(test_config, tmp_path, monkeypatch):
    from anki_miner.models import TokenizedWord
    from anki_miner.models.curation import PostCurationHandoffDecision
    from anki_miner.orchestration import episode_processor as ep_mod
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    cfg = replace(test_config, language="de", german_offline_phrase_suggestions=True, ai_enabled=True)
    parser = MagicMock()
    example = "Wir fahren nach Berlin."
    word = TokenizedWord("fahren", "fahren", "", example, 3.0, 3.0, 0.0, pos="VERB", surface_start=4, surface_end=10)
    parser.parse_text_units.return_value = (
        [word],
        [_line(), LineLemmas(example, frozenset({"fahren"}), 3, 3, 0)],
        Counter({"fahren": 1}),
    )
    entries = [(2.0, 2.0, TEXT), (3.0, 3.0, example)]
    parser.reading_entries.return_value = entries
    definitions = MagicMock()
    definitions.offline_terms_exist.side_effect = lambda keys: set(keys) & {TERM}
    definitions.offline_term_rows.return_value = {TERM: [("offline meaning", "")]}
    proc = _make_processor(cfg, subtitle_parser=parser, definition_service=definitions)
    monkeypatch.setattr(proc, "_phase2_filter", lambda *_args, **_kwargs: [word])
    provider = MagicMock(return_value=EpisodeEnrichment(candidates=[], sentence_counts={"succeeded": 1}))
    monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", provider)
    out = tmp_path / "phrases.json"

    def curate(words, *, candidates=()):
        return [*words, *(replace(candidate, curation_state="accepted") for candidate in candidates)]

    curate.curates_learning_candidates = True

    def handoff(context):
        assert context.native_selected_count == 2
        assert context.offline_phrase_selected_count == 1
        assert context.native_word_selected_count == 1
        assert context.ai_selected_word_sentences == 1
        if context.stage == "post_native":
            return PostCurationHandoffDecision(
                run_ai_enrichment=True, output_selected=False, ai_sentence_scope="with_unknown"
            )
        return PostCurationHandoffDecision("export_only", "json", out)

    result = proc.process_reading(
        _document([ReadingUnit(TEXT, 2, "p.2"), ReadingUnit(example, 3, "p.3")], kind="book"),
        curation_callback=curate,
        handoff_callback=handoff,
    )
    provider.assert_called_once()
    assert provider.call_args.kwargs["entries"] == [entries[1]]
    assert result.exported_count == 2
    assert TERM in out.read_text()
