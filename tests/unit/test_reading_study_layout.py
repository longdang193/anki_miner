"""Reading keeps attested display-title layout separate from source evidence."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.languages.registry import get_profile
from anki_miner.languages.switching import switch_language
from anki_miner.models.reading import ReadingSourceRef
from anki_miner.orchestration.episode_processor import EpisodeProcessor
from anki_miner.services.enrichment import pipeline
from anki_miner.services.enrichment.schemas import EnrichmentItem, EvidenceRange, SentenceResult
from anki_miner.services.reading import markdown_source
from anki_miner.services.reading.novel_session import _decode_unit, _document_payload
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured

_TITLE = "LESEMOND - DIE NEUE LESELAMPE"
_BODY = "Helles Licht mit langer Laufzeit und endlich wieder lesen wie am Tag?"
_TARGETS = ("mit langer Laufzeit", "wie am Tag?", "DIE NEUE LESELAMPE")


def _load(tmp_path, contents):
    path = tmp_path / "reading.md"
    path.write_text(contents, encoding="utf-8")
    return markdown_source.load(
        ReadingSourceRef(kind="markdown", path=path),
        rules=get_profile("de").sentence_rules,
    )


@pytest.mark.parametrize(
    ("contents", "has_layout"),
    [
        (f"{_TITLE}\n{_BODY}", True),
        (f"{_TITLE} {_BODY}", False),  # Same text but no attested boundary.
        ("WIR WISSEN NICHT\nWas sie heute vorgelesen hat.", False),
        (f"{_TITLE}\nleuchtet auch im Garten.", False),
        ("Im Gegensatz zu alten Lampen\nkann man damit sehr lange lesen.", False),
    ],
)
def test_preserve_layout_only_for_physical_display_title(tmp_path, contents, has_layout):
    document = _load(tmp_path, contents)
    [unit] = document.units
    assert unit.text == " ".join(contents.splitlines())
    assert unit.study_body_start == (len(_TITLE) + 1 if has_layout else 0)
    assert _decode_unit(_document_payload(document)["units"][0]) == unit


def test_reading_excerpts_follow_exact_citations_not_title(tmp_path):
    document = _load(tmp_path, f"{_TITLE}\n{_BODY}\n\nWir lesen jeden Abend.")
    profile = get_profile("de")
    parser = profile.create_parser(switch_language(AnkiMinerConfig(), "de"), defer_tagger=True)
    owner = SimpleNamespace(subtitle_parser=parser)
    entries = parser.reading_entries(document.units)
    offsets = EpisodeProcessor._reading_study_body_starts(owner, document, entries)
    first, _ = entries
    assert first[2][offsets[first] :] == _BODY
    assert not EpisodeProcessor._reading_study_body_starts(
        owner,
        document,
        [(first[0], first[1], first[2].replace("NEUE", "ALTE"))],
    )
    old_doc = replace(document, units=[replace(unit, study_body_start=0) for unit in document.units])
    assert EpisodeProcessor._reading_enrichment_key(document) == EpisodeProcessor._reading_enrichment_key(old_doc)

    def saved_extraction(sentences, *_args, **_kwargs):
        (sentence,) = sentences
        assert sentence.text == first[2]
        items = []
        for target in _TARGETS:
            left = sentence.text.index(target)
            right = left + len(target) - 1
            start = next(i for i, t in enumerate(sentence.tokens) if t.start == left)
            end = next(i for i, t in enumerate(sentence.tokens) if t.end == right)
            items.append(
                EnrichmentItem(
                    target.rstrip("?"),
                    "fixed_expression",
                    (EvidenceRange(start, end, left, right, target),),
                    "definition",
                    None,
                    None,
                    None,
                    None,
                    (),
                )
            )
        extracted = SentenceResult(sentence.sentence_id, "success", tuple(items), ())
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentence.sentence_id,
                    result=extracted,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    with (
        patch.object(pipeline, "enrich_sentences", saved_extraction),
        patch.object(pipeline, "repair_phrase_study_sentences", side_effect=AssertionError("not a rewrite case")),
    ):
        result = pipeline.enrich_subtitle_entries(
            configured(tmp_path),
            source_key="layout",
            episode=document.title,
            source_language="de",
            entries=[first],
            merge_cues=False,
            reading_units=True,
            reading_study_body_starts=offsets,
            credential_backend=CredentialBackend(),
            prefer_ai_study_examples=True,
        )
    candidates = {c.canonical_expression: c for c in result.candidates}
    assert len(candidates) == 3
    for target in _TARGETS[:2]:
        body = candidates[target.rstrip("?")]
        assert body.study_sentence == _BODY
        assert body.study_sentence_source == "source_excerpt"
        assert body.source_sentence == first[2]
        assert body.occurrences[0].source_spans == body.source_spans
    title = candidates[_TARGETS[2]]
    assert title.study_sentence is None
    assert "study_example_needs_review" in title.review_flags
