"""Saved Novel sessions reuse local parse checkpoints, never delivery."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from anki_miner.models import LineLemmas, NotMinedReason, TokenizedWord
from anki_miner.models.reading import ImageRef, ReadingDocument, ReadingSourceRef, ReadingUnit
from anki_miner.services.reading.novel_session import NovelSession


def test_checkpoint_survives_a_new_session_with_the_same_input(tmp_path, test_config):
    book = tmp_path / "chapter.epub"
    book.write_bytes(b"fixture")
    ref = ReadingSourceRef("epub", path=book)
    config = replace(test_config, known_words_db_path=tmp_path / "db" / "known.sqlite3")
    original = NovelSession(config, ref, {}, {"tokenizer": "fixture1"})
    doc = ReadingDocument("Chapter", "book", "Books", "Chapter")
    doc.units.append(
        ReadingUnit(
            "Example",
            0,
            "1",
            image_ref=ImageRef(book, "cover.png"),
            ruby=(("Example", "reading"),),
        )
    )
    original.save_document(doc)
    word = TokenizedWord("Example", "example", "", "Example", 0, 0, 0, line_expansion=(1, 0))
    line = LineLemmas("Example", frozenset({"example"}), 0, 0, 0, fronts=frozenset({"Example"}))
    result = ([word], [line], Counter(Example=2))
    diagnostics = ({"skipped": NotMinedReason.WORD_TYPE}, 2)
    original.save_parse(True, result, diagnostics)

    reopened = NovelSession(replace(config, ai_enabled=True), ref, {}, {"tokenizer": "fixture1"})
    assert reopened.load_document() == doc
    assert reopened.load_parse(True) == (result, diagnostics)
    assert reopened.load_parse(False) is None

    new_policy = NovelSession(config, ref, {}, {"tokenizer": "fixture2"})
    assert new_policy.load_document() == doc
    assert new_policy.load_parse(True) is None
    reopened.start_fresh()
    assert reopened.load_document() is None
    assert reopened.load_parse(True) is None


def test_distinct_parts_and_changed_bytes_cannot_reuse_old_parse(tmp_path, test_config):
    book = Path(tmp_path / "chapter.txt")
    book.write_bytes(b"chapter A")
    ref = ReadingSourceRef("txt", path=book, byte_range=(0, 4))
    config = replace(test_config, known_words_db_path=tmp_path / "db" / "known.sqlite3")
    identities = {}
    a = NovelSession(config, ref, identities, {})
    a.save_parse(False, ([], None, Counter()), ({}, 0))
    b = NovelSession(config, replace(ref, byte_range=(4, None)), identities, {})
    assert b.load_parse(False) is None
    book.write_bytes(b"chapter B")  # same file path and length
    assert a.load_parse(False) is None
    changed = NovelSession(config, ref, identities, {})
    assert changed.key != a.key
    assert changed.load_parse(False) is None
