from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

from anki_miner.services.reading import word_family_resource
from scripts.build_de_word_families import build_index

ROOT = Path(__file__).resolve().parents[2]


def test_bundled_word_family_path_and_override(monkeypatch, tmp_path):
    monkeypatch.setattr(word_family_resource, "ANKI_MINER_HOME", tmp_path)
    bundled = word_family_resource.german_word_family_index_path()
    assert bundled == ROOT / "anki_miner" / "resources" / "word_families" / "de-v1.json"
    assert json.loads(bundled.read_text(encoding="utf-8"))["version"] == 1

    override = tmp_path / "word_families" / "de-v1.json"
    override.parent.mkdir()
    override.write_text("invalid", encoding="utf-8")
    assert word_family_resource.german_word_family_index_path() == override


def test_index_retries_if_file_is_replaced_during_validation(monkeypatch, tmp_path):
    path = tmp_path / "de-v1.json"
    replacement = tmp_path / "replacement.json"
    path.write_text('{"version":1,"entries":[]}', encoding="utf-8")
    replacement.write_text('{"version":1,"entries":[]}', encoding="utf-8")
    real_loader = word_family_resource.load_word_family_index
    reads = []

    def load_with_change(file):
        index = real_loader(file)
        if not reads:
            replacement.replace(path)
        reads.append(index)
        return index

    monkeypatch.setattr(word_family_resource, "load_word_family_index", load_with_change)
    cached = word_family_resource.load_local_word_family_index(path)
    assert len(reads) == 2
    assert cached.index is reads[1]
    assert word_family_resource.load_local_word_family_index(path, cached) is cached
    assert len(reads) == 2


def test_builder_uses_direct_corroborated_links_and_flags_particle_senses(tmp_path):
    base = tmp_path / "DErivBase-v2.0.zip"
    with ZipFile(base, "w") as archive:
        archive.writestr(
            "derivbase/DErivBase-v2.0-families.txt",
            "gesund_A Gesundheit_Nf Ungesundheit_Nf\neinstellen_V Einstellung_Nf\nstellen_V\nschick_A schicken_V\n",
        )
        archive.writestr(
            "derivbase/DErivBase-v2.0-rulePaths.txt",
            "Gesundheit_Nf gesund_A 1 Gesundheit_Nf dAN01*> gesund_A\n"
            "gesund_A Ungesundheit_Nf 2 gesund_A dAN01> Gesundheit_Nf dNN01> Ungesundheit_Nf\n"
            "einstellen_V Einstellung_Nf 1 einstellen_V dVN01> Einstellung_Nf\n"
            "schick_A schicken_V 1 schick_A dAV01> schicken_V\n",
        )
    celex = tmp_path / "DErivCelex-v1.txt"
    celex.write_text(
        "1 gesund_A Gesundheit_N Ungesundheit_N\n2 einstellen_V Einstellung_N\n3 schick_A\n4 schicken_V\n5 über_P\n",
        encoding="utf-8",
    )
    index = {entry["lemma"]: entry for entry in build_index(base, celex)}
    assert index["Gesundheit"]["base"] == "gesund"
    assert index["Gesundheit"]["sources"] == ["derivbase_v2", "derivcelex_v1"]
    assert index["Einstellung"]["kind"] == "form_related"
    assert index["Arbeitsverhältnis"]["parts"] == ["Arbeit", "-s-", "Verhältnis"]
    assert "Ungesundheit" not in index
    assert "schicken" not in index


def test_bundled_pack_keeps_clear_work_family_separate_from_uncertain_links(monkeypatch, tmp_path):
    from anki_miner.models.word import TokenizedWord
    from anki_miner.services.reading.word_families import group_word_families, load_word_family_index

    monkeypatch.setattr(word_family_resource, "ANKI_MINER_HOME", tmp_path)
    index = load_word_family_index(word_family_resource.german_word_family_index_path())
    words = [
        ("Arbeitsverhältnis", "NOUN"),
        ("Arbeiter", "NOUN"),
        ("schick", "ADJ"),
        ("Arbeit", "NOUN"),
        ("schicken", "VERB"),
        ("arbeiten", "VERB"),
        ("Einstellung", "NOUN"),
    ]
    rows = [(i, TokenizedWord(lemma, lemma, "", "", 0, 0, 0, pos=pos)) for i, (lemma, pos) in enumerate(words)]
    grouped = group_word_families(rows, index)
    work = [r for r in grouped if r.family_label == "Arbeit"]
    assert [(words[r.row_index][0], r.kind) for r in work] == [
        ("Arbeit", "base"),
        ("Arbeiter", "relative"),
        ("arbeiten", "relative"),
        ("Arbeitsverhältnis", "compound"),
    ]
    assert work[-1].explanation == "Arbeit + -s- + Verhältnis"
    by_word = {words[r.row_index][0]: r for r in grouped}
    assert by_word["schick"].family_key is None
    assert by_word["schicken"].family_key is None
    assert by_word["Einstellung"].kind == "form_related"
