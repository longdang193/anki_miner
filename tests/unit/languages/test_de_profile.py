"""The German profile: data, wiring, sentence rules, known-word fold, catalogue and registration."""

from __future__ import annotations

import sys
import tomllib
from importlib.machinery import EXTENSION_SUFFIXES, PathFinder
from importlib.metadata import EntryPoints
from pathlib import Path
from types import SimpleNamespace

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.config.config import _LANGUAGE_CODES
from anki_miner.languages import AVAILABLE_LANGUAGES
from anki_miner.languages._spaced import availability as spaced_availability
from anki_miner.languages._spaced.fields import NOUN_GENDER_FIELD, NOUN_PLURAL_FIELD, POS_FIELD
from anki_miner.languages._spaced.form_of import FormOfLemmaPass, OrderedPasses
from anki_miner.languages._spaced.grammar_hook import GrammarTagHook
from anki_miner.languages._spaced.keys import CasefoldDictKeys
from anki_miner.languages._spaced.morphology import LatinLookupStrategy, SeparableVerbPass, SpacedMinedForm
from anki_miner.languages._spaced.render import PosHook
from anki_miner.languages._spaced.script import LATIN_SUBTITLE_REGEX, LatinScript
from anki_miner.languages.de import availability
from anki_miner.languages.de.catalog import DE_CATALOG
from anki_miner.languages.de.morphology import DE_ABBREVIATIONS, DE_EXCLUDED_SUBTYPES
from anki_miner.languages.registry import get_profile
from anki_miner.languages.switching import switch_language
from anki_miner.services.reading.sentence_splitter import split_sentences

ROOT = Path(__file__).resolve().parents[3]


def test_registration_and_the_extra():
    assert "de" in AVAILABLE_LANGUAGES and _LANGUAGE_CODES == AVAILABLE_LANGUAGES
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert extras["de"] == [
        "spacy>=3.8,<3.8.15",
        "spacy-curated-transformers==0.2.2",
        "torch==2.2.2; python_version < '3.13' and sys_platform == 'darwin' and platform_machine == 'x86_64'",
        "torch==2.4.1; python_version < '3.13' and (sys_platform != 'darwin' or platform_machine != 'x86_64')",
        "torch==2.6.0; python_version >= '3.13' and (sys_platform != 'darwin' or platform_machine != 'x86_64')",
    ]
    assert "anki-miner[de]" in extras["languages"]


def test_the_profile_is_built_from_the_shared_substrate():
    profile = get_profile("de")
    assert (profile.code, profile.display_name, profile.english_name) == ("de", "Deutsch", "German")
    assert isinstance(profile.mined_form, SpacedMinedForm) and isinstance(profile.lookup, LatinLookupStrategy)
    assert isinstance(profile.script, LatinScript) and isinstance(profile.dict_keys, CasefoldDictKeys)
    assert profile.reading is None and profile.sentence_annotator is None
    assert profile.import_encodings == ("utf-8-sig", "cp1252")
    assert profile.audio_track_codes == frozenset({"ger", "deu", "de", "german"})
    assert profile.asr_language == "de" and profile.wiktionary_code == ""
    assert profile.captions.primary == "de" and profile.captions.codes == ("de", "de-AT", "de-CH")
    assert profile.captions.orig_codes == ("de-orig",) and profile.captions.audio_pattern == "^de(-|$)"
    assert profile.capabilities == frozenset(
        {"pos_tag", "noun_gender", "noun_plural", "lemmatised_frequency", "manga_ocr", "video_ocr"}
    )
    assert profile.extra_card_fields == (POS_FIELD, NOUN_GENDER_FIELD, NOUN_PLURAL_FIELD)
    assert [type(hook) for hook in profile.render_hooks] == [PosHook, GrammarTagHook]
    assert profile.render_hooks[1].field_names() == ("noun_gender", "noun_plural")
    assert profile.smoke_sentence == "Er sieht sich den Film an."
    assert profile.unavailable_reason is availability.german_missing_reason
    assert profile.pos_defaults.excluded_subtypes == DE_EXCLUDED_SUBTYPES


def test_audio_speaks_the_front_through_google():
    audio = get_profile("de").audio
    assert (audio.gtts_lang, audio.cache_stem_prefix, audio.sentence_cache_stem_prefix) == (
        "de",
        "googletts_de",
        "sentencetts_de",
    )
    assert [entry.kind for entry in audio.default_chain] == ["wikimedia", "googletts"]
    assert audio.speakable is not None and audio.speakable("Hund", "") == "Hund"


def test_scoped_defaults_turn_on_the_latin_sdh_filter():
    config = switch_language(AnkiMinerConfig(), "de")
    assert config.language == "de"
    assert config.allowed_pos == ("ADJ", "ADV", "NOUN", "VERB") and config.excluded_subtypes == DE_EXCLUDED_SUBTYPES
    assert config.use_subtitle_regex_filter is True and config.subtitle_regex_filter == LATIN_SUBTITLE_REGEX
    assert {config.anki_fields[key] for key in ("pos", "noun_gender", "noun_plural")} == {""}
    assert config.downloader_subtitle_langs == "de"


def test_deck_fronts_fold_onto_the_mined_lemma():
    fold = get_profile("de").dedup_fold
    assert fold is not None
    assert fold("der Hund") == fold("Hund") == "hund"
    assert fold("sich freuen") == fold("freuen") == "freuen"
    assert fold("Straße") == fold("STRASSE") == fold("die Strasse") == "strasse"
    assert fold(fold("das Haus")) == fold("das Haus")


def test_abbreviations_and_german_quotes_in_the_sentence_splitter():
    rules = get_profile("de").sentence_rules
    assert rules.abbreviations == DE_ABBREVIATIONS
    assert split_sentences("Wir treffen uns z.B. am Bahnhof. Dann gehen wir.", rules=rules) == [
        "Wir treffen uns z.B. am Bahnhof.",
        "Dann gehen wir.",
    ]
    assert len(split_sentences("Obst, z. B. Äpfel, ist gesund. Er isst gern.", rules=rules)) == 2
    assert len(split_sentences("Ich mache das so. Dann gehen wir.", rules=rules)) == 2
    assert len(split_sentences("Das ist Max. Er ist nett.", rules=rules)) == 2
    paragraph = (
        "„Das ist gut“, sagte er. Dann ging er nach Hause. Es regnete. "
        "Sie blieb (wie immer) zu Hause. »Komm her!«, rief sie. Er kam."
    )
    assert len(split_sentences(paragraph, rules=rules)) == 6


def test_the_lookup_ladder_offers_the_particle_less_verb():
    assert get_profile("de").lookup.candidates("ansehen", "ansehen", None) == [("sehen", 0)]
    assert get_profile("de").lookup.candidates("sah", "", None) == []


def test_the_parser_carries_the_form_of_repair_then_the_separable_verb_pass():
    profile = get_profile("de")
    parser = profile.create_parser(switch_language(AnkiMinerConfig(), "de"), defer_tagger=True)
    assert isinstance(parser._token_post_pass, OrderedPasses)
    repair, join = parser._token_post_pass._passes
    assert isinstance(repair, FormOfLemmaPass) and isinstance(join, SeparableVerbPass)
    assert parser.normalize is profile.normalize and parser._compound_matcher is None


def test_the_catalogue_ships_the_bilingual_wiktionary_and_a_lemmatised_frequency_list():
    by_id = {spec.id: spec for spec in DE_CATALOG}
    assert set(by_id) == {"wty-de-en", "opensubtitles-de"}
    dictionary, frequency = by_id["wty-de-en"], by_id["opensubtitles-de"]
    assert dictionary.kind == "dict"
    assert (
        dictionary.url
        == "https://huggingface.co/datasets/daxida/wty-release/resolve/main/latest/dict/de/en/wty-de-en.zip"
    )
    assert frequency.kind == "freq" and frequency.lemmatise is True
    assert (
        frequency.url == "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/de/de_50k.txt"
    )
    assert all("CC BY-SA 4.0" in spec.license_note for spec in DE_CATALOG)
    assert get_profile("de").catalog == DE_CATALOG


def test_readiness_reports_the_incompatible_dev_environment(monkeypatch):
    monkeypatch.setattr(availability, "_spacy_missing_reason", lambda: None)
    monkeypatch.setattr(availability, "sys", SimpleNamespace(version_info=(3, 13, 5)))
    monkeypatch.setattr(availability, "module_importable", lambda name: name != "torch")
    reason = availability.german_missing_reason()
    assert reason is not None and "transformer runtime" in reason and "Python 3.12" in reason


def test_readiness_does_not_confuse_factory_metadata_with_an_importable_module(monkeypatch):
    monkeypatch.setattr(availability, "_spacy_missing_reason", lambda: None)
    monkeypatch.setattr(availability, "module_importable", lambda _name: True)
    monkeypatch.setattr(availability, "_native_modules_available", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(availability, "sys", SimpleNamespace(version_info=(3, 12, 13), frozen=True))
    monkeypatch.setattr(
        availability,
        "distribution",
        lambda _name: SimpleNamespace(entry_points=EntryPoints(())),
    )
    reason = availability.german_missing_reason()
    assert reason is not None and "Settings" in reason


def _fake_runtime(root, monkeypatch, *, suffix, spacy_root=None, model=True):
    """Filesystem-only shape of a runtime; importing any package is an error."""
    spacy_root = spacy_root or root
    packages = (
        root / "torch",
        spacy_root / "spacy",
        spacy_root / "spacy/tokens",
        root / "curated_tokenizers",
        root / "curated_transformers",
        root / "spacy_curated_transformers",
    )
    if model:
        packages = (*packages, root / "de_dep_news_trf")
    for package in packages:
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text(
            "raise AssertionError('readiness must not import packages')", encoding="utf-8"
        )
    (root / "torch/_C").mkdir()  # PyTorch's real _C stub directory is not the native module.
    (root / "torch/_C/__init__.pyi").touch()
    for extension in (
        root / "torch/_C",
        spacy_root / "spacy/tokens/doc",
        root / "curated_tokenizers/_bbpe",
        root / "curated_tokenizers/_spp",
        root / "curated_tokenizers/_wordpiece",
    ):
        extension.with_name(extension.name + suffix).touch()
    metadata = root / "spacy_curated_transformers-0.3.0.dist-info"
    metadata.mkdir()
    (metadata / "entry_points.txt").write_text(
        "[spacy_factories]\ncurated_transformer = spacy_curated_transformers:factory\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(root))

    # Ignore any real spaCy/Torch modules earlier unrelated tests may already
    # have imported. The filesystem lookup still runs through CPython.
    def locate(name):
        return PathFinder.find_spec(name, [str(root), str(spacy_root)])

    monkeypatch.setattr(availability, "find_spec", locate)
    monkeypatch.setattr(spaced_availability, "find_spec", locate)


def test_readiness_rejects_foreign_native_modules_despite_discoverable_metadata(tmp_path, monkeypatch):
    foreign = ".cp999-win_amd64.pyd" if sys.platform == "win32" else ".cpython-999-x86_64-linux-gnu.so"
    _fake_runtime(tmp_path, monkeypatch, suffix=foreign)
    monkeypatch.setattr(availability, "sys", SimpleNamespace(version_info=(3, 13, 5)))
    assert availability._has_transformer_factory()
    assert all(availability.module_importable(name) for name in availability._TRANSFORMER_MODULES)

    reason = availability.german_missing_reason()

    assert reason is not None and "Python 3.12" in reason


@pytest.mark.parametrize("model", [False, True])
def test_readiness_accepts_a_compatible_pip_runtime_on_python_313(tmp_path, monkeypatch, model):
    _fake_runtime(tmp_path, monkeypatch, suffix=EXTENSION_SUFFIXES[0], model=model)
    monkeypatch.setattr(availability, "sys", SimpleNamespace(version_info=(3, 13, 5)))
    if not model:
        monkeypatch.setattr(availability, "_spacy_missing_reason", lambda: "German mining needs de_dep_news_trf.")

    reason = availability.german_missing_reason()

    assert reason == (None if model else "German mining needs de_dep_news_trf.")


@pytest.mark.parametrize("minor", [12, 13])
@pytest.mark.parametrize("frozen", [False, True])
def test_readiness_honors_the_managed_pack_abi_even_with_untagged_extensions(tmp_path, monkeypatch, minor, frozen):
    runtime = tmp_path / "language_packs" / "_spacy_transformer"
    spacy = tmp_path / "language_packs" / "_spacy"
    _fake_runtime(runtime, monkeypatch, spacy_root=spacy, suffix=EXTENSION_SUFFIXES[-1])
    monkeypatch.setattr(availability, "sys", SimpleNamespace(version_info=(3, minor, 0), frozen=frozen))

    reason = availability.german_missing_reason()

    if minor == 12:
        assert reason is None
    else:
        assert reason is not None and ("Settings" if frozen else "Python 3.12") in reason


def test_clean_313_does_not_hide_interpreter_guidance_behind_missing_spacy(monkeypatch):
    monkeypatch.setattr(availability, "_spacy_missing_reason", lambda: "German mining needs spaCy.")
    monkeypatch.setattr(availability, "sys", SimpleNamespace(version_info=(3, 13, 5)))
    monkeypatch.setattr(availability, "module_importable", lambda _name: False)

    reason = availability.german_missing_reason()

    assert reason is not None and "Python 3.12" in reason and "installed Anki Miner" in reason
