# German word-family index, version 1

`de-v1.json` is a transformed language resource, not application code. The
DErivBase/DErivCELEX-derived index is distributed under
[Creative Commons Attribution-ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/).

The [University of Stuttgart source page](https://www.ims.uni-stuttgart.de/en/research/resources/lexica/derivbase/)
provides both inputs and identifies their license as CC BY-SA 3.0:

- **DErivBase 2.0**: Britta Zeller, Jan Šnajder, and Sebastian Padó,
  [DErivBase: Inducing and Evaluating a Derivational Morphology Resource for German](https://aclanthology.org/P13-1118/);
  Britta Zeller, Sebastian Padó, and Jan Šnajder,
  [Towards Semantic Validation of a Derivational Lexicon](https://aclanthology.org/C14-1163/).
- **DErivCELEX v1**: Elnaz Shafaei Bajestan, Diego Frassinelli, Gabriella Lapesa,
  and Sebastian Padó, *DErivCELEX: Development and Evaluation of a German
  Derivational Morphology Lexicon based on CELEX*, DeriMo 2017.

The builder extracts only one-step directed paths that remain in the same
DErivBase semantic cluster and share one unambiguous DErivCELEX family. Verb
compounds and particle-dependent links are labeled form-related, not asserted
as the same meaning in an example sentence. The data are reformatted for local
lookup and do not contain source sentences or dictionary definitions.

A small set of factual links and compound spellings was entered manually,
cross-checking the dictionary descriptions for
[Arbeit](https://de.wiktionary.org/wiki/Arbeit),
[Arbeiter](https://en.wiktionary.org/wiki/Arbeiter),
[stapelbar](https://de.wiktionary.org/wiki/stapelbar), and the word pages for
[Arbeitsamt](https://de.wiktionary.org/wiki/Arbeitsamt),
[Arbeitskraft](https://de.wiktionary.org/wiki/Arbeitskraft),
[Arbeitsplatz](https://de.wiktionary.org/wiki/Arbeitsplatz),
[Arbeitsvertrag](https://de.wiktionary.org/wiki/Arbeitsvertrag),
[Arbeitsverhältnis](https://de.wiktionary.org/wiki/Arbeitsverh%C3%A4ltnis),
[Arbeitszeit](https://de.wiktionary.org/wiki/Arbeitszeit),
[Arbeitgeber](https://de.wiktionary.org/wiki/Arbeitgeber),
[Arbeitnehmer](https://de.wiktionary.org/wiki/Arbeitnehmer),
[Arbeitsalltag](https://de.wiktionary.org/wiki/Arbeitsalltag),
[Hausaufgabe](https://de.wiktionary.org/wiki/Hausaufgabe),
[Haustür](https://de.wiktionary.org/wiki/Haust%C3%BCr),
[Buchhandlung](https://de.wiktionary.org/wiki/Buchhandlung),
[Fahrradweg](https://de.wiktionary.org/wiki/Fahrradweg),
[Kaffeetasse](https://de.wiktionary.org/wiki/Kaffeetasse), and
[Zugfahrt](https://de.wiktionary.org/wiki/Zugfahrt). Neither page prose nor
illustrative quotations are included. These notes cover a limited number of
compounds; the app does not guess splits for other compounds.

To reproduce the index from the repository root, download the original
v2.0 ZIP and v1 text file from Stuttgart, then run:

```bash
python scripts/build_de_word_families.py \
  --derivbase derivbase-v2.0.zip --derivcelex derivcelex-v1.txt \
  --output anki_miner/resources/word_families/de-v1.json
```
