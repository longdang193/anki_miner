# de_dep_news_trf

Anki Miner uses spaCy's `de_dep_news_trf` 3.8.0 as the German tagger,
lemmatiser and dependency parser. The model is licensed MIT; its notice is in
`LICENSE`. The model uses the TIGER Corpus and the German BERT model; the
released weights and code are distributed under their stated upstream terms.

The model is excluded from the application bundle and arrives as a language
pack downloaded on demand. The unmodified Explosion wheel is verified against
the SHA-256 digest pinned in `anki_miner/languages/de/pack.py`. Its own
`LICENSE` and `LICENSES_SOURCES` files remain beside the model data after
extraction. This notice ships with the application that delivers the model.
