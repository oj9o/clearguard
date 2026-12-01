# ATCO2 sample (12 real exchanges)

Twelve controller-pilot exchanges from the ATCO2 test set 1h (Zuluaga-Gomez et al. 2022,
arXiv:2211.04054; https://huggingface.co/datasets/Jzuluaga/atco2_corpus_1h), kept so the
REAL RADIO session works without a download. `uv run clearguard atco2-fetch` downloads the
full hour into `data/atco2/`, which the app then uses instead.
