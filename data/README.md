# Mandarin speech data

Install dependencies and download a reproducible AISHELL-1 subset:

python -m pip install datasets soundfile
python scripts/download_mandarin_data.py --speakers 8 --utterances 20

The files will be stored under data/mandarin/aishell1 and indexed by data/mandarin/manifest.csv.

AISHELL-1 is used for Mandarin speaker-channel and mixture experiments. Large raw datasets are downloaded locally and are not committed to GitHub.
