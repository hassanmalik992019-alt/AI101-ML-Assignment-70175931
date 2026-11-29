# C1 dataset access

**Dataset:** Hugging Face Helsinki-NLP/opus-100 config en-ur

**Required experiments:** Load OPUS-100 en-ur official splits. Clean empty/duplicates, length ratio>3, >30 tokens, target without Urdu script; record counts. Sample 50k-100k train and 2k validation/test. Report lengths, vocabulary, OOV. Train own GRU/LSTM encoder-decoder with Bahdanau/Luong attention, teacher forcing and early stopping. Compare Helsinki-NLP/opus-mt-en-ur. Greedy vs beam-4. sacreBLEU/chrF, loss curves, length buckets, two attention maps, ten examples.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
