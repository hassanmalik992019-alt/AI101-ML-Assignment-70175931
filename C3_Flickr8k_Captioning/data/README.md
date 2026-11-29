# C3 dataset access

**Dataset:** Kaggle adityajn105/flickr8k

**Required experiments:** Download Flickr8k via Kaggle. Split by image 6000/1000/1091. Caption lengths/vocab before/after min-frequency 5; lowercase, strip punctuation, start/end tokens. Frozen ImageNet ResNet-50 encoder and cached features. Train merge CNN-LSTM decoder; second variation spatial attention or alternate CNN. Greedy vs beam k=3/5. Corpus BLEU-1..4 against all five references, loss curves, distinct-word count, six examples (3 good/3 poor) with images.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
