# C2 dataset access

**Dataset:** Hugging Face EdinburghNLP/xsum

**Required experiments:** Load official XSum splits; fixed-seed 20k/1k/1k subsets. Report article/summary length mean/median/p95, compression and novel bigrams. Lead-1 baseline. Train own attention LSTM/GRU encoder-decoder (article ~400 tokens, summary ~40) with early stopping. Fine-tune t5-small for 2-3 epochs, beam search no_repeat_ngram_size=3. ROUGE-1/2/L F1, generated length, loss curves, five examples, manually audit 20 outputs for hallucinations.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
