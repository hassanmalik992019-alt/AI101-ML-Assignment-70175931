# C1 — English to Urdu Translation

Dataset: OPUS-100 en-ur. https://huggingface.co/datasets/Helsinki-NLP/opus-100

Clean 50k–100k train pairs and 2k validation/test pairs; report every filter count; train own GRU/LSTM encoder-decoder with attention and teacher forcing; compare Helsinki-NLP/opus-mt-en-ur; greedy vs beam-4; sacreBLEU/chrF, loss curves, length buckets, attention heatmaps and ten examples. Run on GPU and record hardware/time. No results are claimed here yet.