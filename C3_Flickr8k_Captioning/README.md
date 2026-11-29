# C3 — Flickr8k Image Captioning

Dataset: https://www.kaggle.com/datasets/adityajn105/flickr8k

Split by image 6000/1000/1091 so captions for one image never cross splits. Clean captions, add start/end tokens, cache frozen CNN features, train CNN-LSTM merge decoder and a second architecture variation. Compare greedy and beam k=3/5. Report corpus BLEU-1..4 against all five references, loss curves, distinct words and six good/poor examples with images. Record GPU/runtime. No results are claimed here yet.