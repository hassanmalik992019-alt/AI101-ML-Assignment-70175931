# C3 dataset — Flickr8k

The experiment automatically downloads the public Flickr8k image-caption repack:

- Hugging Face: https://huggingface.co/datasets/intro/flickr8k
- License shown on the dataset card: CC0-1.0.
- Official split counts in the repack: 6,000 train, 1,000 development, 1,000 test images.
- Five human-written captions per image.
- Original research citation: Hodosh, Young & Hockenmaier (2013), Framing Image Description as a Ranking Task, JAIR 47, 853–899.

The script downloads the dataset with datasets.load_dataset('intro/flickr8k'), saves image files into a local cache (not the Git repository), trains a ResNet50-feature + LSTM caption decoder, and evaluates a pretrained BLIP baseline on the same untouched test images. It caches CNN features under outputs/ to avoid recomputing them for every caption. A CUDA GPU is strongly recommended; CPU training can take a long time.

The dataset's Hugging Face card lists the CC0-1.0 license and explicit train/dev/test splits. See the dataset card before reuse.
