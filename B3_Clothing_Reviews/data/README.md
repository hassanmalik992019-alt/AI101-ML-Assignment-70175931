# B3 dataset — Women's Clothing E-Commerce Reviews

The experiment downloads the public CC0-1.0 repack of the original Kaggle dataset automatically:

- Hugging Face: https://huggingface.co/datasets/chibifire/kaggle-womens-ecom-clothing-reviews
- Original source: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
- 23,486 review rows; columns include rating, review text/title, age, clothing ID, recommendation indicator and product taxonomy.
- The source is released under CC0-1.0; cite the upstream Kaggle dataset and the Hugging Face repack.

No Kaggle password or token is required. The script uses datasets.load_dataset and writes actual dataset statistics under outputs/dataset_statistics.json. The target is the five-level ordinal Rating. Do not use Recommended IND as an input feature because it is a related outcome and may leak target information.
