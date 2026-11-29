# C3 — Analysis questions (Flickr8k Image Captioning)

**Student:** Hassan Malik · **Roll:** 70175931 · **Section:** BSES Section C

This file addresses the three analysis questions in the AI-101 assignment brief (Pool C, Task C3). Numerical conclusions must be filled from the executed C3 notebook outputs; no BLEU scores or manual error counts are invented here.

## 1. Does beam search improve BLEU, and does it make captions more generic?

Beam search keeps the best (k) partial sequences at each decoding step, whereas greedy decoding commits to the single highest-probability next word. It can improve corpus BLEU when a locally less likely word leads to a better complete sentence. It does not guarantee improvement: a language model may assign high probability to common, safe phrases, so a wider beam can favour fluent but generic captions and reduce image-specific details.

**Required evidence:** evaluate the same checkpoint and same held-out test images with greedy decoding, beam width 3 and beam width 5. Report BLEU-1 through BLEU-4 against all five references. Compare mean caption length and distinct-word count across the three decoding methods. State whether BLEU improved and whether diversity fell only after those measurements are available.

## 2. Why do models produce safe, repetitive captions, and what does distinct-word count show?

Flickr8k captions contain recurring objects, actions and sentence patterns. A model trained with token-level cross-entropy is rewarded for predicting common next words; when visual features are weak or ambiguous, frequent captions can minimise expected loss. A single pooled image vector also discards spatial detail, making it harder to distinguish attributes, object counts and relations. Limited training data, a vocabulary-frequency cutoff, exposure bias from teacher forcing, and short training can reinforce generic outputs.

The number of distinct generated words is a coarse diversity indicator. A low count relative to the vocabulary and number of generated tokens can indicate repetitive or collapsed captions. It is not a quality metric by itself: a model can use many different words incorrectly. Interpret it together with BLEU, caption length, repeated n-grams and inspected examples.

**Required evidence:** report the distinct-word count for each decoder/model on the identical test set, the total generated-token count, and at least six image-caption examples (three stronger and three weaker). Discuss whether low diversity coincides with repeated generic phrases in those examples.

## 3. Which errors are common: counting, colours, actions, or biased assumptions?

These error types must be identified by checking generated captions against the actual test images and their five human references. Common visual-captioning failure modes include:
- **Counting:** confusing one object with several, or omitting a count.
- **Colours/attributes:** naming an incorrect colour or missing a distinguishing attribute.
- **Actions/relations:** describing the wrong action or relationship between objects.
- **Unsupported assumptions:** adding details not visible in the image. Do not infer a person's gender or other sensitive traits from appearance; describe only observable content.

**Required evidence:** manually review a documented sample of test predictions (ideally the six required examples plus a larger fixed sample). Count each error category using a stated annotation rule; categories may overlap. Include representative image/prediction examples and report the sample size. Do not present these counts as model-wide rates unless the sample was exhaustive.

## Reproducibility checklist before finalising these answers

- [ ] Keep all five captions for an image in exactly one split.
- [ ] Use the assignment split sizes: 6,000 train / 1,000 validation / 1,091 test images.
- [ ] Report vocabulary size before and after the minimum-frequency threshold, frequent words, and caption-length distribution.
- [ ] Train the required CNN-encoder/LSTM-decoder merge model.
- [ ] Train one required variation (different CNN backbone, spatial attention, or pretrained GloVe embeddings); a zero-shot BLIP comparison is optional and does not replace this required variation.
- [ ] Evaluate greedy, beam-3 and beam-5 decoding for both trained models on the same test images, using corpus BLEU-1 to BLEU-4 against all five references.
- [ ] Save training/validation loss curves, six image examples, distinct-word counts, hardware and training time.
- [ ] Populate the final report only from saved notebook outputs and manually reviewed examples.

**Current repository note:** the present C3 script uses a 1,000/200/200 subset, trains one ResNet-50-feature/LSTM decoder, and optionally compares zero-shot BLIP. That is a useful prototype, but it does not yet satisfy the full C3 model-variation, beam-search, or official split-size requirements above. The notebook/report must not describe those requirements as completed until the experiment is extended and executed.
