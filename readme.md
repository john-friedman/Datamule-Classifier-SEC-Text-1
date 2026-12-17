# Datamule Classifier SEC Text 1

Seeing if we can classify events such as 'class_action_filing' from text.

## Abstract

We improve on Massive's event [disclosure classification](https://arxiv.org/pdf/2607.08346) with three BERT based models trained on data labelled by Perplexity Decider v1.3. Decider labelling cost ~$120. We used a 60/20/20 train/validate/test split.

We estimate labelling the entire [SEC Standardized Text Corpus](https://datamule.xyz/articles/sec-standardized-text/) with Mini on a [Modal](https://modal.com/) RTX PRO 6000 to cost ~$5, and labelling every 8-K filing and attachement $0.50. For fun, we label every 8-K document using a laptop GPU in half an hour.

This was a weekend learning project for [Datamule](https://datamule.xyz/)'s post training effort. Will likely revisit after our initial pretrain.

## Model Benchmarks

**test**

| Model | Micro-F1 | Weighted F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| BERT Tiny Senpai (4.4M) | 25.96% | 14.53% | 79.29% | 15.52% |
| BERT Mini Senpai (14.4M) | 74.95% | 71.44% | 87.01% | 65.83% |
| BERT Small Senpai (28.8M) | 75.85% | 72.70% | 85.94% | 67.89% |
| electra-loop-early-exit-sec-pretrain (6.17M) | 75.98% | 74.56% | 82.52% | 70.39% |
| ALBERT Base PABEE Senpai | 77.81% | 75.98% | 87.40% | 70.11% |
| ALBERT Base Senpai | 77.92% | 76.17% | 87.01% | 70.55% |

**validate**

| Model | Micro-F1 | Weighted F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| Massive | - | - | 72.6% | - |
| BERT Tiny Senpai (4.4M) | 26.03% | 14.61% | 78.86% | 15.59% |
| BERT Mini Senpai (14.4M) | 74.39% | 70.74% | 86.66% | 65.16% |
| BERT Small Senpai (28.8M) | 75.27% | 72.05% | 85.53% | 67.21% |
| electra-loop-early-exit-sec-pretrain (6.17M) | 75.64% | 74.11% | 82.53% | 69.82% |
| ALBERT Base Senpai | 77.23% | 75.45% | 86.42% | 69.81% |
| ALBERT Base PABEE Senpai | 77.46% | 75.54% | 87.37% | 69.56% |


**misc**
- We used cutoff = 0.5. 
- Massive's paper provided only precision for their model. 
- We used 8-K filings + attachments. We believe Massive mostly used the 8-K root form alone.
- We experimented with self training, hence Senpai name. Unfortunately, Kohai performed worse.
- Doubling training data increased Micro F-1 for Mini by 3 pp.
- Test data was used properly. We trained on train, and validated with validate.
- We optimized for Weighted F1


## Inference Optimization

We are able to process ~1.7mTok/s on a GeForce RTX 5060 Laptop GPU for BERT Mini Senpai using Int8 quantization. Scores here are from an old setup, and are meaningless except for providing intuition on output quality by quantization.

> Update: ALBERT Base ran at 180k/tok/s, ALBERT Base PABEE Senpai at 300k/tok/s.

> Update 2: electra-loop-early-exit-sec-pretrain ran at 10m/tok/s, and on laptop CPU (i7) at 1m/tok/s.

**Quantization & Sparsity**

| Quantization (BERT Mini Senpai) | Micro-F1   | Weighted F1 | Precision | Recall |
| -------------------------- | ---------- | ----------- | --------- | ------ |
| W16A16-BF16                | 80.79%     | 80.68%      | 80.44%    | 81.15% |
| W16A16-FP16                | 80.79%     | 80.69%      | 80.40%    | 81.19% |
| W8A16-INT8/FP16            | 80.86%     | 80.71%  | 80.69%    | 81.03% |
| W8A8-INT8                  | 80.79%     | 80.66%      | 80.57%    | 81.01% |
| W4A16-INT4/FP16-G128       | 79.69%     | 79.61%      | 81.29%    | 78.15% |
| W8A8-FP8-E4M3              | 80.62%     | 80.58%      | 79.99%    | 81.26% |
| W32A32-FP32 + 2:4          | 21.18%     | 16.67%      | 98.79%    | 11.86% |
| W16A16-BF16 + 2:4          | 21.12%     | 16.65%      | 98.84%    | 11.82% |
| W16A16-FP16 + 2:4          | 21.19%     | 16.67%      | 98.79%    | 11.87% |
| W8A16-INT8/FP16 + 2:4      | 20.69%     | 16.33%      | 98.86%    | 11.55% |
| W8A8-INT8 + 2:4            | 20.72%     | 16.35%      | 98.86%    | 11.57% |
| W4A16-INT4/FP16 + 2:4      | 19.87%     | 14.99%      | 98.65%    | 11.05% |
| W8A8-FP8-E4M3 + 2:4        | 20.68%     | 16.25%      | 98.71%    | 11.55% |


## Decision Model Benchmarks

We labelled 129 events over 50 8-K filings (includes attachments). Sol 6.1 High used as judge.

| Model | Micro F1 | Cost|
|---|---:|---:|
| Jev 1.14.0 | 92.9% | $0.05463 |
| Google Gemini Decision 1 | 90.7% | $0.14491 |
| GPT-6 Luna Decisions | 90.6% | $0.19082 |
| Perplexity Decider Flash v1.3 | 87.9% | $0.01168 |
| Perplexity Decider v1.3 | 87.6% | $0.02336 |

## Data

**Labels**

See events.json. 

**Training data**

We used Perplexity Decider v1.3 to label every 2023 8-K Filing, including attachments. This cost ~$120 and is stored as labelled_filings_small.parquet, which rounds score to two digit decimals, then multiplys by 100 to allow for int8 storage.

We use a 60/20/20 train, validate, split:
    - 136,261 training documents (labelled_filings_train.parquet)
    - 45,481 validation documents (labelled_filings_validation.parquet)
    - 45,071 test documents (labelled_filings_test.parquet)
    - 129 score targets 
    
**Every 8-K document labelled**

We label every 8-K and 8-K/A document, and store as every_8k_document_labelled_mini.parquet.

**Mistake**

I meant to use [doc2struct](https://github.com/john-friedman/doc2struct)'s convert to markdown function. I forgot to tell my coding agent this. Instead it did:

```text
Combine the row fields: preamble, standardized title, text, matrix, footnotes, and postamble. Tables use tabs between cells and newlines between rows; empty and repeated fields are skipped.
```

Which is basically the same.


## Acknowledgments

We thank:
- Perplexity and Modal for free credits that supported this open source work. 
- Ángel Hernández Parreño for the idea.
- Rian Dolphin, Joe Dursun, Jarrett Blankenship, Katie Adams, and Quinton Pike for their earlier work.


