# Results log

Tracks every version of the Phase 2 experiments for *A Word Sense Disambiguation Corpus for Urdu*. Each update goes in its own folder and earlier versions are never changed.

| Version | Folder | Date | What changed |
|---|---|---|---|
| 1 | `Base_Paper_Imp` | 2026-12-14 | First full run. Standard settings; the unclear (`-1`) examples are kept everywhere. |
| 2 | `Base_Paper_Imp/Version_2` | 2026-12-14 | Bag of Words leaves out the unclear examples. Settings tuned by cross-validation on the training files. ID3 gets a depth limit. |
| 3 | `Base_Paper_Imp/Version_3` | 2026-12-14 | Word embeddings only, following the paper's text: deeplearning4j, one instance per sentence, no tuning. Unstated settings use the tools' defaults (Weka for the five models). |
| 4 | `Base_Paper_Imp/Version_4_5` | 2026-12-15 | Version 3 with one change: contextual embeddings from Urdu BERT (`farahadeeba/urdu-bert-64k`, last layer, target word's vector) instead of Word2Vec. ID3 needs Weka's FilteredClassifier to turn the numbers into ranges. |
| 5 | `Base_Paper_Imp/Version_4_5` | 2026-12-15 | Version 4 with one change: ID3 gets a fix, chosen by 10-fold cross-validation on the training files from four Weka options (all defaults). Bagging was chosen. The other four models are unchanged from version 4. |

**Versions 4 and 5 share one folder.** The separate `Version_4` and `Version_5` folders were combined into `Version_4_5` on 2026-12-15. No result was changed or re-run. Where both versions had a file with the same name, each kept its own file under a clear name:

| File in version 4 | File in version 5 |
|---|---|
| `wsd_common.py` (used by the version 4 notebooks) | `wsd_common_v5.py` (used by the version 5 notebooks: `5_ID3_Fixes` and `7` to `13`) |
| `7_Comparison_V4.ipynb` | `7_Comparison_V5.ipynb` |
| `results/id3.csv` (ID3, no fix: 67.96) | `results/id3_v5.csv` (ID3 with bagging: 76.37) |

The version 5 notebooks were changed in one line only, to import `wsd_common_v5`. Their saved outputs still show the old file name `results\id3.csv` for version 5's ID3 results; the file is now `results/id3_v5.csv`.

## Accuracy (%), average of 50 words

Most-frequent-sense baseline: 69.30 with the unclear examples, 75.67 without them (paper: 68.76).

| Model | Features | Unclear examples in version 2 | Version 1 | Version 2 | Paper |
|---|---|---|---|---|---|
| Naive Bayes | BoW | left out | 73.66 | 80.06 | 81.50 |
| Naive Bayes | BoW | kept | 73.66 | 73.66 | 81.50 |
| Naive Bayes | PoS-3x3 | kept | 72.55 | 73.78 | 73.44 |
| Naive Bayes | PoS-2x2 | kept | 72.48 | 73.60 | 73.42 |
| Naive Bayes | PoS-1x1 | kept | 72.45 | 72.45 | 73.17 |
| Naive Bayes | WE-100 | kept | 70.33 | 69.62 | 71.84 |
| Naive Bayes | WE-200 | kept | 70.58 | 70.35 | 72.36 |
| Naive Bayes | WE-300 | kept | 70.73 | 69.50 | 72.23 |
| Naive Bayes | WE-400 | kept | 70.84 | 70.53 | 71.89 |
| Naive Bayes | WE-500 | kept | 70.87 | 70.52 | 71.84 |
| SVM | BoW | left out | 73.63 | 80.25 | 78.82 |
| SVM | BoW | kept | 73.63 | 73.88 | 78.82 |
| SVM | PoS-3x3 | kept | 69.28 | 73.56 | 69.41 |
| SVM | PoS-2x2 | kept | 70.75 | 73.80 | 70.93 |
| SVM | PoS-1x1 | kept | 72.44 | 73.05 | 72.62 |
| SVM | WE-100 | kept | 70.44 | 70.44 | 72.03 |
| SVM | WE-200 | kept | 70.53 | 70.53 | 72.35 |
| SVM | WE-300 | kept | 70.61 | 70.61 | 72.23 |
| SVM | WE-400 | kept | 70.72 | 70.72 | 72.08 |
| SVM | WE-500 | kept | 70.56 | 70.56 | 71.55 |
| ID3 | BoW | left out | 65.87 | 78.63 | 73.59 |
| ID3 | BoW | kept | 65.87 | 71.37 | 73.59 |
| ID3 | PoS-3x3 | kept | 63.59 | 70.50 | 72.51 |
| ID3 | PoS-2x2 | kept | 65.75 | 71.08 | 72.56 |
| ID3 | PoS-1x1 | kept | 69.29 | 70.93 | 60.43 |
| ID3 | WE-100 | kept | 70.01 | 70.20 | 71.74 |
| ID3 | WE-200 | kept | 70.07 | 69.64 | 71.86 |
| ID3 | WE-300 | kept | 70.49 | 69.71 | 72.17 |
| ID3 | WE-400 | kept | 70.50 | 69.71 | 71.85 |
| ID3 | WE-500 | kept | 70.35 | 70.16 | 71.43 |
| KNN | BoW | left out | 68.00 | 74.40 | 73.95 |
| KNN | BoW | kept | 68.00 | 68.00 | 73.95 |
| KNN | PoS-3x3 | kept | 72.31 | 73.06 | 67.32 |
| KNN | PoS-2x2 | kept | 72.90 | 72.90 | 69.10 |
| KNN | PoS-1x1 | kept | 72.08 | 71.51 | 70.30 |
| KNN | WE-100 | kept | 70.58 | 70.01 | 71.49 |
| KNN | WE-200 | kept | 70.58 | 70.06 | 71.52 |
| KNN | WE-300 | kept | 70.71 | 70.17 | 71.66 |
| KNN | WE-400 | kept | 70.68 | 70.31 | 71.44 |
| KNN | WE-500 | kept | 70.98 | 70.58 | 70.98 |
| Multilayer Perceptron | BoW | left out | 73.30 | 80.24 | 76.89 |
| Multilayer Perceptron | BoW | kept | 73.30 | 74.41 | 76.89 |
| Multilayer Perceptron | PoS-3x3 | kept | 70.34 | 72.28 | 67.82 |
| Multilayer Perceptron | PoS-2x2 | kept | 69.66 | 72.97 | 68.36 |
| Multilayer Perceptron | PoS-1x1 | kept | 70.70 | 71.72 | 69.74 |
| Multilayer Perceptron | WE-100 | kept | 70.04 | 70.36 | 70.51 |
| Multilayer Perceptron | WE-200 | kept | 70.01 | 70.26 | 71.43 |
| Multilayer Perceptron | WE-300 | kept | 69.96 | 70.26 | 70.75 |
| Multilayer Perceptron | WE-400 | kept | 69.87 | 70.39 | 70.53 |
| Multilayer Perceptron | WE-500 | kept | 70.13 | 70.93 | 70.00 |

Version 1 kept the unclear examples in every row. For Bag of Words, compare version 1 with the "kept" row of version 2; the "left out" row uses easier data, so it is not a like-for-like improvement.

## Version 3: word embeddings, accuracy (%)

Most-frequent-sense baseline: 70.77 in version 3, 69.30 in versions 1 and 2 (paper: 68.76). Version 3 counts one instance per sentence; versions 1 and 2 counted every labelled occurrence. Compare each version with its own baseline.

| Model | Features | Version 1 | Version 2 | Version 3 | Paper |
|---|---|---|---|---|---|
| Naive Bayes | WE-100 | 70.33 | 69.62 | 71.32 | 71.84 |
| Naive Bayes | WE-200 | 70.58 | 70.35 | 71.41 | 72.36 |
| Naive Bayes | WE-300 | 70.73 | 69.50 | 71.44 | 72.23 |
| Naive Bayes | WE-400 | 70.84 | 70.53 | 71.44 | 71.89 |
| Naive Bayes | WE-500 | 70.87 | 70.52 | 71.44 | 71.84 |
| SVM | WE-100 | 70.44 | 70.44 | 71.45 | 72.03 |
| SVM | WE-200 | 70.53 | 70.53 | 71.41 | 72.35 |
| SVM | WE-300 | 70.61 | 70.61 | 71.20 | 72.23 |
| SVM | WE-400 | 70.72 | 70.72 | 71.39 | 72.08 |
| SVM | WE-500 | 70.56 | 70.56 | 71.48 | 71.55 |
| KNN | WE-100 | 70.58 | 70.01 | 71.40 | 71.49 |
| KNN | WE-200 | 70.58 | 70.06 | 70.94 | 71.52 |
| KNN | WE-300 | 70.71 | 70.17 | 70.98 | 71.66 |
| KNN | WE-400 | 70.68 | 70.31 | 70.94 | 71.44 |
| KNN | WE-500 | 70.98 | 70.58 | 70.83 | 70.98 |
| ID3 | WE-100 | 70.01 | 70.20 | 71.26 | 71.74 |
| ID3 | WE-200 | 70.07 | 69.64 | 70.89 | 71.86 |
| ID3 | WE-300 | 70.49 | 69.71 | 71.05 | 72.17 |
| ID3 | WE-400 | 70.50 | 69.71 | 70.87 | 71.85 |
| ID3 | WE-500 | 70.35 | 70.16 | 70.74 | 71.43 |
| Multilayer Perceptron | WE-100 | 70.04 | 70.36 | 71.05 | 70.51 |
| Multilayer Perceptron | WE-200 | 70.01 | 70.26 | 70.83 | 71.43 |
| Multilayer Perceptron | WE-300 | 69.96 | 70.26 | 70.63 | 70.75 |
| Multilayer Perceptron | WE-400 | 69.87 | 70.39 | 70.54 | 70.53 |
| Multilayer Perceptron | WE-500 | 70.13 | 70.93 | 70.67 | 70.00 |

## Version 4: contextual embeddings (BERT), accuracy (%)

Same sentences and baseline as version 3 (70.77). The Word2Vec columns average WE-100 to WE-500.

| Model | Version 4 (BERT) | Version 3 (Word2Vec) | Paper (Word2Vec) | Paper (Bag of Words) |
|---|---|---|---|---|
| Naive Bayes | 78.60 | 71.41 | 72.03 | 81.50 |
| SVM | 79.66 | 71.39 | 72.05 | 78.82 |
| KNN | 74.27 | 71.02 | 71.42 | 73.95 |
| ID3 | 67.96 | 70.96 | 71.81 | 73.59 |
| Multilayer Perceptron | 79.78 | 70.74 | 70.64 | 76.89 |

## Version 5: ID3 fixes, accuracy (%)

Same sentences, BERT vectors and baseline (70.77) as version 4. The fix was chosen by cross-validation on the training files; the test column was not used to choose.

| ID3 with | Cross-validation on training | Test |
|---|---|---|
| No fix (version 4) | 69.35 | 67.96 |
| Principal components | 74.68 | 77.18 |
| Attribute selection | 69.42 | 68.76 |
| Bagging (chosen) | 75.88 | 76.37 |
| Random subspace | 74.00 | 74.77 |
