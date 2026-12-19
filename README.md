# Urdu Word Sense Disambiguation: Lexical Sample Task

Many Urdu words have more than one meaning. Word sense disambiguation (WSD) finds the meaning that a word has in a given sentence. This repository holds the code and results of our experiments on the [ULS-WSD-18 corpus](https://github.com/alisaeed007/ULS-WSD-18-Corpus), which has 50 target words (30 nouns, 11 adjectives, and 9 verbs) in 7185 sentences.

There are two sets of experiments:

| | Idea | Models | Role |
|---|---|---|---|
| **Proposed Set of Experiments 1** (`Set_01`) | Describe the target word by its vector from an Urdu BERT model instead of Word2Vec features | One classifier per word: naive Bayes, SVM, KNN, ID3, and multilayer perceptron (MLP) | Main method |
| **Proposed Set of Experiments 2** (`Set_02`) | Match the target word with the descriptions (glosses) of its senses, using DistilBERT vectors | One network for all 50 words, our own design with attention and cosine similarity | Exploratory |

## Results

### Proposed Set of Experiments 1

Accuracy in percent on the test files, averaged over the 50 words. Always choosing the most frequent sense gives 70.77.

| Classifier | Urdu BERT (ours) | Word2Vec, our reproduction | Word2Vec, published | Bag of words, published |
|---|---|---|---|---|
| Naive Bayes | 78.60 | 71.41 | 72.03 | **81.50** |
| SVM | 79.66 | 71.39 | 72.05 | 78.82 |
| KNN | 74.27 | 71.02 | 71.42 | 73.95 |
| ID3 | 67.96 (76.37 with bagging) | 70.96 | 71.81 | 73.59 |
| MLP | **79.78** | 70.74 | 70.64 | 76.89 |

- The Word2Vec columns are the mean of five feature sizes (100 to 500 nearest words).
- The published results are from Table 7 of Saeed et al. (see [Citation](#citation)). Their bag-of-words naive Bayes model (81.50) is still the highest score in this table.
- Bagging was chosen for ID3 by 10-fold cross-validation on the training files only.
- The code of our Word2Vec reproduction is in `Set_01/Version_3`. [`Results_Log.md`](Set_01/BasePaperCode/Results_Log.md) records every version of the experiments.

### Proposed Set of Experiments 2

This network is our own proposed model. It is not part of the corpus paper.

| Measure | Score |
|---|---|
| Accuracy over sentence-sense pairs, test files | 86.95 |
| Accuracy if every pair is answered "no" | 81.89 |

**Do not compare these scores with Set 1.** Set 2 counts every pair of a sentence and a sense as one decision, and most pairs are wrong by design. Set 1 counts one decision per sentence. The network in Set 2 also gives the same answer to every sentence of a word, so we treat it as exploratory.

## Repository structure

```
Set_01/
  BasePaperCode/            First reproduction of the corpus paper (scikit-learn)
    0_Train_Word2Vec.ipynb    trains Word2Vec and finds the nearest words
    1_MFS_Baseline.ipynb      most frequent sense baseline
    2_ ... 6_                 one notebook per classifier
    7_Comparison.ipynb        all models next to the published results
    wsd_common.py             shared code: data, features, scores
    Results_Log.md            history and scores of all versions
    embeddings/, results/     saved vectors and scores
  Version_3/                Word2Vec reproduction, our main baseline (deeplearning4j and Weka)
    0_Train_Word2Vec.ipynb    trains Word2Vec and finds the nearest words
    2_ ... 6_                 one notebook per classifier
    7_Comparison.ipynb        comparison with the published results
    wsd_common.py             shared code
    embeddings/, results/     nearest words and saved scores
  proposedSolution/         Proposed Set of Experiments 1 (Urdu BERT and Weka)
    0_Contextual_Embeddings.ipynb   makes the BERT vectors
    2_ ... 6_                       one notebook per classifier
    5_ID3_Fixes.ipynb               chooses bagging for ID3
    7_ ... 13_                      comparisons and charts
    wsd_common.py, wsd_common_v5.py shared code
    embeddings/, results/           saved BERT vectors, scores, and charts
Set_02/                     Proposed Set of Experiments 2 (PyTorch)
  MaxCosineSimilarity.ipynb   the matching network; gives the 86.95 above
  DistilBERT_model_1.ipynb    the same network without attention; its training failed (loss is nan)
  1_MaxCosineSimilarity.ipynb Google Colab version with two more layers; its saved test output is from an earlier run
  Data/                       DistilBERT vectors and labels of all pairs (Git LFS), number of senses for each sentence
```

`BasePaperCode` counts every tagged occurrence of a word, so its baseline is 69.30. `Version_3` and `proposedSolution` count one instance per sentence, so their baseline is 70.77. Compare each score with its own baseline.

## Setup

The two data files in `Set_02/Data` are large (1.2 GB together) and are stored with [Git LFS](https://git-lfs.com). Install Git LFS before you clone the repository. To clone without the large files, use:

```
git clone --config lfs.fetchexclude="*" https://github.com/FoziQureshi/WSD_LS.git
```

You can download them later with `git lfs pull --include="Set_02/Data/*" --exclude=""`.

We used Windows, Python 3.10, and these packages:

```
pip install numpy==2.2.6 pandas==2.3.3 scikit-learn==1.7.2 matplotlib==3.10.9 gensim==4.4.0 torch==2.5.1 transformers==4.57.3 jpype1==1.5.2 jupyterlab
```

The notebooks look for the data and tools in fixed places, which are not part of this repository:

| What | Where to get it | Where to put it | Needed for |
|---|---|---|---|
| ULS-WSD-18 corpus | [GitHub](https://github.com/alisaeed007/ULS-WSD-18-Corpus) | `DataSet/ULS-WSD-18-Corpus/` | `Version_3`, `proposedSolution` |
| The same corpus, a second copy | as above | `Set_01/DataSet/ULS-WSD-18-Corpus/` | `BasePaperCode` |
| UrMono text corpus, `urdu-plain-text-corpus.gz` | [LINDAT](https://hdl.handle.net/11858/00-097C-0000-0023-65A9-5) | `DataSet/UrMono/` for `Version_3`, `Set_01/DataSet/UrMono/` for `BasePaperCode` | Only to train Word2Vec again |
| Weka 3.6.14, `weka-stable-3.6.14.jar` | [Maven Central](https://repo1.maven.org/maven2/nz/ac/waikato/cms/weka/weka-stable/3.6.14/) | `java_tools/weka/` | `Version_3`, `proposedSolution` |
| Java 8 runtime for Windows | [Adoptium](https://adoptium.net/temurin/releases/?version=8) | `java_tools/java/<folder>/`, so that `bin/server/jvm.dll` is inside it | `Version_3`, `proposedSolution` |
| deeplearning4j 0.9.1 (`deeplearning4j-nlp` and `nd4j-native`, with the jar files they depend on) | [Maven Central](https://repo1.maven.org/maven2/org/deeplearning4j/deeplearning4j-nlp/0.9.1/) | `java_tools/deeplearning4j/` | Only to train Word2Vec again in `Version_3` |
| Urdu BERT, `farahadeeba/urdu-bert-64k` | [Hugging Face](https://huggingface.co/farahadeeba/urdu-bert-64k/tree/6f426996ca3507762f3e351704fa63ceab684baf) | `models/urdu-bert-64k/`, with a text file `REVISION.txt` that holds the revision number | Only to make the BERT vectors again |

The paths are set at the top of each `wsd_common.py` file, so you can also change them there.

## How to run

**Set 1.** Open the notebooks in number order. The Word2Vec neighbors and the BERT vectors are already saved in the `embeddings` folders, so you can skip the notebooks that start with `0_`. `Version_3` comes before `proposedSolution`, which compares its scores with those in `Version_3/results`.

**Set 2.** Create the folder `Set_02/saved_model_DistilBERT` first, because the notebook saves the trained network there. Then run `MaxCosineSimilarity.ipynb`. It needs the two large files in `Set_02/Data`. The notebook sets no random seed, so the score changes a little from run to run.

## Files not included

- **Trained network of Set 2.** This is our own proposed model, not a model of the corpus paper. The file of the run that gave 86.95 was overwritten by a later run.
- **Trained Word2Vec model of `Version_3`** (1.3 GB). The experiments need only its nearest words, which are in `Version_3/embeddings/nearest_words.csv`. Run `0_Train_Word2Vec.ipynb` to make the model again.

## Citation

The corpus and the published results come from this paper. Please cite it if you use them:

> A. Saeed, R. M. A. Nawab, M. Stevenson, and P. Rayson, "A word sense disambiguation corpus for Urdu," *Language Resources and Evaluation*, vol. 53, no. 3, pp. 397–418, 2019, doi: [10.1007/s10579-018-9438-7](https://doi.org/10.1007/s10579-018-9438-7).

Our own paper on these experiments is in preparation.
