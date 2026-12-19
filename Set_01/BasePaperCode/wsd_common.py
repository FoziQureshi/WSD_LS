"""Shared code for the Phase 2 notebooks.

Paper: "A Word Sense Disambiguation Corpus for Urdu"
       (Saeed, Nawab, Stevenson and Rayson), ULS-WSD-18 corpus.

Every notebook uses the same data loading, features and scoring from this file,
so the only thing that changes between notebooks is the model.
"""
import re
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, namedtuple
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "DataSet" / "ULS-WSD-18-Corpus"
RESULTS_DIR = HERE / "results"
NEAREST_WORDS = HERE / "embeddings" / "nearest_words.csv"  # made by notebook 0

FEATURES = ["BoW", "PoS-3x3", "PoS-2x2", "PoS-1x1", "WE-100", "WE-200", "WE-300", "WE-400", "WE-500"]

# One labelled occurrence of a target word. `target` is its position, `urdu` its spelling.
Example = namedtuple("Example", "sentence_id words tags target sense urdu")


# ---------------------------------------------------------------- data loading
def word_list():
    """The 50 target words: number, name, Urdu spelling and word type."""
    rows = []
    for path in (DATA_DIR / "TRAIN").glob("*.xml"):
        number, name, urdu = re.match(r"(\d+) (\S+) \((.+)\)", path.stem).groups()
        number = int(number)
        kind = "Noun" if number <= 30 else "Verb" if number <= 39 else "Adjective"
        rows.append((number, name, urdu, kind))
    if len(rows) != 50:
        raise FileNotFoundError(f"Expected 50 training files in {DATA_DIR / 'TRAIN'}, found {len(rows)}")
    return pd.DataFrame(sorted(rows), columns=["No", "Word", "Urdu", "Type"]).set_index("No")


def load_word(number, split, keep_unclear=True):
    """Read every labelled occurrence of one target word. split: 'TRAIN' or 'TEST'.

    The annotators used -1 for "Sense not Clear", and the paper does not say what
    was done with those labels. keep_unclear=True treats -1 as one more sense,
    which gives the baseline closest to the published one. False leaves them out.
    """
    paths = [p for p in (DATA_DIR / split).glob("*.xml") if p.name.startswith(f"{number} ")]
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one {split} file for word {number}, found {len(paths)}")
    urdu = re.search(r"\((.+?)\)", paths[0].stem).group(1)
    examples = []
    for sentence in ET.parse(paths[0]).getroot().iter("s"):
        tokens = list(sentence.iter("wf"))
        words = [(t.text or "").strip() for t in tokens]
        tags = [t.get("pos", "").strip() for t in tokens]  # some tags have stray spaces
        for i, token in enumerate(tokens):
            sense = token.get("ws")
            if sense is None or (sense == "-1" and not keep_unclear):
                continue
            examples.append(Example(sentence.get("snum"), words, tags, i, sense, urdu))
    return examples


# -------------------------------------------------------------------- features
def context_words(example):
    """Bag of Words: the set of words around the target. Order is ignored."""
    return {w for i, w in enumerate(example.words) if i != example.target and w}


def context_tags(example, size):
    """POS tags of `size` words on each side, in order. '-' marks a sentence edge."""
    positions = [p for p in range(-size, size + 1) if p != 0]
    tags = []
    for p in positions:
        i = example.target + p
        tags.append((p, example.tags[i] if 0 <= i < len(example.tags) else "-"))
    return tags


@lru_cache(maxsize=1)
def nearest_words():
    """The 500 words closest to each target word in the Word2Vec model, nearest first."""
    if not NEAREST_WORDS.exists():
        raise FileNotFoundError("Run 0_Train_Word2Vec.ipynb first: it creates embeddings/nearest_words.csv")
    table = pd.read_csv(NEAREST_WORDS, index_col="Rank", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    return {urdu: list(table[urdu]) for urdu in table}


def near_words(example, n):
    """Word embeddings: which of the target's n nearest words are in the sentence."""
    return context_words(example) & set(nearest_words()[example.urdu][:n])


def feature_items(example, feature):
    if feature == "BoW":
        return context_words(example)
    kind, size = feature.split("-")
    if kind == "WE":
        return near_words(example, int(size))         # "WE-100" -> 100
    return set(context_tags(example, int(size[0])))   # "PoS-2x2" -> 2


def make_features(train, test, feature):
    """Turn examples into 0/1 tables: 1 = this word (or tag at this position) is present.

    BoW and PoS columns come from the training data only, so nothing leaks from
    the test set. WE columns are the target's nearest words, fixed in advance.
    """
    train_items = [feature_items(e, feature) for e in train]
    test_items = [feature_items(e, feature) for e in test]
    if feature.startswith("WE-"):
        names = nearest_words()[train[0].urdu][:int(feature[3:])]
    else:
        names = sorted(set().union(*train_items))
    columns = {name: i for i, name in enumerate(names)}

    def table(rows):
        X = np.zeros((len(rows), len(columns)), dtype=np.float32)
        for r, items in enumerate(rows):
            for item in items:
                if item in columns:
                    X[r, columns[item]] = 1
        return X

    return table(train_items), table(test_items), names


# -------------------------------------------------------------------- scoring
def score(y_true, y_pred):
    """Accuracy (%), and precision / recall / F1 weighted by sense frequency."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"Accuracy": 100 * accuracy_score(y_true, y_pred), "Precision": p, "Recall": r, "F1": f}


def run_model(make_model, features=FEATURES, keep_unclear=True):
    """Train and test a separate model for each of the 50 words, on each feature type.

    make_model: function returning a new, untrained model.
    Returns one row per word and feature type.
    """
    rows = []
    for number, info in word_list().iterrows():
        train, test = (load_word(number, s, keep_unclear) for s in ("TRAIN", "TEST"))
        y_train = np.array([e.sense for e in train])
        y_test = np.array([e.sense for e in test])
        for feature in features:
            X_train, X_test, _ = make_features(train, test, feature)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*least populated class.*")
                model = make_model().fit(X_train, y_train)
            rows.append({"No": number, **info, "Feature": feature, **score(y_test, model.predict(X_test))})
    return pd.DataFrame(rows)


def run_baseline(keep_unclear=True):
    """Most Frequent Sense: always predict the commonest sense in the training data."""
    rows = []
    for number, info in word_list().iterrows():
        train, test = (load_word(number, s, keep_unclear) for s in ("TRAIN", "TEST"))
        commonest = Counter(e.sense for e in train).most_common(1)[0][0]
        y_test = [e.sense for e in test]
        rows.append({"No": number, **info, "Feature": "MFS", "Predicted sense": commonest,
                     **score(y_test, [commonest] * len(y_test))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ published results
# Table 7 of the paper: (accuracy, precision, recall, F1)
PAPER = {
    "Naive Bayes": {"BoW": (81.495, .790, .814, .784), "PoS-3x3": (73.437, .647, .734, .674),
                    "PoS-2x2": (73.417, .647, .734, .673), "PoS-1x1": (73.173, .631, .731, .662)},
    "SVM": {"BoW": (78.824, .767, .788, .760), "PoS-3x3": (69.414, .672, .694, .673),
            "PoS-2x2": (70.932, .657, .709, .675), "PoS-1x1": (72.619, .655, .726, .675)},
    "ID3": {"BoW": (73.591, .683, .735, .694), "PoS-3x3": (72.511, .610, .725, .653),
            "PoS-2x2": (72.560, .609, .725, .653), "PoS-1x1": (60.429, .600, .723, .642)},
    "KNN": {"BoW": (73.953, .690, .739, .696), "PoS-3x3": (67.322, .673, .673, .663),
            "PoS-2x2": (69.101, .676, .691, .674), "PoS-1x1": (70.301, .648, .703, .663)},
    "Multilayer Perceptron": {"BoW": (76.8892, .750, .768, .746), "PoS-3x3": (67.818, .661, .678, .662),
                              "PoS-2x2": (68.358, .661, .683, .665), "PoS-1x1": (69.743, .653, .697, .664)},
}

# Table 7, word-embedding rows: WE-100, WE-200, WE-300, WE-400, WE-500
PAPER_WE = {
    "Naive Bayes": [(71.836, .585, .718, .623), (72.361, .589, .723, .628), (72.233, .625, .722, .648),
                    (71.888, .572, .718, .619), (71.842, .574, .718, .618)],
    "SVM": [(72.032, .608, .720, .640), (72.348, .629, .723, .644), (72.233, .625, .722, .648),
            (72.081, .627, .720, .650), (71.554, .620, .715, .647)],
    "ID3": [(71.738, .593, .717, .632), (71.855, .603, .718, .636), (72.171, .610, .721, .642),
            (71.847, .609, .718, .641), (71.434, .606, .714, .636)],
    "KNN": [(71.488, .622, .714, .638), (71.522, .631, .715, .643), (71.664, .651, .716, .653),
            (71.444, .644, .714, .653), (70.978, .639, .709, .651)],
    "Multilayer Perceptron": [(70.507, .628, .705, .634), (71.43, .643, .714, .648), (70.748, .641, .707, .647),
                              (70.535, .640, .705, .650), (69.996, .639, .699, .650)],
}
for _model, _rows in PAPER_WE.items():
    PAPER[_model].update(zip(FEATURES[4:], _rows))

PAPER_MFS = 68.763


def compare_with_paper(results, model_name):
    """Average over the 50 words and put the paper's numbers alongside."""
    ours = results.groupby("Feature")[["Accuracy", "Precision", "Recall", "F1"]].mean()
    ours = ours.loc[[f for f in FEATURES if f in ours.index]]
    ours["Paper accuracy"] = [PAPER[model_name][f][0] for f in ours.index]
    ours["Paper F1"] = [PAPER[model_name][f][3] for f in ours.index]
    ours["Accuracy difference"] = ours["Accuracy"] - ours["Paper accuracy"]
    return ours.round({"Accuracy": 2, "Precision": 3, "Recall": 3, "F1": 3, "Paper accuracy": 2,
                       "Paper F1": 3, "Accuracy difference": 2})


def compare_unclear(kept, dropped, model_name):
    """Accuracy with the unclear (-1) examples kept, and with them left out."""
    table = pd.DataFrame({
        "Keep -1": kept.groupby("Feature")["Accuracy"].mean(),
        "Drop -1": dropped.groupby("Feature")["Accuracy"].mean(),
        "Paper": {f: s[0] for f, s in PAPER[model_name].items()},
    })
    return table.loc[FEATURES].round(2)


def by_word_type(results):
    """Average accuracy for nouns, verbs and adjectives."""
    table = results.pivot_table(index="Feature", columns="Type", values="Accuracy", aggfunc="mean")
    order = [f for f in FEATURES if f in table.index] or list(table.index)
    return table.loc[order, ["Noun", "Verb", "Adjective"]].round(2)


def save_results(results, model_name):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}.csv"
    results.to_csv(path, index=False, encoding="utf-8-sig")  # opens correctly in Excel
    return path.relative_to(HERE)
