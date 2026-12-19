"""Shared code for the ID3 fixes, VERSION 5 (folder Version_4_5, shared with version 4).

Paper: "A Word Sense Disambiguation Corpus for Urdu"
       (Saeed, Nawab, Stevenson and Rayson), ULS-WSD-18 corpus.

Version 5 is version 4 with one change: ID3, which scored below the baseline
with BERT features, gets one of four fixes. The fix is chosen by cross-validation
on the training files only; the test files are used once, for the final score.
Everything else is version 4's: the same sentences, labels, splits, the same
saved BERT vectors (embeddings/, made by version 4's notebook 0) and the same
scores. The other four models are unchanged, so their version 4 results are reused.

Versions 4 and 5 share this folder. Version 4's notebooks use wsd_common.py and
keep their result files (results/<model>.csv). Version 5's notebooks use this
file, and its ID3 results are saved as results/id3_v5.csv, so version 4's
results/id3.csv is kept unchanged.
"""
import re
import xml.etree.ElementTree as ET
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import jpype
import jpype.imports
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
DATA_DIR = PROJECT / "DataSet" / "ULS-WSD-18-Corpus"
JAVA_TOOLS = PROJECT / "java_tools"
BERT_MODEL = PROJECT / "models" / "urdu-bert-64k"
VECTORS = HERE / "embeddings" / "bert_target_vectors.npz"  # made by version 4, notebook 0
RESULTS_DIR = HERE / "results"

FEATURES = ["BERT"]
VERSION_3 = HERE.parent / "Version_3"
VERSION_4 = HERE  # version 4 shares this folder

# One labelled sentence: its words in order, the target's position, the sense and the target word.
Example = namedtuple("Example", "words target sense urdu")


def start_java(memory="12g"):
    """Start Java once, with deeplearning4j and Weka available to Python."""
    if not jpype.isJVMStarted():
        jvm = next(JAVA_TOOLS.glob("java/*/bin/server/jvm.dll"))
        jpype.startJVM(str(jvm), f"-Xmx{memory}", "-Dfile.encoding=UTF-8",
                       classpath=[str(JAVA_TOOLS / "deeplearning4j" / "*"), str(JAVA_TOOLS / "weka" / "*")])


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


def load_word(number, split):
    """Read one target word's sentences. split: 'TRAIN' or 'TEST'.

    One example per sentence, because the paper counts 4,790 training and 2,395
    test instances, the same as its sentences. Those counts include the sentences
    labelled -1 ("Sense not Clear"), so -1 is kept as a label like any other.
    If a sentence has several labelled occurrences, the first one is used.
    """
    paths = [p for p in (DATA_DIR / split).glob("*.xml") if p.name.startswith(f"{number} ")]
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one {split} file for word {number}, found {len(paths)}")
    urdu = re.search(r"\((.+?)\)", paths[0].stem).group(1)
    examples = []
    for sentence in ET.parse(paths[0]).getroot().iter("s"):
        tokens = list(sentence.iter("wf"))
        target = next((i for i, t in enumerate(tokens) if t.get("ws") is not None), None)
        if target is None:
            continue  # two training sentences have no label
        words = [(t.text or "").strip() for t in tokens]
        examples.append(Example(words, target, tokens[target].get("ws"), urdu))
    return examples


# -------------------------------------------------------------------- features
def load_bert():
    """The Urdu BERT model and its tokenizer, ready to produce vectors."""
    from transformers import AutoTokenizer, BertModel
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = BertModel.from_pretrained(BERT_MODEL, add_pooling_layer=False).eval()
    return tokenizer, model


def bert_vectors(examples, tokenizer, model, batch_size=32):
    """The target word's vector from BERT's last layer, one row per sentence.

    BERT reads the whole sentence, so the same word gets a different vector in
    each sentence. If the target were split into several word pieces their vectors
    would be averaged, but each of the 50 target words is a single piece.
    """
    import torch
    rows = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        encoded = tokenizer([e.words for e in batch], is_split_into_words=True, padding=True,
                            truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            layer = model(**encoded).last_hidden_state
        for i, e in enumerate(batch):
            pieces = [j for j, w in enumerate(encoded.word_ids(i)) if w == e.target]
            if not pieces:
                raise ValueError(f"Target word not found after tokenizing: {e.urdu}")
            rows.append(layer[i, pieces].mean(dim=0).numpy())
    return np.array(rows)


@lru_cache(maxsize=1)
def saved_vectors():
    if not VECTORS.exists():
        raise FileNotFoundError("Run 0_Contextual_Embeddings.ipynb first: it creates embeddings/bert_target_vectors.npz")
    return dict(np.load(VECTORS))


def make_features(number, split, examples):
    """The saved BERT vectors of one word's training or test sentences, in file order."""
    X = saved_vectors()[f"{number}_{split}"]
    if len(X) != len(examples):
        raise ValueError(f"Saved vectors do not match the sentences of word {number} ({split})")
    return X


# ---------------------------------------------------------------------- models
def weka_table(X, senses, labels):
    """Put a table of numbers into Weka's format, with the sense as the class."""
    from weka.core import Attribute, FastVector, Instance, Instances
    sense_values = FastVector()
    for label in labels:
        sense_values.addElement(label)
    columns = FastVector()
    for j in range(X.shape[1]):
        columns.addElement(Attribute(f"bert{j + 1}"))  # a numeric column
    columns.addElement(Attribute("sense", sense_values))
    data = Instances("sentences", columns, len(X))
    data.setClassIndex(X.shape[1])
    for row, sense in zip(X, senses):
        data.add(Instance(1.0, jpype.JArray(jpype.JDouble)(np.append(row, labels.index(sense)))))
    return data


def _run_word(job):
    make_classifier, number, info, feature = job
    train, test = load_word(number, "TRAIN"), load_word(number, "TEST")
    y_train, y_test = [e.sense for e in train], [e.sense for e in test]
    labels = sorted(set(y_train))  # the test labels are never shown to the model
    if len(labels) == 1:
        predicted = labels * len(test)  # only one sense in training, so nothing to learn
    else:
        classifier = make_classifier()
        classifier.buildClassifier(weka_table(make_features(number, "TRAIN", train), y_train, labels))
        rows = weka_table(make_features(number, "TEST", test), [labels[0]] * len(test), labels)
        answers = [float(classifier.classifyInstance(rows.instance(i))) for i in range(len(test))]
        predicted = ["no answer" if np.isnan(a) else labels[int(a)] for a in answers]
    return {"No": number, **info, "Feature": feature, **score(y_test, predicted)}


def _cross_validate_word(job):
    make_classifier, number, folds = job
    from java.util import Random
    train = load_word(number, "TRAIN")
    y = [e.sense for e in train]
    labels = sorted(set(y))
    data = weka_table(make_features(number, "TRAIN", train), y, labels)
    data.randomize(Random(1))
    data.stratify(folds)  # each fold keeps roughly the same mix of senses
    correct = 0
    for k in range(folds):
        fit, check = data.trainCV(folds, k, Random(1)), data.testCV(folds, k)
        classifier = make_classifier()
        classifier.buildClassifier(fit)
        for i in range(check.numInstances()):
            row = check.instance(i)
            answer = float(classifier.classifyInstance(row))
            correct += (not np.isnan(answer)) and answer == row.classValue()  # no answer counts as wrong
    return 100 * correct / len(train)


def cross_validate(make_classifier, folds=10, threads=12):
    """Average accuracy over the 50 words by 10-fold cross-validation on the TRAINING files only."""
    start_java()
    jobs = [(make_classifier, number, folds) for number in word_list().index]
    with ThreadPoolExecutor(threads) as pool:
        return float(np.mean(list(pool.map(_cross_validate_word, jobs))))


def run_model(make_classifier, features=FEATURES, threads=12):
    """Train and test a separate classifier for each word and each feature set."""
    start_java()
    jobs = [(make_classifier, number, info.to_dict(), f) for number, info in word_list().iterrows() for f in features]
    with ThreadPoolExecutor(threads) as pool:
        return pd.DataFrame(pool.map(_run_word, jobs))


def run_baseline():
    """Most Frequent Sense: always predict the commonest sense in the training file."""
    rows = []
    for number, info in word_list().iterrows():
        commonest = Counter(e.sense for e in load_word(number, "TRAIN")).most_common(1)[0][0]
        y_test = [e.sense for e in load_word(number, "TEST")]
        rows.append({"No": number, **info, "Feature": "MFS", **score(y_test, [commonest] * len(y_test))})
    return pd.DataFrame(rows)


def score(y_true, y_pred):
    """Accuracy (%), and precision / recall / F1 weighted by sense frequency."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"Accuracy": 100 * accuracy_score(y_true, y_pred), "Precision": p, "Recall": r, "F1": f}


# ------------------------------------------------------------ published results
# Table 7 of the paper, WE-100 to WE-500: (accuracy, precision, recall, F1)
PAPER = {
    "Naive Bayes": [(71.836, .585, .718, .623), (72.361, .589, .723, .628), (72.233, .625, .722, .648),
                    (71.888, .572, .718, .619), (71.842, .574, .718, .618)],
    "SVM": [(72.032, .608, .720, .640), (72.348, .629, .723, .644), (72.233, .625, .722, .648),
            (72.081, .627, .720, .650), (71.554, .620, .715, .647)],
    "KNN": [(71.488, .622, .714, .638), (71.522, .631, .715, .643), (71.664, .651, .716, .653),
            (71.444, .644, .714, .653), (70.978, .639, .709, .651)],
    "ID3": [(71.738, .593, .717, .632), (71.855, .603, .718, .636), (72.171, .610, .721, .642),
            (71.847, .609, .718, .641), (71.434, .606, .714, .636)],
    "Multilayer Perceptron": [(70.507, .628, .705, .634), (71.43, .643, .714, .648), (70.748, .641, .707, .647),
                              (70.535, .640, .705, .650), (69.996, .639, .699, .650)],
}
PAPER_MFS = 68.763


def version_3(model_name):
    """Version 3's saved results for one model (Word2Vec, WE-100 to WE-500)."""
    return pd.read_csv(VERSION_3 / "results" / file_name(model_name))


def version_4(model_name):
    """Version 4's saved results for one model (BERT)."""
    return pd.read_csv(VERSION_4 / "results" / file_name(model_name))


def file_name(model_name):
    """The result file name used by versions 3 and 4, for example id3.csv."""
    return f"{model_name.lower().replace(' ', '_')}.csv"


def result_file(model_name):
    """Version 5's own result file, for example results/id3_v5.csv."""
    return RESULTS_DIR / file_name(model_name).replace(".csv", "_v5.csv")


def save_results(results, model_name):
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(result_file(model_name), index=False, encoding="utf-8-sig")  # opens correctly in Excel
    return result_file(model_name).relative_to(HERE)
