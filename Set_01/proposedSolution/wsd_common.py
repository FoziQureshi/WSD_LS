"""Shared code for the contextual-embedding notebooks, VERSION 4.

Paper: "A Word Sense Disambiguation Corpus for Urdu"
       (Saeed, Nawab, Stevenson and Rayson), ULS-WSD-18 corpus.

Version 4 is version 3 with one change: the Word2Vec embeddings are replaced by
contextual embeddings from an Urdu BERT model. Everything else is kept as in
version 3: the same sentences, labels, train and test files, the same five Weka
classifiers at their default settings, the same scores and averaging.

  Version 3 (Word2Vec): the target's 100 to 500 nearest words in the Word2Vec model;
                        each sentence gets a 1 for every one of them it contains.
  Version 4 (BERT):     the target word's own 768-number vector from the BERT model,
                        computed from the whole sentence, so it differs between sentences.

Model: farahadeeba/urdu-bert-64k, a BERT-base model trained only on Urdu,
       saved in NLP_FAST/models/urdu-bert-64k at a fixed revision.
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
VECTORS = HERE / "embeddings" / "bert_target_vectors.npz"  # made by notebook 0
RESULTS_DIR = HERE / "results"

FEATURES = ["BERT"]
VERSION_3 = HERE.parent / "Version_3"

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
    return pd.read_csv(VERSION_3 / "results" / result_file(model_name).name)


def compare_with_paper(results, model_name):
    """Version 4 next to version 3 and the paper. Word2Vec rows average WE-100 to WE-500."""
    measures = ["Accuracy", "Precision", "Recall", "F1"]
    paper = pd.DataFrame(PAPER[model_name], columns=measures)
    table = pd.DataFrame({
        "Version 4 (BERT)": results[measures].mean(),
        "Version 3 (Word2Vec)": version_3(model_name)[measures].mean(),
        "Paper (Word2Vec)": paper.mean()}).T
    return table.round({"Accuracy": 2, "Precision": 3, "Recall": 3, "F1": 3})


def by_word_type(results, model_name):
    """Average accuracy for nouns, verbs and adjectives, next to version 3's (average of WE-100 to WE-500)."""
    types = ["Noun", "Verb", "Adjective"]
    return pd.DataFrame({"Version 4 (BERT)": results.groupby("Type")["Accuracy"].mean(),
                         "Version 3 (Word2Vec)": version_3(model_name).groupby("Type")["Accuracy"].mean()}).T[types].round(2)


def result_file(model_name):
    return RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}.csv"


def save_results(results, model_name):
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(result_file(model_name), index=False, encoding="utf-8-sig")  # opens correctly in Excel
    return result_file(model_name).relative_to(HERE)
