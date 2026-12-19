"""Shared code for the word-embedding notebooks, VERSION 3.

Paper: "A Word Sense Disambiguation Corpus for Urdu"
       (Saeed, Nawab, Stevenson and Rayson), ULS-WSD-18 corpus.

Version 3 covers only the word-embedding (WE) experiments and follows the paper's
text. Where the paper gives no value, the tool's own default is used, so no
setting was chosen or tuned by us.

What the paper states (section in brackets), and where it is done here:
  - Skip-gram Word2Vec, deeplearning4java library, whole UrMono corpus [4.1.4]  -> notebook 0
  - "extract nearest word embeddings for all 50 target words" [4.1.4]           -> notebook 0
  - 100, 200, 300, 400 and 500 nearest words [4.1.4]                            -> FEATURES
  - the N "neighboring words ... are used to form a feature vector" [5]         -> make_features
  - 4,790 training and 2,395 test instances, one per sentence [3.6]             -> load_word
  - Naive Bayes, SVM, KNN, ID3, Multilayer Perceptron [4.2]                     -> notebooks 2 to 6
  - trained and tested separately for each word on the given splits,
    results averaged over all 50 words [4.2]                                    -> run_model
  - accuracy, precision, recall and F1 [4.3]                                    -> score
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
CORPUS = PROJECT / "DataSet" / "UrMono" / "urdu-plain-text-corpus.gz"
JAVA_TOOLS = PROJECT / "java_tools"
NEAREST_WORDS = HERE / "embeddings" / "nearest_words.csv"  # made by notebook 0
RESULTS_DIR = HERE / "results"

FEATURES = ["WE-100", "WE-200", "WE-300", "WE-400", "WE-500"]

# One labelled sentence. `words` are the words around the target, `urdu` is the target.
Example = namedtuple("Example", "words sense urdu")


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
        words = {(t.text or "").strip() for i, t in enumerate(tokens) if i != target}
        examples.append(Example(words - {""}, tokens[target].get("ws"), urdu))
    return examples


# -------------------------------------------------------------------- features
@lru_cache(maxsize=1)
def nearest_words():
    """The 500 words nearest to each target word in the Word2Vec model, nearest first."""
    if not NEAREST_WORDS.exists():
        raise FileNotFoundError("Run 0_Train_Word2Vec.ipynb first: it creates embeddings/nearest_words.csv")
    table = pd.read_csv(NEAREST_WORDS, index_col="Rank", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    return {urdu: list(table[urdu]) for urdu in table}


def make_features(examples, feature):
    """One column per nearest word: 1 if that word is in the sentence, otherwise 0.

    The paper says the N neighbouring words "are used to form a feature vector" but
    gives no formula. A target word's neighbours are the same for every sentence, so
    what can differ between sentences is whether each one appears. This is also how
    the paper defines its Bag of Words features.
    """
    neighbours = nearest_words()[examples[0].urdu][:int(feature[3:])]
    return np.array([[word in e.words for word in neighbours] for e in examples], dtype=float)


# ---------------------------------------------------------------------- models
def weka_table(X, senses, labels):
    """Put a 0/1 table into Weka's format, with every column a yes/no category."""
    from weka.core import Attribute, FastVector, Instance, Instances
    yes_no = FastVector()
    for value in ("0", "1"):
        yes_no.addElement(value)
    sense_values = FastVector()
    for label in labels:
        sense_values.addElement(label)
    columns = FastVector()
    for j in range(X.shape[1]):
        columns.addElement(Attribute(f"word{j + 1}", yes_no))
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
        classifier.buildClassifier(weka_table(make_features(train, feature), y_train, labels))
        rows = weka_table(make_features(test, feature), [labels[0]] * len(test), labels)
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


def compare_with_paper(results, model_name):
    """Version 3 and the paper side by side (averages over the 50 words)."""
    ours = results.groupby("Feature")[["Accuracy", "Precision", "Recall", "F1"]].mean().loc[FEATURES]
    paper = pd.DataFrame(PAPER[model_name], index=FEATURES, columns=ours.columns)
    return pd.DataFrame({"Accuracy": ours["Accuracy"].round(2), "Accuracy, paper": paper["Accuracy"].round(2),
                         "Difference": (ours["Accuracy"] - paper["Accuracy"]).round(2),
                         "Precision": ours["Precision"].round(3), "Precision, paper": paper["Precision"],
                         "Recall": ours["Recall"].round(3), "Recall, paper": paper["Recall"],
                         "F1": ours["F1"].round(3), "F1, paper": paper["F1"]})


def by_word_type(results):
    """Average accuracy for nouns, verbs and adjectives."""
    table = results.pivot_table(index="Feature", columns="Type", values="Accuracy", aggfunc="mean")
    return table.loc[FEATURES, ["Noun", "Verb", "Adjective"]].round(2)


def result_file(model_name):
    return RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}.csv"


def save_results(results, model_name):
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(result_file(model_name), index=False, encoding="utf-8-sig")  # opens correctly in Excel
    return result_file(model_name).relative_to(HERE)
