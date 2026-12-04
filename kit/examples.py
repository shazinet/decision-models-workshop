"""The labelled train messages most similar to a message, to show the model as examples.

TF-IDF cosine similarity on words and word pairs; standard library only, no API call.
Examples always come from train.csv. A train message is never shown as its own example.
"""
import csv
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _tokens(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class Index:
    def __init__(self):
        with open(ROOT / "data" / "train.csv", encoding="utf-8", newline="") as f:
            self.rows = list(csv.DictReader(f))
        docs = [Counter(_tokens(r["text"])) for r in self.rows]
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((1 + len(docs)) / (1 + c)) + 1 for t, c in df.items()}
        self.vectors = [self._vector(d) for d in docs]

    def _vector(self, counts):
        v = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def nearest(self, text, k, exclude_id=None):
        q = self._vector(Counter(_tokens(text)))
        scored = [(sum(w * vec.get(t, 0.0) for t, w in q.items()), i)
                  for i, vec in enumerate(self.vectors) if self.rows[i]["id"] != exclude_id]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.rows[i] for _, i in scored[:k]]


def templates(version, rows, split):
    """{row id: state template with {examples} filled in}. {text} is left for clients.decide."""
    k = version["examples"]["k"]
    index = Index()
    out = {}
    for row in rows:
        exclude = row["id"] if split == "train" else None
        lines = "\n".join(f'- "{e["text"]}" -> {e["label"]}' for e in index.nearest(row["text"], k, exclude))
        out[row["id"]] = version["state_template"].replace("{examples}", lines)
    return out
