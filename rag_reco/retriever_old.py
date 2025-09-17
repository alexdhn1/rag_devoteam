"""Récupération d'information depuis un corpus (TF‑IDF + BM25 simplifié)."""
from __future__ import annotations
from typing import List, Tuple
from .data_models import Document, RetrievedChunk


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class CorpusIndex:
def __init__(self, docs: List[Document]):
self.docs = docs
self.vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1)
self.matrix = self.vectorizer.fit_transform([d.contenu for d in docs])


def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
q_vec = self.vectorizer.transform([query])
sims = cosine_similarity(q_vec, self.matrix)[0]
idxs = np.argsort(-sims)[:top_k]
out: List[RetrievedChunk] = []
for i in idxs:
d = self.docs[i]
out.append(RetrievedChunk(
doc_id=d.doc_id,
titre=d.titre,
extrait=d.contenu[:400] + ("…" if len(d.contenu) > 400 else ""),
score=float(sims[i])
))
return out




def build_corpus(docs_json: List[dict]) -> List[Document]:
docs = []
for j in docs_json:
docs.append(Document(
doc_id=j.get("id") or j.get("doc_id") or j.get("titre"),
titre=j.get("titre", "Sans titre"),
contenu=j.get("contenu", ""),
tags=j.get("tags"),
url=j.get("url"),
))
return docs