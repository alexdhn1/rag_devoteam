"""Retriever basé sur Qdrant (DB vectorielle Docker)."""
from __future__ import annotations
from typing import List
from .data_models import Document, RetrievedChunk

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from sentence_transformers import SentenceTransformer


COLLECTION_NAME = "formations"


class QdrantRetriever:
    def __init__(self, docs: List[Document], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.docs = docs
        self.model = SentenceTransformer(model_name)
        self.client = QdrantClient(host="localhost", port=6333)

        # Crée la collection si elle n’existe pas
        dim = self.model.get_sentence_embedding_dimension()
        self.client.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=rest.VectorParams(size=dim, distance=rest.Distance.COSINE),
        )

        # Indexation des documents
        embeddings = self.model.encode([d.contenu for d in docs]).tolist()
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                rest.PointStruct(id=i, vector=emb, payload={"doc_id": d.doc_id, "titre": d.titre, "contenu": d.contenu, "url": d.url,})
                for i, (d, emb) in enumerate(zip(docs, embeddings))
            ]
        )

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        q_emb = self.model.encode([query]).tolist()[0]
        res = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=q_emb,
            limit=top_k,
        )
        out: List[RetrievedChunk] = []
        for r in res:
            p = r.payload
            out.append(RetrievedChunk(
                doc_id=p["doc_id"],
                titre=p["titre"],
                extrait=p["contenu"][:400] + ("…" if len(p["contenu"]) > 400 else ""),
                score=float(r.score),
                url=p.get("url"),
            ))
        return out


def build_corpus(docs_json: List[dict]) -> List[Document]:
    docs = []
    for i, j in enumerate(docs_json):
        # Identifiant robuste
        doc_id = j.get("id") or j.get("doc_id") or f"doc_{i}"

        # Construire le titre : type + "_" + dernière partie de l'URL
        url = j.get("url") or j.get("source") or ""
        suffix = url.rstrip("/").split("/")[-1] if url else f"doc{i}"
        titre = f"{j.get('type', 'SansType')}_{suffix}"

        # Contenu : "contenu" si dispo, sinon "content"
        contenu = j.get("contenu") or j.get("content", "")

        docs.append(Document(
            doc_id=doc_id,
            titre=titre,
            contenu=contenu,
            tags=j.get("tags"),
            url=url,
        ))
    return docs
