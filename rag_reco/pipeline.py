"""Chaîne multi-nœuds: Ingestion -> Récupération -> Génération."""
from __future__ import annotations
from typing import List, Dict, Any

from .ingest import load_evaluations, tokenize
from .retriever_qdrant import build_corpus, QdrantRetriever
from .generator import generate


def run_pipeline(
    evaluations_json: List[Dict[str, Any]],
    corpus_json: List[Dict[str, Any]],
    *,
    top_k: int = 5,
    provider: str = "none",
    llm_model: str = "claude-3-sonnet-20240229",
) -> List[Dict[str, Any]]:
    # 1) Ingestion
    evaluations = load_evaluations(evaluations_json)

    # 2) Indexation / Récupération
    docs = build_corpus(corpus_json)
    index = QdrantRetriever(docs)

    results = []
    for ev in evaluations:
        # Construire une requête simple
        toks = tokenize(ev.evaluation)
        query = " ".join(toks) or ev.evaluation
        retrieved = index.search(query, top_k=top_k)

        # 3) Génération de recommandations
        reco = generate(
            employe=ev.employe,
            resume_besoins=ev.evaluation,
            retrieved=retrieved,
            provider=provider,
            anthropic_model=llm_model,  # utilisera pour Anthropic
            openai_model=llm_model,     # utilisera pour OpenAI
        )
        results.append({
            "employe": reco.employe,
            "resume_besoins": reco.resume_besoins,
            "recommandations": reco.recommandations,
            "sources": reco.sources,
        })
    return results
