from rag_reco.retriever_qdrant import build_corpus, QdrantRetriever
def test_qdrant_retriever_search():
    docs_json = [
        {"id": "d1", "titre": "Gestion de projet – Initiation", "contenu": "Planning, risques, équipe."},
        {"id": "d2", "titre": "Communication – Atelier", "contenu": "Feedback, écoute active."},
    ]
    docs = build_corpus(docs_json)
    retriever = QdrantRetriever(docs)
    res = retriever.search("gestion projet", top_k=1)
    assert res and res[0].doc_id == "d1"
