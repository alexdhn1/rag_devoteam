from rag_reco.data_models import RetrievedChunk
from rag_reco.generator import generate

def test_generate_heuristic_returns_5_recommendations():
    chunks = [RetrievedChunk(doc_id=f"d{i}", titre=f"Module {i}", extrait="contenu", score=1.0) for i in range(10)]
    reco = generate("Alice", "Besoin en communication", chunks, provider="none")
    assert len(reco.recommandations) == 5
    assert reco.employe == "Alice"
