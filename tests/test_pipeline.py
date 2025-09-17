from rag_reco.pipeline import run_pipeline

def test_pipeline_end_to_end():
    evaluations = [
        {"employe": "Marie Dupont", "evaluation": "Besoins de renforcer la gestion de projet et la communication.", "score": 70},
    ]
    corpus = [
        {"id": "c1", "titre": "Gestion de projet – Fundamentals", "contenu": "WBS, planning, risques, communication d'équipe."},
        {"id": "c2", "titre": "Communication interpersonnelle – Atelier", "contenu": "Écoute active, feedback constructif."},
    ]
    out = run_pipeline(evaluations, corpus, top_k=2, provider="none")
    assert out and out[0]["employe"] == "Marie Dupont"
    assert len(out[0]["recommandations"]) == 5
