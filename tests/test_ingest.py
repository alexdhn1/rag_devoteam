from rag_reco.ingest import load_evaluations, tokenize

def test_load_evaluations():
    items = [{"employe": "Marie", "evaluation": "Besoin en gestion de projet.", "score": 70}]
    evs = load_evaluations(items)
    assert len(evs) == 1
    assert evs[0].employe == "Marie"

def test_tokenize_basic_split():
    text = "Besoins de renforcer la gestion de projet et la communication"
    toks = tokenize(text)
    # Vérifie que la phrase a bien été découpée
    assert "besoins" in toks
    assert "gestion" in toks
    assert "projet" in toks
    # Vérifie que stopwords restent bien
    assert "de" in toks
    assert "la" in toks
