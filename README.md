# RAG Reco Formation

Pipeline **RAG (Retrieval-Augmented Generation)** qui transforme des évaluations RH courtes et imprécises en **recommandations de formation personnalisées**, à partir d'un corpus documentaire (programmes de formation, bonnes pratiques, études de cas).

Projet de démonstration : données fictives, périmètre volontairement réduit, code lisible de bout en bout.

## Ce que fait le pipeline

```
évaluations JSON ──► ingestion ──► retrieval (Qdrant + embeddings) ──► génération (LLM ou repli) ──► recommendations.json
```

1. **Ingestion** (`rag_reco/ingest.py`) : chaque évaluation devient un objet `Evaluation` (employé, texte, score). Tokenisation minimale (minuscules + split), sans suppression de stopwords pour garder tout le contexte utile aux embeddings.
2. **Retrieval** (`rag_reco/retriever_qdrant.py`) : le corpus est encodé avec `sentence-transformers/all-MiniLM-L6-v2` et indexé dans une collection **Qdrant** (similarité cosinus). Pour chaque évaluation, les `top_k` documents les plus proches sont renvoyés avec leur score et un extrait de 400 caractères.
3. **Génération** (`rag_reco/generator.py`) : le besoin de l'employé et les extraits récupérés sont envoyés à un LLM (Anthropic ou OpenAI) qui produit une liste numérotée de 5 recommandations. **Sans clé API, un repli heuristique** propose les titres des documents les plus pertinents.
4. **Sortie** : un JSON par employé avec le résumé du besoin, les recommandations et les sources (id, titre, score, URL).

## Structure

```
rag_devoteam/
├── rag_reco/
│   ├── cli.py               # point d'entrée : python -m rag_reco.cli
│   ├── pipeline.py          # enchaînement ingest → retrieve → generate
│   ├── ingest.py            # chargement des évaluations
│   ├── retriever_qdrant.py  # indexation + recherche vectorielle (Qdrant)
│   ├── generator.py         # appel LLM (Anthropic / OpenAI) ou repli heuristique
│   └── data_models.py       # dataclasses Evaluation, Document, RetrievedChunk, Recommendation
├── tests/                   # pytest (le retriever et le pipeline nécessitent Qdrant lancé)
├── testtechniquerag/        # données d'exemple : employee.json, formation.json, énoncé PDF
├── docker-compose.yml       # Qdrant 1.10 (ports 6333 / 6334)
└── requirements.txt
```

## Lancer le projet

```bash
# 1. Dépendances (Python 3.10+)
pip install -r requirements.txt

# 2. Qdrant en local
docker compose up -d

# 3. Pipeline sans LLM (repli heuristique, aucune clé nécessaire)
python -m rag_reco.cli \
  --evaluations testtechniquerag/employee.json \
  --corpus testtechniquerag/formation.json \
  --out recommendations.json

# 4. Pipeline avec Claude
export ANTHROPIC_API_KEY="..."
python -m rag_reco.cli \
  --provider anthropic --llm_model claude-opus-5 \
  --evaluations testtechniquerag/employee.json \
  --corpus testtechniquerag/formation.json
```

Options : `--top_k` (5 par défaut), `--provider none|openai|anthropic`, `--llm_model` (nom du modèle transmis tel quel au fournisseur), `--out`.

Pour le backend OpenAI : `pip install openai` et `OPENAI_API_KEY` dans l'environnement.

### Format des données

```jsonc
// évaluations
[{ "employe": "Marie Dupont", "evaluation": "Besoins de renforcer la gestion de projet…", "score": 70 }]

// corpus
[{ "content": "Ce programme de formation…", "type": "programme de formation", "source": "https://…/gestion-projet" }]
```

Le corpus accepte aussi les clés `contenu`, `titre`, `id`/`doc_id`, `url`, `tags`. Sans `titre`, le titre est construit à partir de `type` et de la fin de l'URL.

## Tests

```bash
pip install pytest
docker compose up -d      # requis par test_retriever et test_pipeline
pytest
```

`test_generator` et `test_ingest` tournent sans Qdrant ni clé API.

## Choix d'implémentation

- **Qdrant externalisé en Docker** plutôt qu'un index en mémoire : séparation des responsabilités, et la même collection peut être réutilisée par d'autres services.
- **Embeddings `all-MiniLM-L6-v2`** : bon compromis rapidité / qualité sémantique pour un corpus court en français.
- **Repli sans LLM** : le pipeline reste exécutable et testable sans clé API, ce qui simplifie la CI et les démonstrations.
- **Post-traitement de la sortie LLM** (`_parse_recommendations`) : suppression des phrases d'introduction, regroupement des lignes de continuation, troncature à 5 éléments pour une sortie homogène.
- **Modules indépendants** : chaque étape peut être remplacée (reranking par cross-encoder, chunking de documents longs, filtres par métadonnées) sans toucher aux autres.

## Limites connues

- La collection Qdrant est recréée à chaque exécution (`recreate_collection`) : pas de persistance de l'index entre deux runs.
- La requête envoyée au retriever est le texte brut de l'évaluation, sans reformulation.
- Aucune évaluation quantitative de la qualité du retrieval n'est incluse.
