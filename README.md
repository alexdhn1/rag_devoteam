# RAG Reco Formation

# 📘 RAG Formation Recommandations

## 🎯 Contexte
L’objectif de ce projet est de fournir des **recommandations de formation personnalisées** à partir :  
- d’**évaluations incomplètes d’employés** (besoins résumés, scores),  
- et d’un **corpus documentaire** (programmes de formation, meilleures pratiques, études de cas).  

La difficulté est que les évaluations sont souvent trop courtes ou imprécises pour générer directement des recommandations.  
👉 Pour enrichir ces évaluations, nous utilisons une approche **RAG (Retrieval-Augmented Generation)**.

---

## ⚙️ Architecture de la solution

La solution repose sur une chaîne multi-nœuds composée de trois étapes principales :  

1. **Ingestion & Prétraitement**
   - Les évaluations JSON sont transformées en objets `Evaluation`.  
   - Un tokeniseur basique découpe les textes (sans suppression de stopwords pour garder le maximum de contexte utile aux embeddings).  

2. **Récupération d’informations (Retriever)**
   - Le corpus est indexé dans une **base vectorielle Qdrant** (déployée en Docker).  
   - Les documents sont encodés en vecteurs avec un modèle `sentence-transformers/all-MiniLM-L6-v2`.  
   - La recherche se fait par similarité cosinus (embeddings).  
   - Le retriever renvoie les `top_k` documents les plus pertinents (titre, extrait, URL, score).  

3. **Génération de recommandations**
   - Les informations récupérées sont fusionnées avec l’évaluation de l’employé.  
   - Deux backends possibles :  
     - **OpenAI GPT** (`gpt-4o-mini`)  
     - **Anthropic Claude** (`claude-3-sonnet-20240229`)  
   - En l’absence de clé API, un **fallback heuristique** propose simplement les titres des documents les plus pertinents.  
   - La sortie est post-traitée pour garantir une liste **de 5 recommandations claires et concises**, numérotées, sans phrases d’intro.  

---

## 📂 Structure du projet


rag_devoteam/
│
├── rag_reco/
│ ├── ingest.py # Chargement et prétraitement des évaluations
│ ├── retriever_qdrant.py # Retriever basé sur Qdrant + embeddings
│ ├── generator.py # Génération (LLM ou fallback heuristique)
│ ├── pipeline.py # Chaîne end-to-end (ingest → retrieve → generate)
│ ├── data_models.py # Modèles Pydantic (Evaluation, Document, etc.)
│ └── cli.py # Interface CLI pour exécuter la pipeline
│
├── tests/ # Tests unitaires
├── sample_data/ # Données JSON d’exemple
└── README.md # Documentation du projet



---

## 🚀 Utilisation

### 1. Préparer l’environnement
    pip install -r requirements.txt
    $env:ANTHROPIC_API_KEY="api_key"


### 2. Lancer Qdrant (Docker)
    docker compose up -d

### 3. Exécuter la pipeline
    python -m rag_reco.cli --provider anthropic --llm_model claude-3-sonnet-20240229 --evaluations sample_data/employee.json --corpus sample_data/formation.json 
claude-3-7-sonnet-20250219




## ✅ Choix d’implémentation

- **Vector DB (Qdrant)**  
  - Externalisée en Docker pour une séparation claire des responsabilités.  
  - Utilisation de la similarité cosinus sur embeddings modernes afin de capturer le sens des textes au-delà des simples mots-clés.  

- **Embeddings**  
  - Modèle `sentence-transformers/all-MiniLM-L6-v2`, choisi pour son compromis entre rapidité d’exécution et qualité sémantique.  

- **LLM Providers**  
  - Support de deux backends : **OpenAI GPT** et **Anthropic Claude**.  
  - Architecture extensible permettant d’ajouter facilement d’autres modèles à l’avenir.  
  - Fallback heuristique si aucune clé API n’est fournie : les recommandations sont générées directement à partir des titres du corpus.  

- **Post-traitement**  
  - Nettoyage de la sortie du LLM avec la fonction `_parse_recommendations`.  
  - Suppression des phrases d’introduction inutiles (ex. “Voici 5 recommandations …”).  
  - Fusion automatique du titre et de l’explication pour produire une recommandation cohérente et concise.  
  - Garantie de toujours obtenir **exactement 5 recommandations** pour homogénéité des résultats.  

- **Extensibilité**  
  - Code organisé en modules indépendants (`ingest`, `retriever`, `generator`, `pipeline`).  
  - Chaque composant peut être remplacé ou amélioré facilement (ex. ajout de reranking avec un cross-encoder, filtres contextuels, ou gestion du chunking de documents longs). 
  
   
