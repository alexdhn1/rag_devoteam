"""Génération de recommandations via OpenAI ou Anthropic Claude."""
from __future__ import annotations
from typing import List, Dict, Any
from .data_models import RetrievedChunk, Recommendation
import os
import re


TEMPLATE = (
    "Vous êtes un assistant RH. À partir d'un besoin résumé et d'extraits de corpus, "
    "proposez des recommandations de formation concrètes et priorisées en français."
    "Contraintes :\n"
    "- N’ajoutez pas d’introduction ou de conclusion, seulement la liste numérotée."
)


def _format_sources(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
    return [
        {"doc_id": c.doc_id, "titre": c.titre, "score": round(c.score, 4), "url": c.url}
        for c in chunks
    ]



def _parse_recommendations(content: str, max_items: int = 5) -> List[str]:
    """
    Nettoie et restructure les recommandations générées par le LLM.
    - Supprime les phrases d'intro inutiles ("Voici 5 recommandations...")
    - Concatène les lignes qui ne commencent pas par un chiffre
    - Retourne max_items recommandations propres
    """
    lines = [l.strip() for l in content.split("\n") if l.strip()]

    recos = []
    buffer = ""

    for line in lines:
        # 🔹 Ignore les phrases d’intro
        if re.match(r"^(voici|recommandations?)", line.lower()):
            continue

        # 🔹 Si la ligne commence par un chiffre → nouvelle reco
        if re.match(r"^\d+\.", line):
            if buffer:
                recos.append(buffer.strip())
            buffer = line
        else:
            # 🔹 Sinon on l’attache à la reco précédente
            buffer += " " + line

    if buffer:
        recos.append(buffer.strip())

    # Tronquer à max_items
    return recos[:max_items]


def generate(
    employe: str,
    resume_besoins: str,
    retrieved: List[RetrievedChunk],
    provider: str = "none",
    openai_model: str = "gpt-4o-mini",
    anthropic_model: str = "claude-3-sonnet-20240229",
) -> Recommendation:
    recos: List[str]

    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()
            system = TEMPLATE
            context = "\n\n".join([f"- {c.titre}: {c.extrait}" for c in retrieved])
            user = (
                f"Employé: {employe}\nBesoins: {resume_besoins}\n\n"
                f"Considérez les informations suivantes:\n{context}\n\n"
                f"Délivrez 5 recommandations numérotées."
            )
            msg = client.chat.completions.create(
                model=openai_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.3,
            )
            content = msg.choices[0].message.content
            recos = _parse_recommendations(content, max_items=5)
        except Exception as e:
            recos = [f"[ERREUR OpenAI: {e}]"]

    elif provider == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            context = "\n\n".join([f"- {c.titre}: {c.extrait}" for c in retrieved])
            user_prompt = (
                f"Employé: {employe}\n"
                f"Besoins: {resume_besoins}\n\n"
                f"Corpus:\n{context}\n\n"
                f"Délivrez 5 recommandations de formation personnalisées, numérotées."
            )
            msg = client.messages.create(
                model=anthropic_model,
                max_tokens=500,
                system=TEMPLATE,  # ✅ prompt système ici
                messages=[{"role": "user", "content": user_prompt}],
            )

            # Correction : accéder proprement au texte
            lines = [c.text for c in msg.content if c.type == "text"]
            content = "\n".join(lines)
            recos = [l.strip("-• ") for l in content.split("\n") if l.strip()][:5]

        except Exception as e:
            recos = [f"[ERREUR Anthropic: {e}]"]

    else:
        # fallback heuristique : au moins 5 recos
        recos = [f"Suivre le module {c.titre}." for c in retrieved[:5]]
        while len(recos) < 5:
            recos.append("Recommandation générique : développer les soft skills.")

    return Recommendation(
        employe=employe,
        resume_besoins=resume_besoins,
        recommandations=recos,
        sources=_format_sources(retrieved),
    )
