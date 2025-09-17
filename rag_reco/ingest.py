"""Module d’ingestion des évaluations et prétraitement basique."""

from __future__ import annotations
from typing import List, Dict
from .data_models import Evaluation


def load_evaluations(items: List[Dict]) -> List[Evaluation]:
    """Charge les évaluations JSON vers les objets Evaluation."""
    return [
        Evaluation(
            employe=j.get("employe", "Inconnu"),
            evaluation=j.get("evaluation", ""),
            score=j.get("score", 0),
        )
        for j in items
    ]


def tokenize(text: str) -> List[str]:
    """
    Découpe un texte en tokens simples.
    Version simplifiée : minuscules + split sur espaces.
    Pas de suppression de stopwords (meilleur pour embeddings modernes).
    """
    return text.lower().split()
