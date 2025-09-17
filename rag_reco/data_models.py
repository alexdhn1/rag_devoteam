from dataclasses import dataclass
from typing import List, Dict, Any, Optional


@dataclass
class Evaluation:
    employe: str
    evaluation: str
    score: Optional[int] = None
    meta: Optional[Dict[str, Any]] = None


@dataclass
class Document:
    doc_id: str
    titre: str
    contenu: str
    tags: Optional[List[str]] = None
    url: Optional[str] = None


@dataclass
class RetrievedChunk:
    doc_id: str
    titre: str
    extrait: str
    score: float
    url: Optional[str] = None


@dataclass
class Recommendation:
    employe: str
    resume_besoins: str
    recommandations: List[str]
    sources: List[Dict[str, Any]]