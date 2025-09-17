"""Interface CLI pour exécuter la pipeline."""
import json
import argparse
from pathlib import Path
from .pipeline import run_pipeline


def main():
    p = argparse.ArgumentParser(description="RAG Reco Formation")
    p.add_argument("--evaluations", type=Path, default=Path("sample_data/evaluations.json"))
    p.add_argument("--corpus", type=Path, default=Path("sample_data/corpus.json"))
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--provider", choices=["none", "openai", "anthropic"], default="none")
    p.add_argument("--llm_model", default="gpt-4o-mini", help="Nom du modèle (OpenAI ou Anthropic)")
    p.add_argument("--out", type=Path, default=Path("recommendations.json"))
    args = p.parse_args()

    evaluations = json.loads(args.evaluations.read_text(encoding="utf-8"))
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))

    out = run_pipeline(
        evaluations_json=evaluations,
        corpus_json=corpus,
        top_k=args.top_k,
        provider=args.provider,
        llm_model=args.llm_model,   # ✅ un seul paramètre
    )

    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✔ Recommandations écrites dans {args.out}")


if __name__ == "__main__":
    main()
