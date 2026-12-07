"""Build the retrieval index and cache question embeddings.

Corpus = unique SQuAD validation contexts + files in data/docs/ (md/txt/pdf, ~300-word chunks).
Writes data/index/emb.npy (L2-normalised, float32), data/index/passages.jsonl, and
data/index/questions.npz (qids + embeddings of exactly the text the model sees).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute.config import DATA  # noqa: E402  (sets HF_HOME)

import numpy as np  # noqa: E402
from datasets import load_dataset  # noqa: E402

from neuroroute.backends.ollama import OllamaClient  # noqa: E402
from neuroroute.nodes.retrieve import DOC_PREFIX, INDEX_DIR, QUERY_PREFIX, normalise  # noqa: E402

DOCS = DATA / "docs"


def chunk_words(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    words = text.split()
    if not words:
        return []
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += size - overlap
    return out


def read_doc(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="replace")


def doc_passages() -> list[dict]:
    out = []
    if not DOCS.exists():
        return out
    for p in sorted(DOCS.iterdir()):
        if p.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        for j, ch in enumerate(chunk_words(read_doc(p))):
            out.append({"id": f"doc:{p.stem}:{j}", "title": p.stem, "text": ch, "source": "docs"})
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-only", action="store_true",
                    help="rebuild passages from data/docs only, keeping the SQuAD part")
    a = ap.parse_args()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    cl = OllamaClient(timeout_s=600)

    ds = load_dataset("rajpurkar/squad", split="validation")
    seen: dict[str, dict] = {}
    for r in ds:
        if r["context"] not in seen:
            seen[r["context"]] = {"id": f"squad:{len(seen)}", "title": r["title"].replace("_", " "),
                                  "text": r["context"], "source": "squad"}
    passages = list(seen.values()) + doc_passages()
    print(f"passages: {len(passages)} (docs: {sum(p['source'] == 'docs' for p in passages)})")
    texts = [DOC_PREFIX + f"{p['title']}: {p['text']}" for p in passages]
    emb = normalise(np.asarray(await cl.embed(texts, batch=32), dtype=np.float32))
    np.save(INDEX_DIR / "emb.npy", emb)
    with open(INDEX_DIR / "passages.jsonl", "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print("index:", emb.shape)

    if not a.docs_only:
        qs = [json.loads(line) for line in open(DATA / "processed" / "questions.jsonl",
                                                encoding="utf-8")]
        qemb = np.asarray(await cl.embed([QUERY_PREFIX + q["question"] for q in qs], batch=32),
                          dtype=np.float32)
        np.savez(INDEX_DIR / "questions.npz", qids=np.array([q["qid"] for q in qs]), emb=qemb)
        print("question embeddings:", qemb.shape)
    await cl.aclose()


if __name__ == "__main__":
    asyncio.run(main())
