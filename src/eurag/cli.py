"""Command line interface.

eurag ingest  --preset ai-act --langs en de
eurag build   --embedder intfloat/multilingual-e5-base
eurag ask     "Which AI practices are prohibited?"
eurag make-qa --n 150
eurag eval    --modes bm25 dense hybrid --rerank
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RAW = Path("data/raw")
CHUNKS = Path("data/chunks.jsonl")
INDEX = Path("data/index")
EVAL = Path("data/eval/synthetic.jsonl")


def cmd_ingest(a: argparse.Namespace) -> None:
    from eurag.eurlex import PRESETS, fetch
    from eurag.ingest import load_document, save_chunks

    celexes = [PRESETS[p] for p in a.preset] + a.celex
    chunks = []
    for celex in celexes:
        for lang in a.langs:
            path = fetch(celex, lang, RAW)
            doc_chunks = load_document(path, celex, lang, max_words=a.max_words, overlap=a.overlap)
            print(f"{celex} [{lang}]: {len(doc_chunks)} chunks")
            chunks.extend(doc_chunks)
    print(f"wrote {save_chunks(chunks, CHUNKS)} chunks to {CHUNKS}")


def cmd_build(a: argparse.Namespace) -> None:
    from eurag.embed import get_embedder
    from eurag.index import Index
    from eurag.ingest import read_chunks

    chunks = read_chunks(CHUNKS)
    t = time.perf_counter()
    index = Index(chunks, get_embedder(a.embedder))
    index.save(INDEX)
    print(f"indexed {len(chunks)} chunks with {a.embedder} in {time.perf_counter() - t:.1f}s")


def _retriever(a: argparse.Namespace, mode: str = "hybrid", rerank: bool = False):
    from eurag.embed import get_embedder
    from eurag.index import Index
    from eurag.retrieve import Retriever

    reranker = None
    if rerank:
        from eurag.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(a.reranker)
    return Retriever(Index.load(INDEX, get_embedder(a.embedder)), reranker, mode=mode)


def _generator(name: str):
    from eurag.generate import ExtractiveGenerator, HFGenerator, OpenAICompatibleGenerator

    if name == "extractive":
        return ExtractiveGenerator()
    if name.startswith("openai:"):
        return OpenAICompatibleGenerator(name.removeprefix("openai:"))
    return HFGenerator(name)


def cmd_ask(a: argparse.Namespace) -> None:
    from eurag.pipeline import RAGPipeline

    pipe = RAGPipeline(_retriever(a, rerank=not a.no_rerank), _generator(a.llm), top_k=a.k)
    ans = pipe.answer(a.question)
    print(ans.text, "\n")
    for i, h in enumerate(ans.sources, start=1):
        mark = "*" if i in ans.cited else " "
        print(f"{mark}[{i}] {h.chunk.label}  score={h.score:.3f}")


def cmd_make_qa(a: argparse.Namespace) -> None:
    from eurag.evaluate import make_synthetic_items, write_eval
    from eurag.ingest import read_chunks

    gen = _generator(a.llm)
    items = make_synthetic_items(read_chunks(CHUNKS), gen.generate, a.n, tuple(a.langs))
    write_eval(items, EVAL)
    print(f"wrote {len(items)} questions to {EVAL}. Hand-check a sample before reporting numbers!")


def cmd_eval(a: argparse.Namespace) -> None:
    from eurag.evaluate import evaluate_retrieval, read_eval

    items = read_eval(Path(a.eval_file))
    configs = [(m, False) for m in a.modes] + ([("hybrid", True)] if a.rerank else [])
    results = {}
    for mode, rr in configs:
        name = f"{mode}+rerank" if rr else mode
        ret = _retriever(a, mode, rr)
        t = time.perf_counter()
        results[name] = evaluate_retrieval(lambda q, r=ret: r.search(q, k=20), items)
        results[name]["all"]["sec_per_query"] = (time.perf_counter() - t) / len(items)
        print(name, json.dumps(results[name]["all"], indent=None))
    out = Path("results") / f"retrieval_{a.embedder.split('/')[-1]}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="eurag")
    p.add_argument("--embedder", default="intfloat/multilingual-e5-base")
    p.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest")
    s.add_argument("--preset", nargs="*", default=["ai-act"])
    s.add_argument("--celex", nargs="*", default=[])
    s.add_argument("--langs", nargs="+", default=["en", "de"])
    s.add_argument("--max-words", type=int, default=220)
    s.add_argument("--overlap", type=int, default=40)
    s.set_defaults(fn=cmd_ingest)

    sub.add_parser("build").set_defaults(fn=cmd_build)

    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--no-rerank", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("make-qa")
    s.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")  # fits a free Colab T4
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--langs", nargs="+", default=["en", "de", "tr"])
    s.set_defaults(fn=cmd_make_qa)

    s = sub.add_parser("eval")
    s.add_argument("--eval-file", default=str(EVAL))
    s.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid"])
    s.add_argument("--rerank", action="store_true")
    s.set_defaults(fn=cmd_eval)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
