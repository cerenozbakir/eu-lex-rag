"""Gradio demo. Runs locally, in Colab (share=True) or as a Hugging Face Space.

Environment variables:
  EURAG_INDEX      index directory           (default: data/index)
  EURAG_EMBEDDER   embedding model           (default: intfloat/multilingual-e5-base)
  EURAG_RERANKER   reranker model or "none"  (default: BAAI/bge-reranker-v2-m3)
  EURAG_LLM        HF model id, or "extractive" for a no-LLM CPU demo
"""

from __future__ import annotations

import html
import os
from pathlib import Path

import gradio as gr

from eurag.embed import get_embedder
from eurag.generate import ExtractiveGenerator, HFGenerator
from eurag.index import Index
from eurag.pipeline import RAGPipeline
from eurag.rerank import CrossEncoderReranker
from eurag.retrieve import Retriever

INDEX = Path(os.environ.get("EURAG_INDEX", "data/index"))
EMBEDDER = os.environ.get("EURAG_EMBEDDER", "intfloat/multilingual-e5-base")
RERANKER = os.environ.get("EURAG_RERANKER", "BAAI/bge-reranker-v2-m3")
LLM = os.environ.get("EURAG_LLM", "Qwen/Qwen2.5-1.5B-Instruct")

EXAMPLES = [
    "Which AI practices are prohibited under the AI Act?",
    "Welche Pflichten haben Anbieter von Hochrisiko-KI-Systemen?",
    "Yapay zeka sistemleri için şeffaflık yükümlülükleri nelerdir?",
    "When does the AI Act apply to general-purpose AI models?",
]


def load_pipeline() -> RAGPipeline:
    index = Index.load(INDEX, get_embedder(EMBEDDER))
    reranker = None if RERANKER == "none" else CrossEncoderReranker(RERANKER)
    generator = ExtractiveGenerator() if LLM == "extractive" else HFGenerator(LLM)
    return RAGPipeline(Retriever(index, reranker), generator)


PIPE = load_pipeline()


def ask(question: str, langs: list[str]):
    PIPE.retriever.langs = set(langs) if langs else None
    ans = PIPE.answer(question)
    rows = []
    for i, h in enumerate(ans.sources, start=1):
        mark = "✅" if i in ans.cited else ""
        snippet = html.escape(h.chunk.text[:400]) + ("…" if len(h.chunk.text) > 400 else "")
        rows.append(f"**[{i}] {h.chunk.label}** {mark}\n\n{snippet}")
    return ans.text, "\n\n---\n\n".join(rows)


with gr.Blocks(title="EU-Lex RAG") as demo:
    gr.Markdown(
        "# EU-Lex RAG\nAsk about EU legislation in English, German or Turkish. "
        "Answers cite the retrieved articles; ✅ marks the sources the model actually used."
    )
    with gr.Row():
        q = gr.Textbox(label="Question", scale=4)
        langs = gr.CheckboxGroup(["en", "de"], value=["en", "de"], label="Source languages")
    btn = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    sources = gr.Markdown(label="Sources")
    gr.Examples(EXAMPLES, inputs=q)
    btn.click(ask, [q, langs], [answer, sources])
    q.submit(ask, [q, langs], [answer, sources])

if __name__ == "__main__":
    demo.launch(share=bool(os.environ.get("COLAB_RELEASE_TAG")))
