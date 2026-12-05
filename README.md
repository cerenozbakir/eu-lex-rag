# EU-Lex RAG ⚖️

**Cross-lingual question answering over EU legislation, with cited sources and measured retrieval quality.**

Ask about the EU AI Act in **English, German or Turkish**, and get an answer grounded in the actual articles. Every claim cites `[n]` a retrieved passage, and the evaluation checks whether those citations point to the right article, across languages.

[![CI](https://github.com/cerenozbakir/eu-lex-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/cerenozbakir/eu-lex-rag/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cerenozbakir/eu-lex-rag/blob/main/notebooks/colab_quickstart.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> 🚧 **Status: in active development.** The pipeline, tests and evaluation code are done; benchmark numbers and the hosted demo are being added (see [Roadmap](#roadmap)).

---

## Why this project

Legal and compliance teams in Europe work across languages: the regulation is published in 24 languages, but questions come in whatever language the user speaks. Plain keyword search fails across languages, and plain LLMs make up article numbers. This project explores how far a small, fully open-source stack gets on that problem, and **measures** it instead of eyeballing it.

## How it works

```
                ┌──────────── BM25 (keyword, per language) ───────────┐
question ──────►│                                                      ├─► RRF fusion ─► cross-encoder ─► top-k ─► LLM ─► answer + [citations]
 (EN/DE/TR)     └──── multilingual-e5 dense search (cross-lingual) ───┘               reranker
                                                                                   (bge-reranker-v2-m3)
```

| Stage | Choice | Why |
|---|---|---|
| Chunking | Split on EUR-Lex structure (article / recital / annex), then overlapping windows | Every chunk maps to a real citation like *Article 5* |
| Sparse retrieval | BM25 with light per-language stopwords | Exact legal terms ("social scoring", "Hochrisiko") |
| Dense retrieval | `intfloat/multilingual-e5-base` | Turkish question ↔ German/English passage in one vector space |
| Fusion | Reciprocal Rank Fusion | Rank-based, so BM25 and cosine scores never need calibrating |
| Reranking | `BAAI/bge-reranker-v2-m3` (multilingual cross-encoder) | Precision at the top, where the LLM reads |
| Generation | `Qwen2.5-1.5B-Instruct` (local) or any OpenAI-compatible API | Fits a free Colab T4; prompt forces inline `[n]` citations |

## Evaluation

Gold labels are **language-independent sections**: if an English question's answer is *Article 5*, retrieving *Artikel 5* from the German text counts as a hit. Reported metrics:

- **Retrieval:** Recall@k, nDCG@k, MRR@10, broken down by question language (EN / DE / TR)
- **Citations:** share of answers with a citation, citation precision (cited passage is gold), citation recall

The eval set is built by sampling articles and having an LLM write one question per article (`eurag make-qa`), cycling through EN/DE/TR, followed by a **manual check** of a sample.

### Results

*Coming soon: being run on Colab. The table will compare `bm25`, `dense`, `hybrid` and `hybrid + rerank` per language.*

| Config | Recall@5 (all) | EN | DE | TR | MRR@10 |
|---|---|---|---|---|---|
| BM25 | – | – | – | – | – |
| Dense (e5) | – | – | – | – | – |
| Hybrid (RRF) | – | – | – | – | – |
| Hybrid + rerank | – | – | – | – | – |

## Quickstart

**Colab (recommended):** click the badge above and run all cells on a T4 GPU.

**Local:**
```bash
pip install -e ".[models,app]"
eurag ingest --preset ai-act --langs en de   # download + chunk the AI Act
eurag build                                   # BM25 + embeddings
eurag ask "Which AI practices are prohibited?"
python app.py                                 # Gradio demo
```

No GPU? `eurag --embedder hashing build` and `eurag --embedder hashing ask "..." --llm extractive --no-rerank` run the whole pipeline on CPU with no model downloads (much lower quality; meant for development).

## Project structure

```
src/eurag/
  ingest.py     EUR-Lex HTML → structured, citable chunks
  eurlex.py     download acts by CELEX number (AI Act, GDPR, DSA presets)
  embed.py      multilingual-e5 wrapper + offline hashing baseline
  index.py      BM25 + dense index, save/load
  retrieve.py   hybrid retrieval with Reciprocal Rank Fusion
  rerank.py     cross-encoder reranking
  generate.py   citation-forcing prompt, local / API / extractive generators
  evaluate.py   section-level metrics, citation scores, synthetic QA generation
  cli.py        `eurag` command
app.py          Gradio demo (Colab / Hugging Face Spaces)
tests/          21 unit tests on EUR-Lex-shaped fixtures, run in CI
```

## Roadmap

- [x] Structure-aware EUR-Lex ingestion (EN/DE)
- [x] Hybrid retrieval (BM25 + multilingual dense + RRF) and cross-encoder reranking
- [x] Grounded generation with parsed citations
- [x] Cross-lingual evaluation framework + synthetic question generation
- [x] Tests + CI
- [ ] Run benchmark on the AI Act and publish results table
- [ ] Hand-verified test set (≥ 100 questions)
- [ ] Hosted demo on Hugging Face Spaces
- [ ] Answer faithfulness check (NLI- or LLM-judge-based)
- [ ] German compound splitting for BM25 ("Hochrisiko-KI-System" → parts) and its effect on recall
- [ ] Add GDPR and DSA to the corpus

## Limitations

- Synthetic questions favour wording close to the source; the hand-checked set is the more honest benchmark.
- This is a research project, **not legal advice**.

## License

MIT. EU legislation texts are © European Union, reused under the [EUR-Lex reuse policy](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html).
