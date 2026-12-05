"""Grounded answer generation with numbered citations.

The model sees sources as [1] ... [k] and must cite them inline. We then parse
the citations back out, which lets the evaluation check that every claim is
attributed to a retrieved passage.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

import requests

from eurag.types import ScoredChunk

SYSTEM_PROMPT = (
    "You are a careful assistant for EU legislation. Answer ONLY from the numbered sources. "
    "Cite every claim with its source number in square brackets, e.g. [2]. "
    "If the sources do not contain the answer, say so plainly instead of guessing. "
    "Answer in the language of the question, even if the sources are in another language. "
    "Be concise: at most 6 sentences."
)

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def format_sources(hits: list[ScoredChunk], max_chars: int = 1500) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        text = h.chunk.text if len(h.chunk.text) <= max_chars else h.chunk.text[:max_chars] + " …"
        blocks.append(f"[{i}] {h.chunk.label}\n{text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[ScoredChunk]) -> list[dict[str, str]]:
    user = f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Return the distinct, valid source numbers cited in `text`, in order of first use."""
    seen: list[int] = []
    for group in _CITE.findall(text):
        for num in group.split(","):
            i = int(num)
            if 1 <= i <= n_sources and i not in seen:
                seen.append(i)
    return seen


class Generator(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str: ...


class HFGenerator:
    """Local instruction-tuned model via transformers. Qwen2.5-1.5B fits a free Colab T4."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens: int = 384,
        device_map: str = "auto",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=device_map,
        )
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict[str, str]]) -> str:
        import torch

        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(
            out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()


class OpenAICompatibleGenerator:
    """Any server speaking the OpenAI chat API (vLLM, Ollama, Together, OpenAI ...)."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
    ):
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, messages: list[dict[str, str]]) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class ExtractiveGenerator:
    """No-LLM fallback: returns the top passage with a citation. Useful for tests and CPU demos."""

    def generate(self, messages: list[dict[str, str]]) -> str:
        user = messages[-1]["content"]
        m = re.search(r"\[1\] [^\n]*\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.DOTALL)
        if not m:
            return "The sources do not contain an answer."
        first = re.split(r"(?<=[.;])\s", m.group(1).strip(), maxsplit=1)[0]
        return f"{first} [1]"
