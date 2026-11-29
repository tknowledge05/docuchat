"""Answer generation: the "G" in RAG.

The retrieved chunks are pasted into the prompt as numbered sources, and the
model is told to answer only from them and cite them like [1]. Grounding the
answer this way is what keeps the model from making things up.
"""

from __future__ import annotations

import os
from typing import Protocol

from app.store import Hit

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite sources inline like [1] or [2][3]. If the sources do not contain the "
    "answer, say you couldn't find it in the documents. Be concise."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        where = h.chunk.doc_name + (f", page {h.chunk.page}" if h.chunk.page else "")
        blocks.append(f"[{i}] ({where})\n{h.chunk.text}")
    sources = "\n\n".join(blocks)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str) -> None:
        import anthropic

        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self._model = model

    def complete(self, system: str, prompt: str) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=800,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAILLM:
    def __init__(self, model: str) -> None:
        import openai

        self._client = openai.OpenAI()  # reads OPENAI_API_KEY
        self._model = model

    def complete(self, system: str, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=800,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


class ExtractiveLLM:
    """No-API fallback: returns the best-matching passage verbatim.

    Lets the app (and CI) run end-to-end without any API key.
    """

    def complete(self, system: str, prompt: str) -> str:
        body = prompt.split("Sources:\n\n", 1)[-1].split("\n\nQuestion:", 1)[0]
        first = body.split("\n\n[2] (", 1)[0]
        return "Most relevant passage (no LLM configured):\n\n" + first


def make_llm(provider: str, model: str) -> LLM:
    if provider == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLM(model)
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        return OpenAILLM(model)
    return ExtractiveLLM()
