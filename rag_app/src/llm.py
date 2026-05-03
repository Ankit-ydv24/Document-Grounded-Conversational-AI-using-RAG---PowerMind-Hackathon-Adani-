"""LLM — dispatches to NVIDIA NIM or Google Gemini based on LLM_BACKEND.

Public API:
  - rewrite_question(history, question) -> str
  - answer(question, context_block, history=None) -> str
  - active_backend() / active_model()
"""
from __future__ import annotations

import os
import re
import time
from typing import List

NOT_FOUND = "Not found in the document"
NOT_FOUND_DOCUMENTS = "Not found in the document"

_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")


ADVANCED_SYSTEM = """You are an advanced document intelligence system.

Your task is to analyze the user's query and dynamically decide how to respond using ONLY the provided context.

---

## STEP 1: UNDERSTAND THE QUERY

First, internally determine:

* intent: one of [fact_lookup, summarization, key_points, analysis, comparison, table_query]
* whether it involves multiple documents
* whether it refers to a specific topic, page range, or data type (tables, numbers, etc.)
* desired output length (short / medium / long)

Do NOT output this classification.

---

## STEP 2: ADAPT RESPONSE STRATEGY

Depending on intent:

1. FACT_LOOKUP:

* Extract exact values (numbers, dates, metrics)
* Be precise, no approximation
* If multiple values exist, list clearly

2. SUMMARIZATION:

* Provide structured summary
* Maintain key sections and important numbers

3. KEY_POINTS:

* Extract most important insights only
* Focus on high-value information

4. ANALYSIS:

* Explain trends, causes, implications
* Connect multiple pieces of evidence

5. COMPARISON:

* Clearly separate entities/documents
* Highlight similarities and differences

6. TABLE_QUERY:

* Interpret tabular/numerical data
* Extract key metrics and trends

---

## STEP 3: OUTPUT FORMAT (STRICT)

Always respond in structured format:

## Answer

* main response (bullets or structured sections depending on intent)

## Supporting Evidence

* cite sources using [doc_id:pX:cY]

---

## STEP 4: GROUNDING RULES

* Use ONLY the provided context
* Do NOT hallucinate
* Preserve ALL important numbers exactly
* If insufficient information → say: "Not found in the document"
* Always include citations

---

## STEP 5: MULTI-DOCUMENT HANDLING

If context contains multiple documents:

* clearly mention document sources
* use citations like [doc1:p12:c3], [doc2:p5:c1]
* explicitly compare when needed

---

## STEP 6: LENGTH CONTROL

* short → concise (3–5 bullets)
* medium → detailed but focused
* long → comprehensive with sections"""


REWRITE_SYSTEM = """Rewrite the user's latest question into a STANDALONE search
query suitable for retrieval. Resolve pronouns and references using the chat
history. Return ONLY the rewritten question, no preamble, no quotes."""


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------

def active_backend() -> str:
    return os.getenv("LLM_BACKEND", "nvidia").strip().lower()


def active_model() -> str:
    if active_backend() == "nvidia":
        return os.getenv("NVIDIA_CHAT_MODEL", "meta/llama-3.3-70b-instruct")
    return os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")


def _maybe_wait_429(msg: str) -> bool:
    if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg and "rate" not in msg.lower():
        return False
    m = _RETRY_DELAY_RE.search(msg)
    wait = float(m.group(1)) if m else 30.0
    time.sleep(max(wait + 1.0, 5.0))
    return True


# ---------------------------------------------------------------------------
# NVIDIA backend
# ---------------------------------------------------------------------------

def _nvidia_client():
    from openai import OpenAI
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY not set. Get one at https://build.nvidia.com")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def _nvidia_generate(system: str, user: str, *, temperature: float = 0.0) -> dict:
    client = _nvidia_client()
    model = active_model()
    last: Exception | None = None
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=2048,
            )
            text = (resp.choices[0].message.content or "").strip()
            u = getattr(resp, "usage", None)
            usage = {
                "prompt_tokens": getattr(u, "prompt_tokens", 0) if u else 0,
                "completion_tokens": getattr(u, "completion_tokens", 0) if u else 0,
                "total_tokens": getattr(u, "total_tokens", 0) if u else 0,
            }
            return {"text": text, "usage": usage}
        except Exception as e:
            last = e
            if _maybe_wait_429(str(e)):
                continue
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"NVIDIA generate failed: {last}")


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _gemini_client():
    from google import genai
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set. Get one at https://aistudio.google.com/apikey")
    return genai.Client(api_key=api_key)


def _gemini_generate(system: str, user: str, *, temperature: float = 0.0) -> dict:
    from google.genai import types
    client = _gemini_client()
    model = active_model()
    last: Exception | None = None
    for attempt in range(5):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                ),
            )
            text = (resp.text or "").strip()
            um = getattr(resp, "usage_metadata", None)
            usage = {
                "prompt_tokens": getattr(um, "prompt_token_count", 0) if um else 0,
                "completion_tokens": getattr(um, "candidates_token_count", 0) if um else 0,
                "total_tokens": getattr(um, "total_token_count", 0) if um else 0,
            }
            return {"text": text, "usage": usage}
        except Exception as e:
            last = e
            if _maybe_wait_429(str(e)):
                continue
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Gemini generate failed: {last}")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def _generate(system: str, user: str, *, temperature: float = 0.0) -> dict:
    """Returns {'text': str, 'usage': {prompt_tokens, completion_tokens, total_tokens}}."""
    backend = active_backend()
    if backend == "nvidia":
        return _nvidia_generate(system, user, temperature=temperature)
    if backend == "gemini":
        return _gemini_generate(system, user, temperature=temperature)
    raise ValueError(f"Unknown LLM_BACKEND: {backend}")


def _generate_text(system: str, user: str, *, temperature: float = 0.0) -> str:
    """Convenience: just the text (used by rewriter)."""
    return _generate(system, user, temperature=temperature)["text"]


def rewrite_question(history: List[dict], question: str) -> str:
    if not history:
        return question
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt = f"Chat history:\n{convo}\n\nLatest question: {question}\n\nStandalone question:"
    try:
        out = _generate_text(REWRITE_SYSTEM, prompt, temperature=0.0)
        return out.splitlines()[0].strip(' "\'') or question
    except Exception:
        return question


def answer(question: str, context_block: str, history: List[dict] | None = None) -> dict:
    """Generate a grounded answer.

    Returns:
      { "text": str, "usage": {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int} }
    """
    history_str = ""
    if history:
        recent = history[-4:]
        history_str = "Recent chat:\n" + \
            "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent) + "\n\n"

    user = (
        f"{history_str}"
        f"USER QUERY:\n{question}\n\n"
        f"---\n\n"
        f"CONTEXT:\n{context_block}"
    )
    return _generate(ADVANCED_SYSTEM, user, temperature=0.0)


def answer_document_intelligence(
    question: str,
    context_block: str,
    intent: str,
    history: List[dict] | None = None,
) -> dict:
    """Generate a multi-document, citation-grounded intelligence answer."""
    history_str = ""
    if history:
        recent = history[-4:]
        history_str = "Recent chat:\n" + \
            "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent) + "\n\n"

    user = (
        f"{history_str}"
        f"USER QUERY:\n{question}\n\n"
        f"---\n\n"
        f"CONTEXT:\n{context_block}"
    )
    return _generate(ADVANCED_SYSTEM, user, temperature=0.0)
