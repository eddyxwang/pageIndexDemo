"""LLM utilities for the PageIndex vectorless RAG demo.

The main reasoning logic lives in retriever.py.
This module provides the naive (vector-style) baseline for comparison.
"""
import json
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    return _client


def naive_rag_answer(question: str, chunks: list[str]) -> str:
    """Baseline: dump all chunks into context and ask LLM to answer.

    This simulates a traditional vector-based RAG approach where
    fixed-size chunks are retrieved and concatenated as context.
    """
    context = "\n\n---\n\n".join(
        f"**Chunk #{i+1}:**\n{chunk}" for i, chunk in enumerate(chunks)
    )

    prompt = f"""You are a document analysis assistant. Answer the question based ONLY on the text chunks below.

## Text Chunks
{context}

## Question
{question}

## Instructions
- Answer based only on the provided chunks.
- Reference chunk numbers when citing information.
- If the chunks don't contain enough information, say so."""

    client = _get_client()
    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1500,
    )
    return resp.choices[0].message.content or "Unable to generate answer based on the provided chunks."


def naive_chunk_document(nodes, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Simulate traditional RAG: concatenate all text then split into fixed chunks."""
    all_text = "\n\n".join(n.text for n in nodes)
    chunks = []
    i = 0
    while i < len(all_text):
        end = min(i + chunk_size, len(all_text))
        chunks.append(all_text[i:end])
        i += chunk_size - overlap
    return chunks


def naive_retrieve_chunks(question: str, chunks: list[str], top_k: int = 5) -> list[tuple[int, str]]:
    """Simulate vector retrieval by asking LLM to pick the most relevant chunks.

    For fairness in the demo comparison, we use the same LLM to select
    chunks (since we removed the embedding dependency). This is actually
    MORE generous to the naive approach than real vector search.
    """
    chunk_previews = "\n".join(
        f"[{i}] {chunk[:120]}..." for i, chunk in enumerate(chunks)
    )

    prompt = f"""Given this question, select the {top_k} most relevant chunk numbers.

## Question
{question}

## Available Chunks (showing first 120 chars each)
{chunk_previews}

Respond with a JSON array of chunk indices, e.g. [3, 7, 12, 0, 5]"""

    client = _get_client()
    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=100,
    )

    try:
        content = resp.choices[0].message.content or "[]"
        # Try to find JSON in the response
        start = content.find("[")
        end = content.rfind("]") + 1
        if start >= 0 and end > start:
            result = json.loads(content[start:end])
        else:
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                result = json.loads(content[start:end])
                result = result if isinstance(result, list) else result.get("indices", result.get("chunks", []))
            else:
                result = []
        indices = [int(i) for i in result if 0 <= int(i) < len(chunks)][:top_k]
    except (json.JSONDecodeError, ValueError, TypeError):
        indices = list(range(min(top_k, len(chunks))))

    return [(i, chunks[i]) for i in indices]
