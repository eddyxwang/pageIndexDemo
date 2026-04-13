"""Vectorless Reasoning-based Retriever — PageIndex style.

Mimics how a human navigates a document:
1. Read the ToC (node summaries) to understand structure
2. LLM selects the most relevant section
3. Extract information from that section
4. Check if information is sufficient — if not, pick another section
5. Answer once enough context is gathered
"""
import json
import os
from dataclasses import dataclass, field

from openai import OpenAI
from dotenv import load_dotenv

from .loader import FlatNode
from .tree_index import TreeIndex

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


@dataclass
class NavigationStep:
    """One step in the reasoning trace."""
    step_num: int
    action: str           # "select_section" | "extract_info" | "answer"
    node_id: str | None
    node_title: str | None
    breadcrumb: str | None
    pages: str | None
    reasoning: str        # LLM's explanation for this step
    extracted_info: str   # info extracted from this section


@dataclass
class ReasoningResult:
    """Final result from the reasoning-based retrieval."""
    answer: str
    steps: list[NavigationStep] = field(default_factory=list)
    sections_visited: list[str] = field(default_factory=list)
    total_steps: int = 0


def _build_toc(nodes: list[FlatNode], tree: TreeIndex) -> str:
    """Build a Table of Contents string from the document tree."""
    lines = []
    for node in nodes:
        indent = "  " * node.depth
        pages = f"p.{node.start_index}-{node.end_index}"
        breadcrumb = " > ".join(tree.get_breadcrumb(node.node_id))
        summary_preview = node.summary[:200].replace("\n", " ").strip()
        lines.append(
            f"{indent}[{node.node_id}] {node.title} ({pages})\n"
            f"{indent}  Path: {breadcrumb}\n"
            f"{indent}  Summary: {summary_preview}..."
        )
    return "\n".join(lines)


def _select_section(question: str, toc: str, visited: list[str], gathered_info: str) -> dict:
    """Ask LLM to select the next section to read, or decide info is sufficient."""
    visited_str = ", ".join(visited) if visited else "None"
    gathered_str = gathered_info if gathered_info else "No information gathered yet."

    prompt = f"""You are navigating a document to answer a question. You have a Table of Contents with section summaries.

## Question
{question}

## Table of Contents
{toc}

## Already Visited Sections
{visited_str}

## Information Gathered So Far
{gathered_str}

## Your Task
Decide what to do next:
1. If you have gathered SUFFICIENT information to fully answer the question, respond with action "answer".
2. If you need more information, select the MOST RELEVANT unvisited section by its node_id.

Respond in JSON format ONLY:
- To select a section: {{"action": "select_section", "node_id": "XXXX", "reasoning": "why this section is likely relevant"}}
- To answer: {{"action": "answer", "reasoning": "why the gathered information is sufficient"}}"""

    client = _get_client()
    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=300,
    )
    content = resp.choices[0].message.content or ""
    # Try to extract JSON from the response
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Try to find JSON in the response text
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(content[start:end])
        return {"action": "answer", "reasoning": "Failed to parse LLM response, answering with gathered info."}


def _extract_info(question: str, node: FlatNode, tree: TreeIndex) -> str:
    """Ask LLM to extract relevant information from a section's full text."""
    breadcrumb = " > ".join(tree.get_breadcrumb(node.node_id))

    # Include children summaries for context
    children = tree.get_children(node.node_id)
    children_info = ""
    if children:
        children_info = "\n\nThis section has the following subsections:\n"
        for c in children:
            children_info += f"- [{c.node_id}] {c.title}: {c.summary[:150]}...\n"

    prompt = f"""You are extracting information from a document section to answer a question.

## Question
{question}

## Section: {node.title}
Path: {breadcrumb}
Pages: p.{node.start_index}-{node.end_index}
{children_info}

## Section Content
{node.text[:6000]}

## Your Task
Extract ALL information from this section that is relevant to answering the question.
- Be specific: include exact numbers, names, dates, steps, conditions.
- If this section references other sections, note which ones.
- If this section contains NO relevant information, say "No relevant information found."
- Cite the page numbers where the information comes from."""

    client = _get_client()
    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=800,
    )
    return resp.choices[0].message.content or "No information extracted."


def _generate_answer(question: str, gathered_info: str, sections_visited: list[str]) -> str:
    """Generate the final answer using all gathered information."""
    prompt = f"""You are a document analysis assistant. Answer the question using ONLY the information gathered from the document sections below.

## Question
{question}

## Gathered Information
{gathered_info}

## Instructions
- Answer comprehensively based on the gathered information.
- Cite page numbers (e.g., [p.5-7]) for every claim.
- If the information is insufficient for a complete answer, say so explicitly.
- Structure your answer clearly with headers or bullet points if appropriate."""

    client = _get_client()
    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1500,
    )
    return resp.choices[0].message.content or "Unable to generate answer."


class ReasoningRetriever:
    """Vectorless, reasoning-based retriever following PageIndex approach."""

    def __init__(self, nodes: list[FlatNode], tree: TreeIndex, doc_name: str):
        self.nodes = nodes
        self.tree = tree
        self.doc_name = doc_name
        self._node_map = {n.node_id: n for n in nodes}
        self._toc = _build_toc(nodes, tree)

    def retrieve_and_answer(self, question: str, max_iterations: int = 5) -> ReasoningResult:
        """Iteratively navigate the document to answer the question."""
        visited: list[str] = []
        gathered_info = ""
        steps: list[NavigationStep] = []
        step_num = 0

        for iteration in range(max_iterations):
            # Step 1: LLM decides what to do next
            decision = _select_section(question, self._toc, visited, gathered_info)
            action = decision.get("action", "answer")
            reasoning = decision.get("reasoning", "")

            if action == "answer":
                # LLM says we have enough info — generate final answer
                step_num += 1
                steps.append(NavigationStep(
                    step_num=step_num,
                    action="answer",
                    node_id=None,
                    node_title=None,
                    breadcrumb=None,
                    pages=None,
                    reasoning=reasoning,
                    extracted_info="",
                ))
                break

            # action == "select_section"
            node_id = decision.get("node_id", "")
            node = self._node_map.get(node_id)
            if not node or node_id in visited:
                # Bad selection or revisit — try to answer with what we have
                step_num += 1
                steps.append(NavigationStep(
                    step_num=step_num,
                    action="answer",
                    node_id=node_id,
                    node_title="(invalid or already visited)",
                    breadcrumb=None,
                    pages=None,
                    reasoning=f"Section {node_id} invalid or already visited. Answering with gathered info.",
                    extracted_info="",
                ))
                break

            # Step 2: Extract info from the selected section
            visited.append(node_id)
            extracted = _extract_info(question, node, self.tree)
            breadcrumb = " > ".join(self.tree.get_breadcrumb(node_id))
            pages = f"p.{node.start_index}-{node.end_index}"

            step_num += 1
            steps.append(NavigationStep(
                step_num=step_num,
                action="select_section",
                node_id=node_id,
                node_title=node.title,
                breadcrumb=breadcrumb,
                pages=pages,
                reasoning=reasoning,
                extracted_info=extracted,
            ))

            gathered_info += f"\n\n### From: {node.title} ({pages})\nPath: {breadcrumb}\n{extracted}"

        # Generate final answer
        answer = _generate_answer(question, gathered_info, visited)

        return ReasoningResult(
            answer=answer,
            steps=steps,
            sections_visited=visited,
            total_steps=len(steps),
        )
