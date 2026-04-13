"""Load PageIndex JSON and flatten the recursive tree into a flat node list."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEMO_DOC_DIR = Path(__file__).parent.parent / "demo_doc"

DOC_FILES = {
    "Basel MAR21": "document-structure-pi-cmnra4kac0hnj01pgup95flle.json",
    "HSBC Interim Report 2025": "document-structure-pi-cmnr9slc00hdr01pgaw84thvo.json",
}


@dataclass
class FlatNode:
    node_id: str
    title: str
    summary: str
    text: str
    start_index: int
    end_index: int
    depth: int
    parent_id: str | None
    children_ids: list[str] = field(default_factory=list)
    doc_name: str = ""


def _flatten(nodes: list[dict], depth: int, parent_id: str | None, doc_name: str) -> list[FlatNode]:
    result = []
    for node in nodes:
        nid = node["node_id"]
        children = node.get("nodes", [])
        flat = FlatNode(
            node_id=nid,
            title=node["title"],
            summary=node.get("summary", ""),
            text=node.get("text", ""),
            start_index=node.get("start_index", 0),
            end_index=node.get("end_index", 0),
            depth=depth,
            parent_id=parent_id,
            children_ids=[c["node_id"] for c in children],
            doc_name=doc_name,
        )
        result.append(flat)
        if children:
            result.extend(_flatten(children, depth + 1, nid, doc_name))
    return result


def load_document(doc_name: str) -> list[FlatNode]:
    filename = DOC_FILES[doc_name]
    path = DEMO_DOC_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return _flatten(raw, depth=0, parent_id=None, doc_name=doc_name)


def load_all_documents() -> dict[str, list[FlatNode]]:
    return {name: load_document(name) for name in DOC_FILES}
