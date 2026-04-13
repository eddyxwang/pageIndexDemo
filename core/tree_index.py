"""Hierarchical tree operations: breadcrumbs, parent/child/sibling lookups."""
from .loader import FlatNode


class TreeIndex:
    def __init__(self, nodes: list[FlatNode]):
        self._by_id: dict[str, FlatNode] = {n.node_id: n for n in nodes}

    def get(self, node_id: str) -> FlatNode | None:
        return self._by_id.get(node_id)

    def get_parent(self, node_id: str) -> FlatNode | None:
        node = self._by_id.get(node_id)
        if node and node.parent_id:
            return self._by_id.get(node.parent_id)
        return None

    def get_children(self, node_id: str) -> list[FlatNode]:
        node = self._by_id.get(node_id)
        if not node:
            return []
        return [self._by_id[cid] for cid in node.children_ids if cid in self._by_id]

    def get_siblings(self, node_id: str) -> list[FlatNode]:
        node = self._by_id.get(node_id)
        if not node or not node.parent_id:
            return []
        parent = self._by_id[node.parent_id]
        return [self._by_id[cid] for cid in parent.children_ids if cid != node_id and cid in self._by_id]

    def get_breadcrumb(self, node_id: str) -> list[str]:
        """Return title path from root to this node."""
        path = []
        current = self._by_id.get(node_id)
        while current:
            path.append(current.title)
            current = self._by_id.get(current.parent_id) if current.parent_id else None
        path.reverse()
        return path
