"""Validated evidence graphs and deterministic semantic cuts."""
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop, heappush
import json
from types import MappingProxyType

ROLES = frozenset("""
background prior_work motivation problem gap direction hypothesis insight
method_overview method_detail setup result analysis limitation future_direction
contribution critique fix
""".split())


def digest(value):
    """Canonical JSON content identity (no non-finite numeric values)."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Node:
    id: str
    role: str
    text: str
    parents: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("node needs an ID")
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role}")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("empty evidence")
        if not isinstance(self.parents, tuple) or any(
            not isinstance(p, str) for p in self.parents
        ) or len(set(self.parents)) != len(self.parents):
            raise ValueError("invalid parent list")


class PaperGraph:
    def __init__(self, paper_id, source, nodes):
        if not all(isinstance(s, str) and s.strip() for s in (paper_id, source)):
            raise ValueError("paper identity and source required")
        self.paper_id, self.source = paper_id, source
        nodes = tuple(nodes)
        self.nodes = MappingProxyType({n.id: n for n in nodes})
        if not nodes or len(self.nodes) != len(nodes):
            raise ValueError("empty graph or duplicate node IDs")
        children = {n.id: [] for n in nodes}
        indegree = {}
        for n in nodes:
            indegree[n.id] = len(n.parents)
            for p in n.parents:
                if p not in children:
                    raise ValueError(f"missing parent {p}")
                children[p].append(n.id)
        ready = [k for k, v in indegree.items() if not v]
        heapify(ready)
        order = []
        while ready:
            k = heappop(ready)
            order.append(k)
            for child in children[k]:
                indegree[child] -= 1
                if not indegree[child]:
                    heappush(ready, child)
        if len(order) != len(nodes):
            raise ValueError("cycle in evidence graph")
        self.order = tuple(order)
        self.children = MappingProxyType({k: tuple(sorted(v)) for k, v in children.items()})
        self.fingerprint = digest([paper_id, source, [
            [n.id, n.role, n.text, sorted(n.parents)]
            for n in sorted(nodes, key=lambda n: n.id)
        ]])

    @classmethod
    def from_dict(cls, data):
        return cls(data["paper_id"], data["source"], [
            Node(n["id"], n["role"], n["text"], tuple(n.get("parents", ())))
            for n in data["nodes"]
        ])

    def select(self, roles):
        return tuple(k for k in self.order if self.nodes[k].role in roles)

    def descendants(self, ids):
        seen, todo = set(ids), list(ids)
        while todo:
            for child in self.children[todo.pop()]:
                if child not in seen:
                    seen.add(child)
                    todo.append(child)
        return seen


@dataclass(frozen=True)
class Cut:
    operation: str
    context: tuple[str, ...]
    evidence: tuple[str, ...]
    paper_id: str
    graph_hash: str

    @property
    def id(self):
        return digest([self.operation, self.context, self.evidence,
                       self.paper_id, self.graph_hash])


def compile_cuts(g):
    """PESTO-inspired rules; reject context downstream of known answers."""
    out = {}
    def add(op, c, a):
        c, a = tuple(sorted(set(c))), tuple(sorted(set(a)))
        if not c or not a or set(c) & g.descendants(a):
            return
        cut = Cut(op, c, a, g.paper_id, g.fingerprint)
        out[cut.id] = cut

    def local(op, ctx, targets, fallback=True):
        pool = g.select(ctx)
        for target in g.select(targets):
            parents = tuple(p for p in g.nodes[target].parents if p in pool)
            add(op, parents or (pool if fallback else ()), (target,))

    def paper(op, ctx, targets):
        add(op, g.select(ctx), g.select(targets))

    local("direction_to_idea", {"direction", "motivation"}, {"insight", "hypothesis"})
    local("literature_to_gap", {"prior_work"}, {"gap"})
    local("gap_to_method", {"gap", "problem", "motivation", "method_overview"},
          {"method_detail", "method_overview"})
    paper("method_to_experiments", {"method_overview", "method_detail"}, {"setup", "result"})
    local("setup_to_results", {"setup"}, {"result"}, False)
    local("results_to_analysis", {"result"}, {"analysis"})
    local("method_to_critique", {"method_overview", "method_detail"}, {"critique"})
    local("critique_to_fix", {"critique"}, {"fix"})
    background = g.select({"background"})
    for target in g.select({"method_detail"}):
        if set(g.nodes[target].parents) & set(background):
            add("background_to_detail", background, (target,))
    local("hypothesis_to_result", {"hypothesis"}, {"result"}, False)
    paper("results_to_limitations", {"result"}, {"limitation", "future_direction"})
    paper("direction_to_contribution", {"problem", "motivation", "gap"}, {"contribution"})
    return tuple(sorted(out.values(), key=lambda c: (c.operation, c.id)))


def materialize(g, cut):
    """Preserve separate context/reference fields; never infer factual answers."""
    if cut.graph_hash != g.fingerprint or cut.paper_id != g.paper_id:
        raise ValueError("cut belongs to another graph")
    if cut not in compile_cuts(g):
        raise ValueError("unrecognized cut")
    return _materialize_verified(g, cut)


def _materialize_verified(g, cut):
    return {
        "id": cut.id, "paper_id": g.paper_id, "source": g.source,
        "graph_hash": g.fingerprint, "operation": cut.operation,
        "context": [{"id": k, "text": g.nodes[k].text} for k in cut.context],
        "reference_evidence": [{"id": k, "text": g.nodes[k].text} for k in cut.evidence],
    }


def compile_records(g):
    """Compile once per graph, rather than revalidating every generated cut."""
    return tuple(_materialize_verified(g, cut) for cut in compile_cuts(g))
