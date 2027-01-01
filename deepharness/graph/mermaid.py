"""Mermaid renderer for a built graph, for READMEs, pull requests and docs.

The box drawing in diagram.py needs a terminal and grows too wide for a large
graph. Mermaid text is laid out by whatever displays it, so crossing edges and
loops between parallel branches come out right without any routing here.
"""

from __future__ import annotations

from collections.abc import Sequence

from .builder import Condition, NodeSpec, condition_name

_ESCAPES = str.maketrans(
    {
        "#": "#35;",
        "&": "#amp;",
        '"': "#quot;",
        "<": "#lt;",
        ">": "#gt;",
        "`": "#96;",
        "\n": " ",
    }
)


def _quoted(text: str) -> str:
    """Quote a label so that no character in it is read as Mermaid syntax."""
    return f'"{text.translate(_ESCAPES)}"'


def _label(condition: Condition | None) -> str:
    if condition is None:
        return ""
    return f"|{_quoted(condition_name(condition) or 'conditional')}|"


def to_mermaid(
    nodes: dict[str, NodeSpec],
    predecessors: dict[str, list[tuple[str, Condition | None]]],
    loops: Sequence[tuple[str, str, Condition | None, frozenset[str]]] = (),
) -> str:
    """Render the graph as a Mermaid flowchart.

    Nodes are numbered rather than identified by name: a name can be any
    string, and some valid ones, such as "end", are Mermaid keywords.
    """
    ids = {name: f"n{index}" for index, name in enumerate(nodes)}
    lines = ["flowchart TD"]
    for name, spec in nodes.items():
        left, right = ("([", "])") if spec.start or spec.end else ("[", "]")
        lines.append(f"    {ids[name]}{left}{_quoted(name)}{right}")
    for target, sources in predecessors.items():
        for source, condition in sources:
            lines.append(f"    {ids[source]} -->{_label(condition)} {ids[target]}")
    for source, target, condition, _body in loops:
        lines.append(f"    {ids[source]} -.->{_label(condition)} {ids[target]}")
    return "\n".join(lines)
