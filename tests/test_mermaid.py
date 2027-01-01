from dataclasses import dataclass

import pytest

from deepharness import Graph


@dataclass
class State:
    score: int = 0


def good(state: State) -> bool:
    return state.score >= 8


def _node(state: State) -> State:
    return state


def build(*names: str, start: str, end: str = "") -> Graph:
    graph = Graph(State)
    for name in names:
        graph.add(name=name, start=name == start, end=name == end)(_node)
    return graph


def test_a_whole_graph():
    graph = build("write", "review", "publish", start="write", end="publish")
    graph.connect("write", "review")
    graph.connect("review", "publish", condition=good)
    graph.connect("review", "write", loop=True, condition=lambda s: s.score < 8)
    assert graph.build().mermaid() == (
        "flowchart TD\n"
        '    n0(["write"])\n'
        '    n1["review"]\n'
        '    n2(["publish"])\n'
        "    n0 --> n1\n"
        '    n1 -->|"good"| n2\n'
        '    n1 -.->|"conditional"| n0'
    )


def test_an_unconditional_loop_has_no_label():
    graph = build("a", "b", start="a")
    graph.connect("a", "b", condition=good)
    graph.connect("b", "a", loop=True)
    assert "    n1 -.-> n0" in graph.build().mermaid().splitlines()


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("end", "end"),
        ("two words", "two words"),
        ('say "hi"', "say #quot;hi#quot;"),
        ("a]-->b", "a]--#gt;b"),
        ("<b>#1</b>", "#lt;b#gt;#35;1#lt;/b#gt;"),
        ("two\nlines", "two lines"),
        ("`code`", "#96;code#96;"),
        ("レビュー", "レビュー"),
    ],
)
def test_a_name_cannot_break_the_syntax(name, label):
    out = build(name, start=name).build().mermaid()
    assert out == f'flowchart TD\n    n0(["{label}"])'
