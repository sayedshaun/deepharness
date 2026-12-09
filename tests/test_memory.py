"""Long-term memory: facts outlive the connection and stay apart per namespace."""

import threading

import pytest

from deepharness.tools import SqliteMemory


@pytest.fixture
def memory(tmp_path):
    store = SqliteMemory(tmp_path / "memory.db")
    yield store
    store.close()


def test_facts_survive_reopening(tmp_path):
    first = SqliteMemory(tmp_path / "memory.db")
    first.add("shaun", "The user is vegetarian.")
    first.close()

    second = SqliteMemory(tmp_path / "memory.db")
    assert second.recent("shaun") == ["The user is vegetarian."]
    second.close()


def test_namespaces_are_kept_apart(memory):
    memory.add("shaun", "The user is vegetarian.")
    memory.add("rahim", "The user eats fish.")

    assert memory.recent("rahim") == ["The user eats fish."]
    assert memory.search("rahim", "vegetarian") == []


def test_recent_is_newest_first_and_limited(memory):
    for n in range(5):
        memory.add("shaun", f"fact {n}")

    assert memory.recent("shaun", limit=3) == ["fact 4", "fact 3", "fact 2"]


def test_search_matches_any_word_best_first(memory):
    memory.add("shaun", "The user lives in Dhaka.")
    memory.add("shaun", "The user is allergic to peanuts.")
    memory.add("shaun", "Peanuts, even a trace of peanuts, are dangerous.")

    assert memory.search("shaun", "peanuts")[0].startswith("Peanuts")
    assert set(memory.search("shaun", "Dhaka allergic")) == {
        "The user lives in Dhaka.",
        "The user is allergic to peanuts.",
    }
    assert memory.search("shaun", "peanuts", limit=1) == [
        "Peanuts, even a trace of peanuts, are dangerous."
    ]


@pytest.mark.parametrize("query", ['" OR namespace:*', "NEAR(a b", "a AND", "*", ""])
def test_search_never_reads_the_query_as_fts_syntax(memory, query):
    memory.add("shaun", "The user is vegetarian.")

    assert memory.search("shaun", query) == []


def test_usable_from_other_threads(memory):
    worker = threading.Thread(target=memory.add, args=("shaun", "Saved in a thread."))
    worker.start()
    worker.join()

    assert memory.recent("shaun") == ["Saved in a thread."]
