import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from personal_ai_assistant.orchestration.langgraph.checkpointing import build_checkpoint_graph, thread_config


def test_checkpoint_history():
    graph = build_checkpoint_graph()
    config = thread_config("one")
    result = graph.invoke({"request": "API"}, config)
    assert graph.get_state(config).values == result
    assert len(list(graph.get_state_history(config))) >= 2


def test_thread_isolation():
    graph = build_checkpoint_graph()
    for name in ("one", "two"):
        graph.invoke({"request": name}, thread_config(name))
    assert graph.get_state(thread_config("one")).values["request"] == "one"
    assert graph.get_state(thread_config("two")).values["request"] == "two"


def test_sqlite_recovery(tmp_path):
    path = str(tmp_path / "state.sqlite")
    config = thread_config("recover")
    calls = []
    def fail():
        raise RuntimeError("interrupted")
    with SqliteSaver.from_conn_string(path) as saver:
        graph = build_checkpoint_graph(saver, before_finish=fail, on_research=lambda: calls.append(1))
        with pytest.raises(RuntimeError, match="interrupted"):
            graph.invoke({"request": "API"}, config)
        assert graph.get_state(config).values["research"] == "Requirements: API"
    with SqliteSaver.from_conn_string(path) as saver:
        graph = build_checkpoint_graph(saver, on_research=lambda: calls.append(1))
        assert graph.invoke(None, config)["result"] == "Completed: Requirements: API"
    assert calls == [1]


def test_invalid_thread():
    with pytest.raises(ValueError):
        thread_config(" ")
