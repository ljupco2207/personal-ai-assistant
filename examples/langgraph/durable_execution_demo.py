from tempfile import TemporaryDirectory
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from personal_ai_assistant.orchestration.langgraph.checkpointing import build_checkpoint_graph, thread_config

def fail():
    raise RuntimeError("Simulated interruption")

def main():
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "checkpoints.sqlite")
        config = thread_config("durable-demo")
        with SqliteSaver.from_conn_string(path) as saver:
            graph = build_checkpoint_graph(saver, before_finish=fail)
            try:
                graph.invoke({"request": "REST API"}, config)
            except RuntimeError as exc:
                if str(exc) != "Simulated interruption":
                    raise
                print(exc)
        with SqliteSaver.from_conn_string(path) as saver:
            graph = build_checkpoint_graph(saver)
            print("Recovered:", graph.invoke(None, config))

if __name__ == "__main__":
    main()
