from .workflow_task import WorkflowTask

class DependencyGraph:
    def __init__(self, tasks: tuple[WorkflowTask, ...]):
        if not tasks or any(not isinstance(t, WorkflowTask) for t in tasks):
            raise ValueError("Expected tasks")
        self.tasks = tuple(tasks)
        ids = {t.task_id for t in tasks}
        if len(ids) != len(tasks):
            raise ValueError("Duplicate task ID")
        if any(set(t.dependencies) - ids for t in tasks):
            raise ValueError("Unknown dependency")
        remaining = list(tasks)
        done = set()
        while remaining:
            ready = [t for t in remaining if set(t.dependencies) <= done]
            if not ready:
                raise ValueError("Circular dependency")
            done.update(t.task_id for t in ready)
            remaining = [t for t in remaining if t.task_id not in done]
