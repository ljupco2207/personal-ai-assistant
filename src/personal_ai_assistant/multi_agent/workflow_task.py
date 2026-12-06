from dataclasses import dataclass

@dataclass(frozen=True)
class WorkflowTask:
    task_id: str
    task: str
    dependencies: tuple[str, ...] = ()
    context: str = ""

    def __post_init__(self):
        for value in (self.task_id, self.task):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Expected nonblank task ID and task")
        if not isinstance(self.context, str):
            raise ValueError("Invalid context")
        if not isinstance(self.dependencies, tuple) or any(not isinstance(d, str) or not d.strip() for d in self.dependencies):
            raise ValueError("Invalid dependencies")
        if len(set(self.dependencies)) != len(self.dependencies) or self.task_id in self.dependencies:
            raise ValueError("Duplicate or self dependency")
