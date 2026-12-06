from dataclasses import dataclass
from .workflow_task import WorkflowTask
from .dependency_graph import DependencyGraph

@dataclass(frozen=True)
class WorkflowPlan:
    tasks: tuple[WorkflowTask, ...]

    def __post_init__(self):
        if not isinstance(self.tasks, tuple):
            raise ValueError("Tasks must be a tuple")
        DependencyGraph(self.tasks)
