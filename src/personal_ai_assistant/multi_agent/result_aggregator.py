from .task_execution_result import TaskExecutionResult, TaskStatus

class ResultAggregator:
    @staticmethod
    def aggregate(results: tuple[TaskExecutionResult, ...]) -> dict[str, str]:
        return {r.task_id: r.result.output for r in results
                if r.status == TaskStatus.SUCCESS and r.result is not None and r.result.output is not None}
