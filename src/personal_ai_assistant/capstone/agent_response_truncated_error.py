
class AgentResponseTruncatedError(RuntimeError):
    """Raised when the model reaches its output token limit."""

    def __init__(self, max_output_tokens: int) -> None:
        self.max_output_tokens = max_output_tokens

        super().__init__(
            "The model response was truncated after "
            f"reaching the {max_output_tokens} token limit."
        )
