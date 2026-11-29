
class ToolError(Exception):
    """Base exception for tool-related errors."""


class ToolNotFoundError(ToolError):
    """Raised when a tool is not registered."""


class ToolValidationError(ToolError):
    """Raised when tool arguments are invalid."""


class ToolExecutionError(ToolError):
    """Raised when tool execution fails."""


class ToolTimeoutError(ToolExecutionError):
    """Raised when a tool exceeds its execution deadline."""
