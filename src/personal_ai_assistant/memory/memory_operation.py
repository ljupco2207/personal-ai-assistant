
from enum import StrEnum


class MemoryOperation(StrEnum):
    ADD = "add"
    UPDATE = "update"
    NOOP = "noop"
    SUPERSEDE = "supersede"
    DEACTIVATE = "deactivate"
    DELETE = "delete"
