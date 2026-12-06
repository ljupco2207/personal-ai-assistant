from enum import StrEnum


class MessageType(StrEnum):
    TASK_REQUEST = 'task_request'
    TASK_RESULT = 'task_result'
    ERROR = 'error'
    FEEDBACK = 'feedback'
    STATUS_UPDATE = 'status_update'
