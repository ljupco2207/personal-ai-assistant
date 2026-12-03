
import re

from personal_ai_assistant.memory.memory_candidate import (
    MemoryCandidate,
)


class MemoryCandidateFilter:

    SENSITIVE_PATTERNS = (
        r"\bsk-[a-zA-Z0-9_-]{10,}",
        r"\bghp_[a-zA-Z0-9]{10,}",
        r"\bAKIA[A-Z0-9]{16}\b",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"\b(?:password|passwd|api[_ -]?key|"
        r"access[_ -]?token|secret)\s*[:=]\s*\S+",
    )

    def __init__(
        self,
        min_importance: float = 0.6,
        min_confidence: float = 0.8,
    ) -> None:

        if not 0 <= min_importance <= 1:
            raise ValueError(
                "min_importance must be between 0 and 1"
            )

        if not 0 <= min_confidence <= 1:
            raise ValueError(
                "min_confidence must be between 0 and 1"
            )

        self.min_importance = min_importance
        self.min_confidence = min_confidence

    def filter(
        self,
        candidates: list[MemoryCandidate],
        user_messages: list[str],
    ) -> list[MemoryCandidate]:

        accepted: list[MemoryCandidate] = []

        seen: set[tuple[str, str, str]] = set()

        for candidate in candidates:

            if candidate.importance < self.min_importance:
                continue

            if candidate.confidence < self.min_confidence:
                continue

            if not self._has_evidence(
                candidate,
                user_messages,
            ):
                continue

            if self._contains_sensitive_data(candidate):
                continue

            identity = (
                candidate.memory_type.value,
                candidate.key,
                candidate.content.casefold(),
            )

            if identity in seen:
                continue

            seen.add(identity)
            accepted.append(candidate)

        return accepted

    @staticmethod
    def _has_evidence(
        candidate: MemoryCandidate,
        user_messages: list[str],
    ) -> bool:

        return any(
            candidate.evidence in message
            for message in user_messages
        )

    def _contains_sensitive_data(
        self,
        candidate: MemoryCandidate,
    ) -> bool:

        text = (
            f"{candidate.key}\n"
            f"{candidate.content}\n"
            f"{candidate.evidence}"
        )

        return any(
            re.search(pattern, text, re.IGNORECASE)
            is not None
            for pattern in self.SENSITIVE_PATTERNS
        )
