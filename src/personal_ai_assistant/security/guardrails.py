"""Bounded text and configured literal secret redaction, not injection detection."""
def validate_input(text: str, max_chars: int = 20000) -> str:
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError('Invalid limit')
    if not isinstance(text, str) or not text.strip() or len(text) > max_chars:
        raise ValueError('Invalid input')
    return text


def redact_output(text: str, secrets: tuple[str, ...]) -> str:
    if not isinstance(text, str) or any(not isinstance(s, str) or not s for s in secrets):
        raise ValueError('Invalid redaction configuration')
    for secret in sorted(set(secrets), key=len, reverse=True):
        text = text.replace(secret, '[REDACTED]')
    return text
