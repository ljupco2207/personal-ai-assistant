"""Allow only bounded, non-sensitive outcome metadata."""
SAFE_STATUSES = frozenset({'success', 'failed', 'completed', 'timeout', 'skipped', 'cancelled', 'raised', 'unknown'})


def resolve_status(result, status_resolver=None):
    try:
        status = (status_resolver(result) if status_resolver is not None else
                  ('failed' if getattr(result, 'is_success', True) is False else 'success'))
        return status if type(status) is str and status in SAFE_STATUSES else 'unknown'
    except Exception:
        return 'unknown'
