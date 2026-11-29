
from pathlib import Path


class ResourceAccessDeniedError(PermissionError):
    pass


class FileAccessPolicy:

    def __init__(
        self,
        allowed_root: Path,
    ) -> None:

        self._allowed_root = allowed_root.resolve(
            strict=True
        )

        if not self._allowed_root.is_dir():
            raise ValueError(
                "Allowed root must be a directory"
            )

    def authorize(self, requested_path: str) -> Path:

        path = Path(requested_path)

        if path.is_absolute():
            raise ResourceAccessDeniedError(
                "Absolute paths are not allowed"
            )

        resolved_path = (
            self._allowed_root / path
        ).resolve()

        if not resolved_path.is_relative_to(
            self._allowed_root
        ):
            raise ResourceAccessDeniedError(
                "Access outside workspace is denied"
            )

        return resolved_path
