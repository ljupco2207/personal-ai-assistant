
import asyncio

from typing import Any

from pydantic import BaseModel, Field, ConfigDict

from personal_ai_assistant.capstone.resource_policy import (
    FileAccessPolicy,
)


class ReadFileArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        max_length=1024,
        description="Relative path inside the workspace",
    )


class ReadFileTool:

    ALLOWED_EXTENSIONS = frozenset({
        ".txt",
        ".md",
        ".json",
    })

    MAX_FILE_SIZE = 100 * 1024

    def __init__(
        self,
        access_policy: FileAccessPolicy,
    ) -> None:

        self._access_policy = access_policy

    async def execute(
        self,
        arguments: ReadFileArguments,
    ) -> dict[str, Any]:

        return await asyncio.to_thread(
            self._read_file,
            arguments.path,
        )

    def _read_file(
        self,
        requested_path: str,
    ) -> dict[str, Any]:

        path = self._access_policy.authorize(
            requested_path
        )

        if not path.is_file():
            raise ValueError(
                "Requested resource is not a regular file"
            )

        if path.suffix.lower() not in self.ALLOWED_EXTENSIONS:
            raise ValueError(
                "File type is not supported"
            )

        if path.stat().st_size > self.MAX_FILE_SIZE:
            raise ValueError(
                "File exceeds maximum allowed size"
            )

        with path.open("rb") as file:
            data = file.read(self.MAX_FILE_SIZE + 1)

        if len(data) > self.MAX_FILE_SIZE:
            raise ValueError(
                "File exceeds maximum allowed size"
            )

        content = data.decode("utf-8")

        return {
            "path": requested_path,
            "content": content,
            "size_bytes": len(data),
        }
