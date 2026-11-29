
import pytest

from pydantic import ValidationError

from personal_ai_assistant.capstone.read_file_tool import (
    ReadFileArguments,
    ReadFileTool,
)

from personal_ai_assistant.capstone.resource_policy import (
    FileAccessPolicy,
    ResourceAccessDeniedError,
)


@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "workspace"
    directory.mkdir()

    return directory


@pytest.fixture
def read_file_tool(workspace):
    policy = FileAccessPolicy(workspace)

    return ReadFileTool(policy)


# 1. Read text file

@pytest.mark.asyncio
async def test_read_text_file(workspace, read_file_tool):
    file = workspace / "notes.txt"
    file.write_text("Hello AI", encoding="utf-8")

    result = await read_file_tool.execute(
        ReadFileArguments(path="notes.txt")
    )

    assert result == {
        "path": "notes.txt",
        "content": "Hello AI",
        "size_bytes": 8,
    }


# 2. Read Markdown file

@pytest.mark.asyncio
async def test_read_markdown_file(workspace, read_file_tool):
    file = workspace / "notes.md"
    file.write_text("# Meeting notes", encoding="utf-8")

    result = await read_file_tool.execute(
        ReadFileArguments(path="notes.md")
    )

    assert result["content"] == "# Meeting notes"


# 3. Read JSON file

@pytest.mark.asyncio
async def test_read_json_file(workspace, read_file_tool):
    file = workspace / "data.json"
    file.write_text('{"name": "Assistant"}', encoding="utf-8")

    result = await read_file_tool.execute(
        ReadFileArguments(path="data.json")
    )

    assert result["content"] == '{"name": "Assistant"}'


# 4. Uppercase extension

@pytest.mark.asyncio
async def test_uppercase_extension(workspace, read_file_tool):
    file = workspace / "notes.TXT"
    file.write_text("Hello", encoding="utf-8")

    result = await read_file_tool.execute(
        ReadFileArguments(path="notes.TXT")
    )

    assert result["content"] == "Hello"


# 5. Unsupported extension

@pytest.mark.asyncio
async def test_reject_unsupported_extension(
    workspace,
    read_file_tool,
):
    file = workspace / "script.py"
    file.write_text("print('Hello')", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="File type is not supported",
    ):
        await read_file_tool.execute(
            ReadFileArguments(path="script.py")
        )


# 6. Oversized file

@pytest.mark.asyncio
async def test_reject_oversized_file(
    workspace,
    read_file_tool,
):
    file = workspace / "large.txt"

    file.write_bytes(
        b"a" * (ReadFileTool.MAX_FILE_SIZE + 1)
    )

    with pytest.raises(
        ValueError,
        match="File exceeds maximum allowed size",
    ):
        await read_file_tool.execute(
            ReadFileArguments(path="large.txt")
        )


# 7. Exact size limit

@pytest.mark.asyncio
async def test_accept_file_at_exact_size_limit(
    workspace,
    read_file_tool,
):
    file = workspace / "limit.txt"

    file.write_bytes(
        b"a" * ReadFileTool.MAX_FILE_SIZE
    )

    result = await read_file_tool.execute(
        ReadFileArguments(path="limit.txt")
    )

    assert result["size_bytes"] == ReadFileTool.MAX_FILE_SIZE


# 8. Empty file

@pytest.mark.asyncio
async def test_read_empty_file(workspace, read_file_tool):
    file = workspace / "empty.txt"
    file.write_bytes(b"")

    result = await read_file_tool.execute(
        ReadFileArguments(path="empty.txt")
    )

    assert result["content"] == ""
    assert result["size_bytes"] == 0


# 9. Missing file

@pytest.mark.asyncio
async def test_reject_missing_file(read_file_tool):
    with pytest.raises(
        ValueError,
        match="Requested resource is not a regular file",
    ):
        await read_file_tool.execute(
            ReadFileArguments(path="missing.txt")
        )


# 10. Directory

@pytest.mark.asyncio
async def test_reject_directory(workspace, read_file_tool):
    directory = workspace / "documents"
    directory.mkdir()

    with pytest.raises(
        ValueError,
        match="Requested resource is not a regular file",
    ):
        await read_file_tool.execute(
            ReadFileArguments(path="documents")
        )


# 11. Path traversal

@pytest.mark.asyncio
async def test_reject_path_traversal(
    tmp_path,
    read_file_tool,
):
    secret = tmp_path / "secret.txt"
    secret.write_text("Confidential", encoding="utf-8")

    with pytest.raises(ResourceAccessDeniedError):
        await read_file_tool.execute(
            ReadFileArguments(path="../secret.txt")
        )


# 12. External symbolic link

@pytest.mark.asyncio
async def test_reject_external_symbolic_link(
    tmp_path,
    workspace,
    read_file_tool,
):
    secret = tmp_path / "secret.txt"
    secret.write_text("Confidential", encoding="utf-8")

    link = workspace / "external.txt"
    link.symlink_to(secret)

    with pytest.raises(ResourceAccessDeniedError):
        await read_file_tool.execute(
            ReadFileArguments(path="external.txt")
        )


# 13. Invalid UTF-8 encoding

@pytest.mark.asyncio
async def test_reject_invalid_utf8(
    workspace,
    read_file_tool,
):
    file = workspace / "invalid.txt"
    file.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(UnicodeDecodeError):
        await read_file_tool.execute(
            ReadFileArguments(path="invalid.txt")
        )


# 14. Unicode content

@pytest.mark.asyncio
async def test_unicode_content_byte_count(
    workspace,
    read_file_tool,
):
    content = "Здраво AI 🤖"

    file = workspace / "unicode.txt"
    file.write_text(content, encoding="utf-8")

    result = await read_file_tool.execute(
        ReadFileArguments(path="unicode.txt")
    )

    assert result["content"] == content
    assert result["size_bytes"] == len(
        content.encode("utf-8")
    )

    assert result["size_bytes"] > len(content)


# 15. Empty path argument

def test_reject_empty_path():
    with pytest.raises(ValidationError):
        ReadFileArguments(path="")


# 16. Unexpected argument

def test_reject_unexpected_argument():
    with pytest.raises(ValidationError):
        ReadFileArguments(
            path="notes.txt",
            bypass_security=True,
        )
