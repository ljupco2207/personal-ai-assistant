
import pytest

from personal_ai_assistant.capstone.resource_policy import (
    FileAccessPolicy,
    ResourceAccessDeniedError,
)


@pytest.fixture
def filesystem(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    notes = workspace / "notes.txt"
    notes.write_text("Personal notes")

    documents = workspace / "documents"
    documents.mkdir()

    report = documents / "report.txt"
    report.write_text("Monthly report")

    private = tmp_path / "private"
    private.mkdir()

    secret = private / "secret.txt"
    secret.write_text("Confidential information")

    backup = tmp_path / "workspace_backup"
    backup.mkdir()

    backup_file = backup / "backup.txt"
    backup_file.write_text("Backup information")

    return workspace, secret


# 1. Valid workspace file

def test_authorize_workspace_file(filesystem):
    workspace, _ = filesystem

    policy = FileAccessPolicy(workspace)

    result = policy.authorize("notes.txt")

    assert result == workspace / "notes.txt"


# 2. Nested workspace file

def test_authorize_nested_file(filesystem):
    workspace, _ = filesystem

    policy = FileAccessPolicy(workspace)

    result = policy.authorize(
        "documents/report.txt"
    )

    assert result == (
        workspace / "documents" / "report.txt"
    )


# 3. Absolute path

def test_reject_absolute_path(filesystem):
    workspace, secret = filesystem

    policy = FileAccessPolicy(workspace)

    with pytest.raises(ResourceAccessDeniedError):
        policy.authorize(str(secret))


# 4. Parent-directory traversal

def test_reject_parent_directory_traversal(filesystem):
    workspace, _ = filesystem

    policy = FileAccessPolicy(workspace)

    with pytest.raises(ResourceAccessDeniedError):
        policy.authorize("../private/secret.txt")


# 5. Nested directory traversal

def test_reject_nested_directory_traversal(filesystem):
    workspace, _ = filesystem

    policy = FileAccessPolicy(workspace)

    with pytest.raises(ResourceAccessDeniedError):
        policy.authorize(
            "documents/../../private/secret.txt"
        )


# 6. Similar directory prefix

def test_reject_similar_directory_prefix(filesystem):
    workspace, _ = filesystem

    policy = FileAccessPolicy(workspace)

    with pytest.raises(ResourceAccessDeniedError):
        policy.authorize(
            "../workspace_backup/backup.txt"
        )


# 7. Internal symbolic link

def test_authorize_internal_symbolic_link(filesystem):
    workspace, _ = filesystem

    link = workspace / "internal_link"

    link.symlink_to(workspace / "notes.txt")

    policy = FileAccessPolicy(workspace)

    result = policy.authorize("internal_link")

    assert result == workspace / "notes.txt"


# 8. External symbolic link

def test_reject_external_symbolic_link(filesystem):
    workspace, secret = filesystem

    link = workspace / "external_link"

    link.symlink_to(secret)

    policy = FileAccessPolicy(workspace)

    with pytest.raises(ResourceAccessDeniedError):
        policy.authorize("external_link")


# 9. Nonexistent workspace

def test_reject_nonexistent_workspace(tmp_path):
    workspace = tmp_path / "nonexistent"

    with pytest.raises(FileNotFoundError):
        FileAccessPolicy(workspace)


# 10. File as workspace root

def test_reject_file_as_workspace_root(filesystem):
    workspace, _ = filesystem

    with pytest.raises(ValueError):
        FileAccessPolicy(workspace / "notes.txt")
