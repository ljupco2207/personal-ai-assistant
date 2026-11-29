
from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)


def test_auto_permission():
    policy = build_permission_policy()

    assert (
        policy.get_permission("get_current_time")
        == ToolPermission.AUTO
    )

    assert policy.is_allowed("get_current_time")


def test_approval_permission():
    policy = build_permission_policy()

    assert (
        policy.get_permission("send_email")
        == ToolPermission.APPROVAL
    )

    assert policy.requires_approval("send_email")
    assert not policy.is_allowed("send_email")


def test_denied_permission():
    policy = build_permission_policy()

    assert (
        policy.get_permission("delete_all_files")
        == ToolPermission.DENY
    )

    assert not policy.is_allowed("delete_all_files")


def test_unknown_tools_denied_by_default():
    policy = build_permission_policy()

    assert (
        policy.get_permission("unknown_tool")
        == ToolPermission.DENY
    )

    assert not policy.is_allowed("unknown_tool")


def test_policy_copies_configuration():
    permissions = {
        "get_current_time": ToolPermission.AUTO,
    }

    policy = ToolPermissionPolicy(permissions)

    permissions["get_current_time"] = ToolPermission.DENY

    assert policy.is_allowed("get_current_time")
