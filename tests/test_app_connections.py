"""Connection discovery, fixed launch targets, URL validation and no-send WhatsApp handoff."""
import plistlib
import subprocess
from urllib.parse import parse_qs, urlsplit

import pytest

from src.application.connections import APPS, AppConnections, ConnectionError, browser_url, whatsapp_draft


@pytest.fixture
def connections(tmp_path):
    for _, (_, bundle_id, names, _) in APPS.items():
        contents = tmp_path / names[0] / "Contents"
        contents.mkdir(parents=True)
        (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": bundle_id}))
    calls = []
    bridge = AppConnections(locations=[tmp_path], platform="darwin",
                            runner=lambda command, **kwargs: calls.append((command, kwargs)))
    return bridge, calls


def test_status_reports_installation_without_claiming_account_access(connections):
    bridge, calls = connections
    status = bridge.status()
    assert len(status["apps"]) == 7
    assert all(item["installed"] and item["launch_available"] for item in status["apps"])
    assert all(item["account_connected"] is False for item in status["apps"])
    assert calls == []


def test_launch_is_fixed_app_path_and_no_shell(connections):
    bridge, calls = connections
    result = bridge.launch("chrome", "http://127.0.0.1:8765/")
    command, options = calls[0]
    assert command[:2] == ["/usr/bin/open", "-a"]
    assert command[2].endswith("Google Chrome.app")
    assert command[3] == "http://127.0.0.1:8765/"
    assert options["shell"] is False
    assert options["timeout"] == 10
    assert result["status"] == "launch_requested"
    with pytest.raises(ConnectionError):
        bridge.launch("/bin/sh")
    with pytest.raises(ConnectionError):
        bridge.launch("claude", "https://example.com/")
    assert len(calls) == 1


@pytest.mark.parametrize("url", ["file:///etc/passwd", "javascript:alert(1)", "data:text/html,test",
                                 "https://user:secret@example.com/", "https://example.com/\n--args",
                                 "https://example.com:99999/", "--args", "http://"])
def test_browser_rejects_non_web_or_credential_urls(url):
    with pytest.raises(ConnectionError):
        browser_url(url)


def test_whatsapp_draft_is_encoded_and_never_sent():
    draft = whatsapp_draft("+1 (555) 123-4567", "Hello & goodbye?\nLine two")
    link = urlsplit(draft["url"])
    assert link.scheme == "https" and link.netloc == "wa.me"
    assert link.path == "/15551234567"
    assert parse_qs(link.query)["text"] == ["Hello & goodbye?\nLine two"]
    assert draft["status"] == "draft_ready_not_sent"
    assert "press Send yourself" in draft["notice"]


@pytest.mark.parametrize("phone", ["Rasagulla", "0015551234567", "123", "15551234567&text=bad", ""])
def test_whatsapp_does_not_guess_contacts_or_accept_injected_numbers(phone):
    with pytest.raises(ConnectionError):
        whatsapp_draft(phone, "Hello")


def test_identity_mismatch_and_non_mac_are_not_launch_ready(tmp_path):
    contents = tmp_path / "Claude.app" / "Contents"
    contents.mkdir(parents=True)
    (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "unrecognized.app"}))
    bridge = AppConnections(locations=[tmp_path], platform="linux")
    assert not any(item["launch_available"] for item in bridge.status()["apps"])
    with pytest.raises(ConnectionError, match="macOS"):
        bridge.launch("claude")


def test_launch_failure_is_not_reported_as_connected(connections):
    bridge, _ = connections

    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired("open", 10)

    bridge.runner = fail
    with pytest.raises(ConnectionError, match="could not open"):
        bridge.launch("calculator")


@pytest.mark.parametrize("command,app_id", [
    ("Open Safari", "safari"), ("Open Google Chrome", "chrome"),
    ("Open Calculator", "calculator"), ("Open Claude", "claude"),
    ("Open ChatGPT", "chatgpt"), ("Open Antigravity IDE", "antigravity"), ("Open WhatsApp", "whatsapp"),
])
def test_command_planning_does_not_launch_or_use_models(connections, tmp_path, monkeypatch, command, app_id):
    from src.application.service import Workspace
    from src.application.tasks import resolve_task

    bridge, calls = connections
    workspace = Workspace(tmp_path / "state")
    workspace.connections = bridge
    monkeypatch.setattr(workspace, "health", lambda: pytest.fail("App handoff must not call a model"))
    result = workspace.perform_task(command, [], False, "", "hybrid", "single", None, "app")
    assert result["app_plan"]["app_id"] == app_id
    assert result["app_plan"]["status"] == "awaiting_user_click"
    assert resolve_task(command) == "app"
    assert calls == []


@pytest.mark.parametrize("command", [
    "Open Terminal", "Open Calculator https://example.com", "Open Safari and delete files",
    "Open Chrome file:///etc/passwd", "Open /bin/sh",
])
def test_command_planner_rejects_unlisted_or_compound_actions(connections, command):
    bridge, calls = connections
    with pytest.raises(ConnectionError):
        bridge.plan(command)
    assert calls == []
