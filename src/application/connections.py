"""Allowlisted macOS launch requests and manual WhatsApp handoff, not account access."""
from pathlib import Path
import plistlib
import re
import subprocess
import sys
from urllib.parse import urlencode, urlsplit


class ConnectionError(ValueError):
    pass


APPS = {
    "whatsapp": ("WhatsApp", "net.whatsapp.WhatsApp", ("WhatsApp.app",),
                 "Prepare a message; you press Send in WhatsApp."),
    "safari": ("Safari", "com.apple.Safari", ("Safari.app",), "Launch and open a URL you enter."),
    "chrome": ("Google Chrome", "com.google.Chrome", ("Google Chrome.app",), "Launch and open a URL you enter."),
    "calculator": ("Calculator", "com.apple.calculator", ("Calculator.app",), "Launch only; no calculator UI control."),
    "claude": ("Claude", "com.anthropic.claudefordesktop", ("Claude.app",),
               "Launch only; chats and API are not connected."),
    "chatgpt": ("ChatGPT", "com.openai.codex", ("ChatGPT.app",), "Launch only; chats and API are not connected."),
    "antigravity": ("Antigravity", "com.google.antigravity-ide", ("Antigravity IDE.app", "Antigravity.app"),
                    "Launch only; IDE commands and workspace access are not connected."),
}


def browser_url(value):
    if (not isinstance(value, str) or not value or len(value) > 2048
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ConnectionError("Enter an HTTP or HTTPS URL without spaces.")
    if chr(92) in value:
        raise ConnectionError("Backslashes are not supported in browser URLs.")
    try:
        parts = urlsplit(value)
        valid = (parts.scheme in {"http", "https"} and parts.hostname and not parts.username and not parts.password
                 and (parts.port is None or 1 <= parts.port <= 65535))
    except ValueError:
        valid = False
    if not valid:
        raise ConnectionError("Only HTTP/HTTPS URLs without embedded credentials are supported.")
    return value


def whatsapp_draft(phone, message):
    if not isinstance(phone, str) or len(phone) > 30:
        raise ConnectionError("Enter the recipient's full international phone number.")
    phone = re.sub(r"[ ()-]", "", phone).removeprefix("+")
    if not re.fullmatch(r"[1-9][0-9]{6,14}", phone):
        raise ConnectionError("Use 7-15 digits including the country code; no leading zero.")
    if not isinstance(message, str) or not message.strip() or len(message) > 3000:
        raise ConnectionError("Enter a message between 1 and 3,000 characters.")
    return dict(url="https://wa.me/" + phone + "?" + urlencode({"text": message}),
                status="draft_ready_not_sent", phone=phone, message=message,
                notice="Verify the recipient and message in WhatsApp, then press Send yourself. "
                       "Opening this link shares the entered number and message with WhatsApp.")


class AppConnections:
    def __init__(self, locations=None, platform=None, runner=None):
        self.locations = locations if locations is not None else (
            Path("/Applications"), Path("/System/Applications"), Path.home() / "Applications")
        self.platform = sys.platform if platform is None else platform
        self.runner = subprocess.run if runner is None else runner

    def _path(self, app_id):
        if app_id not in APPS:
            raise ConnectionError("Unknown application. Choose an app from Connections.")
        _, bundle_id, names, _ = APPS[app_id]
        for location in self.locations:
            for name in names:
                path = Path(location) / name
                try:
                    with (path / "Contents/Info.plist").open("rb") as stream:
                        info = plistlib.load(stream)
                    if info.get("CFBundleIdentifier") == bundle_id:
                        return path
                except (OSError, ValueError, plistlib.InvalidFileException):
                    continue
        return None

    def status(self):
        result = []
        for app_id, (label, _, _, description) in APPS.items():
            installed = self._path(app_id) is not None
            result.append(dict(id=app_id, label=label, installed=installed,
                               launch_available=installed and self.platform == "darwin",
                               open_url=app_id in {"safari", "chrome"}, description=description,
                               account_connected=False))
        return dict(apps=result, policy="allowlisted_launch_manual_handoff_v1",
                    notice="Installed does not mean signed in, running, or connected to an API. "
                           "No app chats, contacts, screen contents or IDE files are read.")

    def plan(self, request):
        match = re.fullmatch(
            r"(?:please\s+)?(?:open|launch)\s+"
            r"(WhatsApp|Safari|Google Chrome|Chrome|Calculator|Claude|ChatGPT|Antigravity(?: IDE)?)"
            r"(?:\s+(https?://\S+))?", request.strip(), re.I)
        if not match:
            raise ConnectionError("Use 'Open Safari', 'Open Chrome https://example.com', or another listed app. "
                                  "Prepare WhatsApp messages in App connections using a full recipient number.")
        name = match.group(1).lower()
        aliases = {"google chrome": "chrome", "antigravity ide": "antigravity"}
        app_id = aliases.get(name, name)
        url = match.group(2)
        if url:
            if app_id not in {"safari", "chrome"}:
                raise ConnectionError("Only Safari and Chrome accept URLs.")
            browser_url(url)
        if self.platform != "darwin" or self._path(app_id) is None:
            raise ConnectionError("This supported app is not available for launch on this machine.")
        return dict(answer="Launch prepared. Click the button to open " + APPS[app_id][0] + ".",
                    task_type="app", model_name="Local app connector", model_mode="single", verification=None,
                    evidence=[], elapsed_seconds=0, routing={"strategy": "explicit app handoff"},
                    app_plan=dict(app_id=app_id, label=APPS[app_id][0], url=url, status="awaiting_user_click"))

    def launch(self, app_id, url=None):
        if self.platform != "darwin":
            raise ConnectionError("Native app launch is available only on macOS.")
        path = self._path(app_id)
        if path is None:
            raise ConnectionError("This supported application is not installed at a recognized location.")
        command = ["/usr/bin/open", "-a", str(path)]
        if url:
            if app_id not in {"safari", "chrome"}:
                raise ConnectionError("URL opening is supported only for Safari and Chrome.")
            command.append(browser_url(url))
        try:
            self.runner(command, check=True, timeout=10, capture_output=True, shell=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ConnectionError("macOS could not open the app. "
                                  "Check the server terminal and app installation.") from exc
        return dict(app_id=app_id, status="launch_requested",
                    notice="macOS accepted the launch request. App readiness and login were not checked.")
