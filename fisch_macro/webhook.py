"""Non-blocking Discord webhook notifier using Python stdlib (zero extra dependencies)."""

from __future__ import annotations

import datetime
import json
import threading
import urllib.error
import urllib.request
from typing import Optional, Tuple

from .config import WebhookParams


class DiscordWebhookNotifier:
    """Sends rich Discord embed notifications asynchronously without stalling the reel loop."""

    def __init__(self, params: WebhookParams) -> None:
        self.params = params

    def send_embed_async(
        self,
        title: str,
        description: str,
        color: int = 0x0EA5E9,
        fields: Optional[list[Tuple[str, str, bool]]] = None,
    ) -> None:
        if not self.params.enabled or not self.params.url.strip():
            return
        url = self.params.url.strip()
        thread = threading.Thread(
            target=self._post_safe,
            args=(url, title, description, color, fields or []),
            name="DiscordWebhook",
            daemon=True,
        )
        thread.start()

    def send_test_sync(self, url: str) -> Tuple[bool, str]:
        """Synchronously send a test embed so the UI can report immediate success/failure."""
        cleaned = url.strip()
        if not cleaned.startswith(("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/")):
            return False, "URL must start with https://discord.com/api/webhooks/..."
        return self._post(
            cleaned,
            title="tidecast. — Webhook Connected",
            description="Test notification succeeded. Catch milestones and timeout alerts will appear here.",
            color=0xA78BFA,
            fields=[("Status", "Online", True), ("Mode", "Screen-Vision PD", True)],
        )

    def _post_safe(
        self,
        url: str,
        title: str,
        description: str,
        color: int,
        fields: list[Tuple[str, str, bool]],
    ) -> None:
        try:
            self._post(url, title, description, color, fields)
        except Exception:
            pass

    @staticmethod
    def _post(
        url: str,
        title: str,
        description: str,
        color: int,
        fields: list[Tuple[str, str, bool]],
    ) -> Tuple[bool, str]:
        embed = {
            "title": title,
            "description": description,
            "color": color,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "footer": {"text": "tidecast. — Screen-Vision Macro"},
            "fields": [
                {"name": name, "value": value, "inline": inline}
                for name, value, inline in fields
            ],
        }
        body = json.dumps({"username": "tidecast.", "embeds": [embed]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "tidecast/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                if 200 <= resp.status < 300:
                    return True, f"Sent (HTTP {resp.status})"
                return False, f"Unexpected HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            return False, f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            return False, str(exc)
