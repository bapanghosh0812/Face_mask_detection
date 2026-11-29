"""Optional AI analyst that writes compliance reports (Anthropic API).

If ANTHROPIC_API_KEY is set (in the environment or in a `.env` file next to the
project), MaskGuard can turn raw session statistics into a written compliance
report and answer free-form questions about it. Without a key everything still
works — the app falls back to the on-device insights in analytics.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

MODEL = os.environ.get("MASKGUARD_AI_MODEL", "claude-opus-5-5")
ROOT = Path(__file__).resolve().parent.parent

SYSTEM = """You are the MaskGuard analyst, a concise safety-compliance analyst for a face-mask monitoring system.
You receive JSON statistics from a monitoring session: a summary, a per-second timeline and violation events.
Facts about the data:
- "unique_people" counts tracked individuals, not frames. "compliance" is masked / (masked + unmasked) in percent.
- "uncertain" faces had borderline scores (mask below the nose, poor light, turned head).
- No images or identities are included; never speculate about who people are.
Write for a shop owner or facility manager: plain language, short sentences, practical actions.
Use Markdown with these sections: **Overview**, **Key findings** (3-5 bullets), **Recommendations** (2-4 bullets).
Quote numbers exactly from the data. If the data is too small to conclude anything, say so briefly."""


def load_env() -> None:
    """Minimal .env loader (KEY=VALUE lines) so users don't need extra packages."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def enabled() -> bool:
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _compact(stats: dict) -> str:
    """Keep the prompt small: drop thumbnails and down-sample long timelines."""
    data = {k: v for k, v in stats.items() if k != "events"}
    events = [{k: v for k, v in e.items() if k != "thumbnail"} for e in stats.get("events", [])]
    data["events"] = events[-200:]
    tl = data.get("timeline", [])
    if len(tl) > 240:
        step = len(tl) / 240
        data["timeline"] = [tl[int(i * step)] for i in range(240)]
    return json.dumps(data, separators=(",", ":"))


class AIError(RuntimeError):
    pass


def ask(stats: dict, question: str | None = None) -> str:
    """Generate a report (question=None) or answer a question about the session."""
    if not enabled():
        raise AIError("AI reports are not configured. Add ANTHROPIC_API_KEY to the .env file.")
    import anthropic

    client = anthropic.Anthropic(max_retries=2, timeout=90)
    task = (f"Answer this question about the session in at most 150 words: {question}"
            if question else "Write the compliance report for this session.")
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": "medium"},
            # If the model declines, the API transparently retries on a suitable fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": f"<session_data>\n{_compact(stats)}\n</session_data>\n\n{task}"}],
        )
    except anthropic.AuthenticationError as e:
        raise AIError("The API key was rejected. Check ANTHROPIC_API_KEY in your .env file.") from e
    except anthropic.PermissionDeniedError as e:
        raise AIError("This API key does not have access to the model.") from e
    except anthropic.RateLimitError as e:
        raise AIError("Rate limited by the AI service — wait a minute and try again.") from e
    except anthropic.APIStatusError as e:
        raise AIError(f"AI service error ({e.status_code}). Try again later.") from e
    except anthropic.APIConnectionError as e:
        raise AIError("Could not reach the AI service. Check your internet connection.") from e

    if response.stop_reason == "refusal":
        raise AIError("The AI declined to answer this request.")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise AIError("The AI returned an empty answer.")
    return text
