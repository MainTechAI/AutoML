"""Feedback: sent to the project's feedback service (a function on automl-lab.vercel.app with private storage).

Anonymous messages are rewritten first by the user's *own* AI model (the one connected in Settings; a local
model such as Ollama works), so the writing style can't identify them, and the user sees and approves the rewritten
text. Only that text is sent, with no name, email or system details; the original never leaves this computer
unrewritten. The server enforces that an anonymous message was preceded by a rewrite here (each rewrite id can be
used once); the user may still edit the rewritten text before sending.
"""
from __future__ import annotations

import os
import platform
import secrets
import sys
import time

from pydantic import BaseModel, Field

from . import __version__
from .llm import Provider, ask

FEEDBACK_URL = os.environ.get("AUTOML_FEEDBACK_URL", "https://automl-lab.vercel.app/api/feedback")
REWRITE_TTL = 3600  # seconds a rewrite can be sent after it was made
_rewrites: dict[str, tuple[float, str]] = {}

SYSTEM = ("You anonymise user feedback about a software product before it is stored and possibly published. "
          "The reader must not be able to recognise the author from how the text is written.")


class Rewrite(BaseModel):
    text: str = Field(description="The feedback rewritten in plain, neutral English")
    removed: list[str] = Field(description="Short descriptions of personal details removed, e.g. 'a company name'; "
                                           "empty if none")


def anonymise(provider: Provider, message: str) -> dict:
    prompt = ("Rewrite this feedback so its author can't be recognised from it:\n"
              "- plain, neutral English with short, ordinary sentences; no distinctive phrases, slang, emoji, "
              "unusual punctuation or formatting, and no spelling quirks;\n"
              "- keep every point, request, problem description and concrete detail about the software (steps, "
              "error messages, settings, versions), and keep the tone (positive, critical) but not its intensity;\n"
              "- remove names of people, companies, institutions, projects, places, email addresses, URLs and "
              "anything else that identifies the author or their data, and say what you removed;\n"
              "- add nothing that is not in the original.\n\n"
              "Feedback:\n<<<\n{}\n>>>")
    original = message[:6000]
    # The log of LLM calls stays on disk, and with the original in it the anonymous text could be traced back to
    # its author's own words: the log keeps the instructions and the answer, and only the length of the original.
    out = ask(provider, SYSTEM, prompt.format(original), Rewrite, max_tokens=4000, effort="low", log_name="feedback",
              log_prompt=prompt.format(f"[the original message, {len(original)} characters, is not stored]")
              ).model_dump()
    rid = secrets.token_urlsafe(12)
    now = time.time()
    for k in [k for k, (t, _) in _rewrites.items() if now - t > REWRITE_TTL]:
        _rewrites.pop(k, None)
    _rewrites[rid] = (now, out["text"])
    return dict(rewrite_id=rid, text=out["text"], removed=out["removed"])


def rewrite_known(rewrite_id: str | None) -> bool:
    entry = _rewrites.get(rewrite_id or "")
    return bool(entry) and time.time() - entry[0] <= REWRITE_TTL


def forget_rewrite(rewrite_id: str | None) -> None:
    """Single-use rewrite ids: drop one after the feedback service accepts the message."""
    if rewrite_id:
        _rewrites.pop(rewrite_id, None)


def payload(body: dict) -> dict:
    """What is sent: anonymous messages carry no name, email or system details."""
    anonymous = bool(body.get("anonymous"))
    source = "desktop" if getattr(sys, "frozen", False) else "python"
    return dict(category=body.get("category"), rating=body.get("rating"), message=body.get("message"),
                anonymous=anonymous, publish=body.get("publish", True) is not False,
                name=None if anonymous else body.get("name"), email=None if anonymous else body.get("email"),
                website=body.get("website") or "",
                app=dict(version=__version__, source=source, os=None if anonymous else platform.system()))
