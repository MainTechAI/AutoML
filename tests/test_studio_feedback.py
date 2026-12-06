"""Feedback: anonymous messages are rewritten by the user's own AI first and carry nothing personal."""
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import feedback  # noqa: E402
from automl_studio.llm import Provider, ProviderConfig  # noqa: E402


class FakeProvider(Provider):
    name, default_model, needs_key = "fake", "fake-1", False

    def __init__(self, answers):
        super().__init__(ProviderConfig(provider="fake"))
        self.answers, self.prompts = list(answers), []

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        self.prompts.append(prompt)
        return self.answers.pop(0)


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))


def test_the_rewrite_uses_the_users_model_and_reports_what_it_removed():
    p = FakeProvider([json.dumps(dict(text="The export button does nothing.", removed=["a company name"]))])
    out = feedback.anonymise(p, "Hiii!!! at ACME Corp the export btn does NOTHING lol")
    assert out["text"] == "The export button does nothing." and out["removed"] == ["a company name"]
    assert "ACME Corp" in p.prompts[0] and "neutral English" in p.prompts[0]
    assert feedback.rewrite_known(out["rewrite_id"]) and not feedback.rewrite_known("made-up")


def test_anonymous_payload_has_no_name_email_or_system():
    body = dict(message="m", anonymous=True, name="Ann", email="a@b.co", category="bug", rating=4)
    p = feedback.payload(body)
    assert p["name"] is None and p["email"] is None and p["app"]["os"] is None and p["anonymous"]
    assert p["app"]["version"] and p["publish"] is True
    signed = feedback.payload(dict(body, anonymous=False, publish=False))
    assert signed["name"] == "Ann" and signed["email"] == "a@b.co" and signed["publish"] is False


def test_the_server_sends_anonymous_feedback_only_after_a_rewrite(monkeypatch):
    from automl_studio import server
    sent = []

    async def fake_service(method, path="", body=None, token=None):
        sent.append((method, path, body, token))
        return {"ok": True, "id": "x1"} if method == "POST" else {"items": []}
    monkeypatch.setattr(server, "_feedback_service", fake_service)
    monkeypatch.setattr(server, "_provider", lambda name=None: FakeProvider(
        [json.dumps(dict(text="Neutral text.", removed=[]))]))
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}

    r = client.post("/api/feedback", headers=h, json=dict(message="My own words", anonymous=True))
    assert r.status_code == 400 and not sent  # nothing leaves without the rewrite
    rw = client.post("/api/feedback/rewrite", headers=h, json=dict(message="My own words")).json()
    assert rw["text"] == "Neutral text." and not sent  # the rewrite itself sends nothing
    r = client.post("/api/feedback", headers=h, json=dict(message=rw["text"], anonymous=True, rewrite_id=rw["rewrite_id"],
                                                          name="Ann", email="a@b.co"))
    assert r.status_code == 200 and r.json()["id"] == "x1"
    method, path, body, _ = sent[0]
    assert body["message"] == "Neutral text." and body["name"] is None and body["email"] is None
    assert body["app"]["os"] is None

    client.post("/api/feedback", headers=h, json=dict(message="Signed", name="Bo", publish=False))
    assert sent[1][2]["name"] == "Bo" and sent[1][2]["publish"] is False and sent[1][2]["app"]["os"]
    client.get("/api/feedback/admin", headers=dict(h, **{"x-admin-token": "t0k"}))
    assert sent[2] == ("GET", "-admin", None, "t0k")


def test_anonymous_rewrite_id_is_single_use_after_acceptance_but_retryable_on_failure(monkeypatch):
    from fastapi import HTTPException
    from automl_studio import server
    attempts = []

    async def flaky_service(method, path="", body=None, token=None):
        attempts.append(body)
        if len(attempts) == 1:
            raise HTTPException(502, "temporary outage")
        return {"ok": True, "id": "x2"}

    monkeypatch.setattr(server, "_feedback_service", flaky_service)
    monkeypatch.setattr(server, "_provider", lambda name=None: FakeProvider(
        [json.dumps(dict(text="Rewritten text.", removed=[]))]))
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}

    rw = client.post("/api/feedback/rewrite", headers=h, json=dict(message="Original")).json()
    body = dict(message=rw["text"], anonymous=True, rewrite_id=rw["rewrite_id"])
    assert client.post("/api/feedback", headers=h, json=body).status_code == 502  # failed send keeps the rewrite id
    assert feedback.rewrite_known(rw["rewrite_id"])
    assert client.post("/api/feedback", headers=h, json=body).status_code == 200  # retry succeeds
    assert not feedback.rewrite_known(rw["rewrite_id"])
    assert client.post("/api/feedback", headers=h, json=body).status_code == 400  # cannot be reused once accepted
    assert len(attempts) == 2
