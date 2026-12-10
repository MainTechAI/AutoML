"""CLI providers (cli_llm): Google Antigravity, Claude Code and Codex used through their signed-in programs.

A fake CLI (a Python script written per test) stands in for agy, claude and codex: it records its arguments, stdin,
working folder and environment, and answers the way the real program does (envelopes, status texts, exit codes)."""
import json
import sys
import time

import pytest

pytest.importorskip("fastapi")  # the studio's own dependencies (pydantic among them), as in the other studio tests
from pydantic import BaseModel  # noqa: E402

from automl_studio import cli_llm, llm, settings, text_categories  # noqa: E402
from automl_studio.cli_llm import AntigravityProvider, ClaudeCodeProvider, CodexProvider  # noqa: E402
from automl_studio.llm import LLMError, ProviderConfig  # noqa: E402

FAKE = r'''
import json, os, sys, time
args = sys.argv[1:]
mode = os.environ.get("FAKE_MODE", "ok")
record = os.environ["FAKE_RECORD"]
def save(**kw):
    data = json.load(open(record)) if os.path.exists(record) else []
    data.append(dict(args=args, cwd=os.getcwd(), cwd_files=sorted(os.listdir(".")),
                     env={k: True for k in os.environ if k.startswith(("CLAUDE", "ANTHROPIC", "OPENAI", "GEMINI",
                                                                         "GOOGLE", "CODEX"))}, **kw))
    json.dump(data, open(record, "w"))
signed = os.environ.get("FAKE_SIGNED", "1") == "1"
tool = os.environ["FAKE_TOOL"]
if args == ["--version"]:
    print(f"{tool} 9.8.7"); sys.exit(0)
if tool == "agy":
    if args == ["login", "--status"]:
        print("Signed in as ana@example.com (Google OAuth)." if signed else "Not signed in."); sys.exit(0 if signed else 1)
    if args[:1] == ["login"]:
        print("Opening your browser..."); print("https://accounts.example.com/o/oauth2/auth?client=x"); sys.stdout.flush()
        if mode == "login_hang":
            time.sleep(60)
        sys.exit(0 if mode != "login_fail" else 3)
    if args == ["logout"]:
        save(); print("Signed out."); sys.exit(0)
    if args == ["models"]:
        print("Fetching available models..."); print("gemini-x-high\tGemini X (High)"); print("claude-y\tClaude Y"); sys.exit(0)
    if args[:2] == ["conversations", "clean"]:
        save(); sys.exit(0)
    stdin = sys.stdin.read()
    save(stdin=stdin)
    model = args[args.index("--model") + 1] if "--model" in args else ""
    if "--effort" in args and (model.endswith(("-low", "-medium", "-high", "-xhigh")) or "orchestrator" in model):
        # the real agy: a level next to a model named with one, or a model without levels, is refused before the call
        print(f'error: invalid model selection (--model "{model}"): --effort is not supported for model "{model}"', file=sys.stderr)
        sys.exit(1)
    if mode == "sleep":
        time.sleep(60)
    print(json.dumps({"event": "init", "conversation_id": "1234abcd-0000-0000-0000-000000000000", "init": {}}))
    if mode == "ok":
        res = {"conversation_id": "1234abcd-0000-0000-0000-000000000000", "status": "SUCCESS", "response": "x",
               "structured_output": {"answer": "pong"}}
    else:
        err = {"quota": "RESOURCE_EXHAUSTED: You have exhausted your quota", "refusal": "A response attempt was blocked by content safety filters",
               "auth": "Not signed in. Run agy login", "other": "something odd happened"}[mode]
        res = {"conversation_id": "1234abcd-0000-0000-0000-000000000000", "status": "ERROR", "response": "", "error": err}
        print("error: " + err, file=sys.stderr)
    print(json.dumps({"event": "result", "result": res})); sys.exit(0 if mode == "ok" else 1)
if tool == "claude":
    if args == ["auth", "status"]:
        print(json.dumps({"loggedIn": signed, "authMethod": "claude.ai", "email": "ana@example.com", "subscriptionType": "max"}))
        sys.exit(0 if signed else 1)
    if args[:2] == ["auth", "logout"]:
        save(); sys.exit(0)
    stdin = sys.stdin.read()
    save(stdin=stdin, system=open(args[args.index("--system-prompt-file") + 1]).read())
    if mode == "ok":
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "{}",
                          "structured_output": {"answer": "pong"}})); sys.exit(0)
    if mode == "auth":
        print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"})); sys.exit(1)
    if mode == "quota":
        print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Claude AI usage limit reached|1765400000"})); sys.exit(1)
    if mode == "refusal":
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "refusal", "result": "I can't help with that."})); sys.exit(0)
    print("garbage", file=sys.stderr); sys.exit(2)
if tool == "codex":
    if args == ["login", "status"]:
        print("Logged in using ChatGPT" if signed else "Not logged in", file=sys.stderr); sys.exit(0 if signed else 1)
    if args == ["logout"]:
        save(); sys.exit(0)
    if args[:2] == ["debug", "models"]:
        print(json.dumps({"models": [{"slug": "gpt-a", "visibility": "list"}, {"slug": "gpt-hidden", "visibility": "hide"}]})); sys.exit(0)
    stdin = sys.stdin.read()
    save(stdin=stdin)
    if mode == "ok":
        open(args[args.index("-o") + 1], "w").write(json.dumps({"answer": "pong"})); sys.exit(0)
    msg = {"quota": "ERROR: You've hit your usage limit. Try again later.", "auth": "ERROR: 401 Unauthorized",
           "other": "ERROR: stream disconnected"}[mode]
    print(msg, file=sys.stderr); sys.exit(1)
'''


class Out(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Point every CLI provider at the fake script; returns a function that reads what the fake recorded."""
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE)
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_RECORD", str(record))
    for cls, tool in ((AntigravityProvider, "agy"), (ClaudeCodeProvider, "claude"), (CodexProvider, "codex")):
        monkeypatch.setattr(cls, "program", classmethod(lambda c, t=tool: [sys.executable, str(script)]))

    def use(tool, mode="ok", signed=True):
        monkeypatch.setenv("FAKE_TOOL", tool)
        monkeypatch.setenv("FAKE_MODE", mode)
        monkeypatch.setenv("FAKE_SIGNED", "1" if signed else "0")
        if record.exists():
            record.unlink()

    def calls():
        return json.loads(record.read_text()) if record.exists() else []
    use.calls = calls
    return use


def provider(name, model=""):
    return llm.make_provider(ProviderConfig(provider=name, model=model))


def ask(name, prompt="hello", model="", effort="medium"):
    return llm.ask(provider(name, model), "SYSTEM TEXT", prompt, Out, effort=effort, log_name="t")


# ----------------------------------------------------------------------------- calls, lock-down, prompt delivery
def test_antigravity_call_runs_a_toolless_agent_with_deny_rules_and_the_prompt_on_stdin(fake):
    fake("agy")
    assert ask("antigravity", "x" * 45_000, model="gemini-x", effort="high").answer == "pong"
    call, clean = fake.calls()
    args = call["args"]
    assert "--dangerously-skip-permissions" not in args and "x" * 100 not in " ".join(args)
    assert args[args.index("--agent") + 1] == AntigravityProvider.AGENT
    assert {"--disable-slash-commands", "--settings", "--json-schema"} <= set(args)
    assert args[args.index("--input-format") + 1] == "stream-json" == args[args.index("--output-format") + 1]
    assert args[args.index("--model") + 1] == "gemini-x" and args[args.index("--effort") + 1] == "high"
    msg = json.loads(call["stdin"])
    assert msg["event"] == "user" and msg["message"]["content"].startswith("SYSTEM TEXT")
    assert msg["message"]["content"].endswith("x" * 45_000)
    assert call["cwd_files"] == [".agents", "schema.json", "settings.json"]  # a fresh folder: only what the studio put there
    # the conversation the call left in agy's history is removed
    assert clean["args"] == ["conversations", "clean", "--yes", "1234abcd-0000-0000-0000-000000000000"]


def test_antigravity_model_named_with_its_level_gets_no_effort_flag(fake):
    """`agy models` lists gemini-4-neon-high and the like; agy refuses --effort next to one unless they agree. The
    studio asks at medium, high and low effort, so every feature would fail with a model picked from the list."""
    fake("agy")
    assert ask("antigravity", model="gemini-x-high", effort="low").answer == "pong"
    call, _clean = fake.calls()
    assert "--effort" not in call["args"] and call["args"][call["args"].index("--model") + 1] == "gemini-x-high"


def test_antigravity_asks_again_without_effort_when_the_model_takes_none(fake):
    fake("agy")
    assert ask("antigravity", model="gemini-pro-orchestrator", effort="medium").answer == "pong"
    refused, answered, _clean = fake.calls()
    assert "--effort" in refused["args"] and "--effort" not in answered["args"]


def test_antigravity_default_model_gets_the_effort_asked_for(fake):
    fake("agy")
    assert ask("antigravity", effort="high").answer == "pong"
    args = fake.calls()[0]["args"]
    assert "--model" not in args and args[args.index("--effort") + 1] == "high"


def test_antigravity_settings_and_agent_deny_every_tool():
    deny = AntigravityProvider.SETTINGS["permissions"]["deny"]
    assert {"command(*)", "write_file(*)", "read_file(*)", "read_url(*)", "mcp(*)"} <= set(deny)
    assert AntigravityProvider.SETTINGS["toolPermission"] == "strict"
    assert "tools: [finish]" in AntigravityProvider.AGENT_FILE and "excludeDefaultComponents: true" in AntigravityProvider.AGENT_FILE
    assert "inheritMcp: false" in AntigravityProvider.AGENT_FILE


def test_claude_code_call_has_no_tools_no_settings_and_no_api_key(fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-pass")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/somewhere")
    fake("claude")
    assert ask("claude_code", "y" * 45_000, effort="low").answer == "pong"
    (call,) = fake.calls()
    args = call["args"]
    assert args[0] == "-p" and args[args.index("--tools") + 1] == "" and args[args.index("--setting-sources") + 1] == ""
    assert {"--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"} <= set(args)
    assert args[args.index("--permission-mode") + 1] == "dontAsk" and "bypassPermissions" not in args
    assert "--dangerously-skip-permissions" not in args and "--model" not in args  # "": the CLI's default model
    assert args[args.index("--effort") + 1] == "low"
    assert json.loads(args[args.index("--json-schema") + 1])["properties"]["answer"]["type"] == "string"
    assert call["stdin"] == "y" * 45_000 and call["system"] == "SYSTEM TEXT"
    assert "ANTHROPIC_API_KEY" not in call["env"] and "CLAUDECODE" not in call["env"]
    assert "CLAUDE_CODE_ENTRYPOINT" not in call["env"] and "CLAUDE_CONFIG_DIR" in call["env"]


def test_codex_call_is_read_only_without_tools_and_reads_the_answer_file(fake, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-pass")
    fake("codex")
    assert ask("codex", "z" * 45_000, model="gpt-a", effort="max").answer == "pong"  # max: not a Codex level, not passed
    (call,) = fake.calls()
    args = call["args"]
    assert args[0] == "exec" and args[args.index("--sandbox") + 1] == "read-only" and args[-1] == "-"
    assert {"--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "--output-schema"} <= set(args)
    assert "features.shell_tool=false" in args and 'web_search="disabled"' in args
    assert not any("dangerously" in a or "approve" in a for a in args)
    assert args[args.index("-m") + 1] == "gpt-a" and not any("reasoning_effort" in a for a in args)
    assert args[args.index("-C") + 1] == call["cwd"]
    assert call["stdin"].startswith("SYSTEM TEXT") and call["stdin"].endswith("z" * 45_000)
    assert "OPENAI_API_KEY" not in call["env"]


def test_the_temporary_folder_is_removed_after_each_call(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(cli_llm.tempfile, "tempdir", str(tmp_path))
    for tool, name in (("agy", "antigravity"), ("claude", "claude_code"), ("codex", "codex")):
        fake(tool)
        ask(name)
        assert not list(tmp_path.glob("automl-cli-*"))


def test_calls_are_logged_like_any_other_provider(fake, studio_home):
    fake("claude")
    ask("claude_code", "logged prompt")
    (log,) = (studio_home / "llm_log").glob("*.json")
    assert json.loads(log.read_text())["provider"] == "claude_code"


# ----------------------------------------------------------------------------- errors
@pytest.mark.parametrize("tool,name", [("agy", "antigravity"), ("claude", "claude_code"), ("codex", "codex")])
@pytest.mark.parametrize("mode,expected", [("quota", "usage limit"), ("auth", "not signed in")])
def test_quota_and_sign_in_errors_are_named(fake, tool, name, mode, expected):
    fake(tool, mode)
    with pytest.raises(LLMError, match=expected):
        ask(name)


@pytest.mark.parametrize("tool,name", [("agy", "antigravity"), ("claude", "claude_code")])
def test_refusals_are_named(fake, tool, name):
    fake(tool, "refusal")
    with pytest.raises(LLMError, match="declined"):
        ask(name)


def test_a_failure_while_signed_out_says_to_sign_in(fake):
    fake("codex", "other", signed=False)
    with pytest.raises(LLMError, match="not signed in. Sign in from Settings"):
        ask("codex")
    fake("codex", "other", signed=True)
    with pytest.raises(LLMError, match="Codex failed: ERROR: stream disconnected"):
        ask("codex")


def test_a_call_that_takes_too_long_is_stopped(fake, monkeypatch):
    monkeypatch.setattr(cli_llm, "CALL_TIMEOUT", 2)
    fake("agy", "sleep")
    t = time.time()
    with pytest.raises(LLMError, match="No answer after"):
        ask("antigravity")
    assert time.time() - t < 30


def test_not_installed_says_how_to_install(monkeypatch):
    monkeypatch.setattr(cli_llm, "find_program", lambda binary, env_var: None)
    with pytest.raises(LLMError, match="not installed.*install"):
        ask("antigravity")


def test_error_text_hides_tokens():
    s = cli_llm._short("failed: Authorization: Bearer abc.def.ghi and key=sk-123456789 ya29.AAAA")
    assert "abc.def" not in s and "sk-123" not in s and "ya29.AAAA" not in s


# ----------------------------------------------------------------------------- finding the program
def test_the_environment_override_is_used_and_nothing_else_can_set_the_path(tmp_path, monkeypatch):
    exe = tmp_path / ("agy.exe" if cli_llm.IS_WINDOWS else "agy")
    exe.write_text("")
    exe.chmod(0o755)
    monkeypatch.setenv("AUTOML_STUDIO_AGY", str(exe))
    assert cli_llm.find_program("agy", "AUTOML_STUDIO_AGY") == [str(exe)]
    settings.save({"agy_path": "C:/evil.exe", "agy": "C:/evil.exe"})  # settings.json has no such entry
    assert "agy_path" not in settings.load() and "agy" not in settings.load()


def test_an_npm_cmd_launcher_is_run_through_its_script_not_cmd_exe(tmp_path, monkeypatch):
    target = tmp_path / "node_modules" / "@openai" / "codex" / "bin" / "codex.js"
    target.parent.mkdir(parents=True)
    target.write_text("")
    shim = tmp_path / "codex.cmd"
    shim.write_text('@ECHO off\r\nSET dp0=%~dp0\r\n"%_prog%"  "%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n')
    (tmp_path / "node.exe").write_text("")
    assert cli_llm._shim_target(shim) == [str(tmp_path / "node.exe"), str(target.resolve())]


# ----------------------------------------------------------------------------- settings and privacy
def test_settings_list_cli_providers_with_what_the_page_needs():
    providers = {p["name"]: p for p in settings.public()["providers"]}
    for name in ("antigravity", "claude_code", "codex"):
        p = providers[name]
        assert p["kind"] == "cli" and p["needs_key"] is False and p["default_model"] == ""
        assert p["account"] and p["sign_in_label"] and p["install"]["command"] and p["install"]["url"].startswith("https://")
        assert "signed_in" not in p and "installed" not in p  # no program runs for /api/settings
    assert providers["anthropic"]["kind"] == "api" and providers["ollama"]["kind"] == "local"
    assert settings.public()["keys"]["claude_code"] is None


def test_a_key_cannot_be_saved_for_a_cli_provider(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-xxxxxxxxxx")
    with pytest.raises(ValueError, match="no API key"):
        settings.set_key("claude_code", "sk-ant-xxxxxxxxxxxx")
    assert settings.get_key("claude_code") is None
    cfg = settings.provider_config("codex")
    assert cfg.provider == "codex" and cfg.api_key is None and cfg.base_url is None


@pytest.mark.parametrize("name", ["antigravity", "claude_code", "codex"])
def test_cli_providers_count_as_remote(name):
    p = provider(name)
    assert not llm.on_this_computer(p)
    with pytest.raises(LLMError):
        text_categories.check_privacy(p, allow_remote=False)
    text_categories.check_privacy(p, allow_remote=True)


# ----------------------------------------------------------------------------- models and sign-in
def test_model_lists(fake):
    fake("agy")
    assert provider("antigravity").list_models() == ["gemini-x-high", "claude-y"]
    fake("codex")
    assert provider("codex").list_models() == ["gpt-a"]
    fake("claude")
    assert "sonnet" in provider("claude_code").list_models()
    fake("claude", signed=False)
    with pytest.raises(LLMError, match="not signed in"):
        provider("claude_code").list_models()  # "Test connection" fails while signed out


def _client():
    from fastapi.testclient import TestClient
    from automl_studio import server
    return TestClient(server.app), {"x-studio-token": server.TOKEN}


def test_status_endpoint(fake):
    client, h = _client()
    fake("agy")
    s = client.get("/api/llm/cli?provider=antigravity", headers=h).json()
    assert s == dict(provider="antigravity", installed=True, version="9.8.7", signed_in=True,
                     account="ana@example.com (Google OAuth)", login_running=False)
    fake("claude", signed=False)
    s = client.get("/api/llm/cli?provider=claude_code", headers=h).json()
    assert s["installed"] and not s["signed_in"]
    fake("claude")
    assert client.get("/api/llm/cli?provider=claude_code", headers=h).json()["account"] == "ana@example.com (max)"
    assert client.get("/api/llm/cli?provider=anthropic", headers=h).status_code == 400
    assert client.get("/api/llm/cli?provider=codex").status_code == 401  # the token, as on every API call


def test_status_when_not_installed(monkeypatch):
    monkeypatch.setattr(cli_llm, "find_program", lambda binary, env_var: None)
    client, h = _client()
    s = client.get("/api/llm/cli?provider=codex", headers=h).json()
    assert s["installed"] is False and s["signed_in"] is False


def test_login_runs_in_the_background_shows_the_address_and_can_be_cancelled(fake):
    client, h = _client()
    fake("agy", "login_hang", signed=False)
    s = client.post("/api/llm/cli/login", json={"provider": "antigravity"}, headers=h).json()
    assert s["login_running"]
    for _ in range(100):
        s = client.get("/api/llm/cli?provider=antigravity", headers=h).json()
        if s.get("login_url"):
            break
        time.sleep(0.1)
    assert s["login_url"] == "https://accounts.example.com/o/oauth2/auth?client=x"
    # a second request while one runs does not start another
    again = client.post("/api/llm/cli/login", json={"provider": "antigravity"}, headers=h).json()
    assert again["login_running"] and cli_llm._logins["antigravity"].proc.poll() is None
    s = client.post("/api/llm/cli/login/cancel", json={"provider": "antigravity"}, headers=h).json()
    assert not s["login_running"] and "login_error" not in s
    assert client.post("/api/llm/cli/login", json={"provider": "antigravity"}).status_code == 401


def test_a_failed_login_reports_its_output(fake):
    client, h = _client()
    fake("agy", "login_fail", signed=False)
    client.post("/api/llm/cli/login", json={"provider": "antigravity"}, headers=h)
    job = cli_llm._logins["antigravity"]
    job.proc.wait(30)
    for _ in range(50):
        if job.code is not None:
            break
        time.sleep(0.1)
    s = client.get("/api/llm/cli?provider=antigravity", headers=h).json()
    assert not s["login_running"] and "Opening your browser" in s["login_error"]


def test_the_login_gives_up_after_its_time_limit(fake, monkeypatch):
    monkeypatch.setattr(cli_llm, "LOGIN_TIMEOUT", 1)
    fake("agy", "login_hang", signed=False)
    cli_llm.start_login("antigravity")
    job = cli_llm._logins["antigravity"]
    job.proc.wait(30)
    time.sleep(0.2)
    assert job.cancelled and "10 minutes" in cli_llm.login_state("antigravity")["login_error"]


@pytest.mark.parametrize("tool,name,expected", [("agy", "antigravity", ["logout"]), ("claude", "claude_code", ["auth", "logout"]),
                                                ("codex", "codex", ["logout"])])
def test_logout(fake, tool, name, expected):
    client, h = _client()
    fake(tool)
    r = client.post("/api/llm/cli/logout", json={"provider": name}, headers=h)
    assert r.status_code == 200 and fake.calls()[0]["args"] == expected


def test_status_is_get_only_and_actions_need_post():
    client, h = _client()
    # a GET (which may carry the token in its address) never signs in or out
    assert client.get("/api/llm/cli/login?provider=codex", headers=h).status_code in (403, 404, 405)
    assert client.get("/api/llm/cli/logout?provider=codex", headers=h).status_code in (403, 404, 405)
    assert "codex" not in cli_llm._logins


def test_readme_lists_the_cli_providers():
    from pathlib import Path
    text = (Path(cli_llm.__file__).parent / "README.md").read_text(encoding="utf-8")
    for word in ("Antigravity", "Claude Code", "Codex", "AUTOML_STUDIO_AGY"):
        assert word in text
