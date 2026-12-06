from io import BytesIO
import json
import ssl
from stat import S_IMODE
from urllib.error import HTTPError, URLError

import pytest

from wsp_card.agent.deepseek import DeepSeekClient, DeepSeekError, save_key
from wsp_card.agent import deepseek


def test_key_config_is_private_and_exclusive(tmp_path):
    file = tmp_path / "key"
    save_key(file, "synthetic-deepseek-key")
    assert S_IMODE(file.stat().st_mode) == 0o600
    assert DeepSeekClient.from_settings(file).model == "deepseek-flash"
    with pytest.raises(FileExistsError):
        save_key(file, "another-synthetic-key")
    alias = tmp_path / "alias"
    alias.symlink_to(file)
    with pytest.raises(ValueError, match="owner-only"):
        DeepSeekClient.from_settings(alias)
    file.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        DeepSeekClient.from_settings(file)


def test_deepseek_uses_official_endpoint_and_keeps_thinking_turn():
    message = {"role": "assistant", "content": None, "reasoning_content": "simulated thinking",
               "tool_calls": [{"id": "call_1", "type": "function",
                               "function": {"name": "run_python", "arguments": "{}"}}]}

    class Opener:
        def open(self, request, timeout):
            assert request.full_url == "https://api.deepseek.com/chat/completions"
            assert request.get_method() == "POST" and timeout == 120
            assert request.get_header("Authorization") == "Bearer synthetic-deepseek-key"
            body = json.loads(request.data)
            assert body["model"] == "deepseek-flash" and body["tool_choice"] == "auto"
            assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"
            assert body["max_tokens"] == 16384
            return BytesIO(json.dumps({"choices": [{"finish_reason": "tool_calls", "message": message}]}).encode())

    schemas = [{"type": "function", "function": {"name": "run_python", "parameters": {"type": "object"}}}]
    assert DeepSeekClient("synthetic-deepseek-key", opener=Opener()).complete([], schemas) == message


def test_answer_only_request_omits_tool_configuration():
    class Opener:
        def open(self, request, timeout):
            body = json.loads(request.data)
            assert "tools" not in body and "tool_choice" not in body
            return BytesIO(b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"answer"}}]}')

    assert DeepSeekClient("synthetic-deepseek-key", opener=Opener()).complete([], [])["content"] == "answer"


def test_deepseek_rejects_partial_turns_and_sanitizes_http_errors():
    class Opener:
        data = b'{"choices":[{"finish_reason":"length","message":{"role":"assistant"}}]}'

        def open(self, request, timeout):
            if self.data is None:
                raise HTTPError(request.full_url, 401, "private detail", {}, BytesIO(b"private response"))
            return BytesIO(self.data)

    test = Opener()
    client = DeepSeekClient("synthetic-deepseek-key", opener=test)
    with pytest.raises(DeepSeekError, match="incomplete"):
        client.complete([], [])
    test.data = None
    with pytest.raises(DeepSeekError, match="^DeepSeek returned an HTTP error$") as error:
        client.complete([], [])
    assert error.value.http_status == 401
    assert not error.value.retryable


def test_direct_client_reuses_connection_and_discards_it_after_tls_eof(monkeypatch):
    events = []

    class Connection:
        def __init__(self, host, *, timeout, context):
            assert host == "api.deepseek.com" and timeout == 120
            assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
            events.append("create")

        def request(self, method, path, *, body, headers):
            assert method == "POST" and path == "/chat/completions"
            assert headers["Authorization"] == "Bearer synthetic-deepseek-key"
            events.append("request")
            if events.count("request") == 3:
                raise URLError(ssl.SSLEOFError(8, "private TLS detail"))

        def getresponse(self):
            response = BytesIO(b'\n\n{"choices":[{"finish_reason":"stop","message":'
                               b'{"role":"assistant","content":"ok"}}]}')
            response.status = 200
            response.length = 0
            return response

        def close(self):
            events.append("close")

    monkeypatch.setattr(deepseek, "getproxies", lambda: {})
    monkeypatch.setattr(deepseek, "HTTPSConnection", Connection)
    client = DeepSeekClient("synthetic-deepseek-key")
    assert client.complete([], [])["content"] == client.complete([], [])["content"] == "ok"
    with pytest.raises(DeepSeekError, match="^DeepSeek transport failed$") as error:
        client.complete([], [])
    assert (error.value.code, error.value.phase, error.value.retryable) == ("tls_peer_closed", "open", True)
    assert events == ["create", "request", "request", "request", "close"]


def test_short_body_with_usable_json_is_still_rejected():
    class Opener:
        def open(self, request, timeout):
            response = BytesIO(b'{"choices":[{"finish_reason":"stop","message":'
                               b'{"role":"assistant","content":"ok"}}]}')
            response.length = 8
            return response

    with pytest.raises(DeepSeekError) as error:
        DeepSeekClient("synthetic-deepseek-key", opener=Opener()).complete([], [])
    assert (error.value.code, error.value.phase, error.value.retryable) == ("incomplete_reply", "read", True)


def test_certificate_failure_reports_stage_and_is_terminal():
    class Opener:
        def open(self, request, timeout):
            raise URLError(ssl.SSLCertVerificationError(1, "private TLS detail"))

    with pytest.raises(DeepSeekError, match="^DeepSeek transport failed$") as error:
        DeepSeekClient("synthetic-deepseek-key", opener=Opener()).complete([], [])
    assert (error.value.code, error.value.phase, error.value.retryable) == ("tls_certificate_error", "open", False)


def test_custom_model_override_preserves_default():
    seen = []

    class Opener:
        def open(self, request, timeout):
            seen.append(json.loads(request.data)["model"])
            return BytesIO(b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]}')

    client = DeepSeekClient("synthetic-deepseek-key", opener=Opener(), model="deepseek-reasoner")
    assert client.model == "deepseek-reasoner"
    assert client.complete([], [])["content"] == "ok"
    assert seen == ["deepseek-reasoner"]
    with pytest.raises(ValueError, match="nonempty"):
        DeepSeekClient("synthetic-deepseek-key", opener=Opener(), model="  ")

