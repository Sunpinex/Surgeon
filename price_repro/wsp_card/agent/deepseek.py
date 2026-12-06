"""DeepSeek V4.1 Flash transport for Surgeon's local tool controller."""

import errno
from http.client import HTTPException, HTTPSConnection, IncompleteRead, RemoteDisconnected
import json
import os
from pathlib import Path
import socket
import ssl
import stat
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener, getproxies

from wsp_card.runs.gate2_assessment import _parse_json


DEFAULT_KEY_FILE = Path(__file__).resolve().parents[3] / ".runtime/wsp-card/deepseek-api-key"
_MAX_KEY_BYTES = 512
_MAX_REPLY_BYTES = 512 * 1024
_MAX_REQUEST_BYTES = 4 * 1024**2
_HOST = "api.deepseek.com"
_CHAT_PATH = "/chat/completions"
_TIMEOUT_SECONDS = 120


class DeepSeekError(RuntimeError):
    def __init__(self, message, *, http_status=None, code=None, phase=None):
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.phase = phase

    @property
    def retryable(self):
        return self.code in {
            "tls_peer_closed", "transport_timeout", "temporary_dns_error", "remote_disconnected",
            "connection_error", "incomplete_reply", "empty_reply", "invalid_response",
            "finish_insufficient_system_resource", "invalid_tool_turn", "empty_stop",
        } or self.http_status in (408, 500, 502, 503, 504)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _PersistentHTTPS:
    """Keep a verified TLS socket for one serial DeepSeek session."""

    def __init__(self):
        self._connection = HTTPSConnection(_HOST, timeout=_TIMEOUT_SECONDS, context=ssl.create_default_context())

    def open(self, request, timeout):
        if request.full_url != f"https://{_HOST}{_CHAT_PATH}" or timeout != _TIMEOUT_SECONDS:
            raise ValueError("unexpected DeepSeek request target or timeout")
        if self._connection is None:
            self._connection = HTTPSConnection(_HOST, timeout=_TIMEOUT_SECONDS, context=ssl.create_default_context())
        self._connection.request(request.get_method(), _CHAT_PATH, body=request.data, headers=dict(request.header_items()))
        response = self._connection.getresponse()
        if not 200 <= response.status < 300:
            # HTTPError owns the response and closes it in the caller, without following redirects.
            raise HTTPError(request.full_url, response.status, "DeepSeek HTTP error", response.headers, response)
        return response

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None


def _transport_code(error):
    cause = error.reason if isinstance(error, URLError) and isinstance(error.reason, BaseException) else error
    if isinstance(cause, ssl.SSLCertVerificationError):
        return "tls_certificate_error"
    if isinstance(cause, ssl.SSLEOFError):
        return "tls_peer_closed"
    if isinstance(cause, ssl.SSLError):
        return "tls_error"
    if isinstance(cause, socket.gaierror):
        return "temporary_dns_error" if cause.errno == socket.EAI_AGAIN else "dns_error"
    if isinstance(cause, TimeoutError):
        return "transport_timeout"
    if isinstance(cause, RemoteDisconnected):
        return "remote_disconnected"
    if isinstance(cause, IncompleteRead):
        return "incomplete_reply"
    if isinstance(cause, ConnectionError) or getattr(cause, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return "connection_error"
    return "transport_error"


def _key_value(key):
    if (not isinstance(key, str) or not 8 <= len(key) <= _MAX_KEY_BYTES
            or any(not 33 <= ord(char) <= 126 for char in key)):
        raise ValueError("provide a valid DeepSeek API key")
    return key


def save_key(path, key):
    """Save a newly provided key to a private path without replacing any file."""
    value = _key_value(key)
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(value + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_key(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
                raise ValueError
            data = file.read(_MAX_KEY_BYTES + 2)
        return _key_value(data.decode("ascii").removesuffix("\n"))
    except (OSError, ValueError):
        raise ValueError("provide DEEPSEEK_API_KEY or an owner-only DeepSeek key file") from None


class DeepSeekClient:
    """Use only the official DeepSeek endpoint, with bounded thinking replies."""

    model = "deepseek-flash"
    endpoint = f"https://{_HOST}{_CHAT_PATH}"

    def __init__(self, api_key, *, opener=None, model=None):
        self._api_key = _key_value(api_key)
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model must be a nonempty string")
            self.model = model.strip()
        if opener is None:
            proxies = getproxies()
            opener = build_opener(_NoRedirect) if proxies.get("https") or proxies.get("all") else _PersistentHTTPS()
        self._opener = opener

    def close(self):
        if isinstance(self._opener, _PersistentHTTPS):
            self._opener.close()

    @classmethod
    def from_settings(cls, key_file=None, *, model=None):
        if key_file is None and os.environ.get("DEEPSEEK_API_KEY"):
            return cls(os.environ["DEEPSEEK_API_KEY"], model=model)
        return cls(_read_key(DEFAULT_KEY_FILE if key_file is None else key_file), model=model)

    def complete(self, messages, tools):
        payload = {"model": self.model, "messages": messages,
                   "thinking": {"type": "enabled"}, "reasoning_effort": "high", "max_tokens": 16384}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (ValueError, TypeError, RecursionError):
            raise DeepSeekError("DeepSeek request could not be encoded", code="invalid_request") from None
        if len(body) > _MAX_REQUEST_BYTES:
            raise DeepSeekError("DeepSeek request exceeds the size limit", code="request_too_large")
        phase = "open"
        try:
            request = Request(self.endpoint, data=body, method="POST",
                              headers={"Authorization": "Bearer " + self._api_key, "Content-Type": "application/json"})
            with self._opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
                phase = "read"
                data = response.read(_MAX_REPLY_BYTES + 1)
                remaining = getattr(response, "length", None)
        except HTTPError as error:
            error.close()
            self.close()
            raise DeepSeekError("DeepSeek returned an HTTP error", http_status=error.code, code="http_error",
                                phase=phase) from None
        except (OSError, URLError, HTTPException) as error:
            self.close()
            raise DeepSeekError("DeepSeek transport failed", code=_transport_code(error), phase=phase) from None
        if len(data) > _MAX_REPLY_BYTES:
            self.close()
            raise DeepSeekError("DeepSeek reply exceeds the size limit", code="reply_too_large")
        if type(remaining) is int and remaining > 0:
            self.close()
            raise DeepSeekError("DeepSeek response body ended early", code="incomplete_reply", phase="read")
        if not data.strip():
            self.close()
            raise DeepSeekError("DeepSeek returned no response body", code="empty_reply", phase="read")
        try:
            choices = _parse_json(data)["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError
            choice = choices[0]
            finish, message = choice["finish_reason"], choice["message"]
        except (ValueError, TypeError, KeyError, RecursionError):
            raise DeepSeekError("DeepSeek reply could not be read", code="invalid_response") from None

        if finish not in ("stop", "tool_calls"):
            known_finishes = ("length", "content_filter", "insufficient_system_resource")
            code = "finish_" + finish if finish in known_finishes else "finish_unexpected"
            raise DeepSeekError("DeepSeek returned an incomplete assistant turn", code=code)
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise DeepSeekError("DeepSeek returned an invalid assistant message", code="invalid_response")
        calls = message.get("tool_calls")
        reasoning, content = message.get("reasoning_content"), message.get("content")
        if finish == "tool_calls":
            if (not isinstance(calls, list) or not calls or not isinstance(reasoning, str)
                    or (content is not None and not isinstance(content, str))):
                raise DeepSeekError("DeepSeek returned an invalid thinking tool turn", code="invalid_tool_turn")
        elif calls or not isinstance(content, str) or not content.strip():
            raise DeepSeekError("DeepSeek returned no final assistant text", code="empty_stop")
        return message
