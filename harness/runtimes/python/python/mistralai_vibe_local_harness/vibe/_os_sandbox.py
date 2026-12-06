"""OS-enforced command sandboxes for Smart Approve.

The policy is data supplied by the Host; this module turns it into the
platform launcher. A policy is deliberately small and host-neutral: extra
writable paths, path patterns that must not be visible, and the HTTP(S) proxy
through which network traffic may leave the machine.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import fnmatch
import json
import os
from pathlib import Path
import shlex
import shutil
import ssl
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit, urlunsplit

from mistralai_vibe_local_harness.vibe._ssl import (
    ClientCertificate,
    build_ssl_context,
    ssl_cache_key,
)


class CommandSandboxUnavailableError(ValueError):
    """The host cannot enforce the command sandbox."""


@dataclass(frozen=True, slots=True)
class CommandSandboxPolicy:
    """What one Smart Approve command may reach."""

    writable_paths: tuple[str, ...] = ()
    writable_files: tuple[str, ...] = ()
    hidden_patterns: tuple[str, ...] = ()
    proxy_url: str | None = None


type CommandSandboxPolicySource = Callable[[], CommandSandboxPolicy]


@dataclass(frozen=True, slots=True)
class SandboxNetworkEndpoints:
    tcp_port: int
    unix_socket: str
    client_url: str


_PROXY_ENV_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_NO_PROXY_NAMES = ("NO_PROXY", "no_proxy")
_LINUX_INNER_PROXY_PORT = 46357
_VALIDATED_PLATFORMS: set[str] = set()


def _sandbox_environment(
    env: Mapping[str, str], bridge: SandboxNetworkEndpoints | None
) -> dict[str, str]:
    result = dict(env)
    for name in (*_PROXY_ENV_NAMES, *_NO_PROXY_NAMES):
        result.pop(name, None)
    if bridge is not None:
        for name in _PROXY_ENV_NAMES:
            result[name] = bridge.client_url
        for name in _NO_PROXY_NAMES:
            result[name] = ""
    return result


def _proxy_url(value: str) -> tuple[str, str, int, bool, str]:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"}:
        raise CommandSandboxUnavailableError(
            f"smart-approve requires an HTTP(S) proxy, not {parsed.scheme or 'a URL without a scheme'}"
        )
    if not parsed.hostname:
        raise CommandSandboxUnavailableError("smart-approve proxy URL has no host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    userinfo = ""
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    return parsed.hostname, userinfo, port, parsed.scheme == "https", parsed.path


class _ProxyBridge:
    def __init__(
        self,
        proxy_url: str,
        *,
        use_system_trust_store: bool,
        client_certificate: ClientCertificate | None,
    ) -> None:
        host, userinfo, port, use_tls, _path = _proxy_url(proxy_url)
        self._host = host
        self._port = port
        self._tls = (
            build_ssl_context(
                use_system_trust_store=use_system_trust_store,
                client_certificate=client_certificate,
            )
            if use_tls
            else None
        )
        self._userinfo = userinfo
        self._tcp_server: asyncio.AbstractServer | None = None
        self._unix_server: asyncio.AbstractServer | None = None
        self.endpoints: SandboxNetworkEndpoints | None = None

    async def start(self, *, unix_socket: bool) -> SandboxNetworkEndpoints:
        if self.endpoints is not None:
            return self.endpoints
        tcp = None
        tcp_port = 0
        socket_path = ""
        unix = None
        if unix_socket:
            socket_dir = _sandbox_socket_dir()
            socket_path = str(
                Path(socket_dir) / f"proxy-{os.getpid()}-{id(self):x}.sock"
            )
            unix = await asyncio.start_unix_server(self._forward, path=socket_path)
        else:
            tcp = await asyncio.start_server(
                self._forward, "127.0.0.1", 0, reuse_address=True
            )
            tcp_port = tcp.sockets[0].getsockname()[1]
        self._tcp_server = tcp
        self._unix_server = unix
        self.endpoints = SandboxNetworkEndpoints(
            tcp_port=tcp_port,
            unix_socket=socket_path,
            client_url=urlunsplit((
                "http",
                f"{self._userinfo}127.0.0.1:{tcp_port}",
                "",
                "",
                "",
            )),
        )
        return self.endpoints

    async def _forward(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(
                self._host, self._port, ssl=self._tls
            )
        except (OSError, ssl.SSLError):
            client_writer.close()
            await client_writer.wait_closed()
            return
        await asyncio.gather(
            _pipe_stream(client_reader, upstream_writer),
            _pipe_stream(upstream_reader, client_writer),
            return_exceptions=True,
        )
        for writer in (client_writer, upstream_writer):
            writer.close()
        await asyncio.gather(
            client_writer.wait_closed(),
            upstream_writer.wait_closed(),
            return_exceptions=True,
        )


async def _pipe_stream(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    try:
        while chunk := await reader.read(64 * 1024):
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    if writer.can_write_eof():
        try:
            writer.write_eof()
        except (ConnectionError, OSError):
            pass


def _sandbox_socket_dir() -> str:
    path = Path(tempfile.gettempdir()) / f"vibe-os-sandbox-{os.getuid()}-{os.getpid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass
    return str(path)


_BRIDGES: dict[tuple[object, str, bool, object], _ProxyBridge] = {}
_BRIDGES_LOCK = asyncio.Lock()


async def _network_bridge(
    proxy_url: str,
    *,
    unix_socket: bool,
    use_system_trust_store: bool,
    client_certificate: ClientCertificate | None,
) -> SandboxNetworkEndpoints:
    tls_key = ssl_cache_key(
        use_system_trust_store=use_system_trust_store,
        client_certificate=client_certificate,
    )
    key = (asyncio.get_running_loop(), proxy_url, unix_socket, tls_key)
    async with _BRIDGES_LOCK:
        bridge = _BRIDGES.get(key)
        if bridge is None:
            bridge = _ProxyBridge(
                proxy_url,
                use_system_trust_store=use_system_trust_store,
                client_certificate=client_certificate,
            )
            _BRIDGES[key] = bridge
        return await bridge.start(unix_socket=unix_socket)


