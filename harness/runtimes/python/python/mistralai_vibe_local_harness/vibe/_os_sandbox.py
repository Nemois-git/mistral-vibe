"""OS-enforced command sandboxes for Smart Approve.

The policy is data supplied by the Host; this module turns it into the
platform launcher. A policy is deliberately small and host-neutral: extra
writable paths, path patterns that must not be visible, and the HTTP(S) proxy
through which network traffic may leave the machine.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import fnmatch
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
from urllib.parse import unquote, urlsplit, urlunsplit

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
_BACKSLASH = ord("\\")
_QUOTE = ord('"')
_COMMA = ord(",")
_VALIDATED_PLATFORMS: set[str] = set()


def validate_command_sandbox_host() -> None:
    """Fail before a session opens when this host cannot start a sandbox."""
    if sys.platform == "darwin":
        tool = shutil.which("sandbox-exec")
        if tool is None:
            raise CommandSandboxUnavailableError(
                "smart-approve requires macOS Seatbelt (sandbox-exec), which was not found"
            )
    elif sys.platform.startswith("linux"):
        tool = shutil.which("bwrap")
        if tool is None:
            raise CommandSandboxUnavailableError(
                "smart-approve requires bubblewrap (bwrap), which was not found"
            )
    else:
        raise CommandSandboxUnavailableError(
            f"smart-approve OS sandboxing is unsupported on {sys.platform}"
        )
    if sys.platform in _VALIDATED_PLATFORMS:
        return
    _probe_platform(tool)
    _VALIDATED_PLATFORMS.add(sys.platform)


def _probe_platform(tool: str) -> None:
    try:
        if sys.platform == "darwin":
            profile = _seatbelt_profile(
                workspace_roots=(Path.cwd(),),
                writable_paths=(),
                writable_files=(),
                hidden_patterns=(),
                network_port=None,
                temporary_root=Path(tempfile.gettempdir()),
            )
            completed = subprocess.run(
                [tool, "-p", profile, "/usr/bin/true"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        else:
            probe = [
                tool,
                "--die-with-parent",
                "--unshare-user",
                "--unshare-net",
                "--unshare-pid",
                "--cap-add",
                "CAP_NET_ADMIN",
            ]
            for root in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
                _append_bind(probe, Path(root))
            true_path = (
                "/usr/bin/true" if Path("/usr/bin/true").exists() else "/bin/true"
            )
            completed = subprocess.run(
                [*probe, true_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CommandSandboxUnavailableError(
            f"smart-approve OS sandbox could not start: {exc}"
        ) from exc
    if completed.returncode != 0:
        raise CommandSandboxUnavailableError(
            f"smart-approve OS sandbox could not start its platform probe "
            f"(exit status {completed.returncode})"
        )


async def prepare_sandboxed_invocation(
    argv: Sequence[str],
    *,
    workspace_roots: Sequence[Path],
    cwd: Path,
    env: Mapping[str, str],
    policy: CommandSandboxPolicy,
    creatable_files: Sequence[Path] = (),
    use_system_trust_store: bool = False,
    client_certificate: ClientCertificate | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Wrap ``argv`` in the host sandbox and return its adjusted environment."""
    await asyncio.to_thread(validate_command_sandbox_host)
    bridge = (
        await _network_bridge(
            policy.proxy_url,
            unix_socket=sys.platform.startswith("linux"),
            use_system_trust_store=use_system_trust_store,
            client_certificate=client_certificate,
        )
        if policy.proxy_url
        else None
    )
    sandbox_env = _sandbox_environment(env, bridge)
    if sys.platform == "darwin":
        return await asyncio.to_thread(
            _darwin_invocation,
            argv,
            workspace_roots=workspace_roots,
            env=sandbox_env,
            policy=policy,
            creatable_files=creatable_files,
            network_port=None if bridge is None else bridge.tcp_port,
        )
    socket_path = "" if bridge is None else bridge.unix_socket
    if bridge is not None:
        parsed = urlsplit(bridge.client_url)
        host = parsed.hostname or "127.0.0.1"
        userinfo = ""
        if parsed.username is not None:
            userinfo = parsed.username
            if parsed.password is not None:
                userinfo += f":{parsed.password}"
            userinfo += "@"
        bridge = SandboxNetworkEndpoints(
            tcp_port=bridge.tcp_port,
            unix_socket=bridge.unix_socket,
            client_url=urlunsplit((
                "http",
                f"{userinfo}{host}:{_LINUX_INNER_PROXY_PORT}",
                "",
                "",
                "",
            )),
        )
        sandbox_env = _sandbox_environment(env, bridge)
    return await asyncio.to_thread(
        _linux_invocation,
        argv,
        workspace_roots=workspace_roots,
        cwd=cwd,
        env=sandbox_env,
        policy=policy,
        creatable_files=creatable_files,
        unix_socket=socket_path,
        bridge_enabled=bridge is not None,
    )


def _darwin_invocation(
    argv: Sequence[str],
    *,
    workspace_roots: Sequence[Path],
    env: dict[str, str],
    policy: CommandSandboxPolicy,
    creatable_files: Sequence[Path],
    network_port: int | None,
) -> tuple[list[str], dict[str, str]]:
    # One empty scratch directory per command, never the user's shared temp
    # root: temporary files are operational scratch, not a read grant over
    # everything else the user or another application left there.
    temporary_root = Path(tempfile.mkdtemp(prefix="vibe-sandbox-")).resolve()
    temporary_root.chmod(0o700)
    env["TMPDIR"] = str(temporary_root)
    profile = _seatbelt_profile(
        workspace_roots=workspace_roots,
        writable_paths=policy.writable_paths,
        writable_files=(
            *policy.writable_files,
            *(str(path) for path in creatable_files),
        ),
        hidden_patterns=policy.hidden_patterns,
        network_port=network_port,
        temporary_root=temporary_root,
    )
    _register_scratch_dir(temporary_root)
    return [
        str(shutil.which("sandbox-exec") or "sandbox-exec"),
        "-p",
        profile,
        *argv,
    ], env


def _linux_invocation(
    argv: Sequence[str],
    *,
    workspace_roots: Sequence[Path],
    cwd: Path,
    env: dict[str, str],
    policy: CommandSandboxPolicy,
    creatable_files: Sequence[Path],
    unix_socket: str,
    bridge_enabled: bool,
) -> tuple[list[str], dict[str, str]]:
    inner_argv = _linux_inner_argv(
        argv, bridge_enabled=bridge_enabled, unix_socket=unix_socket
    )
    return (
        _bubblewrap_argv(
            inner_argv,
            workspace_roots=workspace_roots,
            writable_paths=policy.writable_paths,
            writable_files=policy.writable_files,
            creatable_files=creatable_files,
            hidden_patterns=policy.hidden_patterns,
            unix_socket=unix_socket,
            env_file=_linux_env_file(env),
            cwd=cwd,
        ),
        env,
    )


def sandboxed_exec_line(argv: Sequence[str]) -> str:
    """A POSIX shell line replacing the shell with the sandbox launcher."""
    return "exec " + shlex.join(argv)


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


def _digest_fields(value: bytes) -> dict[bytes, bytes]:
    parts: list[bytes] = []
    start = 0
    quoted = False
    escaped = False
    for index, byte in enumerate(value):
        if escaped:
            escaped = False
        elif byte == _BACKSLASH and quoted:
            escaped = True
        elif byte == _QUOTE:
            quoted = not quoted
        elif byte == _COMMA and not quoted:
            parts.append(value[start:index])
            start = index + 1
    parts.append(value[start:])
    fields: dict[bytes, bytes] = {}
    for part in parts:
        name, separator, raw = part.strip().partition(b"=")
        if not separator:
            continue
        raw = raw.strip()
        if raw.startswith(b'"') and raw.endswith(b'"'):
            raw = raw[1:-1]
        fields[name.lower()] = raw
    return fields


def _valid_digest_uri(uri: bytes | None, target: bytes) -> bool:
    if uri == target:
        return True
    if uri is None:
        return False
    try:
        parsed_target = urlsplit(target)
    except ValueError:
        return False
    if parsed_target.scheme not in {b"http", b"https"} or not parsed_target.netloc:
        return False
    origin_form = parsed_target.path or b"/"
    if parsed_target.query:
        origin_form += b"?" + parsed_target.query
    return uri == origin_form


def _valid_digest_identity(
    fields: dict[bytes, bytes], *, username: str, nonce: str
) -> bool:
    return (
        fields.get(b"username") == username.encode()
        and fields.get(b"realm") == b"vibe-sandbox"
        and fields.get(b"nonce") == nonce.encode()
    )


def _expected_digest_response(
    *,
    username: str,
    password: str,
    nonce: str,
    fields: dict[bytes, bytes],
    method: bytes,
    uri: bytes,
) -> bytes:
    ha1 = (
        hashlib
        .md5(f"{username}:vibe-sandbox:{password}".encode(), usedforsecurity=False)
        .hexdigest()
        .encode()
    )
    ha2 = hashlib.md5(method + b":" + uri, usedforsecurity=False).hexdigest().encode()
    qop = fields.get(b"qop")
    if qop:
        material = b":".join((
            ha1,
            nonce.encode(),
            fields.get(b"nc") or b"",
            fields.get(b"cnonce") or b"",
            qop,
            ha2,
        ))
    else:
        material = b":".join((ha1, nonce.encode(), ha2))
    return hashlib.md5(material, usedforsecurity=False).hexdigest().encode()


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
        self._upstream_authorization = None
        if userinfo:
            username, _separator, password = userinfo[:-1].partition(":")
            self._upstream_authorization = (
                "Basic "
                + base64.b64encode(
                    f"{unquote(username)}:{unquote(password)}".encode()
                ).decode()
            )
        self._local_user = "vibe-sandbox"
        self._local_password = secrets.token_urlsafe(24)
        self._local_digest_nonce = secrets.token_hex(16)
        self._local_authorization = (
            "Basic "
            + base64.b64encode(
                f"{self._local_user}:{self._local_password}".encode()
            ).decode()
        )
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
            socket_path = str(Path(socket_dir) / f"{id(self):x}.sock")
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
                f"{self._local_user}:{self._local_password}@127.0.0.1:{tcp_port}",
                "",
                "",
                "",
            )),
        )
        return self.endpoints

    def _valid_local_credentials(self, value: bytes, request_line: bytes) -> bool:
        scheme, separator, proof = value.partition(b" ")
        if not separator:
            return False
        if scheme.lower() == b"basic":
            expected = self._local_authorization.partition(" ")[2].encode()
            return hmac.compare_digest(proof, expected)
        if scheme.lower() != b"digest":
            return False
        request_parts = request_line.split(b" ")
        if len(request_parts) <= 1:
            return False
        fields = _digest_fields(proof)
        uri = fields.get(b"uri")
        response = fields.get(b"response")
        if (
            uri is None
            or response is None
            or not _valid_digest_identity(
                fields, username=self._local_user, nonce=self._local_digest_nonce
            )
            or not _valid_digest_uri(uri, request_parts[1])
        ):
            return False
        expected = _expected_digest_response(
            username=self._local_user,
            password=self._local_password,
            nonce=self._local_digest_nonce,
            fields=fields,
            method=request_parts[0],
            uri=uri,
        )
        return hmac.compare_digest(response, expected)

    def _rewrite_proxy_head(self, head: bytes) -> bytes | None:
        lines = head[:-4].split(b"\r\n")
        if not lines or not lines[0]:
            return None
        kept: list[bytes] = []
        credentials: list[bytes] = []
        for line in lines[1:]:
            name, separator, value = line.partition(b":")
            if not separator or not name:
                return None
            if name.lower() == b"proxy-authorization":
                credentials.append(value.strip())
            elif name.lower() in {b"connection", b"proxy-connection"}:
                continue
            else:
                kept.append(line)
        if len(credentials) != 1:
            return None
        if not self._valid_local_credentials(credentials[0], lines[0]):
            return None
        if self._upstream_authorization is not None:
            kept.append(
                b"Proxy-Authorization: " + self._upstream_authorization.encode()
            )
        kept.append(b"Connection: close")
        return b"\r\n".join([lines[0], *kept]) + b"\r\n\r\n"

    async def _forward(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await client_reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
            client_writer.close()
            await client_writer.wait_closed()
            return
        rewritten = self._rewrite_proxy_head(head)
        if rewritten is None:
            client_writer.write(
                b"HTTP/1.1 407 Proxy Authentication Required\r\n"
                b'Proxy-Authenticate: Basic realm="vibe-sandbox"\r\n'
                + b'Proxy-Authenticate: Digest realm="vibe-sandbox", nonce="'
                + self._local_digest_nonce.encode()
                + b'", algorithm=MD5, qop="auth"\r\n'
                + b"Connection: close\r\nContent-Length: 0\r\n\r\n"
            )
            await client_writer.drain()
            client_writer.close()
            await client_writer.wait_closed()
            return
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(
                self._host, self._port, ssl=self._tls
            )
        except (OSError, ssl.SSLError):
            client_writer.close()
            await client_writer.wait_closed()
            return
        upstream_writer.write(rewritten)
        await upstream_writer.drain()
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


_SCRATCH_DIRS: set[Path] = set()
_SCRATCH_LOCK = threading.Lock()
_SCRATCH_ATEXIT_REGISTERED = False


@dataclass(slots=True)
class _ScratchFrame:
    fd: int
    names: list[str]
    index: int
    name: str | None
    parent_fd: int | None


def _remove_scratch_tree(root: Path) -> None:
    owner_access = stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR
    open_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    mode = os.lstat(root).st_mode
    if not stat.S_ISDIR(mode):
        os.unlink(root)
        return
    if mode & owner_access != owner_access:
        os.chmod(root, owner_access, follow_symlinks=False)
    root_fd = os.open(root, open_flags)
    try:
        root_names = os.listdir(root_fd)
    except BaseException:
        os.close(root_fd)
        raise
    frames = [_ScratchFrame(root_fd, root_names, 0, None, None)]
    try:
        while frames:
            frame = frames[-1]
            if frame.index == len(frame.names):
                frames.pop()
                os.close(frame.fd)
                if frame.name is None or frame.parent_fd is None:
                    os.rmdir(root)
                else:
                    os.rmdir(frame.name, dir_fd=frame.parent_fd)
                continue
            name = frame.names[frame.index]
            frame.index += 1
            try:
                child_mode = os.stat(
                    name, dir_fd=frame.fd, follow_symlinks=False
                ).st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(child_mode):
                os.unlink(name, dir_fd=frame.fd)
                continue
            if child_mode & owner_access != owner_access:
                os.chmod(name, owner_access, dir_fd=frame.fd, follow_symlinks=False)
            child_fd = os.open(name, open_flags, dir_fd=frame.fd)
            try:
                child_names = os.listdir(child_fd)
            except BaseException:
                os.close(child_fd)
                raise
            frames.append(_ScratchFrame(child_fd, child_names, 0, name, frame.fd))
    finally:
        for frame in frames:
            os.close(frame.fd)


def _cleanup_scratch_dirs() -> None:
    with _SCRATCH_LOCK:
        paths = tuple(_SCRATCH_DIRS)
        _SCRATCH_DIRS.clear()
    for path in paths:
        try:
            _remove_scratch_tree(path)
        except OSError:
            pass


def _register_scratch_dir(path: Path) -> None:
    global _SCRATCH_ATEXIT_REGISTERED
    with _SCRATCH_LOCK:
        if not _SCRATCH_ATEXIT_REGISTERED:
            atexit.register(_cleanup_scratch_dirs)
            _SCRATCH_ATEXIT_REGISTERED = True
        _SCRATCH_DIRS.add(path)


def cleanup_sandbox_scratch(path: str | None) -> None:
    if not path:
        return
    scratch = Path(path)
    with _SCRATCH_LOCK:
        if scratch not in _SCRATCH_DIRS:
            return
    try:
        _remove_scratch_tree(scratch)
    except FileNotFoundError:
        pass
    except OSError:
        return
    with _SCRATCH_LOCK:
        _SCRATCH_DIRS.discard(scratch)


_SANDBOX_STATE_DIRS: set[Path] = set()


def _cleanup_sandbox_state_dirs() -> None:
    for path in _SANDBOX_STATE_DIRS:
        shutil.rmtree(path, ignore_errors=True)


def _sandbox_state_dir(kind: str) -> str:
    path = (
        Path(tempfile.gettempdir())
        / f"vibe-os-sandbox-{kind}-{os.getuid()}-{os.getpid()}"
    )
    path.mkdir(mode=0o700, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass
    if not _SANDBOX_STATE_DIRS:
        atexit.register(_cleanup_sandbox_state_dirs)
    _SANDBOX_STATE_DIRS.add(path)
    return str(path)


def _sandbox_socket_dir() -> str:
    return _sandbox_state_dir("proxy")


def _linux_env_file(env: Mapping[str, str]) -> Path:
    payload = json.dumps(dict(env), sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    directory = Path(_sandbox_state_dir("env"))
    path = directory / f"env-{digest}.json"
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".env-")
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(payload)
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return path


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


def _sb_quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _sb_regex_quote(value: str) -> str:
    # SBPL regex literals are raw strings: doubling backslashes would make them
    # part of the regex rather than quote the next regex metacharacter.
    return value.replace('"', '\\"')


def _seatbelt_filter(pattern: str, *, base: Path) -> str:
    path = Path(pattern).expanduser()
    if not path.is_absolute():
        path = base / path
    text = str(path)
    if any(char in pattern for char in "*?["):
        regex = _glob_regex(text)
        return f'(regex #"{_sb_regex_quote(regex)}")'
    try:
        resolved = str(path.resolve())
        if path.is_dir() or pattern.endswith(("/", os.sep)):
            return f'(subpath "{_sb_quote(resolved)}")'
    except OSError:
        pass
    return f'(literal "{_sb_quote(str(path.resolve()))}")'


def _glob_regex(pattern: str) -> str:
    translated = fnmatch.translate(pattern)
    # fnmatch wraps Python regexes as ``(?s:...)\Z``; SBPL regexes need
    # neither the flag wrapper nor Python's absolute-end spelling.
    inner = translated[4:-3] if translated.startswith("(?s:") else translated
    return "^" + inner + "$"


def _ancestor_metadata_rules(path: Path) -> list[str]:
    resolved = path.expanduser().resolve()
    return [
        f'(allow file-read-metadata (literal "{_sb_quote(str(parent))}"))'
        for parent in resolved.parents
        if parent != parent.parent
    ]


def _seatbelt_profile(
    *,
    workspace_roots: Sequence[Path],
    writable_paths: Sequence[str],
    writable_files: Sequence[str],
    hidden_patterns: Sequence[str],
    network_port: int | None,
    temporary_root: Path,
) -> str:
    system_reads = [
        "/System",
        "/usr",
        "/bin",
        "/sbin",
        "/opt",
        "/private/etc",
        "/etc",
        "/dev",
    ]
    writable = [
        *(str(root) for root in workspace_roots),
        *(str(Path(path)) for path in writable_paths),
    ]
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec)",
        "(allow process-fork)",
        "(allow signal (target same-sandbox))",
        "(allow sysctl-read)",
        '(allow file-read* (literal "/"))',
        '(allow file-read* (literal "/var"))',
    ]
    lines.extend(_ancestor_metadata_rules(temporary_root))
    for root in writable:
        lines.extend(_ancestor_metadata_rules(Path(root)))
    for filename in writable_files:
        lines.extend(_ancestor_metadata_rules(Path(filename)))
    for root in system_reads:
        lines.append(f'(allow file-read* (subpath "{_sb_quote(root)}"))')
    for root in writable:
        resolved = str(Path(root).expanduser().resolve())
        lines.append(
            f'(allow file-read* file-write* (subpath "{_sb_quote(resolved)}"))'
        )
    for filename in writable_files:
        resolved = str(Path(filename).expanduser().resolve())
        lines.append(
            f'(allow file-read* file-write* (literal "{_sb_quote(resolved)}"))'
        )
    lines.extend([
        '(allow file-read* file-write* (literal "/dev/null"))',
        '(allow file-read* (literal "/private/var/select/sh"))',
        f'(allow file-read* file-write* (subpath "{_sb_quote(str(temporary_root))}"))',
    ])
    for pattern in hidden_patterns:
        hidden = _seatbelt_filter(pattern, base=workspace_roots[0])
        lines.append(f"(deny file-read* file-write* {hidden})")
    if network_port is not None:
        lines.append(
            f'(allow network-outbound (remote tcp "localhost:{network_port}"))'
        )
    return "\n".join(lines)


OS_SANDBOX_HELPER_FLAG = "--internal-os-sandbox-helper"


def linux_sandbox_helper_main(args: Sequence[str]) -> None:
    sys.argv = [sys.argv[0], *args]
    exec(
        compile(_LINUX_FORWARDER, "<linux-sandbox-helper>", "exec"),
        {"__name__": "__main__"},
    )


def _linux_inner_argv(
    argv: Sequence[str], *, bridge_enabled: bool, unix_socket: str
) -> list[str]:
    helper_args = [
        unix_socket,
        str(_LINUX_INNER_PROXY_PORT),
        json.dumps(list(argv)),
        "1" if bridge_enabled else "0",
    ]
    executable = str(Path(sys.executable).resolve())
    if getattr(sys, "frozen", False):
        return [executable, OS_SANDBOX_HELPER_FLAG, *helper_args]
    return [executable, "-I", "-S", "-c", _LINUX_FORWARDER, *helper_args]


def _append_bind(args: list[str], source: Path, *, writable: bool = False) -> None:
    try:
        if source.is_symlink():
            target = os.readlink(source)
            args.extend(["--symlink", target, str(source)])
            return
        if not source.exists():
            return
    except OSError:
        return
    args.extend(["--bind" if writable else "--ro-bind", str(source), str(source)])


def _literal_hidden_paths(
    patterns: Sequence[str], *, workspace: Path
) -> tuple[Path, ...]:
    paths: list[Path] = []
    for pattern in patterns:
        if any(char in pattern for char in "*?["):
            raise CommandSandboxUnavailableError(
                "smart-approve cannot hide a denylisted glob with bubblewrap; "
                f"use exact paths on Linux: {pattern}"
            )
        path = Path(pattern).expanduser()
        if not path.is_absolute():
            path = workspace / path
        paths.append(path)
    return tuple(paths)


def _bind_writable_grant(args: list[str], path: Path) -> None:
    # A missing persistent grant is skipped rather than materialized: launching
    # an unrelated command must never recreate a file or directory the user
    # deleted.
    _append_bind(args, path, writable=True)


def _bind_creatable_file(args: list[str], path: Path) -> None:
    if not os.path.lexists(path):
        raise CommandSandboxUnavailableError(
            "smart-approve cannot sandbox-create the exact approved file "
            f"{path} on Linux; grant its parent directory instead"
        )
    if path.is_symlink() or not path.is_file():
        raise CommandSandboxUnavailableError(
            f"smart-approve approved file {path} is not a regular file"
        )
    _append_bind(args, path, writable=True)


def _unix_socket_paths(roots: Sequence[Path]) -> list[Path]:
    sockets: list[Path] = []
    for root in roots:
        try:
            if stat.S_ISSOCK(root.lstat().st_mode):
                sockets.append(root)
                continue
        except OSError:
            continue
        if not root.is_dir():
            continue
        for directory, _subdirectories, filenames in os.walk(root, followlinks=False):
            for filename in filenames:
                path = Path(directory) / filename
                try:
                    if stat.S_ISSOCK(path.lstat().st_mode):
                        sockets.append(path)
                except OSError:
                    continue
    return sockets


def _bind_hidden_path(args: list[str], path: Path) -> None:
    try:
        if path.is_dir():
            args.extend(["--tmpfs", str(path)])
        elif path.exists():
            args.extend(["--ro-bind", "/dev/null", str(path)])
    except OSError as exc:
        raise CommandSandboxUnavailableError(
            f"smart-approve cannot inspect denylisted path {path}: {exc}"
        ) from exc


def _bubblewrap_argv(
    inner_argv: Sequence[str],
    *,
    workspace_roots: Sequence[Path],
    writable_paths: Sequence[str],
    writable_files: Sequence[str],
    creatable_files: Sequence[Path],
    hidden_patterns: Sequence[str],
    unix_socket: str,
    env_file: Path,
    cwd: Path,
) -> list[str]:
    args = [
        str(shutil.which("bwrap") or "bwrap"),
        "--die-with-parent",
        "--unshare-user",
        "--unshare-net",
        "--unshare-pid",
        "--cap-add",
        "CAP_NET_ADMIN",
        "--unshare-ipc",
        "--unshare-uts",
        "--clearenv",
    ]
    system_roots = [
        Path(root)
        for root in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/opt", "/nix")
    ]
    base_prefix = Path(sys.base_prefix)
    if not any(
        base_prefix.is_relative_to(root) for root in system_roots if root.exists()
    ):
        system_roots.append(base_prefix)
    for root in system_roots:
        _append_bind(args, root)
    executable = Path(sys.executable).resolve()
    if not any(
        executable.is_relative_to(root) for root in system_roots if root.exists()
    ):
        _append_bind(
            args, executable.parent if getattr(sys, "frozen", False) else executable
        )
    for filename in ("passwd", "group", "nsswitch.conf", "resolv.conf", "hosts"):
        _append_bind(args, Path("/etc") / filename)
    _append_bind(args, Path("/etc/ssl"))
    args.extend(["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"])
    args.extend(["--ro-bind", str(env_file), "/run/vibe-sandbox-env.json"])
    for root in workspace_roots:
        _append_bind(args, root, writable=True)
    for path in writable_paths:
        _bind_writable_grant(args, Path(path).expanduser())
    bound_files: set[str] = set()
    writable_trees = (
        *workspace_roots,
        *(Path(path).expanduser() for path in writable_paths),
    )
    for path in creatable_files:
        expanded = path.expanduser()
        key = str(expanded)
        if key in bound_files or any(
            expanded.is_relative_to(root) for root in writable_trees
        ):
            continue
        bound_files.add(key)
        _bind_creatable_file(args, expanded)
    for path in writable_files:
        expanded = Path(path).expanduser()
        key = str(expanded)
        if key in bound_files:
            continue
        bound_files.add(key)
        _bind_writable_grant(args, expanded)
    hidden = _literal_hidden_paths(hidden_patterns, workspace=workspace_roots[0])
    for path in hidden:
        _bind_hidden_path(args, path)
    socket_roots = (
        *workspace_roots,
        *(Path(path).expanduser() for path in writable_paths),
        *(Path(path).expanduser() for path in writable_files),
    )
    for path in _unix_socket_paths(socket_roots):
        args.extend(["--ro-bind", "/dev/null", str(path)])
    if unix_socket:
        socket_directory = str(Path(unix_socket).parent)
        args.extend(["--ro-bind", socket_directory, socket_directory])
    args.extend(["--chdir", str(cwd), *inner_argv])
    return args


# Runs inside the Linux network namespace. It is the only TCP listener there;
# every accepted connection is relayed byte-for-byte over the bind-mounted
# Unix socket to the trusted bridge in the host process.
_LINUX_FORWARDER = r"""
import ctypes
import fnmatch
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading

port = int(sys.argv[2])
argv = json.loads(sys.argv[3])
bridge_enabled = sys.argv[4] == "1"
unix_socket = sys.argv[1]
if bridge_enabled and not os.path.exists(unix_socket):
    raise SystemExit("smart-approve proxy socket is not visible in the sandbox")

def copy(source, target):
    try:
        while True:
            data = source.recv(65536)
            if not data:
                break
            target.sendall(data)
    except OSError:
        pass
    for sock in (source, target):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

def handle(client):
    try:
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        upstream.connect(unix_socket)
    except OSError:
        client.close()
        return
    threading.Thread(target=copy, args=(client, upstream), daemon=True).start()
    threading.Thread(target=copy, args=(upstream, client), daemon=True).start()

def bring_loopback_up():
    # A fresh network namespace starts with lo down. CAP_NET_ADMIN is confined
    # to that namespace, so enabling loopback cannot alter the host network.
    libc = ctypes.CDLL(None, use_errno=True)
    request = ctypes.create_string_buffer(40)
    struct.pack_into("16sH", request, 0, b"lo", 0)
    control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        if libc.ioctl(control.fileno(), 0x8913, request) != 0:  # SIOCGIFFLAGS
            raise OSError(ctypes.get_errno(), "could not inspect loopback")
        flags = struct.unpack_from("H", request, 16)[0]
        struct.pack_into("H", request, 16, flags | 1)  # IFF_UP
        if libc.ioctl(control.fileno(), 0x8914, request) != 0:  # SIOCSIFFLAGS
            raise OSError(ctypes.get_errno(), "could not enable loopback")
    finally:
        control.close()

bring_loopback_up()
listener = None
if bridge_enabled:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen()
    listener.settimeout(0.2)
with open("/run/vibe-sandbox-env.json", encoding="utf-8") as env_file:
    child_env = json.load(env_file)
child = subprocess.Popen(argv, env=child_env)

def forward_signal(signum, _frame):
    if child.poll() is None:
        child.send_signal(signum)

signal.signal(signal.SIGTERM, forward_signal)
signal.signal(signal.SIGINT, forward_signal)
while child.poll() is None:
    if listener is None:
        try:
            child.wait(0.2)
        except subprocess.TimeoutExpired:
            pass
        continue
    try:
        connection, _ = listener.accept()
    except TimeoutError:
        continue
    except socket.timeout:
        continue
    threading.Thread(target=handle, args=(connection,), daemon=True).start()
raise SystemExit(child.returncode)
"""


__all__ = [
    "CommandSandboxPolicy",
    "CommandSandboxPolicySource",
    "CommandSandboxUnavailableError",
    "prepare_sandboxed_invocation",
    "sandboxed_exec_line",
    "validate_command_sandbox_host",
]
