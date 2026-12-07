from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import re
import socket
import ssl
import sys
from types import SimpleNamespace
from typing import cast

import pytest

from mistralai_vibe_local_harness.vibe import (
    _os_sandbox as os_sandbox,
    _runtime_config,
    _shell_tools,
)
from mistralai_vibe_local_harness.vibe._os_sandbox import (
    CommandSandboxPolicy,
    CommandSandboxUnavailableError,
    prepare_sandboxed_invocation,
    validate_command_sandbox_host,
)
from mistralai_vibe_local_harness.vibe._processes._manager import (
    ProcessTerminalSnapshot,
)
from mistralai_vibe_local_harness.vibe._runtime import DurableSessionRuntime
from mistralai_vibe_local_harness.vibe._runtime_config import LocalRuntimeAdapterConfig
from mistralai_vibe_local_harness.vibe._ssl import ClientCertificate
from vibe.app_server._unified_permissions import UnifiedPermissionResolver
from vibe.core.tools.models import ApprovedRule, PermissionScope
from vibe.core.tools.permissions import PermissionStore


@pytest.fixture(autouse=True)
def clear_sandbox_probe_cache() -> None:
    os_sandbox._VALIDATED_PLATFORMS.clear()


def test_seatbelt_glob_translation_uses_fnmatch_character_classes() -> None:
    regex = os_sandbox._glob_regex("/tmp/secret-[ab]")[1:-1]
    assert re.fullmatch(regex, "/tmp/secret-a")
    assert not re.fullmatch(regex, "/tmp/secret-c")

    negated = os_sandbox._glob_regex("/tmp/secret-[!ab]")[1:-1]
    assert re.fullmatch(negated, "/tmp/secret-c")
    assert not re.fullmatch(negated, "/tmp/secret-a")


def test_validate_fails_closed_on_unsupported_platform(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    with pytest.raises(CommandSandboxUnavailableError, match="unsupported"):
        validate_command_sandbox_host()


def test_validate_fails_closed_without_linux_bubblewrap(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: None)

    with pytest.raises(CommandSandboxUnavailableError, match="bubblewrap"):
        validate_command_sandbox_host()


def test_validate_fails_closed_without_macos_seatbelt(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: None)

    with pytest.raises(CommandSandboxUnavailableError, match="sandbox-exec"):
        validate_command_sandbox_host()


def test_proxy_bridge_uses_the_runtime_tls_policy(monkeypatch) -> None:
    certificate = ClientCertificate(cert_file="cert.pem")
    context = ssl.create_default_context()
    calls: list[dict[str, object]] = []

    def build_context(**kwargs: object) -> ssl.SSLContext:
        calls.append(kwargs)
        return context

    monkeypatch.setattr(os_sandbox, "build_ssl_context", build_context)

    bridge = os_sandbox._ProxyBridge(
        "https://proxy.example:8443",
        use_system_trust_store=True,
        client_certificate=certificate,
    )

    assert bridge._tls is context
    assert calls == [
        {"use_system_trust_store": True, "client_certificate": certificate}
    ]


def test_proxy_bridge_rewrites_only_authenticated_client_credentials() -> None:
    bridge = os_sandbox._ProxyBridge(
        "http://proxy.example:8080",
        use_system_trust_store=False,
        client_certificate=None,
    )
    head = (
        b"CONNECT example.test:443 HTTP/1.1\r\n"
        + b"Host: example.test:443\r\n"
        + b"Proxy-Authorization: "
        + bridge._local_authorization.encode()
        + b"\r\n\r\n"
    )

    rewritten = bridge._rewrite_proxy_head(head)

    assert rewritten is not None
    assert bridge._local_authorization.encode() not in rewritten
    assert b"Proxy-Authorization:" not in rewritten
    assert b"Connection: close" in rewritten
    assert bridge._rewrite_proxy_head(head.replace(b"Basic ", b"Basic x", 1)) is None


def test_proxy_bridge_accepts_digest_for_its_local_capability() -> None:
    bridge = os_sandbox._ProxyBridge(
        "http://proxy.example:8080",
        use_system_trust_store=False,
        client_certificate=None,
    )
    ha1 = hashlib.md5(
        f"{bridge._local_user}:vibe-sandbox:{bridge._local_password}".encode(),
        usedforsecurity=False,
    ).hexdigest()
    ha2 = hashlib.md5(b"CONNECT:example.test:443", usedforsecurity=False).hexdigest()
    material = f"{ha1}:{bridge._local_digest_nonce}:00000001:clientnonce:auth:{ha2}"
    response = hashlib.md5(material.encode(), usedforsecurity=False).hexdigest()
    credentials = (
        f'Digest username="{bridge._local_user}", realm="vibe-sandbox", '
        f'nonce="{bridge._local_digest_nonce}", uri="example.test:443", '
        f'response="{response}", qop=auth, nc=00000001, cnonce="clientnonce"'
    ).encode()

    assert bridge._valid_local_credentials(
        credentials, b"CONNECT example.test:443 HTTP/1.1"
    )


def test_proxy_bridge_injects_upstream_basic_credentials_after_local_auth() -> None:
    bridge = os_sandbox._ProxyBridge(
        "http://user:pass@proxy.example:8080",
        use_system_trust_store=False,
        client_certificate=None,
    )
    head = (
        b"CONNECT example.test:443 HTTP/1.1\r\n"
        + b"Proxy-Authorization: "
        + bridge._local_authorization.encode()
        + b"\r\n\r\n"
    )

    rewritten = bridge._rewrite_proxy_head(head)

    assert rewritten is not None
    assert b"Proxy-Authorization: Basic dXNlcjpwYXNz" in rewritten
    assert bridge._local_authorization.encode() not in rewritten


@pytest.mark.asyncio
async def test_proxy_bridge_hides_upstream_credentials_from_commands() -> None:
    bridge = os_sandbox._ProxyBridge(
        "http://user:pass@proxy.example:8080",
        use_system_trust_store=False,
        client_certificate=None,
    )
    endpoints = await bridge.start(unix_socket=False)
    try:
        assert endpoints.client_url.startswith(f"http://{bridge._local_user}:")
        assert "user:pass" not in endpoints.client_url
    finally:
        assert bridge._tcp_server is not None
        bridge._tcp_server.close()
        await bridge._tcp_server.wait_closed()


def test_proxy_bridge_accepts_digest_origin_form_for_absolute_http_targets() -> None:
    bridge = os_sandbox._ProxyBridge(
        "http://proxy.example:8080",
        use_system_trust_store=False,
        client_certificate=None,
    )
    ha1 = hashlib.md5(
        f"{bridge._local_user}:vibe-sandbox:{bridge._local_password}".encode(),
        usedforsecurity=False,
    ).hexdigest()
    ha2 = hashlib.md5(b"GET:/item?x=1", usedforsecurity=False).hexdigest()
    material = f"{ha1}:{bridge._local_digest_nonce}:{ha2}"
    response = hashlib.md5(material.encode(), usedforsecurity=False).hexdigest()
    credentials = (
        f'Digest username="{bridge._local_user}", realm="vibe-sandbox", '
        f'nonce="{bridge._local_digest_nonce}", uri="/item?x=1", '
        f'response="{response}"'
    ).encode()

    assert bridge._valid_local_credentials(
        credentials, b"GET http://example.test/item?x=1 HTTP/1.1"
    )


@pytest.mark.asyncio
async def test_macos_invocation_hides_denied_paths_and_filters_network(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os_sandbox, "validate_command_sandbox_host", lambda: None)
    monkeypatch.setattr(
        os_sandbox.shutil, "which", lambda _name: "/usr/bin/sandbox-exec"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(os_sandbox.tempfile, "mkdtemp", lambda prefix: str(scratch))
    secret = workspace / "secret.txt"
    secret.write_text("secret")

    argv, env = await prepare_sandboxed_invocation(
        ["/bin/sh", "-c", "cat secret.txt"],
        workspace_roots=(workspace,),
        cwd=workspace,
        env={"HTTP_PROXY": "http://direct.example:8080", "NO_PROXY": "*"},
        policy=CommandSandboxPolicy(
            hidden_patterns=(str(secret),), proxy_url="http://127.0.0.1:1"
        ),
    )

    assert argv[0] == "/usr/bin/sandbox-exec"
    assert argv[3:] == ["/bin/sh", "-c", "cat secret.txt"]
    profile = argv[2]
    deny = f'(deny file-read* file-write* (literal "{secret}"))'
    assert deny in profile
    assert profile.index(deny) > profile.index(f'(subpath "{workspace}")')
    assert f'(allow file-read-metadata (literal "{tmp_path}"))' in profile
    assert '(allow network-outbound (remote tcp "localhost:' in profile
    assert env["TMPDIR"] == str(scratch)
    assert env["HTTP_PROXY"].startswith("http://vibe-sandbox:")
    assert "@127.0.0.1:" in env["HTTP_PROXY"]
    assert env["HTTPS_PROXY"] == env["HTTP_PROXY"]
    assert env["NO_PROXY"] == ""


@pytest.mark.asyncio
async def test_foreground_command_cleanup_removes_macos_scratch(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    os_sandbox._register_scratch_dir(scratch)

    async def fake_prepare(argv, **_kwargs):
        return argv, {"TMPDIR": str(scratch)}

    async def fake_spawn(*_args, **_kwargs):
        return object()

    async def fake_collect(*_args, **_kwargs):
        return {
            "command": "true",
            "stdout": "",
            "stderr": "",
            "returncode": 0,
            "was_truncated": False,
        }

    monkeypatch.setattr(_shell_tools, "prepare_sandboxed_invocation", fake_prepare)
    monkeypatch.setattr(_shell_tools._sandbox_helper, "spawn_shell", fake_spawn)
    monkeypatch.setattr(_shell_tools._sandbox_helper, "collect_bash", fake_collect)
    config = LocalRuntimeAdapterConfig(command_sandbox=lambda: CommandSandboxPolicy())

    await _shell_tools.run_bash(_shell_tools.BashArgs(command="true"), config)

    assert not scratch.exists()


@pytest.mark.asyncio
async def test_background_process_terminal_snapshot_removes_macos_scratch(
    monkeypatch, tmp_path: Path
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    os_sandbox._register_scratch_dir(scratch)
    runtime = object.__new__(DurableSessionRuntime)
    runtime._process_sandbox_scratch = {"process-test": str(scratch)}
    runtime._terminal_tasks = {}
    runtime._pending_terminal_snapshots = {}
    runtime._terminal_retry_wakeup = asyncio.Event()
    monkeypatch.setattr(runtime, "_schedule_terminal_snapshot", lambda _snapshot: None)

    runtime.submit_terminal_snapshot(
        ProcessTerminalSnapshot(
            process_id="process-test",
            pty_backend="posix",
            started_at="2026-01-01T00:00:00Z",
            finished_at="2026-01-01T00:00:01Z",
            status="completed",
            exit_code=0,
            output_available=True,
        )
    )

    async with asyncio.timeout(1):
        while scratch.exists():
            await asyncio.sleep(0.01)


def test_scratch_cleanup_removes_readonly_directories(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    readonly = scratch / "docs"
    readonly.mkdir(parents=True)
    (readonly / "guide.txt").write_text("read-only")
    readonly.chmod(0)
    os_sandbox._register_scratch_dir(scratch)

    try:
        os_sandbox.cleanup_sandbox_scratch(str(scratch))
    finally:
        if readonly.exists():
            readonly.chmod(0o755)

    assert not scratch.exists()
    assert scratch not in os_sandbox._SCRATCH_DIRS


def test_scratch_cleanup_unlinks_symlinks_without_following_them(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / "scratch"
    outside = tmp_path / "outside"
    scratch.mkdir()
    outside.mkdir()
    target = outside / "keep.txt"
    target.write_text("keep")
    (scratch / "link").symlink_to(outside, target_is_directory=True)
    os_sandbox._register_scratch_dir(scratch)

    os_sandbox.cleanup_sandbox_scratch(str(scratch))

    assert not scratch.exists()
    assert target.read_text() == "keep"


def test_failed_scratch_cleanup_stays_registered(monkeypatch, tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    os_sandbox._register_scratch_dir(scratch)

    def fail_remove(*_args, **_kwargs) -> None:
        raise PermissionError("still busy")

    monkeypatch.setattr(os_sandbox, "_remove_scratch_tree", fail_remove)

    os_sandbox.cleanup_sandbox_scratch(str(scratch))

    assert scratch in os_sandbox._SCRATCH_DIRS
    os_sandbox._SCRATCH_DIRS.discard(scratch)


@pytest.mark.asyncio
async def test_linux_invocation_uses_network_namespace_and_fail_closed_globs(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox, "validate_command_sandbox_host", lambda: None)
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: "/usr/bin/bwrap")

    argv, _env = await prepare_sandboxed_invocation(
        ["/bin/sh", "-c", "true"],
        workspace_roots=(tmp_path,),
        cwd=tmp_path,
        env={"API_KEY": "secret"},
        policy=CommandSandboxPolicy(),
    )

    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-net" in argv
    assert "--setenv" not in argv
    assert "secret" not in argv
    env_bind = argv.index("/run/vibe-sandbox-env.json")
    assert Path(argv[env_bind - 1]).read_text().find("secret") >= 0
    # Even without a proxy the inner bootstrap runs so loopback is up for
    # localhost-only integration tests inside the fresh network namespace.
    assert argv[-1] == "0"
    chdir = argv.index("--chdir")
    assert argv[chdir + 3 : chdir + 6] == ["-I", "-S", "-c"]
    workspace_bind = argv.index("--bind")
    assert argv[workspace_bind + 1 : workspace_bind + 3] == [
        str(tmp_path),
        str(tmp_path),
    ]

    with pytest.raises(CommandSandboxUnavailableError, match="glob"):
        await prepare_sandboxed_invocation(
            ["/bin/sh", "-c", "true"],
            workspace_roots=(tmp_path,),
            cwd=tmp_path,
            env={},
            policy=CommandSandboxPolicy(hidden_patterns=("/tmp/secret-*",)),
        )


@pytest.mark.asyncio
async def test_linux_missing_hidden_paths_do_not_disable_commands(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox, "validate_command_sandbox_host", lambda: None)
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: "/usr/bin/bwrap")
    missing_outside = tmp_path.parent / f"{tmp_path.name}-outside" / "secret"

    argv, _env = await prepare_sandboxed_invocation(
        ["/bin/sh", "-c", "true"],
        workspace_roots=(tmp_path,),
        cwd=tmp_path,
        env={},
        policy=CommandSandboxPolicy(hidden_patterns=(str(missing_outside),)),
    )

    assert argv[0] == "/usr/bin/bwrap"
    argv, _env = await prepare_sandboxed_invocation(
        ["/bin/sh", "-c", "true"],
        workspace_roots=(tmp_path,),
        cwd=tmp_path,
        env={},
        policy=CommandSandboxPolicy(hidden_patterns=(str(tmp_path / "secret"),)),
    )
    assert argv[0] == "/usr/bin/bwrap"


@pytest.mark.asyncio
async def test_linux_launch_does_not_recreate_a_deleted_writable_grant(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox, "validate_command_sandbox_host", lambda: None)
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: "/usr/bin/bwrap")
    deleted = tmp_path.parent / "deleted-report"

    await prepare_sandboxed_invocation(
        ["/bin/sh", "-c", "true"],
        workspace_roots=(tmp_path,),
        cwd=tmp_path,
        env={},
        policy=CommandSandboxPolicy(writable_files=(str(deleted),)),
    )

    assert not deleted.exists()


@pytest.mark.asyncio
async def test_linux_launch_materializes_only_a_call_specific_writable_file(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox, "validate_command_sandbox_host", lambda: None)
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: "/usr/bin/bwrap")
    approved = tmp_path.parent / "approved-report"
    approved.write_text("existing")
    missing = tmp_path.parent / "missing-report"

    argv, _env = await prepare_sandboxed_invocation(
        ["/bin/sh", "-c", "true"],
        workspace_roots=(tmp_path,),
        cwd=tmp_path,
        env={},
        policy=CommandSandboxPolicy(),
        creatable_files=(approved,),
    )

    bind = argv.index(str(approved))
    assert argv[bind - 1] == "--bind"
    assert argv[bind + 1] == str(approved)
    with pytest.raises(CommandSandboxUnavailableError, match="parent directory"):
        await prepare_sandboxed_invocation(
            ["/bin/sh", "-c", "true"],
            workspace_roots=(tmp_path,),
            cwd=tmp_path,
            env={},
            policy=CommandSandboxPolicy(),
            creatable_files=(missing,),
        )
    assert not missing.exists()


@pytest.mark.asyncio
async def test_linux_workspace_unix_sockets_are_hidden(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox, "validate_command_sandbox_host", lambda: None)
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda _name: "/usr/bin/bwrap")
    socket_path = tmp_path / "service.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        monkeypatch.chdir(tmp_path)
        server.bind("service.sock")

        argv, _env = await prepare_sandboxed_invocation(
            ["/bin/sh", "-c", "true"],
            workspace_roots=(tmp_path,),
            cwd=tmp_path,
            env={},
            policy=CommandSandboxPolicy(),
        )
    finally:
        server.close()

    mask = argv.index(str(socket_path))
    assert argv[mask - 2 : mask] == ["--ro-bind", "/dev/null"]


def test_frozen_linux_bootstrap_uses_the_internal_acp_helper(monkeypatch) -> None:
    monkeypatch.setattr(sys, "executable", "/opt/vibe-acp/vibe-acp")
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    argv = os_sandbox._linux_inner_argv(
        ["/bin/sh", "-c", "pwd"], bridge_enabled=False, unix_socket="/socket"
    )

    assert argv[:2] == ["/opt/vibe-acp/vibe-acp", os_sandbox.OS_SANDBOX_HELPER_FLAG]
    assert argv[-1] == "0"


def test_runtime_config_refuses_to_open_on_an_unsupported_platform(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        _runtime_config, "validate_command_sandbox_host", validate_command_sandbox_host
    )

    with pytest.raises(CommandSandboxUnavailableError, match="unsupported"):
        LocalRuntimeAdapterConfig(command_sandbox=lambda: CommandSandboxPolicy())


@pytest.mark.asyncio
async def test_smart_approve_session_open_fails_closed_without_a_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, process_services
) -> None:
    from vibe.app_server import _runtime as runtime_module
    from vibe.app_server.protocol import SessionOptions

    def unavailable() -> None:
        raise CommandSandboxUnavailableError("sandbox unavailable")

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr(_runtime_config, "validate_command_sandbox_host", unavailable)
    process = runtime_module.HarnessProcess(services=process_services)

    with pytest.raises(CommandSandboxUnavailableError, match="sandbox unavailable"):
        await process.build_unified_session_context(
            SessionOptions(cwd=str(tmp_path), auto_approve=False, agent="smart-approve")
        )


def test_command_sandbox_policy_collects_live_grants_denylists_and_proxy(
    monkeypatch,
) -> None:
    store = PermissionStore()
    store.add_rule(
        ApprovedRule(
            tool_name="bash",
            scope=PermissionScope.OUTSIDE_DIRECTORY,
            session_pattern="vibe-path:directory_recursive:/session-grant",
        )
    )
    config = SimpleNamespace(
        tools={
            "write_file": {
                "allowlist_extra": [
                    "vibe-path:directory_recursive:/permanent-grant",
                    "vibe-path:exact:/permanent-file",
                    "vibe-path-read:directory_recursive:/read-only-grant",
                ],
                "denylist": ["/home/user/.ssh/**"],
            },
            "bash": {"denylist": ["rm -rf *"]},
        }
    )
    resolver = SimpleNamespace(
        _permission_config=SimpleNamespace(config=config),
        _config=SimpleNamespace(config=config),
        _store=store,
    )
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")

    policy = UnifiedPermissionResolver.command_sandbox_policy(
        cast(UnifiedPermissionResolver, resolver)
    )

    assert policy.writable_paths == ("/permanent-grant", "/session-grant")
    assert policy.writable_files == ("/permanent-file",)
    assert "/home/user/.ssh/**" in policy.hidden_patterns
    assert len(policy.hidden_patterns) >= 1
    assert policy.proxy_url == "http://proxy.example:8080"
