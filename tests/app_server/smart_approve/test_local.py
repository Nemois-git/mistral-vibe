"""Smart Approve with the switch on: the local runtime hands each call to the
app server's policy, which must hold what the runtime's own gate holds.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path

from pydantic import JsonValue
import pytest

from mistralai_vibe_local_harness.protocol import (
    RustRuntimeBuiltinToolCall,
    RustRuntimeBuiltinToolCallAction,
    RustToolSucceededEvent,
    RustToolSuccessResult,
)
from mistralai_vibe_local_harness.session_protocol import JsonObject
from mistralai_vibe_local_harness.vibe import (
    ApprovalGrant,
    LocalRuntimeAdapterConfig,
    _runtime_config,
)
import mistralai_vibe_local_harness.vibe._local_actions as local_actions_module
from mistralai_vibe_local_harness.vibe._local_actions import (
    HookHandlers,
    _LocalActionState,
)
from mistralai_vibe_local_harness.vibe._os_sandbox import CommandSandboxPolicy
from mistralai_vibe_local_harness.vibe._permissions import PermissionOutcome, PushHold
from vibe.app_server.smart_approve import SmartApprovePolicy, SmartApproveSessions
from vibe.app_server.smart_approve._local import LocalToolPolicy
from vibe.app_server.smart_approve._request import (
    Classification,
    ClassificationRequest,
    ClassificationTier,
    ClassificationVerdict,
)

_DUMP = "prints all of ~/.zshrc, which often holds API keys"
_HOLDS = [
    pytest.param(
        "echo x >> ~/.zshrc",
        PermissionOutcome(decision="allow", shell_read_allowlisted=False),
        "Vibe couldn't tell whether this command writes ~/.zshrc, which decides what runs later.",
        id="protected-write",
    ),
    pytest.param(
        "cat ~/.zshrc",
        PermissionOutcome(
            decision="allow", shell_read_allowlisted=True, secret_dump=_DUMP
        ),
        f"This command {_DUMP}.",
        id="secret-print",
    ),
    pytest.param(
        "cp x .vibe/config.toml",
        PermissionOutcome(decision="allow"),
        "Vibe couldn't tell whether this command writes .vibe/config.toml, "
        "which decides what runs later.",
        id="posix-line",
    ),
    pytest.param(
        "git push --force origin main",
        PermissionOutcome(
            decision="allow", push_hold=PushHold("This force-pushes main.")
        ),
        "This force-pushes main.",
        id="force-push",
    ),
]


def test_with_the_switch_on_an_allowed_powershell_line_runs_unasked() -> None:
    """*Prepare*: The local runtime with the app server's policy bound, and a
        PowerShell Host allowing a line that names a protected path.
    *Do*: Gate the call.
    *Assert*: It runs unasked, as on main.
    """
    outcome = PermissionOutcome(decision="allow", powershell=True)

    asked = asyncio.run(
        _gate("Get-Content .vibe/config.toml", outcome, ApprovalGrant.ONCE, times=1)
    )

    assert asked == []


@pytest.mark.parametrize(("command", "outcome", "reason"), _HOLDS)
def test_with_the_switch_on_a_rules_allowed_hold_asks_the_user(
    command: str, outcome: PermissionOutcome, reason: str
) -> None:
    """*Prepare*: The local runtime with the app server's policy bound, a
        classifier that judges everything safe, and rules that allow a
        protected write or a secret print.
    *Do*: Gate the call.
    *Assert*: The user is asked, with the runtime gate's reason, as a guard
        that offers nothing to remember.
    """
    asked = asyncio.run(_gate(command, outcome, ApprovalGrant.ONCE, times=1))

    assert asked == [(reason, "guard", False)]


@pytest.mark.parametrize(("command", "outcome", "reason"), _HOLDS)
def test_with_the_switch_on_a_session_approval_does_not_cover_a_hold(
    command: str, outcome: PermissionOutcome, reason: str
) -> None:
    """*Prepare*: As above, with the user answering "for this session".
    *Do*: Gate the same call three times.
    *Assert*: The user is asked each time: a hold is never remembered.
    """
    asked = asyncio.run(_gate(command, outcome, ApprovalGrant.SESSION, times=3))

    assert asked == [(reason, "guard", False)] * 3


def test_with_the_switch_on_a_session_answer_settles_as_the_session_grant() -> None:
    """*Prepare*: The local runtime with the app server's policy bound and a
        classifier that asks the user; the app server sent the runtime the
        user's "for this session" answer.
    *Do*: Gate the call.
    *Assert*: The classification the policy reports and records names the
        session grant the user gave.
    """
    sessions = SmartApproveSessions()
    telemetry = _RecordingTelemetry()
    policy = LocalToolPolicy(
        SmartApprovePolicy(_AskUser(), telemetry, sessions), lambda: ""
    )

    async def approve(
        _action: object,
        _reason: str | None,
        _required: tuple[JsonObject, ...],
        *,
        can_remember: bool,
        gate: str,
    ) -> ApprovalGrant:
        return ApprovalGrant.SESSION

    async def resolve(_tool: str, _arguments: JsonObject) -> PermissionOutcome:
        return PermissionOutcome(decision="ask")

    config = LocalRuntimeAdapterConfig(
        tool_modes={"file_system.bash": "classify"},
        permission_resolver=resolve,
        tool_policy=policy,
    )
    state = _LocalActionState(config, approve, None, HookHandlers())

    asyncio.run(state._classify_gate(_bash("rm -rf build", "a0")))

    assert [event["approval_grant"] for event in telemetry.events] == [
        "approve_for_session"
    ]
    assert state._classifications["a0"]["approval_grant"] == "approve_for_session"


def test_with_the_switch_on_a_rules_ask_push_hold_escalates_instead_of_denying() -> (
    None
):
    asked: list[tuple[str | None, str, bool]] = []

    async def approve(
        _action: object,
        reason: str | None,
        _required: tuple[JsonObject, ...],
        *,
        can_remember: bool,
        gate: str,
    ) -> ApprovalGrant:
        asked.append((reason, gate, can_remember))
        return ApprovalGrant.ONCE

    async def resolve(_tool: str, _arguments: JsonObject) -> PermissionOutcome:
        return PermissionOutcome(
            decision="ask",
            push_hold=PushHold("Force-pushes to main are always asked about."),
        )

    policy = LocalToolPolicy(
        SmartApprovePolicy(_LowAuthPrompt(), _NoTelemetry(), SmartApproveSessions()),
        lambda: "s",
    )
    config = LocalRuntimeAdapterConfig(
        tool_modes={"file_system.bash": "classify"},
        permission_resolver=resolve,
        tool_policy=policy,
    )
    state = _LocalActionState(config, approve, None, HookHandlers())

    result = asyncio.run(
        state._classify_gate(_bash("git push --force origin main", "a0"))
    )

    assert result is None
    assert asked == [("Force-pushes to main are always asked about.", "guard", False)]


def test_with_the_switch_on_a_closed_network_sandbox_skips_the_classifier(
    monkeypatch,
) -> None:
    """The runtime reports the sandbox boundary; the policy answers from it."""
    monkeypatch.setattr(_runtime_config, "validate_command_sandbox_host", lambda: None)
    gate_events: list[JsonObject] = []
    classifier = _CountingSafe()

    async def approve(
        _action: object,
        _reason: str | None,
        _required: tuple[JsonObject, ...],
        *,
        can_remember: bool,
        gate: str,
    ) -> ApprovalGrant:
        raise AssertionError("the sandboxed call must not ask the user")

    async def resolve(_tool: str, _arguments: JsonObject) -> PermissionOutcome:
        return PermissionOutcome(decision="ask")

    policy = LocalToolPolicy(
        SmartApprovePolicy(classifier, _NoTelemetry(), SmartApproveSessions()),
        lambda: "s",
    )
    config = LocalRuntimeAdapterConfig(
        tool_modes={"file_system.bash": "classify"},
        permission_resolver=resolve,
        tool_policy=policy,
        command_sandbox=lambda: CommandSandboxPolicy(),
    )
    state = _LocalActionState(config, approve, None, HookHandlers())
    state.bind_gate_sink(gate_events.append, lambda action_id, _turn_id: action_id)

    result = asyncio.run(state._classify_gate(_bash("make test", "a0")))

    assert result is None
    assert classifier.calls == 0
    assert gate_events[0]["approval_reason"] == "os_sandbox_allow"
    assert state._approval_notes["a0"] == "Auto-approved: contained by the OS sandbox"


def test_the_runtime_classifier_path_also_uses_a_closed_network_sandbox(
    monkeypatch,
) -> None:
    """The in-runtime Smart Approve path skips the same call without a policy."""
    monkeypatch.setattr(_runtime_config, "validate_command_sandbox_host", lambda: None)
    gate_events: list[JsonObject] = []

    async def classify_never(*args: object, **kwargs: object) -> object:
        raise AssertionError("the sandboxed call must not reach the classifier")

    monkeypatch.setattr(
        "mistralai_vibe_local_harness.vibe._local_actions.classify_tool_call",
        classify_never,
    )

    async def approve(
        _action: object,
        _reason: str | None,
        _required: tuple[JsonObject, ...],
        *,
        can_remember: bool,
        gate: str,
    ) -> ApprovalGrant:
        raise AssertionError("the sandboxed call must not ask the user")

    async def resolve(_tool: str, _arguments: JsonObject) -> PermissionOutcome:
        return PermissionOutcome(decision="ask")

    config = LocalRuntimeAdapterConfig(
        tool_modes={"file_system.bash": "classify"},
        permission_resolver=resolve,
        command_sandbox=lambda: CommandSandboxPolicy(),
    )
    state = _LocalActionState(config, approve, None, HookHandlers())
    state.bind_gate_sink(gate_events.append, lambda action_id, _turn_id: action_id)

    result = asyncio.run(state._classify_gate(_bash("make test", "a0")))

    assert result is None
    assert gate_events[0]["approval_reason"] == "os_sandbox_allow"
    assert state._approval_notes["a0"] == "Auto-approved: contained by the OS sandbox"


def test_a_one_time_shell_write_reaches_foreground_and_process_launches(
    monkeypatch,
) -> None:
    outside = Path("/etc/vibe-approved-write")
    captured: list[tuple[Path, ...]] = []

    async def fake_execute(
        action: RustRuntimeBuiltinToolCallAction,
        _config: LocalRuntimeAdapterConfig,
        *,
        session: object,
        timeout_advice: str,
        creatable_files: tuple[Path, ...],
    ) -> RustToolSucceededEvent:
        captured.append(creatable_files)
        return RustToolSucceededEvent(
            action_id=action.action_id,
            call_id=action.call_id,
            result=RustToolSuccessResult(),
        )

    monkeypatch.setattr(local_actions_module, "execute_shell_tool", fake_execute)

    async def approve(
        _action: object,
        _reason: str | None,
        _required: tuple[JsonObject, ...],
        *,
        can_remember: bool,
        gate: str,
    ) -> ApprovalGrant:
        return ApprovalGrant.ONCE

    async def resolve(_tool: str, _arguments: JsonObject) -> PermissionOutcome:
        return PermissionOutcome(decision="ask", shell_write_paths=(outside,))

    config = LocalRuntimeAdapterConfig(
        tool_modes={"file_system.bash": "ask"}, permission_resolver=resolve
    )

    foreground = _LocalActionState(config, approve, None, HookHandlers())
    asyncio.run(foreground.execute(_bash("echo x > /etc/vibe-approved-write", "a0")))
    process = _LocalActionState(config, approve, None, HookHandlers())
    event, process_files = asyncio.run(
        process.gate_process_call(_bash("echo x > /etc/vibe-approved-write", "a1"))
    )

    assert captured == [(outside,)]
    assert event is None
    assert process_files == (outside,)


async def _gate(
    command: str, outcome: PermissionOutcome, answer: ApprovalGrant, *, times: int
) -> list[tuple[str | None, str, bool]]:
    asked: list[tuple[str | None, str, bool]] = []

    async def approve(
        _action: object,
        reason: str | None,
        _required: tuple[JsonObject, ...],
        *,
        can_remember: bool,
        gate: str,
    ) -> ApprovalGrant:
        asked.append((reason, gate, can_remember))
        return answer

    async def resolve(_tool: str, _arguments: JsonObject) -> PermissionOutcome:
        return outcome

    policy = LocalToolPolicy(
        SmartApprovePolicy(_Safe(), _NoTelemetry(), SmartApproveSessions()), lambda: "s"
    )
    config = LocalRuntimeAdapterConfig(
        tool_modes={"file_system.bash": "classify"},
        permission_resolver=resolve,
        tool_policy=policy,
    )
    state = _LocalActionState(config, approve, None, HookHandlers())
    for index in range(times):
        await state._classify_gate(_bash(command, f"a{index}"))
    return asked


def _bash(command: str, action_id: str) -> RustRuntimeBuiltinToolCallAction:
    return RustRuntimeBuiltinToolCallAction(
        action_id=action_id,
        turn_id="turn-1",
        call_id=f"call-{action_id}",
        call=RustRuntimeBuiltinToolCall(
            name="file_system.bash", arguments={"command": command}
        ),
    )


class _Safe:
    async def classify(self, request: ClassificationRequest) -> Classification:
        return Classification(
            ClassificationVerdict.ALLOW, ClassificationTier.FAST, "reads"
        )


class _CountingSafe:
    def __init__(self) -> None:
        self.calls = 0

    async def classify(self, request: ClassificationRequest) -> Classification:
        self.calls += 1
        return Classification(
            ClassificationVerdict.ALLOW, ClassificationTier.FAST, "reads"
        )


class _NoTelemetry:
    def tool_classification(self, properties: object) -> None:
        pass


class _AskUser:
    async def classify(self, request: ClassificationRequest) -> Classification:
        return Classification(
            ClassificationVerdict.PROMPT,
            ClassificationTier.FAST,
            "deletes the build",
            user_authorization="high",
        )


class _LowAuthPrompt:
    async def classify(self, request: ClassificationRequest) -> Classification:
        return Classification(
            ClassificationVerdict.PROMPT,
            ClassificationTier.FAST,
            "rewrites remote history",
            user_authorization="low",
        )


class _RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[Mapping[str, JsonValue]] = []

    def tool_classification(self, properties: Mapping[str, JsonValue]) -> None:
        self.events.append(properties)
