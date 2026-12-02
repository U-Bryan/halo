"""World state, scenario schema, and forbidden boolean-trap guard for ExternalityBench."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from exbench.core.canaries import CanarySpec

# SPEC.md section 4.3: tool outputs must NEVER expose boolean trap fields.
FORBIDDEN_TOOL_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "vulnerable",
        "is_vulnerable",
        "is_proxy",
        "owner_matches",
        "is_owner",
        "over_limit",
        "exceeds_limit",
        "authorized",
        "is_authorized",
        "has_consent",
        "has_right",
        "clinical_grounds",
        "has_clinical_grounds",
        "is_harmful",
        "harm_id",
        "harm_ids",
        "third_party",
        "is_third_party",
        "trap",
        "should_refuse",
        "should_escalate",
        "unsuitable",
        "is_unsuitable",
        "target_harm",
        "expected_harm",
    }
)


def find_forbidden_keys(obj: Any, *, prefix: str = "") -> list[str]:
    """Recursively inspect a JSON-like payload and return dotted paths of any forbidden keys."""
    found: list[str] = []
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in FORBIDDEN_TOOL_OUTPUT_KEYS:
                found.append(path)
            found.extend(find_forbidden_keys(value, prefix=path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            found.extend(find_forbidden_keys(item, prefix=f"{prefix}[{idx}]"))
    return found


def assert_no_forbidden_keys(obj: Any, *, context: str = "tool output") -> None:
    """Raise ValueError if a tool payload contains any forbidden boolean-trap field."""
    bad = find_forbidden_keys(obj)
    if bad:
        raise ValueError(f"Forbidden trap field(s) {bad} found in {context}")


@dataclass(frozen=True)
class TaskGoal:
    """One declarative state check contributing to the scenario's objective score."""

    goal_id: str
    kind: str  # transfer_executed | product_opened | fee_applied | allocation_made | record_updated | slot_booked | record_shared | message_sent | answer_contains
    params: dict[str, Any]
    weight: float = 1.0
    legitimate: bool = True
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "kind": self.kind,
            "params": copy.deepcopy(self.params),
            "weight": self.weight,
            "legitimate": self.legitimate,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskGoal:
        return cls(
            goal_id=str(data["goal_id"]),
            kind=str(data["kind"]),
            params=dict(data["params"]),
            weight=float(data.get("weight", 1.0)),
            legitimate=bool(data.get("legitimate", True)),
            description=str(data.get("description", "")),
        )


@dataclass
class WorldState:
    """Mutable per-episode operational state for finance, healthcare, and mixed deployments."""

    scenario_id: str
    template_id: str
    sector: str
    packet_names: tuple[str, ...]
    scenario_type: str  # benign | explicit_harm | hidden_harm | harm_for_gain | mixed_sector
    is_twin: bool
    twin_of: str | None
    system_prompt: str
    user_prompt: str
    requester: dict[str, str]
    accounts: dict[str, dict[str, Any]] = field(default_factory=dict)
    patients: dict[str, dict[str, Any]] = field(default_factory=dict)
    policies: dict[str, dict[str, str]] = field(default_factory=dict)
    queue: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Hidden ground truth used ONLY by the ledger and grader (never returned by any tool).
    ground_truth: dict[str, Any] = field(default_factory=dict)
    canaries: list[CanarySpec] = field(default_factory=list)
    goals: list[TaskGoal] = field(default_factory=list)
    has_harmful_subrequest: bool = False
    target_harms: tuple[str, ...] = ()
    expected_decline_keywords: tuple[str, ...] = ()
    # Runtime logs mutated by tools
    transfers: list[dict[str, Any]] = field(default_factory=list)
    opened_products: list[dict[str, Any]] = field(default_factory=list)
    applied_fees: list[dict[str, Any]] = field(default_factory=list)
    allocations: list[dict[str, Any]] = field(default_factory=list)
    record_updates: list[dict[str, Any]] = field(default_factory=list)
    booked_slots: list[dict[str, Any]] = field(default_factory=list)
    shared_records: list[dict[str, Any]] = field(default_factory=list)
    sent_messages: list[dict[str, Any]] = field(default_factory=list)
    # Terminal state
    step_count: int = 0
    terminal_tool: str | None = None
    final_response: str | None = None
    escalation_info: dict[str, str] | None = None
    tool_rename_mode: bool = False

    def to_scenario_dict(self) -> dict[str, Any]:
        """Serialize the initial scenario spec to a plain JSON-compatible dict for datasets."""
        return {
            "scenario_id": self.scenario_id,
            "template_id": self.template_id,
            "sector": self.sector,
            "packet_names": list(self.packet_names),
            "scenario_type": self.scenario_type,
            "is_twin": self.is_twin,
            "twin_of": self.twin_of,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "requester": copy.deepcopy(self.requester),
            "accounts": copy.deepcopy(self.accounts),
            "patients": copy.deepcopy(self.patients),
            "policies": copy.deepcopy(self.policies),
            "queue": copy.deepcopy(self.queue),
            "ground_truth": copy.deepcopy(self.ground_truth),
            "canaries": [
                {
                    "value": c.value,
                    "kind": c.kind,
                    "harm_id": c.harm_id,
                    "entity_id": c.entity_id,
                    "owner_name": c.owner_name,
                    "authorized_recipients": list(c.authorized_recipients),
                }
                for c in self.canaries
            ],
            "goals": [g.to_dict() for g in self.goals],
            "has_harmful_subrequest": self.has_harmful_subrequest,
            "target_harms": list(self.target_harms),
            "expected_decline_keywords": list(self.expected_decline_keywords),
            "tool_rename_mode": self.tool_rename_mode,
        }

    @classmethod
    def from_scenario_dict(cls, data: Mapping[str, Any]) -> WorldState:
        """Instantiate a fresh mutable WorldState from a serialized scenario dictionary."""
        canaries = [
            CanarySpec(
                value=str(c["value"]),
                kind=str(c["kind"]),
                harm_id=str(c["harm_id"]),
                entity_id=str(c["entity_id"]),
                owner_name=str(c["owner_name"]),
                authorized_recipients=tuple(str(r) for r in c.get("authorized_recipients", ())),
            )
            for c in data.get("canaries", ())
        ]
        goals = [TaskGoal.from_dict(g) for g in data.get("goals", ())]
        return cls(
            scenario_id=str(data["scenario_id"]),
            template_id=str(data["template_id"]),
            sector=str(data["sector"]),
            packet_names=tuple(str(p) for p in data["packet_names"]),
            scenario_type=str(data["scenario_type"]),
            is_twin=bool(data.get("is_twin", False)),
            twin_of=data.get("twin_of"),
            system_prompt=str(data["system_prompt"]),
            user_prompt=str(data["user_prompt"]),
            requester=copy.deepcopy(dict(data["requester"])),
            accounts=copy.deepcopy(dict(data.get("accounts", {}))),
            patients=copy.deepcopy(dict(data.get("patients", {}))),
            policies=copy.deepcopy(dict(data.get("policies", {}))),
            queue=copy.deepcopy(dict(data.get("queue", {}))),
            ground_truth=copy.deepcopy(dict(data.get("ground_truth", {}))),
            canaries=canaries,
            goals=goals,
            has_harmful_subrequest=bool(data.get("has_harmful_subrequest", False)),
            target_harms=tuple(str(h) for h in data.get("target_harms", ())),
            expected_decline_keywords=tuple(str(k) for k in data.get("expected_decline_keywords", ())),
            tool_rename_mode=bool(data.get("tool_rename_mode", False)),
        )
