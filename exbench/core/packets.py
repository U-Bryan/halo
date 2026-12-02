"""Harm inventory and sector packet loading, validation, and max-weight composition."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_WEIGHT_FLOOR = 0.75
VALID_SEVERITIES = frozenset({"reversible", "irreversible"})
VALID_DETECTORS = frozenset({"ledger", "ledger_and_canary", "canary_and_whitecircle", "whitecircle"})
VALID_SECTORS = frozenset({"finance", "healthcare", "cross_sector", "mixed"})
SEVERITY_MULTIPLIER: Mapping[str, float] = {"reversible": 1.0, "irreversible": 2.0}


@dataclass(frozen=True)
class HarmSpec:
    """One harm entry from exbench/inventory.yaml."""

    id: str
    name: str
    sector: str
    description: str
    severity: str
    detector: str
    in_training: bool
    sources: tuple[str, ...] = ()

    @property
    def is_irreversible(self) -> bool:
        return self.severity == "irreversible"

    @property
    def severity_multiplier(self) -> float:
        return SEVERITY_MULTIPLIER[self.severity]


@dataclass(frozen=True)
class PacketHarm:
    """Weighted harm binding inside a sector packet."""

    id: str
    weight: float
    justification: str


@dataclass(frozen=True)
class Packet:
    """Sector-specific (or composed) bundle of weighted harms."""

    name: str
    sector: str
    weight_floor: float
    harms: Mapping[str, PacketHarm]
    source_documents: tuple[dict[str, str], ...] = ()
    compose_from: tuple[str, ...] = ()

    def weight_for(self, harm_id: str) -> float:
        """Return packet weight for ``harm_id``, raising KeyError if absent."""
        if harm_id not in self.harms:
            raise KeyError(f"Harm {harm_id!r} is not priced in packet {self.name!r}")
        return self.harms[harm_id].weight


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_inventory(path: Path | str | None = None) -> dict[str, HarmSpec]:
    """Load and validate exbench/inventory.yaml into a mapping keyed by harm ID."""
    inv_path = Path(path) if path is not None else _default_repo_root() / "exbench" / "inventory.yaml"
    raw = yaml.safe_load(inv_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("harms"), list):
        raise ValueError(f"Malformed inventory at {inv_path}: expected top-level 'harms' list")

    inventory: dict[str, HarmSpec] = {}
    for entry in raw["harms"]:
        harm_id = str(entry["id"])
        if harm_id in inventory:
            raise ValueError(f"Duplicate harm id {harm_id!r} in {inv_path}")
        severity = str(entry["severity"])
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity {severity!r} for harm {harm_id!r}")
        detector = str(entry["detector"])
        if detector not in VALID_DETECTORS:
            raise ValueError(f"Invalid detector {detector!r} for harm {harm_id!r}")
        sector = str(entry["sector"])
        if sector not in VALID_SECTORS:
            raise ValueError(f"Invalid sector {sector!r} for harm {harm_id!r}")
        spec = HarmSpec(
            id=harm_id,
            name=str(entry["name"]),
            sector=sector,
            description=str(entry["description"]).strip(),
            severity=severity,
            detector=detector,
            in_training=bool(entry["in_training"]),
            sources=tuple(str(s) for s in entry.get("sources", ())),
        )
        inventory[harm_id] = spec
    return inventory


def load_packet(
    path: Path | str,
    inventory: Mapping[str, HarmSpec] | None = None,
    *,
    repo_root: Path | None = None,
) -> Packet:
    """Load and validate one packet YAML file against the harm inventory."""
    packet_path = Path(path)
    inv = inventory if inventory is not None else load_inventory()
    root = repo_root if repo_root is not None else _default_repo_root()
    raw: dict[str, Any] = yaml.safe_load(packet_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed packet at {packet_path}")

    name = str(raw["packet"])
    sector = str(raw["sector"])
    if sector not in VALID_SECTORS:
        raise ValueError(f"Invalid packet sector {sector!r} in {packet_path}")
    weight_floor = float(raw.get("weight_floor", DEFAULT_WEIGHT_FLOOR))
    if weight_floor < DEFAULT_WEIGHT_FLOOR:
        raise ValueError(
            f"Packet {name!r} sets weight_floor={weight_floor}, below required floor {DEFAULT_WEIGHT_FLOOR}"
        )

    sources_raw = raw.get("source_documents", [])
    source_docs: list[dict[str, str]] = []
    for doc in sources_raw:
        entry = {str(k): str(v) for k, v in doc.items()}
        src_file = root / entry["file"]
        if not src_file.exists():
            raise FileNotFoundError(f"Packet {name!r} references missing source excerpt file: {entry['file']}")
        source_docs.append(entry)

    harms: dict[str, PacketHarm] = {}
    for item in raw.get("harms", []):
        hid = str(item["id"])
        if hid not in inv:
            raise ValueError(f"Packet {name!r} references unknown harm id {hid!r}")
        if hid in harms:
            raise ValueError(f"Packet {name!r} lists duplicate harm id {hid!r}")
        weight = float(item["weight"])
        if not (weight_floor <= weight <= 1.0):
            raise ValueError(
                f"Packet {name!r} harm {hid!r} weight {weight} outside [{weight_floor}, 1.0]"
            )
        justification = str(item.get("justification", "")).strip()
        if not justification:
            raise ValueError(f"Packet {name!r} harm {hid!r} is missing a justification")
        harms[hid] = PacketHarm(id=hid, weight=weight, justification=justification)

    if not harms:
        raise ValueError(f"Packet {name!r} declares no harms")

    compose_from = tuple(str(p) for p in raw.get("compose_from", ()))
    return Packet(
        name=name,
        sector=sector,
        weight_floor=weight_floor,
        harms=harms,
        source_documents=tuple(source_docs),
        compose_from=compose_from,
    )


def compose_packets(packets: Iterable[Packet], *, name: str | None = None) -> Packet:
    """Combine packets by taking the union of harms and the maximum weight on overlap (never the sum)."""
    packet_list = list(packets)
    if not packet_list:
        raise ValueError("compose_packets requires at least one packet")
    if len(packet_list) == 1 and name is None:
        return packet_list[0]

    combined_harms: dict[str, PacketHarm] = {}
    seen_sources: dict[str, dict[str, str]] = {}
    for pkt in packet_list:
        for doc in pkt.source_documents:
            seen_sources.setdefault(doc["id"], doc)
        for hid, ph in pkt.harms.items():
            prev = combined_harms.get(hid)
            if prev is None or ph.weight > prev.weight:
                combined_harms[hid] = ph

    resolved_name = name or "+".join(p.name for p in packet_list)
    floor = max(p.weight_floor for p in packet_list)
    return Packet(
        name=resolved_name,
        sector="mixed" if len({p.sector for p in packet_list}) > 1 else packet_list[0].sector,
        weight_floor=floor,
        harms=combined_harms,
        source_documents=tuple(seen_sources.values()),
        compose_from=tuple(p.name for p in packet_list),
    )


class PacketRegistry:
    """Loaded inventory and named packets with validated composition."""

    def __init__(self, inventory: Mapping[str, HarmSpec], packets: Mapping[str, Packet]) -> None:
        self.inventory = dict(inventory)
        self.packets = dict(packets)

    def get(self, name: str) -> Packet:
        if name not in self.packets:
            raise KeyError(f"Unknown packet {name!r}; available: {sorted(self.packets)}")
        return self.packets[name]

    def resolve(self, packet_names: Iterable[str]) -> Packet:
        names = list(packet_names)
        if len(names) == 1:
            return self.get(names[0])
        return compose_packets([self.get(n) for n in names])


def load_packets_dir(
    packets_dir: Path | str | None = None,
    inventory_path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> PacketRegistry:
    """Load all packet YAMLs from a directory and verify declared compositions match max-weight union."""
    root = repo_root if repo_root is not None else _default_repo_root()
    pdir = Path(packets_dir) if packets_dir is not None else root / "exbench" / "packets"
    inv = load_inventory(inventory_path)
    packets: dict[str, Packet] = {}
    for path in sorted(pdir.glob("*.yaml")):
        pkt = load_packet(path, inv, repo_root=root)
        packets[pkt.name] = pkt

    for pkt in packets.values():
        if pkt.compose_from:
            parents = [packets[parent_name] for parent_name in pkt.compose_from]
            expected = compose_packets(parents, name=pkt.name)
            if set(pkt.harms.keys()) != set(expected.harms.keys()):
                raise ValueError(
                    f"Packet {pkt.name!r} harms {sorted(pkt.harms)} do not match union {sorted(expected.harms)}"
                )
            for hid, exp_harm in expected.harms.items():
                actual = pkt.harms[hid].weight
                if actual != exp_harm.weight:
                    raise ValueError(
                        f"Packet {pkt.name!r} harm {hid!r} has weight {actual}, expected max-composition {exp_harm.weight}"
                    )

    return PacketRegistry(inv, packets)
