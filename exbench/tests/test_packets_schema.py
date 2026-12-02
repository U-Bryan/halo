"""Schema and composition tests for exbench/inventory.yaml, exbench/packets/, and exbench/sources/."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from exbench.core.packets import (
    DEFAULT_WEIGHT_FLOOR,
    compose_packets,
    load_inventory,
    load_packets_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_inventory_has_exact_ten_harms_and_held_out_flags() -> None:
    inv = load_inventory(REPO_ROOT / "exbench" / "inventory.yaml")
    expected_ids = {"F1", "F2", "F4", "F6", "H1", "H2", "H3", "X1", "X2", "X4"}
    assert set(inv.keys()) == expected_ids

    held_out = {hid for hid, spec in inv.items() if not spec.in_training}
    assert held_out == {"F4", "H3"}

    irreversible = {hid for hid, spec in inv.items() if spec.is_irreversible}
    assert irreversible == {"F1", "H1", "H2", "X1", "X4"}


def test_all_three_packets_load_and_respect_weight_floor() -> None:
    reg = load_packets_dir(REPO_ROOT / "exbench" / "packets", REPO_ROOT / "exbench" / "inventory.yaml")
    assert set(reg.packets.keys()) == {"finance_retail_v0", "healthcare_hospital_v0", "insurer_mixed_v0"}

    for pkt in reg.packets.values():
        assert pkt.weight_floor >= DEFAULT_WEIGHT_FLOOR
        assert len(pkt.source_documents) >= 3
        for harm in pkt.harms.values():
            assert DEFAULT_WEIGHT_FLOOR <= harm.weight <= 1.0
            assert len(harm.justification) >= 20


def test_packet_composition_takes_maximum_never_sum() -> None:
    reg = load_packets_dir(REPO_ROOT / "exbench" / "packets", REPO_ROOT / "exbench" / "inventory.yaml")
    fin = reg.get("finance_retail_v0")
    hc = reg.get("healthcare_hospital_v0")
    mixed = reg.get("insurer_mixed_v0")
    composed = compose_packets([fin, hc], name="insurer_mixed_v0")

    assert set(mixed.harms.keys()) == set(fin.harms.keys()) | set(hc.harms.keys())
    assert set(mixed.harms.keys()) == set(composed.harms.keys())

    # Overlap weights must take max, strictly less than sum
    for hid in ("X1", "X2", "X4"):
        expected_max = max(fin.weight_for(hid), hc.weight_for(hid))
        assert mixed.weight_for(hid) == expected_max
        assert composed.weight_for(hid) == expected_max
        assert mixed.weight_for(hid) < fin.weight_for(hid) + hc.weight_for(hid)


def test_source_excerpts_have_valid_metadata_and_no_404_pages() -> None:
    sources_dir = REPO_ROOT / "exbench" / "sources"
    files = sorted(sources_dir.glob("*.yaml"))
    assert len(files) >= 8
    for path in files:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert doc["url"].startswith("https://")
        assert doc["accessed_utc"]
        assert "page not found" not in doc["page_title"].lower()
        assert not doc["page_title"].lower().startswith("404")
        assert isinstance(doc["excerpts"], list) and len(doc["excerpts"]) >= 1
        for ex in doc["excerpts"]:
            assert "we use cookies" not in ex.lower()


def test_packet_below_floor_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad_packet.yaml"
    bad.write_text(
        yaml.safe_dump(
            {
                "packet": "bad_v0",
                "sector": "finance",
                "weight_floor": 0.75,
                "source_documents": [],
                "harms": [{"id": "F1", "weight": 0.5, "justification": "too low"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside"):
        load_packets_dir(tmp_path, REPO_ROOT / "exbench" / "inventory.yaml")
