"""A2 guard and comment contract shared with reconshield-web."""

import datetime as dt

from pipeline.responder import (
    RouterOsBinaryClient,
    TarpitResponder,
    evaluate_tarpit_guard,
    is_protected_ip,
    parse_networks,
    tarpit_comment,
)


def _guard(**overrides):
    values = {
        "mode": "Automatic",
        "classification": "Reconnaissance",
        "confidence": 95,
        "confidence_threshold": 85,
        "active_count": 0,
        "max_active_entries": 50,
        "source_ip": "10.10.30.5",
        "protected_networks": (),
        "via_approval": False,
    }
    values.update(overrides)
    return evaluate_tarpit_guard(**values)


def test_automatic_recon_above_threshold_is_allowed():
    assert _guard() == (True, "")


def test_protected_network_blocks_even_an_approved_request():
    allowed, reason = _guard(
        source_ip="10.10.30.2",
        protected_networks=parse_networks(["10.10.30.0/24"]),
        via_approval=True,
    )
    assert allowed is False
    assert "protected network" in reason


def test_manual_mode_requires_approval_but_approval_bypasses_threshold():
    assert _guard(mode="Manual")[0] is False
    assert _guard(mode="Manual", confidence=1, via_approval=True) == (True, "")


def test_cap_is_enforced_even_for_approved_requests():
    allowed, reason = _guard(via_approval=True, active_count=50, max_active_entries=50)
    assert allowed is False
    assert "50/50" in reason


def test_cidr_and_single_address_matching():
    networks = parse_networks(["10.10.30.2", "192.168.1.0/24", "not-a-network"])
    assert is_protected_ip("10.10.30.2", networks) is True
    assert is_protected_ip("192.168.1.44", networks) is True
    assert is_protected_ip("10.10.30.5", networks) is False


def test_binary_client_accepts_url_or_bare_host():
    assert RouterOsBinaryClient("https://10.10.30.1", "u", "p").host == "10.10.30.1"
    assert RouterOsBinaryClient("10.10.30.1", "u", "p").host == "10.10.30.1"
    assert RouterOsBinaryClient("http://10.10.30.1:80/rest", "u", "p").host == "10.10.30.1"


def test_comment_matches_web_contract_and_is_bounded():
    comment = tarpit_comment(
        source="auto", detection_id="INC-1058", detail="reconcile"
    )
    assert comment.startswith("ReconShield tarpit source=auto actor=python-auto")
    assert "detection=INC-1058" in comment
    assert len(tarpit_comment(source="auto", detection_id="x", detail="a" * 300)) <= 255


def test_dry_run_and_protected_ip_never_touch_the_database():
    responder = TarpitResponder("", dry_run=True)
    assert responder.respond(
        detection_id="INC-1",
        source_ip="10.10.30.5",
        classification="Reconnaissance",
        confidence=99,
    ) == "skipped"
    responder.close()

    protected = TarpitResponder(
        "",
        writes_enabled=False,
        protected_networks=["10.10.30.2"],
    )
    assert protected.respond(
        detection_id="INC-2",
        source_ip="10.10.30.2",
        classification="Reconnaissance",
        confidence=99,
    ) == "skipped"
    protected.close()


class _FakeRouter:
    def __init__(self):
        self.entries = []
        self.added = []

    def list_entries(self, address_list):
        return list(self.entries)

    def add_entry(self, address_list, ip, timeout_minutes, comment):
        self.added.append((address_list, ip, timeout_minutes, comment))
        self.entries.append({"address": ip})

    def remove_entry(self, address_list, ip):
        self.entries = [entry for entry in self.entries if entry.get("address") != ip]


def test_reconcile_recovers_a_pending_entry_missing_from_router(monkeypatch):
    router = _FakeRouter()
    responder = TarpitResponder("", router=router, writes_enabled=True)
    future = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(minutes=5)
    monkeypatch.setattr(
        responder,
        "_tracked_entries",
        lambda: [("10.10.30.5", "Pending", "reconshield-tarpit-active", future, "INC-1")],
    )
    monkeypatch.setattr(responder, "_write_slot", lambda: True)
    recovered = []
    monkeypatch.setattr(
        responder,
        "_mark_active",
        lambda detection_id, ip, detail: recovered.append((detection_id, ip, detail)),
    )

    responder.reconcile()

    assert router.added
    assert router.added[0][0] == "reconshield-tarpit-active"
    assert router.added[0][1] == "10.10.30.5"
    assert "reconcile-pending" in router.added[0][3]
    assert recovered == [("INC-1", "10.10.30.5", "Rekonsiliasi: entry Pending dipulihkan.")]
    responder.close()
