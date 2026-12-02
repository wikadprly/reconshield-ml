"""Automatic tarpit executor for the A2 architecture.

The detection pipeline writes a detection/evidence row, then this module reads
the same mitigation policy the web control plane uses and applies the RouterOS
address-list write itself. The web app remains a second writer only for explicit
admin actions, so every write path shares the same guard and idempotency rules.

Contract shared with ``reconshield-web``:

* address-list: the policy row's ``addressList`` (default
  ``reconshield-tarpit-active``);
* address-list timeout: ``<durationMinutes>m``;
* comment: ``ReconShield tarpit source=auto|manual ...``;
* one ``tarpit_entries`` row per IP; Active/Pending means "do not reset the
  timer", while Released/Expired may be re-used for a new mitigation.
"""

from __future__ import annotations

import base64
import datetime as dt
import ipaddress
import json
import math
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass

import pymysql

import config

ACTOR_AUTO = "python-auto"
TARPIT_SOURCE_AUTO = "auto"
TARPIT_SOURCE_MANUAL = "manual"
COMMENT_PREFIX = "ReconShield tarpit"


@dataclass(frozen=True)
class TarpitPolicy:
    mode: str
    confidence_threshold: int
    duration_minutes: int
    max_duration_minutes: int
    max_active_entries: int
    address_list: str


def default_policy() -> TarpitPolicy:
    return TarpitPolicy(
        mode="Automatic",
        confidence_threshold=85,
        duration_minutes=60,
        max_duration_minutes=360,
        max_active_entries=50,
        address_list=config.DEFAULT_ADDRESS_LIST,
    )


def parse_networks(values) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    networks = []
    for value in values:
        try:
            networks.append(ipaddress.ip_network(str(value), strict=False))
        except ValueError:
            continue
    return tuple(networks)


def is_protected_ip(ip: str, networks) -> bool:
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(address in network for network in networks)


def evaluate_tarpit_guard(
    *,
    mode: str,
    classification: str,
    confidence: float,
    confidence_threshold: float,
    active_count: int,
    max_active_entries: int,
    source_ip: str,
    protected_networks,
    via_approval: bool = False,
) -> tuple[bool, str]:
    if classification != "Reconnaissance":
        return False, "Klasifikasi bukan Reconnaissance."
    if is_protected_ip(source_ip, protected_networks):
        return False, f"IP sumber {source_ip} termasuk protected network."
    if mode == "Manual" and not via_approval:
        return False, "Mode Manual: mitigasi memerlukan persetujuan admin."
    if not via_approval and confidence < confidence_threshold:
        return False, (
            f"Keyakinan {confidence:g}% di bawah ambang {confidence_threshold:g}%."
        )
    if active_count >= max_active_entries:
        return False, (
            f"Batas entri aktif tercapai ({active_count}/{max_active_entries})."
        )
    return True, ""


def tarpit_comment(
    *,
    source: str,
    detection_id: str | None,
    actor: str = ACTOR_AUTO,
    detail: str | None = None,
) -> str:
    parts = [COMMENT_PREFIX, f"source={source}", f"actor={actor}"]
    if detection_id:
        parts.append(f"detection={detection_id}")
    if detail:
        parts.append(detail)
    return " ".join(parts)[:255]


class RouterOsClient:
    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        *,
        verify_tls: bool = False,
        timeout: float = 5.0,
    ):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/rest"):
            self.base_url += "/rest"
        self.username = username
        self.password = password
        self.timeout = timeout
        self.context = ssl.create_default_context() if verify_tls else ssl._create_unverified_context()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request(self, method: str, path: str, body: dict | None = None):
        headers = {
            "Accept": "application/json",
            "Authorization": "Basic "
            + base64.b64encode(f"{self.username}:{self.password}".encode()).decode(),
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(
            self._url(path), data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=self.context) as response:
                payload = response.read()
                return json.loads(payload) if payload else None
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"RouterOS REST {method} {path} gagal: {exc.code} {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"RouterOS REST {method} {path} tidak terjangkau: {exc.reason}") from exc

    def list_entries(self, address_list: str) -> list[dict]:
        query = urllib.parse.urlencode({"list": address_list})
        result = self._request("GET", f"/ip/firewall/address-list?{query}")
        return result if isinstance(result, list) else []

    def find_entry(self, address_list: str, ip: str) -> dict | None:
        for entry in self.list_entries(address_list):
            if entry.get("address") == ip:
                return entry
        return None

    def add_entry(
        self,
        address_list: str,
        ip: str,
        *,
        timeout_minutes: int,
        comment: str,
    ) -> None:
        self._request(
            "POST",
            "/ip/firewall/address-list",
            {
                "list": address_list,
                "address": ip,
                "timeout": f"{max(1, timeout_minutes)}m",
                "comment": comment[:255],
            },
        )

    def remove_entry(self, address_list: str, ip: str) -> bool:
        entry = self.find_entry(address_list, ip)
        row_id = entry.get(".id") if entry else None
        if not row_id:
            return False
        self._request(
            "DELETE",
            f"/ip/firewall/address-list/{urllib.parse.quote(str(row_id), safe='')}",
        )
        return True


class RouterOsBinaryClient:
    """RouterOS binary API transport for the lab's RouterOS 6.48.6 device."""

    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        *,
        port: int = 8728,
        timeout: float = 5.0,
    ):
        self.host = self._parse_host(base_url)
        self.username = username
        self.password = password
        self.port = port
        self.timeout = timeout

    @staticmethod
    def _parse_host(value: str) -> str:
        raw = value.strip()
        if "://" in raw:
            host = urllib.parse.urlsplit(raw).hostname
            if host:
                return host
        return raw.split("/", 1)[0].split(":", 1)[0]

    def _connect(self):
        try:
            import librouteros
        except ImportError as exc:
            raise RuntimeError(
                "librouteros belum terpasang; jalankan pip install -r requirements.txt"
            ) from exc
        return librouteros.connect(
            host=self.host,
            username=self.username,
            password=self.password,
            port=self.port,
            timeout=self.timeout,
        )

    def list_entries(self, address_list: str) -> list[dict]:
        from librouteros.query import Key

        api = self._connect()
        try:
            path = api.path("ip", "firewall", "address-list")
            rows = path.select(
                Key("address"),
                Key("list"),
                Key(".id"),
                Key("timeout"),
                Key("comment"),
            ).where(Key("list") == address_list)
            return [dict(row) for row in rows]
        finally:
            api.close()

    def find_entry(self, address_list: str, ip: str) -> dict | None:
        for entry in self.list_entries(address_list):
            if entry.get("address") == ip:
                return entry
        return None

    def add_entry(
        self,
        address_list: str,
        ip: str,
        *,
        timeout_minutes: int,
        comment: str,
    ) -> None:
        api = self._connect()
        try:
            api.path("ip", "firewall", "address-list").add(
                list=address_list,
                address=ip,
                timeout=f"{max(1, timeout_minutes)}m",
                comment=comment[:255],
            )
        finally:
            api.close()

    def remove_entry(self, address_list: str, ip: str) -> bool:
        entry = self.find_entry(address_list, ip)
        row_id = entry.get(".id") if entry else None
        if not row_id:
            return False

        api = self._connect()
        try:
            api.path("ip", "firewall", "address-list").remove(str(row_id))
            return True
        finally:
            api.close()


class TarpitResponder:
    ERROR_LOG_INTERVAL = 30.0

    def __init__(
        self,
        database_url: str,
        *,
        dry_run: bool = False,
        router: RouterOsClient | None = None,
        writes_enabled: bool | None = None,
        protected_networks=None,
        max_writes_per_minute: int | None = None,
        connect=None,
    ):
        self.database_url = database_url
        self.dry_run = dry_run
        self.writes_enabled = (
            config.ROUTER_WRITES_ENABLED if writes_enabled is None else writes_enabled
        )
        self.protected_networks = parse_networks(
            config.PROTECTED_NETWORKS if protected_networks is None else protected_networks
        )
        self.max_writes_per_minute = max(
            1, int(max_writes_per_minute or config.MAX_ROUTER_WRITES_PER_MINUTE)
        )
        self.router = router
        if self.router is None and config.MIKROTIK_API_URL:
            if config.MIKROTIK_API_TRANSPORT == "rest":
                self.router = RouterOsClient(
                    config.MIKROTIK_API_URL,
                    config.MIKROTIK_USERNAME,
                    config.MIKROTIK_PASSWORD,
                    verify_tls=config.MIKROTIK_VERIFY_TLS,
                )
            else:
                self.router = RouterOsBinaryClient(
                    config.MIKROTIK_API_URL,
                    config.MIKROTIK_USERNAME,
                    config.MIKROTIK_PASSWORD,
                    port=config.MIKROTIK_API_PORT,
                )
        self._connect = connect or config.connect_database
        self.conn = None
        self._writes: deque[float] = deque()
        self._last_error_log = 0.0
        self.errors = 0
        if not dry_run and database_url:
            self._reconnect()

    def _now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

    def _reconnect(self) -> bool:
        try:
            self.conn = self._connect(self.database_url, connect_timeout=5)
            self.conn.autocommit(True)
            return True
        except pymysql.err.Error as exc:
            self._report(f"DB reconnect failed: {exc}")
            return False

    def _report(self, message: str) -> None:
        self.errors += 1
        stamp = time.monotonic()
        if stamp - self._last_error_log >= self.ERROR_LOG_INTERVAL:
            self._last_error_log = stamp
            print(f"[responder] {message}; {self.errors} error(s) so far")

    def _run(self, work, what: str):
        for _attempt in (0, 1):
            if self.conn is None or not self.conn.open:
                if not self._reconnect():
                    return None
            try:
                return work(self.conn)
            except pymysql.err.Error as exc:
                self._report(f"{what}: {exc}")
                try:
                    self.conn.close()
                except pymysql.err.Error:
                    pass
                self.conn = None
        return None

    def _write_slot(self) -> bool:
        current = time.monotonic()
        while self._writes and self._writes[0] <= current - 60:
            self._writes.popleft()
        if len(self._writes) >= self.max_writes_per_minute:
            return False
        self._writes.append(current)
        return True

    def _load_policy(self) -> TarpitPolicy | None:
        def read(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT mode, `confidenceThreshold`, `durationMinutes`, "
                    "`maxDurationMinutes`, `maxActiveEntries`, `addressList` "
                    "FROM mitigation_settings WHERE id = 'default'"
                )
                row = cur.fetchone()
            if not row:
                return default_policy()
            return TarpitPolicy(
                mode=str(row[0]),
                confidence_threshold=int(row[1]),
                duration_minutes=int(row[2]),
                max_duration_minutes=int(row[3]),
                max_active_entries=int(row[4]),
                address_list=str(row[5]),
            )

        return self._run(read, "policy read failed")

    def _active_count(self) -> int:
        def read(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM tarpit_entries "
                    "WHERE status IN ('Active', 'Pending', 'Verified')"
                )
                row = cur.fetchone()
            return int(row[0]) if row else 0

        return self._run(read, "active count failed") or 0

    def _find_entry(self, ip: str):
        def read(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, `addressList`, `expiresAt`, `detectionId` "
                    "FROM tarpit_entries WHERE ip = %s",
                    (ip,),
                )
                return cur.fetchone()

        return self._run(read, "tarpit read failed")

    def _audit(
        self,
        cur,
        *,
        previous: str,
        new: str,
        action: str,
        target: str,
        reason: str,
    ) -> None:
        cur.execute(
            "INSERT INTO audit_entries (id, `timestamp`, administrator, "
            "`previousMode`, `newMode`, action, target, reason, `createdAt`) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                f"audit-{uuid.uuid4().hex}",
                self._now(),
                ACTOR_AUTO,
                previous,
                new,
                action,
                target,
                reason[:255],
                self._now(),
            ),
        )

    def _sync_detection(self, cur, detection_id: str | None, status: str) -> None:
        if not detection_id:
            return
        cur.execute(
            "UPDATE detections SET action = 'TARPIT', status = %s, `updatedAt` = %s "
            "WHERE id = %s",
            (status, self._now(), detection_id),
        )

    def _sync_detection_row(self, detection_id: str | None, status: str) -> None:
        if not detection_id:
            return

        def work(conn):
            with conn.cursor() as cur:
                self._sync_detection(cur, detection_id, status)
            conn.commit()

        self._run(work, "detection sync failed")

    def _claim_entry(
        self, detection_id: str | None, ip: str, policy: TarpitPolicy
    ) -> tuple[str, bool]:
        now = self._now()
        expires_at = now + dt.timedelta(minutes=policy.duration_minutes)

        def work(conn):
            previous_autocommit = conn.get_autocommit()
            conn.autocommit(False)
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT status FROM tarpit_entries WHERE ip = %s FOR UPDATE",
                        (ip,),
                    )
                    row = cur.fetchone()
                    if row and row[0] in ("Active", "Pending", "Verified"):
                        conn.commit()
                        return str(row[0]), False

                    previous = str(row[0]) if row else "none"
                    duration = f"{policy.duration_minutes} menit"
                    if row:
                        cur.execute(
                            "UPDATE tarpit_entries SET `detectedAt` = %s, duration = %s, "
                            "`durationMinutes` = %s, `expiresAt` = %s, `addressList` = %s, "
                            "status = 'Pending', `releasedAt` = NULL, `verifiedAt` = NULL, "
                            "`detectionId` = %s, `updatedAt` = %s WHERE ip = %s",
                            (
                                now,
                                duration,
                                policy.duration_minutes,
                                expires_at,
                                policy.address_list,
                                detection_id,
                                now,
                                ip,
                            ),
                        )
                    else:
                        cur.execute(
                            "INSERT INTO tarpit_entries (id, ip, `detectedAt`, duration, "
                            "`durationMinutes`, `expiresAt`, `addressList`, status, "
                            "`createdAt`, `updatedAt`, `detectionId`) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s, 'Pending', %s, %s, %s)",
                            (
                                f"tarpit-{uuid.uuid4().hex}",
                                ip,
                                now,
                                duration,
                                policy.duration_minutes,
                                expires_at,
                                policy.address_list,
                                now,
                                now,
                                detection_id,
                            ),
                        )
                    self._audit(
                        cur,
                        previous=previous,
                        new="Pending",
                        action="tarpit_apply",
                        target=ip,
                        reason=(
                            f"Python auto claim; {tarpit_comment(source=TARPIT_SOURCE_AUTO, detection_id=detection_id)}"
                        ),
                    )
                    self._sync_detection(cur, detection_id, "Review")
                conn.commit()
                return "Pending", True
            except pymysql.err.IntegrityError:
                conn.rollback()
                with conn.cursor() as cur:
                    cur.execute("SELECT status FROM tarpit_entries WHERE ip = %s", (ip,))
                    row = cur.fetchone()
                return (str(row[0]) if row else "Pending"), False
            except Exception:
                conn.rollback()
                raise
            finally:
                try:
                    conn.autocommit(previous_autocommit)
                except pymysql.err.Error:
                    pass

        result = self._run(work, "tarpit claim failed")
        return result if result else ("Pending", False)

    def _mark_active(self, detection_id: str | None, ip: str, detail: str) -> None:
        def work(conn):
            previous_autocommit = conn.get_autocommit()
            conn.autocommit(False)
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT status FROM tarpit_entries WHERE ip = %s FOR UPDATE",
                        (ip,),
                    )
                    row = cur.fetchone()
                    previous = str(row[0]) if row else "none"
                    cur.execute(
                        "UPDATE tarpit_entries SET status = 'Active', `verifiedAt` = %s, "
                        "`updatedAt` = %s WHERE ip = %s",
                        (self._now(), self._now(), ip),
                    )
                    self._sync_detection(cur, detection_id, "Active")
                    self._audit(
                        cur,
                        previous=previous,
                        new="Active",
                        action="tarpit_verify",
                        target=ip,
                        reason=detail,
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                try:
                    conn.autocommit(previous_autocommit)
                except pymysql.err.Error:
                    pass

        self._run(work, "tarpit activate failed")

    def _mark_expired(self, ip: str, detection_id: str | None) -> None:
        def work(conn):
            previous_autocommit = conn.get_autocommit()
            conn.autocommit(False)
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT status FROM tarpit_entries WHERE ip = %s FOR UPDATE",
                        (ip,),
                    )
                    row = cur.fetchone()
                    if not row or row[0] in ("Released", "Expired"):
                        conn.commit()
                        return
                    previous = str(row[0])
                    cur.execute(
                        "UPDATE tarpit_entries SET status = 'Expired', `releasedAt` = %s, "
                        "`updatedAt` = %s WHERE ip = %s",
                        (self._now(), self._now(), ip),
                    )
                    if detection_id:
                        cur.execute(
                            "UPDATE detections SET status = 'Released', `updatedAt` = %s "
                            "WHERE id = %s",
                            (self._now(), detection_id),
                        )
                    self._audit(
                        cur,
                        previous=previous,
                        new="Expired",
                        action="tarpit_release",
                        target=ip,
                        reason="Auto-expire Python executor.",
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                try:
                    conn.autocommit(previous_autocommit)
                except pymysql.err.Error:
                    pass

        self._run(work, "tarpit expire failed")

    def _create_approval(self, detection_id: str, reason: str) -> bool:
        def work(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM approvals WHERE `detectionId` = %s LIMIT 1",
                    (detection_id,),
                )
                if cur.fetchone():
                    return False
                cur.execute(
                    "INSERT INTO approvals (id, `detectionId`, `proposedAction`, status, "
                    "`requestedAt`, reason) VALUES (%s, %s, 'TARPIT', 'pending', %s, %s)",
                    (f"approval-{uuid.uuid4().hex}", detection_id, self._now(), reason[:255]),
                )
            conn.commit()
            return True

        try:
            return bool(self._run(work, "approval create failed"))
        except pymysql.err.IntegrityError:
            return False

    def respond(
        self,
        *,
        detection_id: str,
        source_ip: str,
        classification: str,
        confidence: float,
        via_approval: bool = False,
        reason: str | None = None,
    ) -> str:
        if self.dry_run:
            return "skipped"
        if classification != "Reconnaissance":
            return "skipped"
        if is_protected_ip(source_ip, self.protected_networks):
            return "skipped"

        policy = self._load_policy()
        if policy is None:
            return "skipped"
        if not via_approval and confidence < policy.confidence_threshold:
            return "skipped"
        if not via_approval and policy.mode == "Manual":
            self._create_approval(
                detection_id,
                reason or "Otomatis: mode Manual memerlukan persetujuan admin.",
            )
            return "approval"

        allowed, detail = evaluate_tarpit_guard(
            mode=policy.mode,
            classification=classification,
            confidence=confidence,
            confidence_threshold=policy.confidence_threshold,
            active_count=self._active_count(),
            max_active_entries=policy.max_active_entries,
            source_ip=source_ip,
            protected_networks=self.protected_networks,
            via_approval=via_approval,
        )
        if not allowed:
            return "skipped"
        if not self.writes_enabled or self.router is None:
            return "skipped"

        existing = self._find_entry(source_ip)
        if existing and existing[0] in ("Active", "Pending", "Verified"):
            self._sync_detection_row(
                detection_id,
                "Active" if existing[0] in ("Active", "Verified") else "Review",
            )
            return "synced"

        status, created = self._claim_entry(detection_id, source_ip, policy)
        if not created:
            self._sync_detection_row(
                detection_id, "Active" if status in ("Active", "Verified") else "Review"
            )
            return "synced"

        if not self._write_slot():
            return "pending"

        comment = tarpit_comment(
            source=TARPIT_SOURCE_AUTO,
            detection_id=detection_id,
            detail="approved" if via_approval else None,
        )
        try:
            if self.router.find_entry(policy.address_list, source_ip):
                self._mark_active(detection_id, source_ip, "Entry sudah ada di RouterOS.")
                return "synced"
            self.router.add_entry(
                policy.address_list,
                source_ip,
                timeout_minutes=policy.duration_minutes,
                comment=comment,
            )
        except Exception as exc:
            self._report(f"router add {source_ip} failed: {exc}")
            return "pending"

        if self.router.find_entry(policy.address_list, source_ip):
            self._mark_active(detection_id, source_ip, "Terverifikasi ada di address-list.")
            return "applied"

        self._report(f"router verification failed for {source_ip}")
        return "pending"

    def process_approved_approvals(self, limit: int = 25) -> int:
        if self.dry_run:
            return 0

        def read(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT a.id, a.`detectionId`, d.`sourceIp`, d.classification, "
                    "d.confidence, a.reason FROM approvals a "
                    "JOIN detections d ON d.id = a.`detectionId` "
                    "LEFT JOIN tarpit_entries t ON t.ip = d.`sourceIp` "
                    "AND t.status IN ('Active', 'Pending', 'Verified') "
                    "WHERE a.status = 'approved' AND d.action = 'Pending' "
                    "AND t.id IS NULL ORDER BY a.`decidedAt` ASC LIMIT %s",
                    (limit,),
                )
                return cur.fetchall()

        rows = self._run(read, "approval read failed") or []
        applied = 0
        for _approval_id, detection_id, source_ip, classification, confidence, reason in rows:
            outcome = self.respond(
                detection_id=detection_id,
                source_ip=source_ip,
                classification=classification,
                confidence=confidence,
                via_approval=True,
                reason=reason,
            )
            if outcome in ("applied", "pending", "synced"):
                applied += 1
        return applied

    def _tracked_entries(self):
        def read(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT ip, status, `addressList`, `expiresAt`, `detectionId` "
                    "FROM tarpit_entries WHERE status IN ('Active', 'Pending', 'Verified')"
                )
                return cur.fetchall()

        return self._run(read, "tarpit list failed") or []

    def reconcile(self) -> None:
        entries = self._tracked_entries()
        if not entries:
            return

        now = self._now()
        cache: dict[str, dict[str, dict]] = {}

        def router_map(address_list: str) -> dict[str, dict]:
            if address_list not in cache:
                cache[address_list] = {
                    str(entry.get("address")): entry
                    for entry in (self.router.list_entries(address_list) if self.router else [])
                    if entry.get("address")
                }
            return cache[address_list]

        for ip, status, address_list, expires_at, detection_id in entries:
            if expires_at and expires_at <= now:
                if self.router and self.writes_enabled and self._write_slot():
                    try:
                        self.router.remove_entry(address_list, ip)
                    except Exception as exc:
                        self._report(f"router remove {ip} failed: {exc}")
                        continue
                self._mark_expired(ip, detection_id)
                continue

            if not self.router or not self.writes_enabled:
                continue

            present = ip in router_map(address_list)
            if status == "Pending" and present:
                self._mark_active(detection_id, ip, "Rekonsiliasi: entry ditemukan.")
                continue
            if status == "Pending" and not present:
                if not self._write_slot():
                    continue
                remaining = 1
                if expires_at:
                    remaining = max(1, math.ceil((expires_at - now).total_seconds() / 60))
                try:
                    self.router.add_entry(
                        address_list,
                        ip,
                        timeout_minutes=remaining,
                        comment=tarpit_comment(
                            source=TARPIT_SOURCE_AUTO,
                            detection_id=detection_id,
                            detail="reconcile-pending",
                        ),
                    )
                    cache.pop(address_list, None)
                    if ip in router_map(address_list):
                        self._mark_active(
                            detection_id, ip, "Rekonsiliasi: entry Pending dipulihkan."
                        )
                except Exception as exc:
                    self._report(f"router reconcile pending {ip} failed: {exc}")
                continue
            if status in ("Active", "Verified") and not present:
                if not self._write_slot():
                    continue
                remaining = 1
                if expires_at:
                    remaining = max(1, math.ceil((expires_at - now).total_seconds() / 60))
                try:
                    self.router.add_entry(
                        address_list,
                        ip,
                        timeout_minutes=remaining,
                        comment=tarpit_comment(
                            source=TARPIT_SOURCE_AUTO,
                            detection_id=detection_id,
                            detail="reconcile",
                        ),
                    )
                    cache.pop(address_list, None)
                    if ip in router_map(address_list):
                        self._mark_active(detection_id, ip, "Rekonsiliasi: entry dipulihkan.")
                except Exception as exc:
                    self._report(f"router reconcile {ip} failed: {exc}")

    def tick(self) -> None:
        if self.dry_run:
            return
        try:
            self.reconcile()
        except Exception as exc:
            self._report(f"reconcile failed: {exc}")
        try:
            self.process_approved_approvals()
        except Exception as exc:
            self._report(f"approval processing failed: {exc}")

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except pymysql.err.Error:
                pass
            self.conn = None
