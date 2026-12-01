"""Durable mock-only batch admission using the existing daily quota ledger."""

from contextlib import closing
import json
import sqlite3
from hashlib import sha256

from research.gate1_v3.jev_hybrid import clef
from research.gate1_v3.jev_hybrid.provider import ProviderPaused, Unavailable

from .compiler_v42 import wire
from .partial_ranking import OPTIONS


REQUEST_LIMIT = 30000
EVIDENCE_LIMIT = 30000


def decode_request(body):
    p = json.loads(body)
    if set(p) != {"model", "state", "questions"} or wire(p) != body:
        raise ValueError("Noncanonical request")
    if p["model"] not in clef.MODELS:
        raise ProviderPaused("unapproved_model_or_unknown_price")
    if len(wire(p["state"])) > EVIDENCE_LIMIT:
        raise ProviderPaused("evidence_byte_limit")
    if len(body) > REQUEST_LIMIT:
        raise ProviderPaused("whole_request_byte_limit")
    return p


def forecast(body):
    p = decode_request(body)
    return clef.estimate(p["model"], p)


def fake_response(body, choices):
    doc = decode_request(body)
    if set(choices) != set(doc["questions"]):
        raise ValueError("Mock answer fixture mismatch")
    r = {"success": True, "errors": [], "messages": [],
         "result": {"model": doc["model"], "answers": {
             key: {"type": "choice", "choice": choice, "confidence": .91,
                   "probabilities": {k: .91 if k == choice else .03 for k in OPTIONS}}
             for key, choice in choices.items()}, "usage": {"input_tokens": 70, "output_tokens": 0}}}
    return wire(r).decode()


def require_authorizations(network, transfer):
    if not network or not transfer:
        raise ProviderPaused("separate_network_and_evidence_transfer_authorization_required")


class MockBatch:
    """Local only. A durable request claim precedes every injected callback."""
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS batches (
                  id TEXT PRIMARY KEY, digest TEXT, day TEXT, reserved INTEGER, ledger_id INTEGER);
                CREATE TABLE IF NOT EXISTS jobs (
                  batch TEXT, id TEXT, body_sha256 TEXT, status TEXT, response TEXT,
                  PRIMARY KEY(batch,id), UNIQUE(batch,body_sha256));
            """)

    def admit(self, batch, items, *, day, observed, usage_verified, pricing_verified, billing_verified):
        if not usage_verified or type(observed) is not int or observed < 0:
            raise ProviderPaused("verified_current_usage_required")
        if not pricing_verified or not billing_verified:
            raise ProviderPaused("verified_price_and_billing_assumptions_required")
        if not isinstance(day, str) or not day:
            raise ProviderPaused("verified_current_usage_required")
        docs = [decode_request(body) for _, body in items]
        models = {d["model"] for d in docs}
        if not docs or len(models) != 1:
            raise ValueError("Expected one fixed provider model per batch")
        hashes = [(k, sha256(body).hexdigest()) for k, body in items]
        if len(set(k for k, _ in hashes)) != len(hashes) or len({v for _, v in hashes}) != len(hashes):
            raise ValueError("Duplicate request in batch")
        digest = sha256(wire(hashes)).hexdigest()
        bound = sum(forecast(body)["reserved_neurons"] for _, body in items)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT digest,day,reserved,ledger_id FROM batches WHERE id=?", (batch,)).fetchone()
            if row:
                if row[:3] != (digest, day, bound):
                    raise ValueError("Batch cache identity conflict")
                return {"reserved": row[2], "ledger_id": row[3], "cache": True}
            booking = clef.Ledger(self.path.with_suffix(".quota.sqlite"), "synthetic-account").reserve(
                day, observed, next(iter(models)), bound)
            db.execute("INSERT INTO batches VALUES (?,?,?,?,?)", (batch, digest, day, bound, booking))
            db.executemany("INSERT INTO jobs VALUES (?,?,?,'pending',NULL)", ((batch, k, v) for k, v in hashes))
        return {"reserved": bound, "ledger_id": booking, "cache": False}

    def execute(self, batch, request_id, body, mock):
        request = decode_request(body)
        digest = sha256(body).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body_sha256,status,response FROM jobs WHERE batch=? AND id=?",
                             (batch, request_id)).fetchone()
            if not row or row[0] != digest:
                raise ValueError("Request cache identity conflict or no reservation")
            if row[1] == "ok":
                return {"status": "ok", "cached": True, "raw_response": row[2]}
            blocked = db.execute("SELECT 1 FROM jobs WHERE batch=? AND status IN ('started','unknown','malformed')",
                                 (batch,)).fetchone()
            if blocked or row[1] != "pending":
                raise ProviderPaused("unresolved_prior_attempt_no_retry")
            db.execute("UPDATE jobs SET status='started' WHERE batch=? AND id=?", (batch, request_id))
        raw = None
        try:
            raw = mock(body)
            if raw is None:
                status = "unknown"
            else:
                response = clef.decode(raw, request["questions"], request["model"])
                converted = clef.neurons(request["model"], response["usage"]["input_tokens"])
                status = "ok" if converted <= forecast(body)["reserved_neurons"] else "unknown"
        except TimeoutError:
            status = "unknown"
        except (ValueError, TypeError, Unavailable):
            status = "malformed"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET status=?,response=? WHERE batch=? AND id=?",
                       (status, raw, batch, request_id))
        return {"status": status, "cached": False, "raw_response": raw}


def cache_only(body, entry):
    request = decode_request(body)
    if entry["request_sha256"] != sha256(body).hexdigest():
        raise ValueError("Cached request identity conflict")
    raw = entry.get("raw_response")
    if raw is None:
        raise ProviderPaused("cached_response_unavailable_transport_disabled")
    return clef.decode(raw, request["questions"], request["model"])
