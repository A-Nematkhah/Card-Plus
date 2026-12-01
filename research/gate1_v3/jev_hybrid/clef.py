"""Cloudflare Workers AI System One transport with conservative free-plan admission."""

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import re
import sqlite3

import requests

from .provider import ProviderPaused, Unavailable, valid_probability


MODELS = {"clef": (65_536, 21_818), "clef-flash": (24_576, 3_455)}
DAILY_CAP = 8000
PRIVATE = Path(__file__).resolve().parents[3] / ".cardplus-private"
CREDENTIAL_FILE = PRIVATE.parent / "cloudfare_key.txt"


def utc_now():
    return datetime.now(timezone.utc)


def neurons(model, tokens):
    return (tokens * MODELS[model][1] + 999_999) // 1_000_000


def estimate(model, request):
    def size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))

    state = size(request["state"])
    questions = request["questions"]
    if not 1 <= len(questions) <= 64 or "images" in request:
        raise Unavailable("unsupported_clef_request")
    per_question = [size({k: v})+512 for k, v in questions.items()]
    context = state + sum(per_question)
    if context >= MODELS[model][0]:
        raise ProviderPaused("cloudflare_evidence_may_exceed_context")
    # Charge the state once per question, with template padding and no assumed
    # cache discounts. This is a reservation, not an exact tokenizer count.
    tokens = state*len(per_question) + sum(per_question)
    return {"reserved_input_tokens": tokens, "reserved_neurons": neurons(model, tokens), "request_context_bound": context}


def compact_pair(state):
    """Versioned summary; complete evidence stays in the local archive."""
    result = {k: v for k, v in state.items() if k not in ("protocol", "candidates", "paired_A_minus_B")}
    result["compact_schema"] = "clef_text_v1"
    result["objectives"] = state["protocol"]["objectives"]
    result["units"] = "Distances in metres, discomfort in seconds, outcomes are episode counts."
    result["scope"] = ("Fixed summary projection. Full trajectories, optimizer distributions and stratum reports are "
                       "retained in the local research archive. null denotes unavailable.")
    result["checkpoint_columns"] = ["steps", "updates", "episodes", "success", "native_collision", "timeout",
                                    "normalized_progress", "min_clearance", "discomfort_s", "replay_scenarios",
                                    "success_95", "collision_95", "numerical_status"]
    result["candidates"] = []
    for candidate in state["candidates"]:
        row = {k: v for k, v in candidate.items() if k not in ("offline", "micro_rl")}
        if "offline" in candidate:
            offline = candidate["offline"]
            row["offline"] = {k: offline[k] for k in ("trajectory", "counterfactual", "confirmed_witness_count")}
            row["learnability"] = {name: {k: values[k] for k in ("effective_support", "nonzero", "reward_sd",
                                                                "native_terminal_discounted_share")}
                                   for name, values in offline["signals"].items()}
            row["anti_hacking"] = (offline["probe_metrics"] or {}).get("probe_margin")
        if "micro_rl" in candidate:
            row["micro_rl"] = []
            for seed in candidate["micro_rl"]:
                checkpoints = []
                for p in seed["checkpoints"]:
                    checkpoints.append([
                        p["steps"], p["updates"], p["episodes"], *[p["outcomes"][k] for k in ("success", "collided", "timeout")],
                        p["task_means"].get("normalized_progress"), p["safety_means"].get("minimum_clearance"),
                        p["safety_means"].get("discomfort_seconds"), p["replay"].get("distinct_scenarios"),
                        p["success_collision_interval_95"]["success"], p["success_collision_interval_95"]["collided"],
                        p["optimization"]["numerical_status"],
                    ])
                row["micro_rl"].append({"seed_block": seed["seed_block"], "checkpoints": checkpoints,
                                        "trends": {k: [v["success"]["delta"], v["collided"]["delta"]]
                                                   for k, v in seed["trends"].items()}})
        result["candidates"].append(row)
    if "paired_A_minus_B" in state:
        result["trend_columns"] = ["success_delta", "collision_delta"]
        result["paired_A_minus_B"] = {
            block: {step: [item["success"]["n"], item["success"]["delta"], item["collided"]["delta"],
                           item["success"]["conditional_interval_95"], item["collided"]["conditional_interval_95"]]
                    for step, item in steps.items()} for block, steps in state["paired_A_minus_B"].items()
        }
        result["paired_columns"] = ["n", "success_delta", "collision_delta", "success_95", "collision_95"]
    return result


def read_credentials():
    """Read two labeled values from the local, Git-ignored credential file."""
    try:
        lines = [line.strip() for line in CREDENTIAL_FILE.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    except (OSError, UnicodeError):
        raise ProviderPaused("cloudflare_credential_file_unreadable") from None
    values = {}
    for label, value in zip(lines[::2], lines[1::2]):
        field = " ".join(label.removesuffix(":").lower().replace("_", " ").split())
        if field in values or not label.endswith(":"):
            raise ProviderPaused("cloudflare_credential_file_invalid")
        values[field] = value[1:-1] if value.startswith('"') and value.endswith('"') else value
    if len(lines) != 4 or set(values) != {"cloudflare account id", "cloudflare api token"}:
        raise ProviderPaused("cloudflare_credential_file_invalid")
    account, token = values["cloudflare account id"], values["cloudflare api token"]
    if not re.fullmatch(r"[a-fA-F0-9]{32}", account) or not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise ProviderPaused("cloudflare_account_id_or_api_token_invalid")
    return account.lower(), token


def authorize_environment(*, verify_snapshot=True):
    if os.getenv("CLOUDFLARE_WORKERS_PLAN") != "free":
        raise ProviderPaused("cloudflare_workers_free_confirmation_required")
    if os.getenv("CLOUDFLARE_WORKERS_AI_EXCLUSIVE") != "1":
        raise ProviderPaused("cloudflare_other_usage_cannot_be_established")
    credentials = read_credentials()
    if verify_snapshot:
        usage_snapshot()
    return credentials


def usage_snapshot():
    now = utc_now()
    day = now.date().isoformat()
    raw = os.getenv("CLOUDFLARE_USED_NEURONS", "")
    if os.getenv("CLOUDFLARE_USAGE_UTC_DATE") != day or not re.fullmatch(r"[0-9]{1,8}", raw):
        raise ProviderPaused("cloudflare_current_utc_day_usage_verification_required")
    if now.hour == 23 and now.minute == 59:
        raise ProviderPaused("cloudflare_daily_reset_imminent_refresh_usage")
    return day, int(raw)


def decode(raw, batch, model):
    envelope = json.loads(raw)
    if (not isinstance(envelope, dict) or envelope.get("success") is not True or
            envelope.get("errors") != [] or not isinstance(envelope.get("messages"), list)):
        raise Unavailable("invalid_cloudflare_response_envelope")
    result = envelope.get("result")
    if not isinstance(result, dict) or result.get("model") not in (model, f"@cf/cloudflare/{model}"):
        raise Unavailable("unexpected_cloudflare_model")
    answers, usage = result.get("answers"), result.get("usage")
    if not isinstance(answers, dict) or set(answers) != set(batch) or not isinstance(usage, dict) or any(
        type(usage.get(k)) is not int or usage[k] < 0 for k in ("input_tokens", "output_tokens")
    ):
        raise Unavailable("invalid_cloudflare_answers_or_usage")
    for key, question in batch.items():
        answer = answers[key]
        kind = question["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise Unavailable("unexpected_cloudflare_answer_type")
        if kind == "noul":
            if not valid_probability(answer.get("noul")):
                raise Unavailable("invalid_cloudflare_noul")
            continue
        criteria = question["criteria"]
        expected = set(criteria) if kind == "choice" else {str(i) for i in range(len(criteria))}
        probs = answer.get("probabilities")
        if (not isinstance(probs, dict) or set(probs) != expected or not all(map(valid_probability, probs.values()))
                or not isclose(sum(probs.values()), 1, abs_tol=1e-5) or not valid_probability(answer.get("confidence"))):
            raise Unavailable("invalid_cloudflare_probabilities")
        if kind == "choice":
            chosen = answer.get("choice")
            if not isinstance(chosen, str) or chosen not in probs or probs[chosen] < max(probs.values())-1e-6:
                raise Unavailable("invalid_cloudflare_choice")
        elif kind == "score":
            value = answer.get("score")
            if (answer.get("legend") != dict(zip(map(str, range(len(criteria))), criteria, strict=True))
                    or type(value) not in (int, float)
                    or not isclose(value, sum(int(i)*p for i, p in probs.items()), abs_tol=1e-5)):
                raise Unavailable("invalid_cloudflare_score")
        else:
            raise Unavailable("unsupported_cloudflare_question")
    return result


class Ledger:
    def __init__(self, path, account):
        self.path = path
        self.account = sha256(account.encode()).hexdigest()

    def reserve(self, day, observed, model, bound):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY, account TEXT, day TEXT, model TEXT, baseline INTEGER,
                reserved INTEGER, input_tokens INTEGER, output_tokens INTEGER, converted_neurons INTEGER,
                overrun INTEGER DEFAULT 0)""")
            db.execute("BEGIN IMMEDIATE")
            baseline, total, overrun = db.execute(
                """SELECT COALESCE(MAX(baseline),0), COALESCE(SUM(reserved),0), COALESCE(MAX(overrun),0)
                   FROM requests WHERE account=? AND day=?""", (self.account, day)
            ).fetchone()
            baseline = max(baseline, observed)
            if overrun or baseline + total + bound > DAILY_CAP:
                raise ProviderPaused("cloudflare_daily_neuron_budget_exhausted_or_unverified")
            return db.execute("INSERT INTO requests(account,day,model,baseline,reserved) VALUES(?,?,?,?,?)",
                              (self.account, day, model, baseline, bound)).lastrowid

    def record(self, row, usage, converted, overrun):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE requests SET input_tokens=?,output_tokens=?,converted_neurons=?,overrun=? WHERE id=?",
                       (usage["input_tokens"], usage["output_tokens"], converted, int(overrun), row))


class Clef:
    name = "cloudflare"

    def __init__(self, model, *, transport=None, ledger_path=None):
        if model not in MODELS:
            raise ValueError("Unapproved Cloudflare model")
        self.model = model
        account, _ = authorize_environment(verify_snapshot=False)
        self.ledger = Ledger(ledger_path or PRIVATE / "clef-usage.sqlite3", account)
        self.transport = transport or requests.post
        self.last_accounting = None

    def decode(self, raw, batch):
        return decode(raw, batch, self.model)

    def send(self, body, timeout):
        request = json.loads(body)
        if request.get("model") != self.model:
            raise ValueError("Cloudflare request model mismatch")
        account, token = authorize_environment(verify_snapshot=False)
        if sha256(account.encode()).hexdigest() != self.ledger.account:
            raise ProviderPaused("cloudflare_account_changed_verify_usage_and_restart")
        day, baseline = usage_snapshot()
        bound = estimate(self.model, request)
        row = self.ledger.reserve(day, baseline, self.model, bound["reserved_neurons"])
        self.last_accounting = {**bound, "utc_date": day, "cloudflare_reported_neurons": None, "ledger_id": row}
        url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{self.model}"
        try:
            response = self.transport(url, data=body,
                                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                                      timeout=min(timeout, 30), allow_redirects=False)
        except requests.RequestException as exc:
            return None, type(exc).__name__, None, False
        raw = response.text.replace(token, "[redacted]")
        raw = re.sub(re.escape(account), "[redacted]", raw, flags=re.IGNORECASE)
        if response.status_code != 200:
            return raw, f"cloudflare_http_{response.status_code}", None, False
        try:
            result = self.decode(raw, request["questions"])
        except (ValueError, Unavailable) as exc:
            # Retain a useful Cloudflare error code without exposing provider text.
            try:
                errors = json.loads(raw).get("errors", [])
                codes = "_".join(str(e["code"]) for e in errors if type(e.get("code")) is int)
            except (ValueError, AttributeError, TypeError):
                codes = ""
            reason = f"cloudflare_api_error_{codes}" if codes else str(exc) if isinstance(exc, Unavailable) else "cloudflare_invalid_json"
            return raw, reason, None, False
        usage = result["usage"]
        converted = neurons(self.model, usage["input_tokens"])
        overrun = converted > bound["reserved_neurons"]
        self.ledger.record(row, usage, converted, overrun)
        self.last_accounting["neurons_from_reported_input_tokens"] = converted
        return raw, "cloudflare_reservation_exceeded" if overrun else None, None, False


def extend_after_provider_pause(root, *, now):
    """Do not spend the existing execution budget while waiting for quota refresh."""
    from research.gate1_v3.offline_benchmark.registry import read, write

    budget_path = root / "experimental_budget.json"
    budget = read(budget_path)
    applied = budget.get("latest_provider_pause_at", 0)
    latest = max((read(p)["at_epoch_seconds"] for p in (root / "jev_hybrid/pauses").glob("*.json")), default=0)
    if applied < latest < budget["deadline"] and latest < now:
        budget["deadline"] += now-latest
        budget["latest_provider_pause_at"] = latest
        write(budget_path, budget)
    return budget["deadline"]
