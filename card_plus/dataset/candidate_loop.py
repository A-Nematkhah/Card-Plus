"""Multi-candidate LLM reward selection via offline dataset gate.

Flow per CARD step (when dataset gate is on):
  1. Seed base prompts (caller).
  2. Fill ``n_candidates`` accepted rewards: rejected ones are discarded and
     rewritten with gate feedback until they pass (or retry budget ends).
  3. Among accepted candidates, keep the one with highest composite score.
  4. Persist only the winner as ``specific_{step}.py``; chat history keeps
     base prompts + winner response (rejects are not kept).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, List, Optional

from card_plus.archive import unified_diff_line_count
from card_plus.dataset.gate import (
    DatasetGateConfig,
    DatasetGateResult,
    run_dataset_gate,
    write_dataset_gate_report,
)
from card_plus.io_utils import json_safe
from card_plus.logging_utils import append_cost_event, print_with_color

# Soft online-learnability guidance (not a hard magnitude ban): gate can still
# pass huge collision terminals, but RL then sees ep_rew≈-700 and learns slowly.
_LEARNABILITY_HINT = (
    "Prefer a progress-dominated dense reward with mild terminals "
    "(collision/success on the same order as a few steps of progress, "
    "e.g. roughly tens not hundreds). Include an explicit success bonus. "
    "Avoid large per-step stall penalties that dominate every non-progress step. "
    "Outcome ranking must still be: success > timeout > collision."
)

_RESPONSE_INSTRUCTION = "Return only one Python reward function in a ```python``` block."
_ALTERNATIVE_PROMPT = (
    "Write a DIFFERENT reward function from any previous candidate. "
    "Use a distinct structure and weighting; do not lightly edit a prior version. "
    + _LEARNABILITY_HINT + " " + _RESPONSE_INSTRUCTION
)


_SUICIDE_RULE = (
    "Hard constraint: the collision terminal penalty must be strictly larger in "
    "magnitude than (episode_horizon * per_step_stall_or_time_penalty), so an "
    "early collision scores worse than waiting out a long no-progress episode."
)

def _reject_rewrite_template(*, suicide: bool) -> str:
    body = (
        "Your previous reward FAILED the offline dataset gate and is discarded.\n"
        "{gate_feedback}\n"
        "Rewrite a NEW reward with a different structure/weighting that ranks "
        "success trajectories above timeout and collision, encourages progress "
        "toward the goal, and does not reward fleeing or clearance farming. "
    )
    body += _LEARNABILITY_HINT + " "
    if suicide:
        body += _SUICIDE_RULE + " "
    return body + _RESPONSE_INSTRUCTION


@dataclass
class CandidateRecord:
    slot: int
    attempt: int
    general_code: str
    specific_code: str
    response: Any
    gate: Optional[DatasetGateResult]
    accepted: bool

    @property
    def composite(self) -> float:
        if self.gate is None:
            return 0.0
        return float(self.gate.composite)


@dataclass
class CandidateSelectionResult:
    winner: CandidateRecord
    accepted: List[CandidateRecord] = field(default_factory=list)
    all_attempts: List[CandidateRecord] = field(default_factory=list)


def learnability_bonus(gate: Optional[DatasetGateResult]) -> float:
    """Soft online-RL preference among gate passers (never rejects).

    Huge |mean_collided| / return_std pass the offline gate by separating
    outcomes, but poison SAC/PPO early learning. This bonus is small so a
    clearly better composite still wins; it mainly breaks near-ties toward
    progress-scale rewards with a positive success mean.
    """
    if gate is None:
        return 0.0
    m = gate.metrics or {}
    mean_s = float(m.get("mean_success", 0.0) or 0.0)
    mean_c = abs(float(m.get("mean_collided", 0.0) or 0.0))
    mean_t = abs(float(m.get("mean_timeout", 0.0) or 0.0))
    ret_std = abs(float(m.get("return_std", 0.0) or 0.0))
    bonus = 0.0
    if mean_s > 0.0:
        bonus += 0.04
    # log soft penalties: -20 → mild, -500/-1000 → several points of composite
    bonus -= 0.035 * math.log10(1.0 + mean_c / 25.0)
    bonus -= 0.020 * math.log10(1.0 + mean_t / 40.0)
    bonus -= 0.020 * math.log10(1.0 + ret_std / 40.0)
    return float(bonus)


def selection_score(rec: CandidateRecord) -> float:
    return float(rec.composite) + learnability_bonus(rec.gate)


def pick_best_accepted(accepted: List[CandidateRecord]) -> CandidateRecord:
    if not accepted:
        raise ValueError("pick_best_accepted requires at least one accepted candidate")
    return max(
        accepted,
        key=lambda r: (selection_score(r), -r.slot, -r.attempt),
    )


def select_best_reward_candidates(
    code_generator: Any,
    *,
    map_dict: dict,
    step: int,
    gate_cfg: DatasetGateConfig,
    n_candidates: int = 5,
    max_retries_per_slot: int = 5,
    run_dir: Optional[str] = None,
    persist_winner: Optional[Callable[[str, str], None]] = None,
    use_learnability: bool = True,
    experimental: Any = None,
) -> CandidateSelectionResult:
    """Generate until ``n_candidates`` pass the gate, then pick max composite."""
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
    if max_retries_per_slot < 1:
        raise ValueError(f"max_retries_per_slot must be >= 1, got {max_retries_per_slot}")
    if not gate_cfg.enabled:
        raise ValueError("select_best_reward_candidates requires an enabled dataset gate")

    base_history = list(code_generator.message_history)
    accepted: List[CandidateRecord] = []
    all_attempts: List[CandidateRecord] = []
    retries_by_slot: List[int] = []
    budget = int(n_candidates * max_retries_per_slot)
    mode = str(gate_cfg.dataset_mode).lower()
    llm_calls = 0
    slot = 0

    print_with_color(
        f"LLM candidates: target={n_candidates} retries/slot={max_retries_per_slot} "
        f"budget={budget}",
        "BLUE",
    )

    rewrite_tmpl = (_reject_rewrite_template(suicide=gate_cfg.dataset_suicide_probe) if experimental is None else
                    "The previous candidate was ineligible.\n{gate_feedback}\n"
                    "Correct the confirmed defects in a new reward. Warnings describe limited offline evidence. "
                    + _RESPONSE_INSTRUCTION)

    while len(accepted) < n_candidates and llm_calls < budget:
        code_generator.message_history = list(base_history)
        if slot > 0:
            code_generator.append_human(_ALTERNATIVE_PROMPT if experimental is None else
                                        "Propose a distinct reward design. " + _RESPONSE_INSTRUCTION)

        slot_ok = False
        for attempt in range(max_retries_per_slot):
            if llm_calls >= budget:
                break
            llm_calls += 1
            try:
                response, general_code, specific_code = code_generator.propose_reward(
                    map_dict, step, generate_type=f"candidate_s{slot}_a{attempt}", max_tries=1,
                )
            except RuntimeError as exc:
                if experimental is not None:
                    experimental.log_attempt(slot, attempt, error=str(exc), messages=code_generator.message_history)
                print_with_color(
                    f"  candidate slot={slot} try={attempt}: codegen failed: {exc}",
                    "YELLOW",
                )
                code_generator.append_human(rewrite_tmpl.format(gate_feedback=str(exc)))
                continue
            suffix = f"cand{slot}_try{attempt}"
            if experimental is not None:
                specific_code = specific_code.replace("\r\n", "\n")
                experimental.log_attempt(slot, attempt, general=general_code, source=specific_code,
                                         response=response, messages=code_generator.message_history)
            gate = experimental.inspect(specific_code, slot, attempt) if experimental is not None else run_dataset_gate(
                gate_cfg,
                reward_code=specific_code,
                run_dir=run_dir,
                step=step,
                report_suffix=suffix,
            )
            keep = bool(gate is not None and gate.keep)
            reject_reason = None

            # Phase-5: reject oversized diffs vs best on disk (when enabled).
            if experimental is None and keep and gate_cfg.dataset_max_diff_gate and run_dir:
                best_path = Path(run_dir) / "card_plus_best" / "specific.py"
                max_lines = int(gate_cfg.max_diff_lines or 60)
                if best_path.is_file():
                    best_code = best_path.read_text(encoding="utf-8")
                    n_diff = unified_diff_line_count(best_code, specific_code)
                    if n_diff > max_lines:
                        keep = False
                        reject_reason = f"Diff vs best is {n_diff} lines > {max_lines}; make a smaller edit."
                        print_with_color(
                            f"  candidate slot={slot} try={attempt}: "
                            f"diff_gate reject lines={n_diff}>{max_lines}",
                            "YELLOW",
                        )

            rec = CandidateRecord(
                slot=slot,
                attempt=attempt,
                general_code=general_code,
                specific_code=specific_code,
                response=response,
                gate=gate,
                accepted=keep,
            )
            all_attempts.append(rec)
            print_with_color(
                f"  candidate slot={slot} try={attempt}: "
                f"keep={keep} composite={rec.composite:.4f}",
                "GREEN" if keep else "YELLOW",
            )

            if keep:
                accepted.append(rec)
                slot_ok = True
                break

            # Reject: keep branch only for rewrite; discarded from final history later.
            code_generator.message_history.append(response)
            feedback = reject_reason or (
                gate.feedback_text() if gate is not None else "gate returned None"
            )
            code_generator.append_human(
                rewrite_tmpl.format(gate_feedback=feedback)
            )

        retries_by_slot.append(attempt)
        if not slot_ok:
            # warn mode: after retries, soft-accept the best attempt of this slot.
            if experimental is None and mode == "warn":
                slot_attempts = [
                    r for r in all_attempts if r.slot == slot and r.gate is not None and r.gate.scored
                ]
                if slot_attempts:
                    best_slot = max(slot_attempts, key=lambda r: r.composite)
                    best_slot.accepted = True
                    accepted.append(best_slot)
                    slot_ok = True
                    print_with_color(
                        f"  slot={slot}: dataset_mode=warn soft-accept "
                        f"try={best_slot.attempt} composite={best_slot.composite:.4f}",
                        "YELLOW",
                    )
            if not slot_ok:
                print_with_color(
                    f"  slot={slot} exhausted retries without a passing reward",
                    "YELLOW",
                )
        slot += 1

    if not accepted:
        if experimental is not None:
            experimental.finish(None, accepted, n_candidates, llm_calls)
        scored = [r for r in all_attempts if r.gate is not None and r.gate.scored]
        detail = (
            f"best_fail_composite={max(r.composite for r in scored):.4f}"
            if scored else "no candidate could be scored"
        )
        raise RuntimeError(
            f"No reward candidate passed the dataset gate after {llm_calls} LLM calls "
            f"({detail})."
        )

    if len(accepted) < n_candidates:
        print_with_color(
            f"Only {len(accepted)}/{n_candidates} candidates passed within budget; "
            f"selecting best among passers",
            "YELLOW",
        )

    winner = (
        experimental.choose(accepted) if experimental is not None
        else pick_best_accepted(accepted) if use_learnability
        else max(accepted, key=lambda r: (r.composite, -r.slot, -r.attempt))
    )
    if experimental is not None:
        experimental.finish(winner, accepted, n_candidates, llm_calls)
    selection = experimental.settings["selection"] if experimental is not None else (
        "composite+learnability" if use_learnability else "composite"
    )
    win_learn = learnability_bonus(winner.gate)
    print_with_color(
        f"Selected among passers by {selection}: "
        f"composite={winner.composite:.4f} learnability={win_learn:+.4f} "
        f"score={(selection_score(winner) if use_learnability else winner.composite):.4f}",
        "BLUE",
    )
    code_generator.message_history = list(base_history) + [winner.response]
    if persist_winner is None:
        code_generator.save_code(winner.general_code, winner.specific_code, step)
    else:
        persist_winner(winner.general_code, winner.specific_code)

    # Persist every accepted candidate for comparison and reproducibility.
    if run_dir is not None:
        cand_root = Path(run_dir) / f"code_{step}" / "candidates"
        cand_root.mkdir(parents=True, exist_ok=True)
        for r in accepted:
            slot_dir = cand_root / f"cand_{r.slot}"
            slot_dir.mkdir(parents=True, exist_ok=True)
            # Path.write_text(..., newline=) needs Python 3.10+; card env is 3.8.
            with (slot_dir / "specific.py").open("w", encoding="utf-8", newline="\n") as f:
                f.write(r.specific_code)
            with (slot_dir / "general.py").open("w", encoding="utf-8", newline="\n") as f:
                f.write(r.general_code)
            meta = {
                "slot": r.slot,
                "attempt": r.attempt,
                "composite": r.composite,
                "metrics": r.gate.metrics if r.gate else {},
            }
            (slot_dir / "meta.json").write_text(
                json.dumps(json_safe(meta), indent=2), encoding="utf-8"
            )

    if run_dir is not None:
        if winner.gate is not None and experimental is None:
            write_dataset_gate_report(winner.gate, run_dir, step)
        out = Path(run_dir) / f"llm_candidates_{step}.json"
        median_retries = float(median(retries_by_slot))
        payload = {
            "step": step,
            "n_candidates_target": n_candidates,
            "n_accepted": len(accepted),
            "llm_calls": llm_calls,
            "llm_calls_per_accepted": (
                float(llm_calls) / float(len(accepted)) if accepted else None
            ),
            "median_retries": median_retries,
            "gate_pass_rate": (
                float(sum(1 for r in all_attempts if r.accepted)) / float(len(all_attempts))
                if all_attempts
                else None
            ),
            "winner": {
                "slot": winner.slot,
                "attempt": winner.attempt,
                "composite": winner.composite,
                "metrics": winner.gate.metrics if winner.gate else {},
                "selection": selection,
            },
            "accepted": [
                {
                    "slot": r.slot,
                    "attempt": r.attempt,
                    "composite": r.composite,
                    "metrics": r.gate.metrics if r.gate else {},
                    "code_dir": str(Path(run_dir) / f"code_{step}" / "candidates" / f"cand_{r.slot}"),
                }
                for r in accepted
            ],
            "all_attempts": [
                {
                    "slot": r.slot,
                    "attempt": r.attempt,
                    "accepted": r.accepted,
                    "composite": r.composite,
                    "reasons": list(r.gate.reasons) if r.gate else [],
                }
                for r in all_attempts
            ],
        }
        out.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")
        print_with_color(f"Wrote candidate summary to {out}", "GREEN")
        append_cost_event(
            run_dir,
            stage="llm_candidates",
            iteration=step,
            llm_calls=llm_calls,
            extra={
                "n_accepted": len(accepted),
                "n_attempts": len(all_attempts),
                "llm_calls_per_accepted": payload["llm_calls_per_accepted"],
                "median_retries": median_retries,
                "gate_pass_rate": payload["gate_pass_rate"],
                "winner_composite": winner.composite,
            },
        )

    print_with_color(
        f"Selected winner slot={winner.slot} try={winner.attempt} "
        f"composite={winner.composite:.4f} "
        f"(accepted={len(accepted)}/{n_candidates})",
        "GREEN",
    )
    return CandidateSelectionResult(
        winner=winner, accepted=accepted, all_attempts=all_attempts
    )
