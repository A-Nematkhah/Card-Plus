"""Read and write the existing CrowdNav run artifacts."""

import ast
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from card_plus.loop_control import write_run_pickle
from code_generation.self_reflection.utils import sanitize_trajectories

LLM_RESPONSE = "llm_response_code"
RL_QUERY = "rl_query_code"
CHECKPOINT = "checkpoint"

ARTIFACT_READ_ERRORS = (OSError, EOFError, pickle.UnpicklingError, ValueError)


def read_llm_response(path: Path) -> dict:
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, dict) or not all(
        isinstance(payload.get(key), list)
        for key in ("message_history", "trajectories_for_check_list")
    ):
        raise ValueError("missing or invalid response fields")
    if "general_code" in payload or "specific_code" in payload:
        if not all(isinstance(payload.get(key), str) and payload[key].strip()
                   for key in ("general_code", "specific_code")):
            raise ValueError("incomplete reward source in response")
        validate_reward_source(payload["specific_code"])
    return payload


def validate_reward_source(source: str) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError("incomplete or invalid reward source") from exc
    if not any(isinstance(node, ast.FunctionDef) and node.name == "compute_dense_reward"
               and any(isinstance(item, ast.Return) for item in ast.walk(node))
               for node in tree.body):
        raise ValueError("missing complete compute_dense_reward function")


def read_reward_source(path: Path, response: dict, *, allow_rollback: bool = False) -> str:
    source = path.read_text(encoding="utf-8")
    validate_reward_source(source)
    expected = response.get("specific_code")
    if expected is None or source == expected:
        return source
    backup = path.with_name(path.stem + ".failed.py")
    if allow_rollback and backup.is_file() and backup.read_text(encoding="utf-8") == expected:
        return expected
    raise ValueError(f"Reward file does not match the saved LLM response: {path}")


def repair_reward_files(run_dir: Path, step: int, response: dict) -> None:
    code_dir = run_dir / f"code_{step}"
    specific = code_dir / f"specific_{step}.py"
    if "specific_code" not in response:
        read_reward_source(specific, response)
        return
    code_dir.mkdir(parents=True, exist_ok=True)
    try:
        read_reward_source(
            specific, response, allow_rollback=(run_dir / f"{CHECKPOINT}_{step + 1}.pkl").is_file()
        )
    except (OSError, ValueError):
        specific.write_text(response["specific_code"], encoding="utf-8")
    general = code_dir / f"general_{step}.py"
    try:
        current = general.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        current = None
    if current != response["general_code"]:
        general.write_text(response["general_code"], encoding="utf-8")


@dataclass
class StepCheckpoint:
    return_check_info: list
    train_info: list
    tpe_v2_result: Optional[Any]
    rl_ran: bool
    dataset_gate_rejected: bool

    @classmethod
    def load(cls, path: Path, *, dataset_gate_enabled: bool):
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, dict) or any(
            not isinstance(payload.get(key), (list, tuple)) or len(payload[key]) != length
            for key, length in (("train_info", 3), ("return_check_info", 5))
        ):
            raise ValueError("incomplete step checkpoint")
        learning_result, check_trajectories, feedback_trajectories = payload["train_info"]
        rl_ran = payload.get("rl_ran", learning_result is not None)
        return cls(
            payload["return_check_info"],
            [
                learning_result,
                sanitize_trajectories(check_trajectories),
                sanitize_trajectories(feedback_trajectories),
            ],
            payload.get("tpe_v2_result"),
            rl_ran,
            payload.get("dataset_gate_rejected", dataset_gate_enabled and not rl_ran),
        )

    def save(self, path: Path):
        # Keep the historical dictionary and positional list format on disk.
        write_run_pickle(path, {
            "return_check_info": self.return_check_info,
            "train_info": self.train_info,
            "tpe_v2_result": self.tpe_v2_result,
            "rl_ran": self.rl_ran,
            "dataset_gate_rejected": self.dataset_gate_rejected,
        })


def load_llm_response(args, llm_response_file_name):
    llm_ans_file = os.path.join(args.log_path, llm_response_file_name)
    try:
        return read_llm_response(Path(llm_ans_file))
    except ARTIFACT_READ_ERRORS as exc:
        raise SystemExit(f"Cannot read LLM response {llm_ans_file}: {exc}") from exc
