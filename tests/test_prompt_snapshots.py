"""Keep rendered benchmark prompts byte-identical across refactors."""

import importlib
import json
from pathlib import Path

import pytest

_FIXTURE = Path(__file__).with_name("fixtures") / "benchmark_prompts.json"
_BENCHMARKS = ("panda", "mobile_panda", "mobile_dual_arm", "metaworld", "crowdnav", "common")


def render_prompts(benchmark, monkeypatch):
    module = importlib.import_module(
        f"code_generation.self_reflection.benchmark_prompt.{benchmark}_prompt"
    )
    rendered = {}
    for name, value in vars(module).items():
        if name.startswith("_") or not isinstance(value, str):
            continue
        rendered[name] = value
        if "{instruction}" in value:
            rendered[name + ".instruction"] = value.format(instruction="Complete the task.")
        if "{inference_results}" in value:
            rendered[name + ".feedback"] = value.format(inference_results="Episode score: 0.5")
    if benchmark == "crowdnav":
        monkeypatch.delenv("CARD_HUMAN_NUM", raising=False)
        for gst in ("0", "1"):
            monkeypatch.setenv("CARD_GST", gst)
            rendered[f"system.gst={gst}"] = module.build_crowdnav_system_prompt("circle-crossing-v0")
        rendered["system.sac_h10"] = module.build_crowdnav_system_prompt("circle-crossing-v0", sac_h10=True)
    return rendered


@pytest.mark.parametrize("benchmark", _BENCHMARKS)
def test_benchmark_prompt_snapshot(benchmark, monkeypatch):
    if benchmark == "crowdnav":
        pytest.importorskip("gym")
        pytest.importorskip("stable_baselines3")
    expected = json.loads(_FIXTURE.read_text(encoding="utf-8"))[benchmark]
    actual = render_prompts(benchmark, monkeypatch)
    assert {key: value.encode("utf-8") for key, value in actual.items()} == {
        key: value.encode("utf-8") for key, value in expected.items()
    }
