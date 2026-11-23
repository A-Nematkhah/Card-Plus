import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("start_step", [0, 1])
@pytest.mark.parametrize("response_state", ["missing", "empty", "complete", "interrupted_setup", "relative_resume"])
def test_resume_requires_saved_llm_response(tmp_path, start_step, response_state):
    powershell = shutil.which("pwsh") or shutil.which("powershell")
    if powershell is None:
        pytest.skip("PowerShell is required to test the CrowdNav runner")

    source = Path(__file__).resolve().parents[1] / "code_generation" / "self_reflection"
    scripts = tmp_path / "code_generation" / "self_reflection"
    scripts.mkdir(parents=True)
    runner = scripts / "run_crowdnav_card.ps1"
    shutil.copyfile(source / runner.name, runner)
    shutil.copyfile(source / "crowdnav_cost_report.py", scripts / "crowdnav_cost_report.py")
    card = tmp_path / "card_plus"
    card.mkdir()
    (card / "logging_utils.py").write_text(
        'COST_EVENTS_FILE = "crowdnav_cost_events.jsonl"\n', encoding="utf-8"
    )

    run = tmp_path / "run"
    run.mkdir()
    if response_state != "interrupted_setup":
        code = run / "code_0"
        code.mkdir()
        (code / "specific_0.py").write_text("# saved reward\n", encoding="utf-8")
        (run / "rl_query_code_0.pkl").touch()
    if response_state in {"empty", "complete"}:
        (run / "llm_response_code_0.pkl").write_text(
            "ready" if response_state == "complete" else "", encoding="utf-8"
        )

    (scripts / "query_llm_crowdnav.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "run = Path(sys.argv[-1]).parent\n"
        "assert Path(sys.argv[-1]).is_file()\n"
        "response = run / 'llm_response_code_0.pkl'\n"
        "if not response.exists() or response.read_text() != 'ready':\n"
        "    (run / 'query_ran').touch()\n"
        "    response.write_text('ready')\n",
        encoding="utf-8",
    )
    (scripts / "crowdnav_exp_one_step.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "run = Path(sys.argv[sys.argv.index('--log_path') + 1])\n"
        "if sys.argv[sys.argv.index('--step') + 1] == '0':\n"
        "    (run / 'rl_query_code_0.pkl').touch()\n"
        "    (run / 'setup_ran').touch()\n"
        "elif (run / 'llm_response_code_0.pkl').read_text() == 'ready':\n"
        "    (run / 'training_ran').touch()\n",
        encoding="utf-8",
    )
    run_finalists = response_state == "complete"
    if run_finalists:
        (scripts / "crowdnav_finalists.py").write_text(
            "from pathlib import Path\n"
            "import sys\n"
            "run = Path(sys.argv[sys.argv.index('--log_path') + 1])\n"
            "assert (run / 'training_ran').is_file()\n",
            encoding="utf-8",
        )

    result = subprocess.run(
        [
            powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(runner),
            "-ResumeLogPath", "run" if response_state == "relative_resume" else str(run),
            "-StartStep", str(start_step), "-TrainRounds", "1",
            "-NoDatasetRescore",
            *([] if run_finalists else ["-NoCardPlus", "-NoFinalists"]),
            "-TrainNum", "2", "-EvalNum", "2", "-VecEnv", "subproc",
        ],
        env={**os.environ, "CARD_PYTHON": sys.executable},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    gate_banners = [
        line for line in result.stdout.splitlines() if line.startswith("======== Gate ")
    ]
    assert [line.split()[2] for line in gate_banners] == (
        ["1", "2", "3"] if run_finalists else ["1", "2"]
    ), result.stdout
    assert (run / "training_ran").is_file(), result.stdout + result.stderr
    assert (run / "cost_report.json").is_file()
    assert (run / "query_ran").is_file() == (response_state != "complete")
    assert (run / "setup_ran").is_file() == (response_state == "interrupted_setup")
