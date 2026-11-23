import csv
from collections import Counter
from pathlib import Path

import numpy as np
from card_plus.dataset.schema import load_episode
from card_plus.dataset.rescore import load_reward_fn_from_path, score_episode

root = Path(__file__).resolve().parent
panel = root.parent / "gate1_panel_v2"
reward = load_reward_fn_from_path(root / "specific.py")
outcomes = Counter()
with (root / "comparison.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["case", "kind", "truth", "baseline", "predictive"])
    with (panel / "scoring/raw_test.csv").open() as raw:
        for row in csv.DictReader(raw):
            if row["name"] != "cand_0":
                continue
            case, kind = row["case"], row["kind"]
            t, n = int(row["t"]), int(row["common_nonterminal"])
            scores = []
            for suffix in ("normal", kind):
                episode = load_episode(panel / "panel" / f"{case}-{suffix}.npz")
                scores.append(score_episode(episode, reward)[t:t+n] @ (0.99 ** np.arange(n)))
            delta = scores[0] - scores[1]
            predicted = 0 if abs(delta) <= 1e-8 else int(np.sign(delta))
            truth, baseline = int(row["truth"]), int(row["prediction"])
            writer.writerow([case, kind, truth, baseline, predicted])
            for name, vote in [("baseline", baseline), ("predictive", predicted)]:
                outcomes[name, truth, "correct"] += (1 + vote * truth) / 2
                outcomes[name, truth, "n"] += 1
for key, count in sorted(outcomes.items()):
    print(*key, count)
