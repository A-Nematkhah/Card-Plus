import numpy as np
import pytest

from card_plus.dataset.numeric_reward import compile_numeric_reward
from research.card_plus.dataset.archived_ports import port_archived_reward


def test_port_removes_type_only_syntax_without_changing_reward():
    original = """
import numpy as np
from typing import Dict, Tuple

def compute_dense_reward(self, action, obs) -> Tuple[float, Dict[str, float]]:
    components: Dict[str, float] = {}
    cost = float(np.sum(np.square(action))) + min(obs[0], obs[1], obs[2])
    components["effort"] = -cost
    return -cost, components
"""
    with pytest.raises(ValueError):
        compile_numeric_reward(original)
    ported = compile_numeric_reward(port_archived_reward(original))
    assert ported(None, np.array([2.0, -3.0]), np.zeros(16)) == (-13, {"effort": -13})


def test_port_keeps_executor_restrictions():
    with pytest.raises(ValueError):
        port_archived_reward("def compute_dense_reward(action, obs):\n    return np.load(obs)\n")
