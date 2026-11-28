"""Unit tests with synthetic transitions; no real CrowdNav or SB3 execution."""
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from card_plus.dataset.training_transitions import (
    ArchiveError,
    TransitionArchive,
    iter_shards,
    relabel_shards,
)


PROVENANCE = {"reward_sha256": "synthetic", "protocol": "unit-test"}


def archive(path, token=None, shard_rows=3):
    return TransitionArchive(path, run_id="test", provenance=PROVENANCE,
                             obs_dim=116, action_dim=2, shard_rows=shard_rows,
                             resume_token=token)


def row(i):
    ep, step = divmod(i, 5)
    obs = np.full(116, i, dtype=np.float32)
    return dict(training_step=i, episode_id=ep, episode_step=step,
                scenario_id=f"case-{ep}", effective_seed=1000 + ep,
                pre_obs=obs, action=np.array([0.25, 0.5], dtype=np.float32),
                next_obs=obs + 1, simulator_reward=-0.5, sac_reward=1.0,
                terminated=step == 4, truncated=False, sim_collision=step == 4,
                success=False, timeout=False, post_clearance=-0.1 if step >= 3 else 0.2)


def read(root):
    batches = list(iter_shards(root))
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def test_terminal_and_overlap(tmp_path):
    with archive(tmp_path) as w:
        for i in range(6):
            r = row(i)
            if i == 5:
                # A reset observation must not overwrite the previous terminal.
                r['pre_obs'] = np.zeros(116, dtype=np.float32)
            w.append(**r)
    a = read(tmp_path)
    assert a['next_obs'][4, 0] == 5 and a['pre_obs'][5, 0] == 0
    assert a['geometric_overlap'][3] and not a['sim_collision'][3]
    assert a['sim_collision'][4] and a['terminated'][4]
    assert not a['terminated'][-1] and not a['truncated'][-1]
    assert a['episode_id'].tolist() == [0, 0, 0, 0, 0, 1]


def test_resume_and_no_duplicates(tmp_path):
    with archive(tmp_path) as w:
        for i in range(4):
            w.append(**row(i))
        token = w.checkpoint_token()
    with archive(tmp_path, token) as w:
        with pytest.raises(ArchiveError, match='training_step'):
            w.append(**row(3))
        for i in range(4, 10):
            w.append(**row(i))
    assert read(tmp_path)['training_step'].tolist() == list(range(10))
    with pytest.raises(ArchiveError, match='prefix mismatch'):
        archive(tmp_path, token)


def test_corrupt_shard_rejected(tmp_path):
    with archive(tmp_path) as w:
        w.append(**row(0))
        token = w.checkpoint_token()
    with (tmp_path / 'shard-00000000.npz').open('ab') as f:
        f.write(b'corruption')
    with pytest.raises(ArchiveError, match='checksum mismatch'):
        list(iter_shards(tmp_path))
    with pytest.raises(ArchiveError, match='checksum mismatch'):
        archive(tmp_path, token)


def test_incomplete_episode_and_copy(tmp_path):
    with archive(tmp_path) as w:
        r = row(0)
        w.append(**r)
        r['pre_obs'][:] = 999
    a = read(tmp_path)
    assert not a['terminated'][0] and not a['truncated'][0]
    assert a['pre_obs'][0, 0] == 0


def test_bad_inputs(tmp_path):
    with archive(tmp_path) as w:
        for key, value in [('pre_obs', np.zeros(5)), ('sac_reward', float('nan')),
                           ('terminated', 'false'), ('scenario_id', 'x'*129)]:
            r = row(0)
            r[key] = value
            with pytest.raises(ArchiveError):
                w.append(**r)
        w.append(**row(0))
        r = row(1)
        r['pre_obs'] = np.zeros(116)
        with pytest.raises(ArchiveError, match='discontinuity'):
            w.append(**r)


def test_interrupted_flush_keeps_committed_prefix(tmp_path):
    with pytest.raises(RuntimeError):
        with archive(tmp_path) as w:
            for i in range(4):
                w.append(**row(i))
            raise RuntimeError('simulated interruption')
    assert read(tmp_path)['training_step'].tolist() == [0, 1, 2]
    assert json.loads((tmp_path / 'manifest.json').read_text())['rows'] == 3


def test_orphan_not_read_and_replaced_on_resume(tmp_path):
    with archive(tmp_path) as w:
        w.append(**row(0))
        token = w.checkpoint_token()
    (tmp_path / 'shard-00000001.npz').write_bytes(b'orphan')
    assert len(list(iter_shards(tmp_path))) == 1
    with archive(tmp_path, token) as w:
        w.append(**row(1))
    assert read(tmp_path)['training_step'].tolist() == [0, 1]


def test_provenance_mismatch(tmp_path):
    with archive(tmp_path) as w:
        token = w.checkpoint_token()
    with pytest.raises(ArchiveError, match='provenance mismatch'):
        TransitionArchive(tmp_path, run_id='test', provenance={'other': True},
                          shard_rows=3, resume_token=token)


def test_relabel_contract_with_stub_executor(tmp_path, monkeypatch):
    numeric = types.ModuleType('card_plus.dataset.numeric_reward')
    rescore = types.ModuleType('card_plus.dataset.rescore')
    numeric.compile_numeric_reward = lambda _: lambda p, a, o: (float(o[0]-p[0]), {'dense': 1})
    rescore._scalar_reward = lambda result: float(result[0])
    monkeypatch.setitem(sys.modules, numeric.__name__, numeric)
    monkeypatch.setitem(sys.modules, rescore.__name__, rescore)
    with archive(tmp_path) as w:
        for i in range(7):
            w.append(**row(i))
    scores = np.concatenate(list(relabel_shards(tmp_path, 'test')))
    np.testing.assert_array_equal(scores, read(tmp_path)['sac_reward'])


def synthetic_run(root: Path | None, n=500):
    """Same deterministic synthetic environment with and without recorder."""
    random.seed(123)
    np.random.seed(123)
    independent = np.random.default_rng(123)
    obs = independent.normal(size=116).astype(np.float32)
    digest = []
    w = archive(root, shard_rows=128) if root is not None else None
    for i in range(n):
        ep, step = divmod(i, 5)
        if step == 0 and i:
            obs = independent.normal(size=116).astype(np.float32)
        action = np.random.uniform(-1, 1, size=2).astype(np.float32)
        nxt = obs + np.float32(random.random() + action[0])
        r = row(i)
        r.update(pre_obs=obs, next_obs=nxt, action=action)
        if w is not None:
            w.append(**r)
        digest.append((nxt.copy(), action.copy()))
        obs = nxt
    if w is not None:
        w.close()
    return np.asarray([np.concatenate([o, a]) for o, a in digest]), random.getstate(), np.random.get_state(), independent.bit_generator.state


def test_synthetic_recorder_on_off(tmp_path):
    off, py_off, np_off, ind_off = synthetic_run(None)
    on, py_on, np_on, ind_on = synthetic_run(tmp_path)
    np.testing.assert_array_equal(off, on)
    assert py_off == py_on and ind_off == ind_on
    assert np_off[0] == np_on[0] and np_off[2:] == np_on[2:]
    np.testing.assert_array_equal(np_off[1], np_on[1])
    a = read(tmp_path)
    np.testing.assert_array_equal(a['next_obs'], on[:, :116])
    np.testing.assert_array_equal(a['action'], on[:, 116:])
