"""Shared flat CrowdNav observation for simulator and offline probe states."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

SENSOR_RANGE = 5.0
# EvoNav / CrowdNav++ evaluate H ∈ {5,10,15,20}; pad to max so obs width is fixed.
MAX_HUMANS_PAD = 20
OBS_DIM = 16 + 5 * MAX_HUMANS_PAD


def _human_in_robot_fov(
    robot,
    human,
    *,
    sensor_range: float = SENSOR_RANGE,
    fov_rad: Optional[float] = None,
) -> bool:
    """Match CrowdNav ``detect_visible(robot, human, robot1=True)`` (FOV × sensor range)."""
    dx = float(human.px) - float(robot.px)
    dy = float(human.py) - float(robot.py)
    center_dist = math.hypot(dx, dy)
    clearance = center_dist - float(getattr(human, "radius", 0.0)) - float(getattr(robot, "radius", 0.0))
    if clearance > float(sensor_range):
        return False
    if fov_rad is None:
        # CrowdNav config: FOV is a multiplier of π; default 2 → full 2π.
        fov_mult = float(getattr(robot, "FOV", 2.0))
        fov_rad = math.pi * fov_mult
    if fov_rad >= (2.0 * math.pi) - 1e-9:
        return True
    if center_dist < 1e-8:
        return True
    heading = math.atan2(float(robot.vy), float(robot.vx))
    bearing = math.atan2(dy, dx)
    offset = abs((bearing - heading + math.pi) % (2.0 * math.pi) - math.pi)
    return offset <= (fov_rad / 2.0)


def _detected_human_num(sim) -> float:
    """Count humans visible in the robot FOV / sensor range (CrowdNav++ semantics)."""
    get_fov = getattr(sim, "get_num_human_in_fov", None)
    if callable(get_fov):
        try:
            _visible, num_visibles, _masks = get_fov()
            return float(num_visibles)
        except Exception:  # noqa: BLE001
            pass
    robot = sim.robot
    sensor_range = float(getattr(robot, "sensor_range", SENSOR_RANGE))
    fov_rad = getattr(sim, "robot_fov", None)
    if fov_rad is None:
        fov_rad = math.pi * float(getattr(robot, "FOV", 2.0))
    else:
        fov_rad = float(fov_rad)
    humans = getattr(sim, "humans", None) or []
    return float(
        sum(
            1
            for human in humans
            if _human_in_robot_fov(robot, human, sensor_range=sensor_range, fov_rad=fov_rad)
        )
    )


def _human_features(sim) -> Tuple[np.ndarray, float, float, float, float, np.ndarray, np.ndarray]:
    """Return padded human block + nearest/second/third distances and nearest rel pos/vel."""
    robot = sim.robot
    rpx, rpy = float(robot.px), float(robot.py)
    rvx, rvy = float(robot.vx), float(robot.vy)
    rr = float(robot.radius)
    rows = []
    for human in sim.humans:
        dx = float(human.px) - rpx
        dy = float(human.py) - rpy
        dist = math.hypot(dx, dy) - float(human.radius) - rr
        rows.append((dist, dx, dy, float(human.vx) - rvx, float(human.vy) - rvy, float(human.radius)))
    rows.sort(key=lambda item: item[0])

    pad = np.zeros((MAX_HUMANS_PAD, 5), dtype=np.float32)
    for i, (dist, dx, dy, dvx, dvy, radius) in enumerate(rows[:MAX_HUMANS_PAD]):
        pad[i, 0] = dx
        pad[i, 1] = dy
        pad[i, 2] = dvx
        pad[i, 3] = dvy
        pad[i, 4] = radius

    def dist_at(idx: int) -> float:
        return float(rows[idx][0]) if idx < len(rows) else 15.0

    if rows:
        nearest_rel = np.array([rows[0][1], rows[0][2]], dtype=np.float32)
        nearest_rel_v = np.array([rows[0][3], rows[0][4]], dtype=np.float32)
        min_sep = float(rows[0][0])
    else:
        nearest_rel = np.zeros(2, dtype=np.float32)
        nearest_rel_v = np.zeros(2, dtype=np.float32)
        min_sep = 15.0

    return pad, min_sep, dist_at(0), dist_at(1), dist_at(2), nearest_rel, nearest_rel_v


def flatten_observation(sim) -> np.ndarray:
    robot = sim.robot
    pad, min_sep, d0, d1, d2, nearest_rel, nearest_rel_v = _human_features(sim)
    out = np.empty(OBS_DIM, dtype=np.float32)
    out[0] = float(robot.px)
    out[1] = float(robot.py)
    out[2] = float(robot.vx)
    out[3] = float(robot.vy)
    out[4] = float(robot.gx)
    out[5] = float(robot.gy)
    out[6] = float(robot.radius)
    out[7] = min_sep
    out[8] = d0
    out[9] = nearest_rel[0]
    out[10] = nearest_rel[1]
    out[11] = nearest_rel_v[0]
    out[12] = nearest_rel_v[1]
    out[13] = d1
    out[14] = d2
    out[15] = _detected_human_num(sim)
    out[16:] = pad.reshape(-1)
    return out
