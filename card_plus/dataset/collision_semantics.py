"""Versioned diagnostics for the CrowdNav transition contract."""

COLLISION_SEMANTICS_VERSION = "crowdnav-pre-integration-v1"


def collision_metadata(step, previous_clearance):
    """Describe the recorded transition without relabeling it.

    The simulator evaluates strict overlap on its pre-integration state.
    A post-step overlap at a branch boundary must remain visible even if
    the next simulator transition (which could emit Collision) is absent.
    """
    return {
        "collision_semantics_version": COLLISION_SEMANTICS_VERSION,
        "sim_collision": bool(step.collided),
        "geometric_overlap": bool(step.min_separation < 0.0),
        "pre_step_geometric_overlap": bool(previous_clearance < 0.0),
        "swept_collision": None,
        "event_transition_index": step.t if step.collided else None,
        "termination_transition_index": step.t if step.done else None,
    }
