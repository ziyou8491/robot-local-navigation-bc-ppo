import numpy as np


def expert_policy(obs):
    """
    Rule-based local obstacle avoidance expert.

    obs:
        [front_dist, left_dist, right_dist, sin(theta), cos(theta)]
        distances are normalized to [0, 1]

    returns:
        0: forward
        1: turn left
        2: turn right
        3: backward
    """
    front = obs[0]
    left = obs[1]
    right = obs[2]

    # Very close obstacle ahead: escape
    if front < 0.18:
        if left > right:
            return 1
        else:
            return 2

    # Obstacle moderately close ahead: turn to the more open side
    if front < 0.35:
        if left > right:
            return 1
        else:
            return 2

    # If side is too close, steer away
    if left < 0.15:
        return 2
    if right < 0.15:
        return 1

    # Otherwise move forward
    return 0