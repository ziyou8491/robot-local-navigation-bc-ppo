def goal_expert_policy(obs):
    """
    obs:
        [
            front_dist, left_dist, right_dist,
            sin(theta), cos(theta),
            goal_dist,
            sin(goal_angle_error), cos(goal_angle_error)
        ]
    """

    front = obs[0]
    left = obs[1]
    right = obs[2]
    sin_err = obs[6]
    cos_err = obs[7]

    # 1. 近距离避障优先
    if front < 0.20:
        if left > right:
            return 1   # turn left
        else:
            return 2   # turn right

    if left < 0.06:
        return 2

    if right < 0.06:
        return 1

    # 2. 没有危险时，朝向目标
    # sin(angle_error) > 0 表示目标在左侧
    if cos_err < 0.95:
        if sin_err > 0:
            return 1
        else:
            return 2

    # 3. 朝向基本正确，前进
    return 0