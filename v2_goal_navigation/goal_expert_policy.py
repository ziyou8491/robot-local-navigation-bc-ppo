class GoalExpertPolicy:
    def __init__(self):
        self.mode = "go_to_goal"
        self.avoid_dir = 1
        self.avoid_steps = 0

    def reset(self):
        self.mode = "go_to_goal"
        self.avoid_dir = 1
        self.avoid_steps = 0

    def act(self, obs):
        front = obs[0]
        left = obs[1]
        right = obs[2]
        sin_err = obs[6]
        cos_err = obs[7]

        # 进入绕障：固定选择空间更大的一边
        if self.mode == "go_to_goal":
            if front < 0.35:
                self.mode = "avoid"
                self.avoid_dir = 1 if left > right else 2
                self.avoid_steps = 0

        # 绕障模式：不要立刻追目标，先执行一段稳定绕行动作
        if self.mode == "avoid":
            self.avoid_steps += 1

            # 前方很近：继续转
            if front < 0.30:
                return self.avoid_dir

            # 已经转开后，先往前走几步绕出去
            if self.avoid_steps < 12:
                return 0

            # 走了一段后，再允许重新朝目标
            if front > 0.45 and cos_err > 0.60:
                self.mode = "go_to_goal"
            else:
                return 0

        # 普通目标跟踪
        if cos_err < 0.90:
            return 1 if sin_err > 0 else 2

        return 0


_default_expert = GoalExpertPolicy()

def goal_expert_policy(obs):
    return _default_expert.act(obs)