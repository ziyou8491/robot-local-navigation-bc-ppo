import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GoalNavEnv(gym.Env):
    """
    Lightweight 2D local obstacle avoidance environment.

    Observation:
        [front_dist, left_dist, right_dist, sin(theta), cos(theta), 
        goal_dist, sin(goal_angle_error), cos(goal_angle_error)]   #dim:5 -> dim:8

    Action:
        0: forward
        1: turn left
        2: turn right
        3: backward
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        world_size=10.0,
        num_obstacles=12,
        max_steps=300,
        sensor_range=2.0,
        robot_radius=0.15,
        obstacle_radius=0.35,
        seed=None,
    ):
        super().__init__()

        self.world_size = world_size
        self.num_obstacles = num_obstacles
        self.max_steps = max_steps
        self.sensor_range = sensor_range
        self.robot_radius = robot_radius
        self.obstacle_radius = obstacle_radius

        self.forward_step = 0.15
        self.backward_step = 0.08
        self.turn_angle = math.radians(20)

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(4)

        self.rng = np.random.default_rng(seed)

        self.pos = None
        self.theta = None
        self.obstacles = None

        # Goal Navigation related variable
        self.goal_pos = None
        self.goal_radius = 0.4
        self.prev_goal_dist = None  #distance of last step, for computing progress reward

        self.step_count = 0
        self.collision_count = 0
        self.trajectory = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.collision_count = 0
        self.obstacles = self._generate_obstacles()

        self.pos = self._sample_free_position()
        self.theta = self.rng.uniform(-math.pi, math.pi)
        # start pos should not be too close to target
        for _ in range(100):
            self.goal_pos = self._sample_free_position()
            if np.linalg.norm(self.goal_pos - self.pos) > 4.0:
                break
        self.prev_goal_dist = np.linalg.norm(self.goal_pos - self.pos)
        self.trajectory = [self.pos.copy()]

        obs = self._get_obs()
        info = {"collision_count": self.collision_count}
        return obs, info

    def step(self, action):
        self.step_count += 1

        old_pos = self.pos.copy()
        reward = 0.0
        terminated = False
        truncated = False

        if action == 0:
            # forward
            self.pos[0] += self.forward_step * math.cos(self.theta)
            self.pos[1] += self.forward_step * math.sin(self.theta)
            #reward += 0.05  #do not encourage move forward anymore
        elif action == 1:
            # turn left
            self.theta += self.turn_angle
            #reward -= 0.01
        elif action == 2:
            # turn right
            self.theta -= self.turn_angle
            #reward -= 0.01
        elif action == 3:
            self.pos[0] -= self.backward_step * math.cos(self.theta)
            self.pos[1] -= self.backward_step * math.sin(self.theta)
            #reward -= 0.05

        self.theta = self._normalize_angle(self.theta)

        # small step penalty: encourage faster reach target
        reward -= 0.01

        collision = self._check_collision()
        if collision:
            self.pos = old_pos
            self.collision_count += 1
            reward -= 5.0

        # Goal progress reward
        new_goal_dist = np.linalg.norm(self.goal_pos - self.pos)
        progress = self.prev_goal_dist - new_goal_dist
        reward += 2.0 * progress
        self.prev_goal_dist = new_goal_dist

        # update observation
        obs = self._get_obs()

        # Near-obstacle penalty
        front, left, right = obs[0], obs[1], obs[2]
        if front < 0.2:
            reward -= 0.3
        if left < 0.15 or right < 0.15:
            reward -= 0.1

        # success condition
        success = new_goal_dist < self.goal_radius
        if success:
            reward += 20.0
            terminated = True
        
        # timeout condition
        if self.step_count >= self.max_steps:
            truncated = True

        # save trajectory
        self.trajectory.append(self.pos.copy())

        info = {
            "collision": collision,
            "collision_count": self.collision_count,
            "step_count": self.step_count,
            "goal_distance": float(new_goal_dist),
            "success": bool(success),
        }

        return obs, float(reward), terminated, truncated, info

    def _generate_obstacles(self):
        obstacles = []
        margin = 1.0

        for _ in range(self.num_obstacles):
            x = self.rng.uniform(margin, self.world_size - margin)
            y = self.rng.uniform(margin, self.world_size - margin)
            obstacles.append(np.array([x, y], dtype=np.float32))

        return np.array(obstacles, dtype=np.float32)

    def _sample_free_position(self):
        for _ in range(1000):
            pos = self.rng.uniform(0.8, self.world_size - 0.8, size=2).astype(np.float32)
            if not self._position_in_collision(pos):
                return pos

        return np.array([0.5, 0.5], dtype=np.float32)

    def _position_in_collision(self, pos):
        if pos[0] < 0 or pos[0] > self.world_size or pos[1] < 0 or pos[1] > self.world_size:
            return True

        for obs in self.obstacles:
            dist = np.linalg.norm(pos - obs)
            if dist < self.robot_radius + self.obstacle_radius:
                return True

        return False

    def _check_collision(self):
        return self._position_in_collision(self.pos)

    def _get_obs(self):
        front = self._ray_distance(self.theta)
        left = self._ray_distance(self.theta + math.pi / 2)
        right = self._ray_distance(self.theta - math.pi / 2)

        #add goal obs
        goal_vec = self.goal_pos - self.pos
        goal_dist = np.linalg.norm(goal_vec)
        goal_angle = math.atan2(goal_vec[1], goal_vec[0])
        angle_error = self._normalize_angle(goal_angle - self.theta)

        obs = np.array(
            [
                front / self.sensor_range,
                left / self.sensor_range,
                right / self.sensor_range,
                math.sin(self.theta),
                math.cos(self.theta),
                goal_dist / self.world_size,
                math.sin(angle_error),
                math.cos(angle_error),
            ],
            dtype=np.float32,
        )

        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _ray_distance(self, angle):
        """
        Approximate ray casting by sampling points along a ray.
        """
        num_samples = 40
        for i in range(1, num_samples + 1):
            d = self.sensor_range * i / num_samples
            p = self.pos + d * np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)

            if p[0] < 0 or p[0] > self.world_size or p[1] < 0 or p[1] > self.world_size:
                return d

            for obs in self.obstacles:
                if np.linalg.norm(p - obs) < self.obstacle_radius + self.robot_radius:
                    return d

        return self.sensor_range

    @staticmethod
    def _normalize_angle(angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi    #[-pi, pi]