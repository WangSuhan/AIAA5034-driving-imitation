"""Goal-conditioned task and genuinely goal-independent two-valid-exit task."""
import gymnasium as gym
import numpy as np
from lane_env import LaneKeepingEnv, wrap_angle


class StudyEnv(gym.Env):
    def __init__(self, task="goal", teacher=None, horizon=400):
        self.task = task
        self.base = LaneKeepingEnv(horizon=horizon, teacher=teacher)
        self.horizon = horizon
        self.action_space = self.base.action_space
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24 if task == "free" else 12,), np.float32)
        self.branches = {}

    @property
    def expert_queries(self):
        return self.base.expert_queries

    @property
    def absorbed(self):
        return self.base.absorbed

    def _geometry(self):
        network = self.base.sim.current_map.road_network.graph
        self.fork_x = float(network[">>"][">>>"][0].position(network[">>"][">>>"][0].length, 0)[0])
        self.branches = {}
        self.lanes = []
        for start, roads in network.items():
            for end, lanes in roads.items():
                if start.startswith("-") or end.startswith("-"):
                    continue
                for lane in lanes:
                    branch = None
                    for node in (start, end):
                        if node.startswith("1Q"):
                            branch = int(node.split("_")[0][2:])
                    phase = "approach" if start in (">", ">>") else "fork_curve" if start == ">>>" else "exit_straight"
                    item = dict(lane=lane, branch=branch, phase=phase)
                    self.lanes.append(item)
                    if branch is not None:
                        self.branches.setdefault(branch, {})[phase] = lane

    def free_observation(self):
        """Contains no target, route checkpoints, target-relative errors, or selected-route previews."""
        v = self.base.sim.vehicle
        yaw = float(v.heading_theta)
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        features = [(v.position[0] - self.fork_x) / 40, v.position[1] / 40,
                    np.sin(yaw), np.cos(yaw), v.speed / 10,
                    float(np.dot(v.velocity, left)) / 10, self.yaw_delta / .1, self.base.last_action]
        for branch in (0, 1):
            curve, straight = self.branches[branch]["fork_curve"], self.branches[branch]["exit_straight"]
            s0 = max(0., curve.local_coordinates(v.position)[0])
            for distance in (0., 10., 20., 40.):
                s = s0 + distance
                point = curve.position(s, 0) if s <= curve.length else straight.position(s - curve.length, 0)
                delta = point - v.position
                features.extend([np.dot(delta, forward) / 40, np.dot(delta, left) / 40])
        return np.asarray(features, np.float32)

    def nearest(self, target=None):
        position = self.base.sim.vehicle.position
        candidates = [item for item in self.lanes if target is None or item["branch"] in (None, target)]
        result = []
        for item in candidates:
            lane = item["lane"]
            s, lat = lane.local_coordinates(position)
            distance = np.linalg.norm(lane.position(float(np.clip(s, 0, lane.length)), 0) - position)
            result.append((float(distance), float(lat), float(s), item))
        return min(result, key=lambda x: x[0])

    def info(self, raw=None):
        v = self.base.sim.vehicle
        distance, lat, s, item = self.nearest(None if self.task == "free" else self.base.goal_branch)
        heading = wrap_angle(item["lane"].heading_theta_at(s) - v.heading_theta)
        return dict(map_seed=self.base.map_seed, goal_branch=self.base.goal_branch,
                    x=float(v.position[0]), y=float(v.position[1]), yaw=float(v.heading_theta),
                    lateral_m=lat, corridor_distance_m=distance, heading_rad=float(heading),
                    speed_mps=float(v.speed), phase=item["phase"], nearest_branch=item["branch"],
                    failed=self.base.failed, arrived=self.base.arrived, active=not self.base.absorbed,
                    branch_switches=self.branch_switches, exit_branch=self.exit_branch,
                    failure_step=self.base.failure_step,
                    route_completion=float(v.navigation.route_completion) if self.task == "goal" else None)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        obs, _ = self.base.reset(seed=seed, options=options)
        self._geometry()
        distance = float(options.get("approach_distance", 18.))
        if distance != 18.:
            v = self.base.sim.vehicle
            lane = v.navigation.current_ref_lanes[0]
            s = lane.length - distance
            offset, heading = float(options.get("offset", 0.)), float(options.get("heading", 0.))
            v.set_position(lane.position(s, offset))
            v.set_heading_theta(lane.heading_theta_at(s) + heading)
            v.set_velocity(v.heading, value=8.)
            self.base.previous_lateral, self.base.previous_heading = offset, -heading
            obs = self.base.observe()
            self.base.last_obs = obs.copy()
            self.base.last_info = self.base.make_info()
        self.last_yaw = float(self.base.sim.vehicle.heading_theta)
        self.yaw_delta = 0.
        self.branch_switches, self.committed_branch, self.exit_branch = 0, None, None
        return (self.free_observation() if self.task == "free" else obs), self.info()

    def expert_action(self):
        return self.base.expert_action()

    def step(self, action):
        v = self.base.sim.vehicle
        if self.task == "goal":
            obs, reward, terminated, truncated, _ = self.base.step(action)
            self.yaw_delta = wrap_angle(v.heading_theta - self.last_yaw)
            self.last_yaw = float(v.heading_theta)
            if self.base.arrived:
                self.exit_branch = self.base.goal_branch
            return obs, reward, terminated, truncated, self.info()
        self.base.steps += 1
        self.base.total_env_steps += 1
        if not self.base.absorbed:
            steer = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
            throttle = float(np.clip((8. - v.speed) * .5, -1, 1))
            _, _, terminated, truncated, native = self.base.sim.step([steer, throttle])
            self.base.last_action = steer
            self.yaw_delta = wrap_angle(v.heading_theta - self.last_yaw)
            self.last_yaw = float(v.heading_theta)
            distance, lat, s, item = self.nearest()
            arrived = None
            for branch in (0, 1):
                final = self.branches[branch]["exit_straight"]
                longitudinal, lateral = final.local_coordinates(v.position)
                if final.length - 5 <= longitudinal <= final.length + 5 and abs(lateral) <= final.width / 2:
                    arrived = branch
            self.base.arrived = arrived is not None
            self.exit_branch = arrived
            self.base.failed = bool(distance > 1.6 or native.get("out_of_road") or native.get("crash") or
                                    (terminated and not self.base.arrived))
            if self.base.failed:
                self.base.failure_step = self.base.steps
            self.base.absorbed = bool(self.base.failed or self.base.arrived or truncated)
            if v.position[0] > self.fork_x + 8 and item["branch"] is not None:
                if self.committed_branch is not None and self.committed_branch != item["branch"]:
                    self.branch_switches += 1
                self.committed_branch = item["branch"]
        return self.free_observation(), 0., False, self.base.steps >= self.horizon, self.info()

    def close(self):
        self.base.close()
