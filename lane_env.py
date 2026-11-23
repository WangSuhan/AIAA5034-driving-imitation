"""Single-lane MetaDrive benchmark. Steering is learned; speed uses a shared controller."""
import logging

import gymnasium as gym
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from y_fork import YForkDistribution


def wrap_angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


class LaneKeepingEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, horizon=400, map_seeds=range(100), render=False, expert_training=False, teacher=None):
        self.horizon = int(horizon)
        self.expert_training = expert_training
        self.teacher = teacher
        self.map_seeds = list(map_seeds)
        self.sim = MetaDriveEnv(dict(
            use_render=False, image_observation=False, block_dist_config=YForkDistribution,
            map_config=dict(type="block_sequence", config="Q", lane_num=1, lane_width=4.0),
            traffic_density=0.0, accident_prob=0.0,
            start_seed=0, num_scenarios=10000, random_spawn_lane_index=False,
            agent_configs=dict(default_agent=dict(spawn_lane_index=(">>", ">>>", 0))),
            horizon=self.horizon + 1, log_level=logging.ERROR,
            on_continuous_line_done=False,
            vehicle_config=dict(spawn_longitude=8.0, lidar=dict(num_lasers=0),
                                side_detector=dict(num_lasers=0),
                                lane_line_detector=dict(num_lasers=0)),
        ))
        # lat/2, heading/pi, speed/10, previous steer, preview heading changes
        # at 5/10/20/40 m, lat change/2, heading change/pi, absorbing flag.
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), np.float32)
        self.render_mode = "rgb_array" if render else None
        self.expert_queries = 0
        self.total_env_steps = 0
        self.oracle = None

    def lane_state(self):
        v = self.sim.vehicle
        lane = v.navigation.current_ref_lanes[0]
        longitudinal, lateral = lane.local_coordinates(v.position)
        heading = wrap_angle(lane.heading_theta_at(longitudinal) - v.heading_theta)
        return lane, longitudinal, float(lateral), float(heading)

    def observe(self):
        lane, longitudinal, lateral, heading = self.lane_state()
        v = self.sim.vehicle
        preview = []
        for distance in (5., 10., 20., 40.):
            target_lane, s = lane, longitudinal + distance
            if s > lane.length and v.navigation.next_ref_lanes:
                target_lane, s = v.navigation.next_ref_lanes[0], s - lane.length
            preview.append(wrap_angle(target_lane.heading_theta_at(s) - v.heading_theta) / np.pi)
        obs = np.array([lateral / 2, heading / np.pi, v.speed / 10,
                        self.last_action, *preview,
                        (lateral - self.previous_lateral) / 2,
                        wrap_angle(heading - self.previous_heading) / np.pi,
                        float(self.goal_branch * 2 - 1), float(self.absorbed)], dtype=np.float32)
        self.previous_lateral, self.previous_heading = lateral, heading
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        map_seed = int(options.get("map_seed", self.np_random.choice(self.map_seeds)))
        self.sim.reset(seed=map_seed)
        self.steps, self.absorbed, self.failed, self.arrived = 0, False, False, False
        self.failure_step = None
        self.last_action = 0.
        v = self.sim.vehicle
        self.goal_branch = int(options.get("branch", map_seed % 2))
        destination = self.sim.current_map.blocks[-1].get_socket(self.goal_branch).positive_road.end_node
        v.navigation.set_route(v.lane_index, destination)
        lane = v.navigation.current_ref_lanes[0]
        self.spawn_s = max(8., lane.length - 18.)
        offset_range, heading_range = (1.0, 0.12) if self.expert_training else (0.10, 0.015)
        offset = float(options.get("offset", self.np_random.uniform(-offset_range, offset_range)))
        heading = float(options.get("heading", self.np_random.uniform(-heading_range, heading_range)))
        v.set_position(lane.position(self.spawn_s, offset))
        v.set_heading_theta(lane.heading_theta_at(self.spawn_s) + heading)
        v.set_velocity(v.heading, value=8.0)
        self.previous_lateral = offset
        self.previous_heading = -heading
        if self.oracle is not None:
            self.oracle.destroy()
        self.oracle = IDMPolicy(v, random_seed=map_seed)
        self.oracle.enable_lane_change = False
        self.map_seed = map_seed
        obs = self.observe()
        self.last_obs = obs.copy()
        self.last_info = self.make_info()
        return obs, self.last_info.copy()

    def expert_action(self):
        if self.absorbed:
            return np.zeros(1, np.float32)
        self.expert_queries += 1
        if self.teacher is not None:
            return np.asarray(self.teacher.predict(self.last_obs, deterministic=True)[0], dtype=np.float32)
        # MetaDrive's native IDM/PID expert; no learned policy or test data involved.
        return np.array([np.clip(self.oracle.act()[0], -1., 1.)], np.float32)

    def make_info(self):
        _, _, lat, heading = self.lane_state()
        v = self.sim.vehicle
        actual_branch = None
        if v.lane_index and str(v.lane_index[0]).startswith("1Q"):
            actual_branch = int(str(v.lane_index[0]).split("_")[0][2:])
        elif v.lane_index and str(v.lane_index[1]).startswith("1Q"):
            actual_branch = int(str(v.lane_index[1]).split("_")[0][2:])
        return dict(lateral_m=lat, heading_rad=heading, speed_mps=float(self.sim.vehicle.speed),
                    x=float(v.position[0]), y=float(v.position[1]),
                    failed=self.failed, arrived=self.arrived, active=not self.absorbed,
                    goal_branch=self.goal_branch, actual_branch=actual_branch,
                    wrong_branch=actual_branch is not None and actual_branch != self.goal_branch,
                    failure_step=self.failure_step, map_seed=self.map_seed,
                    route_completion=float(getattr(self.sim.vehicle.navigation, "route_completion", 0.)))

    def step(self, action):
        self.total_env_steps += 1
        self.steps += 1
        reward = 0.0
        if not self.absorbed:
            steering = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
            previous_action = self.last_action
            throttle = float(np.clip((8.0 - self.sim.vehicle.speed) * 0.5, -1, 1))
            _, _, terminated, truncated, raw_info = self.sim.step([steering, throttle])
            self.last_action = steering
            _, _, lat, _ = self.lane_state()
            self.failed = bool(abs(lat) > 1.6 or raw_info.get("out_of_road") or raw_info.get("crash"))
            self.arrived = bool(raw_info.get("arrive_dest", False))
            if self.failed:
                self.failure_step = self.steps
            self.absorbed = bool(self.failed or self.arrived or terminated or truncated)
            self.last_obs = self.observe()
            self.last_info = self.make_info()
            if self.expert_training:
                info = self.last_info
                reward = (info["speed_mps"] * np.cos(info["heading_rad"]) * .1
                          - 2.0 * info["lateral_m"] ** 2 - 0.5 * info["heading_rad"] ** 2
                          - 0.01 * steering ** 2 - 0.02 * (steering - previous_action) ** 2
                          + 10. * float(self.arrived) - 10. * float(self.failed))
        # Fixed horizon for every method; stopped states remain absorbing.
        # GAIL reward net explicitly excludes `done` to prevent termination shortcuts.
        obs = self.last_obs.copy()
        obs[-1] = float(self.absorbed)
        info = self.last_info.copy()
        return obs, float(reward), bool(self.expert_training and self.absorbed), self.steps >= self.horizon, info

    def render(self):
        return self.sim.render(mode="topdown", screen_size=(640, 640),
                               film_size=(1200, 1200), scaling=4., window=False, center_on_map=True)

    def map_geometry(self):
        paths = []
        for start, roads in self.sim.current_map.road_network.graph.items():
            for end, lanes in roads.items():
                if start.startswith("-") or end.startswith("-"):
                    continue
                for lane in lanes:
                    paths.append([lane.position(s, 0).tolist() for s in np.linspace(0, lane.length, 120)])
        return paths

    def close(self):
        if self.oracle is not None:
            self.oracle.destroy()
            self.oracle = None
        self.sim.close()
