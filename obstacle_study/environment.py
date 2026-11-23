"""Native MetaDrive obstacle benchmark; student observations never expose route side."""
import logging
import gymnasium as gym
import numpy as np
from panda3d.bullet import BulletBoxShape
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.static_object.traffic_object import TrafficObject
from metadrive.engine.physics_node import BaseRigidBodyNode
from metadrive.constants import MetaDriveType


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class ObstacleBox(TrafficObject):
    """A stationary rectangular Bullet collider with matching top-down dimensions."""
    CLASS_NAME = MetaDriveType.TRAFFIC_BARRIER
    HEIGHT = 1.5
    MASS = 1000.

    def __init__(self, position, heading_theta=0., length=5., width=2., random_seed=None, name=None):
        self._length, self._width = float(length), float(width)
        super().__init__(position, heading_theta, random_seed=random_seed, name=name)
        body = BaseRigidBodyNode(self.name, self.CLASS_NAME)
        self.add_body(body)
        # TrafficObject has world-x local heading zero, unlike the vehicle's rotated model frame.
        self.body.addShape(BulletBoxShape((self.LENGTH / 2, self.WIDTH / 2, self.HEIGHT / 2)))
        self.set_static(True)

    @property
    def LENGTH(self):
        return self._length

    @property
    def WIDTH(self):
        return self._width

    @property
    def top_down_length(self):
        return self.LENGTH

    @property
    def top_down_width(self):
        return self.WIDTH

    @property
    def top_down_color(self):
        return (218, 145, 61)


class ObstacleEnv(gym.Env):
    """Continuous steering, common 8m/s speed controller, identical hidden-side starts.

    Student observation (16D): obstacle-relative x/y, sin/cos yaw, forward/lateral
    velocity, yaw increment, previous steering, obstacle length/width, road halfwidth,
    goal-relative x, vehicle length/width, road-relative y, absorbing flag.
    ``side`` is used exclusively for the privileged expert reference and diagnostics.
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, horizon=180, teacher=None, expert_training=False, render=False):
        self.horizon, self.teacher, self.expert_training = int(horizon), teacher, expert_training
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (16,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), np.float32)
        self.sim = MetaDriveEnv(dict(
            use_render=False, image_observation=False, map_config=dict(
                type="block_sequence", config="S", lane_num=1, lane_width=12., exit_length=150.),
            traffic_density=0., accident_prob=0., start_seed=0, num_scenarios=1,
            random_spawn_lane_index=False, agent_configs=dict(default_agent=dict(spawn_lane_index=(">>", ">>>", 0))),
            horizon=self.horizon + 1, log_level=logging.ERROR, on_continuous_line_done=False,
            crash_object_done=False, out_of_road_done=False,
            vehicle_config=dict(spawn_longitude=10., lidar=dict(num_lasers=0),
                side_detector=dict(num_lasers=0), lane_line_detector=dict(num_lasers=0)),
        ))
        self.box = None
        self.render_mode = "rgb_array" if render else None

    def reference(self, x):
        """Privileged smooth bypass, equal and opposite for the paired expert routes."""
        x = np.asarray(x)
        halfspan = 24.
        u = (x - (self.obstacle_x - halfspan)) / (2 * halfspan)
        active = (u > 0) & (u < 1)
        y = np.where(active, self.side * 3.4 * np.sin(np.pi * u) ** 2, 0.)
        slope = np.where(active, self.side * 3.4 * np.pi / (2 * halfspan) * np.sin(2 * np.pi * u), 0.)
        return y, np.arctan(slope)

    def teacher_observation(self, update=False):
        v = self.sim.vehicle
        x, y = v.position
        ref_y, ref_heading = self.reference(x)
        lateral = float(-(y - ref_y) * np.cos(ref_heading))
        heading = float(wrap(ref_heading - v.heading_theta))
        preview = [wrap(self.reference(x + d)[1] - v.heading_theta) / np.pi for d in (5., 10., 20., 40.)]
        obs = np.array([lateral / 2, heading / np.pi, v.speed / 10, self.last_action, *preview,
            (lateral - self.previous_lateral) / 2,
            wrap(heading - self.previous_heading) / np.pi, float(self.side), float(self.absorbed)], np.float32)
        if update:
            self.previous_lateral, self.previous_heading = lateral, heading
        return obs

    def observe(self):
        v = self.sim.vehicle
        x, y = v.position
        yaw = v.heading_theta
        velocity = np.asarray(v.velocity)
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        return np.array([(self.obstacle_x - x) / 40, -y / 8, np.sin(yaw), np.cos(yaw),
            np.dot(velocity, forward) / 10, np.dot(velocity, left) / 10, self.yaw_delta / .1,
            self.last_action, self.obstacle_length / 10, self.obstacle_width / 10,
            self.road_halfwidth / 8, (self.goal_x - x) / 80, v.LENGTH / 5, v.WIDTH / 2,
            y / 8, float(self.absorbed)], np.float32)

    def geometry(self):
        v = self.sim.vehicle
        return dict(road_x_min=0., road_x_max=150., road_y_min=-self.road_halfwidth,
            road_y_max=self.road_halfwidth, road_halfwidth=self.road_halfwidth,
            start=[self.start_x, self.start_y], goal=[self.goal_x, 0.],
            obstacle_x=self.obstacle_x, obstacle_y=0., obstacle_length=self.obstacle_length,
            obstacle_width=self.obstacle_width, vehicle_length=float(v.LENGTH), vehicle_width=float(v.WIDTH),
            dt=.1, target_speed_mps=8., goal_lateral_tolerance=1., goal_heading_tolerance=.15)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.scenario_id = int(options.get("scenario_id", options.get("map_seed", seed if seed is not None else 0)))
        rng = np.random.default_rng(self.scenario_id)
        self.side = int(options.get("side", 1))
        assert self.side in (-1, 1)
        self.obstacle_x = float(options.get("obstacle_x", rng.uniform(58., 64.)))
        self.obstacle_length = float(options.get("obstacle_length", rng.uniform(4., 6.)))
        self.obstacle_width = float(options.get("obstacle_width", rng.uniform(1.6, 2.2)))
        self.road_halfwidth = 6.
        self.start_x = self.obstacle_x - float(options.get("approach_distance", 24.))
        self.start_y = float(options.get("offset", 0.))
        self.goal_x = self.obstacle_x + 42.
        if self.box is not None:
            self.sim.engine.clear_objects([self.box.id], force_destroy=True)
            self.box = None
        self.sim.reset(seed=0)
        self.box = self.sim.engine.spawn_object(ObstacleBox, position=[self.obstacle_x, 0.],
            length=self.obstacle_length, width=self.obstacle_width, random_seed=self.scenario_id, force_spawn=True)
        v = self.sim.vehicle
        yaw = float(options.get("yaw", options.get("heading", 0.)))
        v.set_position([self.start_x, self.start_y])
        v.set_heading_theta(yaw)
        v.set_velocity(v.heading, value=8.)
        self.steps, self.last_action, self.yaw_delta = 0, 0., 0.
        self.absorbed = self.failed = self.success = self.collision = self.boundary_failure = False
        self.native_obstacle_contact = self.native_other_contact = self.body_boundary_violation = False
        self.side_at_pass, self.minimum_clearance = 0, float("inf")
        self.minimum_clearance = self.clearance()[0]
        self.last_yaw = yaw
        ref_y, ref_heading = self.reference(self.start_x)
        self.previous_lateral = float(-(self.start_y - ref_y) * np.cos(ref_heading))
        self.previous_heading = float(wrap(ref_heading - yaw))
        self.last_teacher_obs = self.teacher_observation(update=True)
        self.last_info = self.info()
        return (self.last_teacher_obs if self.expert_training else self.observe()), self.last_info

    def clearance(self):
        """Euclidean separation of the actual oriented car rectangle and obstacle rectangle."""
        from shapely.geometry import Polygon, box
        v = self.sim.vehicle
        c, s = np.cos(v.heading_theta), np.sin(v.heading_theta)
        corners = np.array([[v.LENGTH / 2, v.WIDTH / 2], [v.LENGTH / 2, -v.WIDTH / 2],
            [-v.LENGTH / 2, -v.WIDTH / 2], [-v.LENGTH / 2, v.WIDTH / 2]])
        car = Polygon(corners @ np.array([[c, s], [-s, c]]) + v.position)
        obstacle = box(self.obstacle_x - self.obstacle_length / 2, -self.obstacle_width / 2,
            self.obstacle_x + self.obstacle_length / 2, self.obstacle_width / 2)
        return float(car.distance(obstacle)), bool(car.intersects(obstacle))

    def info(self):
        v = self.sim.vehicle
        x, y = map(float, v.position)
        phase = "approach" if x < self.obstacle_x - self.obstacle_length / 2 - v.LENGTH / 2 else (
            "obstacle" if x <= self.obstacle_x + self.obstacle_length / 2 + v.LENGTH / 2 else "return")
        ref_y, _ = self.reference(x)
        return dict(scenario_id=self.scenario_id, map_seed=self.scenario_id, x=x, y=y,
            yaw=float(v.heading_theta), speed_mps=float(v.speed), success=bool(self.success),
            arrived=bool(self.success), failed=bool(self.failed), collision=bool(self.collision),
            boundary_failure=bool(self.boundary_failure), phase=phase,
            native_obstacle_contact=bool(self.native_obstacle_contact),
            native_other_contact=bool(self.native_other_contact),
            body_boundary_violation=bool(self.body_boundary_violation),
            min_clearance=float(self.minimum_clearance), side_at_pass=int(self.side_at_pass),
            expert_route_error=float(y-ref_y), obstacle_x=self.obstacle_x, obstacle_y=0.,
            obstacle_length=self.obstacle_length, obstacle_width=self.obstacle_width,
            steps=self.steps, active=not self.absorbed)

    def expert_action(self):
        if self.teacher is None:
            raise RuntimeError("A verified PPO teacher must be supplied for expert actions")
        return np.asarray(self.teacher.predict(self.last_teacher_obs, deterministic=True)[0], np.float32)

    def step(self, action):
        if self.absorbed:
            return (self.last_teacher_obs if self.expert_training else self.observe()), 0., True, False, self.last_info
        self.steps += 1
        v = self.sim.vehicle
        steer = float(np.clip(np.asarray(action).reshape(-1)[0], -1., 1.))
        throttle = float(np.clip((8. - v.speed) * .5, -1., 1.))
        _, _, _, _, native = self.sim.step([steer, throttle])
        self.last_action, self.yaw_delta = steer, float(wrap(v.heading_theta-self.last_yaw))
        self.last_yaw = float(v.heading_theta)
        clear, overlap = self.clearance()
        self.minimum_clearance = min(self.minimum_clearance, clear)
        self.native_obstacle_contact = bool(native.get("crash_object"))
        self.native_other_contact = bool(native.get("crash") and not self.native_obstacle_contact)
        self.collision = bool(self.native_obstacle_contact or overlap)
        x, y = v.position
        lateral_extent = abs(np.sin(v.heading_theta))*v.LENGTH/2 + abs(np.cos(v.heading_theta))*v.WIDTH/2
        self.body_boundary_violation = bool(abs(y) + lateral_extent > self.road_halfwidth or x < 10.)
        # Preserve the original failure union while reporting disjoint obstacle/road outcomes.
        self.boundary_failure = bool((self.body_boundary_violation or self.native_other_contact) and not self.collision)
        self.failed = self.collision or self.boundary_failure
        if self.side_at_pass == 0 and x >= self.obstacle_x:
            self.side_at_pass = 1 if y > 0 else -1
        self.success = bool(x >= self.goal_x and abs(y) <= 1. and abs(wrap(v.heading_theta)) <= .15 and not self.failed)
        timed_out = self.steps >= self.horizon or x > self.goal_x + 10.
        self.absorbed = bool(self.failed or self.success or timed_out)
        self.last_teacher_obs = self.teacher_observation(update=True)
        self.last_info = self.info()
        reward = float(v.speed * np.cos(self.last_teacher_obs[1]*np.pi) * .1
            - 2.*self.last_info["expert_route_error"]**2
            - .5*(self.last_teacher_obs[1]*np.pi)**2 - .01*steer**2
            + 20.*self.success - 20.*self.failed)
        return (self.last_teacher_obs if self.expert_training else self.observe()), reward, bool(self.failed or self.success), bool(timed_out and not (self.failed or self.success)), self.last_info

    def render(self):
        return self.sim.render(mode="topdown", screen_size=(900, 450), film_size=(1500, 600),
            scaling=5., window=False, camera_position=[62., 0.], center_on_map=False)

    def close(self):
        self.sim.close()
