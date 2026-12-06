"""Select workpiece contours and plan/execute them with a robot-specific profile."""
import argparse
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
from dataclasses import replace
import json
import math
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.srv import GetParameters
from geometry_msgs.msg import Point, Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, DisplayTrajectory, JointConstraint, RobotState, PlanningSceneComponents
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPlanningScene, GetPositionFK, GetPositionIK, GetStateValidity
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from visualization_msgs.msg import Marker, MarkerArray

from .geometry import quaternion, rotation
from .robot_view import EXECUTION_DISPLAY_TOPIC
from .return_pose import load_return_pose
from .profiles import ISAAC, load_profile
from .orientation import (
    aimed_orientations, candidates, front_contour_candidates, orbit_orientations, pipe_plate_orientations, pipe_target_standoff, radial_orientations, route_candidates, target_seam_orientations,
    probe_orientations, swept_orientations, tilted_orientation,
)
from .workpiece_model import PREVIEW_TYPE
from .geometry import box_geometry, cylinder_geometry, mesh_geometry
from .probing import probe_contacts
from .table_clearance import JOINT_SAMPLE_RAD, TABLE_CLEARANCE_M, TableClearance
from .isaac_feedback import IsaacFeedbackCapture
from .jaka_feedback import FeedbackCapture
from .operation_lock import welding_operation

PROBE_SPEED_M_S = .02
JAKA_LIFT_HEIGHT_M = .50
JAKA_LIFT_SPEED_M_S = .08
PROBE_STANDOFF_M = .002
NEAR_PROBE_STANDOFF_M = .001
JAKA_PROBE_LOWERING_M = .0009
JAKA_PROBE_GAP_STEP_M = .0001
CLOSE_WELD_OFFSET_M = .015
CLOSE_PROBE_APPROACH_M = .020


def probe_standoffs(contacts, profile):
    gaps = np.full(len(contacts), PROBE_STANDOFF_M)
    if profile.real:
        gaps -= JAKA_PROBE_LOWERING_M
        stations = {}
        for index, contact in enumerate(contacts):
            stations.setdefault(contact['station'], []).append(index)
        if len(stations) == 2:
            xy = np.asarray([contact['position_m'][:2] for contact in contacts])
            # The JAKA base axis is at X=Y=0 in the planning frame.
            pairs = list(stations.values())
            distances = [np.linalg.norm(xy[pair].mean(axis=0)) for pair in pairs]
            if not np.isclose(*distances):
                gaps[pairs[np.argmin(distances)]] = NEAR_PROBE_STANDOFF_M
    return gaps


def pose_message(position, orientation):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, position)
    (pose.orientation.x, pose.orientation.y,
     pose.orientation.z, pose.orientation.w) = map(float, orientation)
    return pose


def pose_transform(pose):
    matrix = np.eye(4)
    q = pose.orientation
    matrix[:3, :3] = rotation([q.x, q.y, q.z, q.w])
    matrix[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return matrix


def object_geometry(obj, frame='world'):
    if obj.id == 'floor' or obj.id.startswith('workspace_'):
        raise ValueError('floor is a collision obstacle, not a welding workpiece')
    if obj.header.frame_id != frame:
        raise ValueError(f'Workpiece must be expressed in the {frame} frame')
    if obj.planes or len(obj.primitives)+len(obj.meshes) != 1:
        raise ValueError('Use one BOX, CYLINDER or triangle mesh per workpiece')
    poses = obj.primitive_poses if obj.primitives else obj.mesh_poses
    if len(poses) != 1:
        raise ValueError('Workpiece requires exactly one geometry pose')
    transform = pose_transform(obj.pose) @ pose_transform(poses[0])
    center, q = transform[:3, 3], quaternion(transform[:3, :3])
    if obj.meshes:
        mesh = obj.meshes[0]
        geometry=mesh_geometry([[v.x, v.y, v.z] for v in mesh.vertices],
                              [list(t.vertex_indices) for t in mesh.triangles], center, q)
        from .workpiece_model import apply_model_seams
        return apply_model_seams(obj,geometry,center,q)
    primitive = obj.primitives[0]
    builders = {SolidPrimitive.BOX: box_geometry, SolidPrimitive.CYLINDER: cylinder_geometry}
    if primitive.type not in builders:
        raise ValueError('Supported shapes: BOX, CYLINDER, planar triangle meshes')
    return builders[primitive.type](primitive.dimensions, center, q)


def object_edges(obj):
    return object_geometry(obj).edges


def profile_of(node):
    # Default keeps old embedders/test stubs compatible.
    return getattr(node, 'profile', ISAAC)


def planning_progress(node, phase, completed=0, total=0, viable=0):
    node.get_logger().info(f'Planning progress: {phase} {completed} {total} {viable}')


class JointMotionPlanningError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(f"Collision-free joint-motion planning failed ({code})")


class WeldingRunner(Node):
    def __init__(self, args):
        super().__init__("welding_simulator")
        self.args = args
        self.profile = load_profile(args.robot, args.robot_config)
        self.latest_state = None
        self.received_at = 0.0
        self.subscription = self.create_subscription(
            JointState, self.profile.joint_states, self.receive_state, qos_profile_sensor_data)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers = self.create_publisher(MarkerArray, "/welding/markers", qos)
        self.display = self.create_publisher(DisplayTrajectory, "/display_planned_path", qos)
        if self.profile.real:
            self.execution_display = self.create_publisher(DisplayTrajectory, EXECUTION_DISPLAY_TOPIC, 10)
        self.service_clients = {}
        self.active_goal = None
        self.body_clearance = None
        self.lift_after_weld = True
        self.feedback_capture = None
        self.cartesian_targets = {}
        self.joint_targets = {}
        self.return_pose = (load_return_pose(args.return_pose, self.profile.joints)
                            if args.return_pose or not self.profile.real else None)
        self.report = {"object": args.object, "mode": args.mode, "status": "started", "stages": []}
        self.report['robot_profile'] = self.profile.payload()

    def receive_state(self, message):
        if (self.profile.accepts(message)
                and all(math.isfinite(p) for p in message.position)):
            self.latest_state = message
            self.received_at = time.monotonic()
            if isinstance(self.feedback_capture, IsaacFeedbackCapture):
                self.feedback_capture.record(message)

    def call(self, service, name, request, timeout=30.0):
        if name not in self.service_clients:
            self.service_clients[name] = self.create_client(service, name)
        client = self.service_clients[name]
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"Service unavailable: {name}. Start the selected robot's MoveIt launch")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise RuntimeError(f"Service timed out: {name}")
        return future.result()

    def remote_parameter(self, node, key):
        result = self.call(GetParameters, f'/{node}/get_parameters', GetParameters.Request(names=[key]))
        if not result.values or not result.values[0].string_value:
            raise RuntimeError(f'{node} did not provide {key}')
        return result.values[0].string_value

    def read_object(self):
        deadline = time.monotonic() + 20
        while True:
            scene = self.call(GetPlanningScene, "/get_planning_scene", GetPlanningScene.Request()).scene
            floor=next((o for o in scene.world.collision_objects if o.id=='floor'),None)
            if self.args.mode != 'preview' and floor is None:
                if time.monotonic() >= deadline:
                    if self.profile.real:
                        raise RuntimeError('Collision table is absent from the real JAKA planning scene')
                    raise RuntimeError('Simulation collision floor is absent. Restart run_sim.sh or run add_floor.py before planning')
                rclpy.spin_once(self,timeout_sec=.2)
                continue
            for obj in scene.world.collision_objects:
                if obj.id == self.args.object:
                    if self.args.mode=='execute' and obj.type.key==PREVIEW_TYPE and not getattr(self.args,'use_scene_workpiece',False):
                        raise RuntimeError('CAD placement is a scanner preview, not a validated robot registration. Calibrate, detect and apply the verified scan before execution.')
                    self.workpiece = deepcopy(obj)
                    self.initial_scene = scene
                    self.planning_floor=deepcopy(floor)
                    self.geometry = object_geometry(obj, self.profile.frame)
                    return self.geometry.edges
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Object '{self.args.object}' is absent from the selected MoveIt scene")
            rclpy.spin_once(self, timeout_sec=0.2)

    def fresh_state(self):
        requested = time.monotonic()
        deadline = requested + 5
        # Wait for a new feedback callback, including after an action completes.
        # A cached sample can still describe motion during the approach.
        while self.latest_state is None or self.received_at <= requested:
            if time.monotonic() > deadline:
                raise RuntimeError(f"No fresh valid joint states on {self.profile.joint_states}; expected {self.profile.joints}")
            rclpy.spin_once(self, timeout_sec=0.1)
        state = deepcopy(self.initial_scene.robot_state)
        state.joint_state = deepcopy(self.latest_state)
        return state

    def settled_state(self, timeout=6.0, window=0.3, tolerance=0.002):
        deadline = time.monotonic() + timeout
        samples = deque()
        while True:
            state = self.fresh_state()
            now = time.monotonic()
            values = dict(zip(state.joint_state.name, state.joint_state.position))
            if samples and values.keys() != samples[-1][1].keys():
                samples.clear()
            samples.append((now, values))
            while len(samples) > 2 and samples[1][0] <= now-window:
                samples.popleft()
            if now-samples[0][0] >= window:
                span = max(max(v[joint] for _, v in samples)-min(v[joint] for _, v in samples)
                           for joint in values)
                if span <= tolerance:
                    return state
            if now >= deadline:
                raise RuntimeError("Robot joints did not settle before execution; check drives and tracking")

    @staticmethod
    def start_errors(state, trajectory):
        path = trajectory.joint_trajectory
        if not path.points or len(path.joint_names) != len(path.points[0].positions):
            raise RuntimeError("Trajectory has no valid start point")
        actual = dict(zip(state.joint_state.name, state.joint_state.position))
        errors = {}
        for name, target in zip(path.joint_names, path.points[0].positions):
            if name not in actual or not math.isfinite(target) or not math.isfinite(actual[name]):
                raise RuntimeError(f"Missing or invalid joint state: {name}")
            errors[name] = abs(target-actual[name])
        if not errors:
            raise RuntimeError("Trajectory has no joints")
        return errors

    def prepare_execution(self, name, trajectory):
        joint_targets = getattr(self, "joint_targets", {})
        replannable = name in self.cartesian_targets or name in joint_targets
        for attempt in range(1, 4):
            actual = self.settled_state()
            if name in self.cartesian_targets:
                if ':probe:' in name:
                    trajectory = self.cartesian(actual, self.cartesian_targets[name], speed_limit=PROBE_SPEED_M_S)
                elif name == 'workpiece:lift' and profile_of(self).real:
                    trajectory = self.cartesian(actual, self.cartesian_targets[name], tcp_speed=JAKA_LIFT_SPEED_M_S)
                else:
                    waypoints = self.cartesian_targets[name]
                    level_pass = any(name == f'{edge.id}:pass_and_retract' and getattr(edge, 'level_tcp', False)
                                     for edge, *_ in getattr(self, 'planned_paths', ()))
                    if level_pass:
                        trajectory = self.cartesian(actual, waypoints, level_z=waypoints[-1].position.z)
                    else:
                        trajectory = self.cartesian(actual, waypoints)
            elif name in joint_targets:
                try:
                    trajectory = self.joint_motion(actual, joint_targets[name])
                except JointMotionPlanningError as error:
                    steered_approach = (
                        self.report.get('chosen_orientation', {}).get('orientation_profile')
                        in ('front_steered', 'front_continuous')
                        and name.endswith(':approach'))
                    if not steered_approach or error.code not in (-1, -2, 99999):
                        raise
                    self.report.setdefault('execution_replan_failures', []).append(
                        dict(stage=name, attempt=attempt, moveit_error_code=error.code))
                    if attempt == 3:
                        raise RuntimeError(f"{name}: {error} after {attempt} attempts. "
                                           "Trajectory was not sent") from error
                    self.get_logger().warning(f"{name}: {error}; retrying from fresh joint feedback")
                    continue
            if replannable:
                replanned = self.report.setdefault("feedback_replanned_stages", [])
                if name not in replanned:
                    replanned.append(name)
            request = GetPlanningScene.Request()
            request.components.components = PlanningSceneComponents.ROBOT_STATE
            moveit_state = self.call(GetPlanningScene, "/get_planning_scene", request).scene.robot_state
            actual = self.fresh_state()
            errors = self.start_errors(actual, trajectory)
            moveit_errors = self.start_errors(moveit_state, trajectory)
            worst = max(errors, key=lambda joint: max(errors[joint], moveit_errors[joint]))
            deviation = max(errors[worst], moveit_errors[worst])
            self.report.setdefault("execution_start_checks", []).append({
                "stage": name, "attempt": attempt, "joint_names": list(trajectory.joint_trajectory.joint_names),
                "trajectory_start": list(trajectory.joint_trajectory.points[0].positions),
                "feedback": dict(zip(actual.joint_state.name, actual.joint_state.position)),
                "moveit_state": dict(zip(moveit_state.joint_state.name, moveit_state.joint_state.position)),
                "feedback_errors": errors, "moveit_errors": moveit_errors,
                "max_error_rad": deviation, "worst_joint": worst})
            if deviation <= 0.005:
                return trajectory
            if not replannable or attempt == 3:
                raise RuntimeError(f"Robot state changed before {name}: {worst} start error {deviation:.6f} rad. "
                                   "Trajectory was not sent; inspect execution_start_checks in the report")
            self.get_logger().warning(f"Robot state changed during path preparation ({worst}: {deviation:.6f} rad); waiting and replanning")

    def publish_markers(self, edges, selected, paths):
        messages = [Marker(action=Marker.DELETEALL)]
        selected_ids = {edge.id for edge in selected}
        for edge in edges:
            marker = Marker()
            marker.header.frame_id = self.profile.frame
            marker.ns = "edges"
            marker.id = len(messages)
            marker.type = Marker.LINE_STRIP
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.006 if edge.id in selected_ids else 0.002
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = (
                (0.1, 1.0, 0.2, 1.0) if edge.id in selected_ids else (0.6, 0.6, 0.6, 0.6))
            values = edge.vertices if hasattr(edge, 'vertices') else (edge.start, edge.end)
            marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in values]
            messages.append(marker)
        for edge, seam, points, q in paths:
            for namespace, values, color in (
                    ("selected_seam", seam, (1.0, 0.1, 0.1)),
                    ("tool_path", points, (0.0, 0.8, 1.0))):
                marker = Marker()
                marker.header.frame_id = self.profile.frame
                marker.ns, marker.id = namespace, len(messages)
                marker.type = Marker.LINE_STRIP
                marker.pose.orientation.w = 1.0
                marker.scale.x = 0.004
                marker.color.r, marker.color.g, marker.color.b = color
                marker.color.a = 1.0
                marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in values]
                messages.append(marker)
        for selection in self.report.get('selection', []):
            for contact in selection.get('probe_contacts', []):
                point = contact['position_m']
                marker = Marker()
                marker.header.frame_id = self.profile.frame
                marker.ns, marker.id = 'probe_contacts', len(messages)
                marker.type = Marker.SPHERE
                marker.pose = pose_message(point, [0, 0, 0, 1])
                marker.scale.x = marker.scale.y = marker.scale.z = .004
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = (1., .75, .1, 1.)
                messages.append(marker)
                label = deepcopy(marker)
                label.ns, label.type = 'probe_labels', Marker.TEXT_VIEW_FACING
                label.pose.position.z += .008
                label.scale.z = .009
                label.text = f"{contact['station']}{contact['side']}"
                messages.append(label)
        self.markers.publish(MarkerArray(markers=messages))

    def inverse_kinematics(self, state, position, orientation):
        ik = GetPositionIK.Request()
        ik.ik_request.group_name = profile_of(self).group
        ik.ik_request.robot_state = state
        ik.ik_request.ik_link_name = profile_of(self).tip
        ik.ik_request.pose_stamped.header.frame_id = profile_of(self).frame
        ik.ik_request.pose_stamped.pose = pose_message(position, orientation)
        ik.ik_request.avoid_collisions = True
        if getattr(self,'orientation_deadline',None) is not None:
            ik.ik_request.timeout.nanosec = 250_000_000
        else:
            ik.ik_request.timeout.sec = 2
        solution = self.call(GetPositionIK, "/compute_ik", ik)
        if solution.error_code.val != 1:
            raise RuntimeError(f"Approach IK failed ({solution.error_code.val}); change edge, offset or --roll")
        result = deepcopy(state)
        result.joint_state = solution.solution.joint_state
        return result

    def approach(self, state, position, orientation, seed=None):
        target = self.inverse_kinematics(state if seed is None else seed, position, orientation)
        return self.joint_motion(state, dict(zip(target.joint_state.name, target.joint_state.position)))

    def joint_motion(self, state, targets):
        request = GetMotionPlan.Request()
        req = request.motion_plan_request
        req.group_name, req.pipeline_id = profile_of(self).group, "ompl"
        req.start_state = state
        req.allowed_planning_time = 5.0
        req.num_planning_attempts = 5
        req.max_velocity_scaling_factor = self.args.scaling
        req.max_acceleration_scaling_factor = self.args.scaling
        constraint = Constraints()
        missing = set(profile_of(self).joints)-set(targets)
        if missing:
            raise RuntimeError(f'Joint goal is missing configured joints: {sorted(missing)}')
        for name, value in targets.items():
            if name in profile_of(self).joints:
                if name not in self.latest_state.name or not math.isfinite(value):
                    raise RuntimeError(f'Missing or invalid joint target/feedback: {name}')
                constraint.joint_constraints.append(JointConstraint(
                    joint_name=name, position=value, tolerance_above=0.001,
                    tolerance_below=0.001, weight=1.0))
        req.goal_constraints = [constraint]
        result = self.call(GetMotionPlan, "/plan_kinematic_path", request).motion_plan_response
        if result.error_code.val != 1:
            raise JointMotionPlanningError(result.error_code.val)
        return result.trajectory

    def cartesian(self, state, waypoints, *, tcp_speed=None, speed_limit=None, level_z=None, retime=True):
        speed = self.args.speed if tcp_speed is None else tcp_speed
        if speed_limit is not None:
            speed = min(speed, speed_limit)
        request = GetCartesianPath.Request()
        request.header.frame_id = profile_of(self).frame
        request.group_name, request.link_name = profile_of(self).group, profile_of(self).tip
        request.start_state = state
        request.waypoints = waypoints
        request.max_step = self.args.step
        request.jump_threshold = 5.0
        request.revolute_jump_threshold = 0.3
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = self.args.scaling
        request.max_acceleration_scaling_factor = self.args.scaling
        if hasattr(request, "cartesian_speed_limited_link"):
            request.cartesian_speed_limited_link = profile_of(self).tip
            request.max_cartesian_speed = speed
        result = self.call(GetCartesianPath, "/compute_cartesian_path", request)
        deadline = getattr(self, 'orientation_deadline', None)
        if (waypoints and result.error_code.val == 1 and .65 <= result.fraction < 1.0 - 1e-9
                and request.max_step > .0025 and deadline is not None and time.monotonic() < deadline):
            # Finer interpolation can retain the valid IK branch near a corner.
            request.max_step = max(.0025, request.max_step / 2)
            refined = self.call(GetCartesianPath, "/compute_cartesian_path", request)
            if refined.error_code.val == 1 and refined.fraction > result.fraction:
                result = refined
        self.report["last_cartesian_fraction"] = result.fraction
        if result.error_code.val != 1 or result.fraction < 1.0 - 1e-9:
            raise RuntimeError(f"Incomplete Cartesian path: {result.fraction:.1%}, code {result.error_code.val}. Nothing executed")
        if retime:
            self.limit_cartesian_speed(state, result.solution, speed, level_z=level_z)
        return result.solution

    def check_body_path(self, name, trajectory, initial):
        """Validate all links in the active scene, including between waypoints."""
        path = trajectory.joint_trajectory
        names = list(path.joint_names)
        joints = dict(zip(initial.name, initial.position))
        if (len(names) != len(self.profile.joints) or set(names) != set(self.profile.joints)
                or not set(names).issubset(joints) or not path.points):
            raise RuntimeError(f'Cannot check whole-body collisions for {name}: incomplete joint trajectory')
        request = GetStateValidity.Request()
        # An empty group requests collision checking for the whole robot.
        request.robot_state.is_diff = True
        request.robot_state.joint_state.name = names
        previous = np.asarray([joints[joint] for joint in names])
        if not np.isfinite(previous).all():
            raise RuntimeError(f'Cannot check whole-body collisions for {name}: invalid starting joint state')
        checked = 0

        def check(position, waypoint):
            nonlocal checked
            request.robot_state.joint_state.position = position.tolist()
            result = self.call(GetStateValidity, '/check_state_validity', request)
            checked += 1
            if not result.valid:
                pairs = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in result.contacts})
                self.report['body_collision_failure'] = dict(stage=name, waypoint=waypoint,
                                                            contacts=pairs, joints=position.tolist())
                details = ', '.join(' / '.join(pair) for pair in pairs) or 'MoveIt rejected the robot state'
                raise RuntimeError(f'Whole-body collision check failed at {name} waypoint {waypoint}: {details}')

        check(previous, 0)
        for waypoint, point in enumerate(path.points, start=1):
            target = np.asarray(point.positions)
            if target.shape != previous.shape or not np.isfinite(target).all():
                raise RuntimeError(f'Cannot check whole-body collisions for {name}: invalid waypoint {waypoint}')
            delta = target - previous
            samples = max(1, math.ceil(float(np.max(np.abs(delta))) / JOINT_SAMPLE_RAD))
            for index in range(1, samples + 1):
                check(previous + (index / samples) * delta, waypoint)
            previous = target
        self.report.setdefault('body_collision_checks', []).append(dict(stage=name, samples=checked))

    def check_world_collisions_enabled(self, scene):
        objects = {obj.id for obj in scene.world.collision_objects}
        body = set(self.profile.frames)
        support = 'Link_0' if self.profile.real else 'base_link_inertia'
        body.add(support)
        matrix = scene.allowed_collision_matrix
        for name, enabled in zip(matrix.default_entry_names, matrix.default_entry_values):
            if enabled and name in (objects | body):
                raise RuntimeError(f'MoveIt permits world collisions by default for {name}')
        for first, row in zip(matrix.entry_names, matrix.entry_values):
            for second, enabled in zip(matrix.entry_names, row.enabled):
                if {first, second} == {support, 'floor'}:
                    continue  # Fixed mounting contact with the raised virtual support.
                if enabled and ((first in body and second in objects) or (second in body and first in objects)):
                    raise RuntimeError(f'MoveIt permits a robot/object collision: {first} / {second}')

    def inspect_descent_target(self, state, target):
        """Inspect a hypothetical endpoint without using its IK for motion."""
        profile = profile_of(self)
        ik = GetPositionIK.Request()
        ik.ik_request.group_name = profile.group
        ik.ik_request.ik_link_name = profile.tip
        ik.ik_request.robot_state = state
        ik.ik_request.pose_stamped.header.frame_id = profile.frame
        ik.ik_request.pose_stamped.pose = target
        ik.ik_request.avoid_collisions = False
        ik.ik_request.timeout.nanosec = 250_000_000
        solution = self.call(GetPositionIK, '/compute_ik', ik)
        if solution.error_code.val != 1:
            return {'endpoint_ik_code': solution.error_code.val}
        request = GetStateValidity.Request()
        request.group_name = profile.group
        request.robot_state = solution.solution
        result = self.call(GetStateValidity, '/check_state_validity', request)
        return {'endpoint_valid': result.valid,
                'endpoint_contacts': sorted({(c.contact_body_1, c.contact_body_2)
                                             for c in result.contacts})}

    def limit_cartesian_speed(self, state, trajectory, speed_limit=None, *, level_z=None):
        """Enforce the requested sampled TCP speed even on older MoveIt servers."""
        previous = None
        factor = 1.0
        heights = []
        speed_limit = self.args.speed if speed_limit is None else speed_limit
        for point in trajectory.joint_trajectory.points:
            request = GetPositionFK.Request()
            request.header.frame_id = profile_of(self).frame
            request.fk_link_names = [profile_of(self).tip]
            request.robot_state = deepcopy(state)
            values = dict(zip(state.joint_state.name, state.joint_state.position))
            values.update(zip(trajectory.joint_trajectory.joint_names, point.positions))
            request.robot_state.joint_state = JointState(name=list(values), position=list(values.values()))
            result = self.call(GetPositionFK, "/compute_fk", request)
            if result.error_code.val != 1 or not result.pose_stamped:
                raise RuntimeError("Cannot verify TCP speed: forward kinematics failed")
            position = result.pose_stamped[0].pose.position
            position = np.array([position.x, position.y, position.z])
            if level_z is not None:
                heights.append(float(position[2]))
            stamp = point.time_from_start.sec + point.time_from_start.nanosec/1e9
            if previous is not None:
                previous_position, previous_stamp = previous
                if stamp <= previous_stamp:
                    raise RuntimeError("MoveIt returned non-increasing trajectory times")
                speed = np.linalg.norm(position-previous_position) / (stamp-previous_stamp)
                factor = max(factor, float(speed/speed_limit))
            previous = position, stamp
        if level_z is not None:
            if not heights or not all(math.isfinite(z) for z in heights):
                raise RuntimeError('Cannot verify TCP height along the level seam')
            deviation = max(abs(min(heights) - level_z), abs(max(heights) - level_z))
            self.report['level_pass_fk'] = dict(target_z_m=level_z, min_z_m=min(heights),
                                                max_z_m=max(heights), max_error_m=deviation)
            if deviation > .0005:
                raise RuntimeError(f'Level seam TCP height deviates by {deviation * 1000:.2f} mm')
        if factor > 1.0:
            factor *= 1.01
            for point in trajectory.joint_trajectory.points:
                seconds = (point.time_from_start.sec + point.time_from_start.nanosec/1e9) * factor
                nanoseconds = round(seconds*1e9)
                point.time_from_start = Duration(sec=nanoseconds//1_000_000_000, nanosec=nanoseconds%1_000_000_000)
                point.velocities = [v/factor for v in point.velocities]
                point.accelerations = [a/(factor*factor) for a in point.accelerations]
        self.report["tcp_speed_time_scale"] = factor

    @staticmethod
    def end_state(state, trajectory):
        result = deepcopy(state)
        joint_path = trajectory.joint_trajectory
        if not joint_path.points:
            raise RuntimeError("MoveIt returned an empty trajectory")
        values = dict(zip(result.joint_state.name, result.joint_state.position))
        values.update(zip(joint_path.joint_names, joint_path.points[-1].positions))
        result.joint_state = JointState(name=list(values), position=list(values.values()))
        return result

    def plan(self, paths):
        return self.plan_best(paths)

    @staticmethod
    def front_sections(edge, seam, nominal, roll, max_tilt, *, offset, vertical_clearance, steered=False):
        cuts = {0, len(seam) - 1}
        for corner in edge.vertices[1:-1]:
            hits = np.flatnonzero(np.linalg.norm(seam - corner, axis=1) < 1e-8)
            cuts.update(map(int, hits))
        cuts = sorted(cuts)
        sections = []
        starts = edge.vertices[:-1]
        spans = np.diff(edge.vertices, axis=0)
        for i, (first, last) in enumerate(zip(cuts, cuts[1:]), start=1):
            selected = slice(first, last + 1)
            segment = replace(edge, id=f'{edge.id}:section_{i}', vertices=seam[[first, last]],
                              segment_normals=None)
            midpoint = seam[[first, last]].mean(axis=0)
            progress = np.clip(np.sum((midpoint-starts)*spans, axis=1) / np.sum(spans**2, axis=1), 0., 1.)
            nearest = np.argmin(np.linalg.norm(midpoint - (starts + progress[:, None]*spans), axis=1))
            points = seam[selected] + offset*edge.segment_normals[nearest] + (0., 0., vertical_clearance)
            _, _, base = segment.path(roll=math.radians(roll))
            if steered:
                # The two side welds approach diagonally from the open front.
                # Each tuple sets extra height, heading from the local outward normal, and wrist roll.
                rise, heading_deg, wrist_deg = (
                    (.020, -70., -90.), (.010, -70., 135.), (0., 0., 135.),
                    (.010, 70., -135.), (0., -45., -90.),
                )[nearest]
                azimuth = math.atan2(edge.segment_normals[nearest, 1], edge.segment_normals[nearest, 0])
                azimuth += math.radians(heading_deg)
                height = offset * edge.segment_normals[nearest, 2] + vertical_clearance + rise
                lateral = height * math.tan(math.radians(25.))
                points = seam[selected] + (lateral * math.cos(azimuth), lateral * math.sin(azimuth), height)
                base = tilted_orientation(nominal, roll=roll + wrist_deg)
            aimed = target_seam_orientations(base, nominal, seam[selected], points, max_tilt)
            sections.append((segment, seam[selected], points, aimed))
        return sections

    def plan_best(self,paths):
        from types import SimpleNamespace
        from .table_limits import require_walls
        from .path_quality import trajectory_quality
        if self.profile.real:
            require_walls(self.initial_scene)
        self.body_clearance = TableClearance(self.remote_parameter('move_group', 'robot_description'),
                                             self.profile, self.planning_floor)
        probes_requested = any(getattr(self.args, flag, False) for flag in ('probe', 'probe_standoff'))
        probe_groups = [item['probe_contacts'] for item in self.report.get('selection', [])
                        if item.get('probe_contacts')]
        if probes_requested:
            probe_points = (point_and_gap for contacts in probe_groups
                            for point_and_gap in zip(contacts, probe_standoffs(contacts, self.profile)))
            for point, gap in probe_points:
                target_z = point['position_m'][2] + gap
                clearance = target_z - self.body_clearance.tabletop
                if clearance < TABLE_CLEARANCE_M - 1e-9:
                    point_id = f"{point['station']}{point['side']}"
                    self.report['probe_height_check'] = dict(
                        point=point_id, target_z_m=target_z, clearance_m=clearance,
                        required_clearance_m=TABLE_CLEARANCE_M)
                    raise RuntimeError(f"CAD probe {point_id}: TCP would be {clearance*1000:.1f} mm "
                                       f"above the table; requires {TABLE_CLEARANCE_M*1000:.1f} mm")
        automatic=self.args.orientation_mode=='auto'
        options=list(candidates(self.args.tilt,self.args.tilt_direction,self.args.max_tilt)) if automatic else [(self.args.tilt,self.args.tilt_direction,0.)]*(4 if self.profile.real else 1)
        start=self.settled_state()
        self.optimization_start=deepcopy(start)
        values=dict(zip(start.joint_state.name,start.joint_state.position))
        original=deepcopy(self.report);publisher=self.display
        self.display=SimpleNamespace(publish=lambda _:None)
        search_started = time.monotonic()
        budget = self.args.orientation_timeout
        self.orientation_deadline = search_started + budget if budget else math.inf
        attempts=[];complete=[]
        self.descent_diagnostics = []
        allow_reordering = automatic and not (probes_requested and probe_groups)
        contour = paths[0][0] if len(paths) == 1 else None
        continuous_front = self.profile.real and getattr(contour, 'id', None) == 'seam_tee_base_front'
        if continuous_front:
            search = front_contour_candidates(paths, options, self.args.max_tilt,
                                              automatic=automatic, allow_reordering=allow_reordering)
        else:
            search = route_candidates(
                paths, options, self.args.max_tilt, allow_reordering=allow_reordering,
                near_joint=getattr(self.args, 'offset', math.inf) <= CLOSE_WELD_OFFSET_M,
                pipe_wrist=self.profile.real)
        if (self.profile.real and automatic and self.args.max_tilt > 0.
                and getattr(contour, 'id', None) == 'seam_center'
                and getattr(contour, 'level_tcp', False)):
            preferred = [(min(30., self.args.max_tilt), 270., -90.),
                         (self.args.max_tilt, 270., -90.),
                         (self.args.max_tilt, 90., 90.)]
            wave_profiles = [('wave_aimed', 'forward', paths, *angles)
                             for angles in dict.fromkeys([*preferred, *options]) if angles[0] > 0.]
            search = [search[0], *wave_profiles, *search[1:]]
        if not self.profile.real:
            search = [option for option in search if not option[0].startswith(('pipe_standoff_', 'front_standoff_', 'front_sections_'))]
        requested_offset = getattr(self.args, 'offset', 0.)
        adaptive_offset = self.profile.real and automatic and requested_offset > 0
        factors = (1., .5, .75, 1.25, 1.5) if adaptive_offset else (1.,)
        # Try the preferred postures throughout the offset range before
        # spending the search budget on less promising orientations.
        search = [(variant, factor) for first in range(0, len(search), 4)
                  for factor in factors for variant in search[first:first + 4]]
        planning_progress(self, 'search', total=len(search))
        limit_complete = budget or continuous_front
        try:
            for (mode, kind, order, tilt, direction, roll), factor in search:
                if time.monotonic() >= self.orientation_deadline or (limit_complete and len(complete) >= 12):
                    break
                self.report=deepcopy(original);self.cartesian_targets={};self.joint_targets={}
                self.anchor_only = mode != 'fixed' or kind != 'forward'
                steered_front = mode.startswith('front_steered')
                front_lift_mm = 0
                if mode.startswith(('front_continuous_', 'front_steered_', 'front_standoff_', 'front_sections_')):
                    front_lift_mm = int(mode.rsplit('_', 1)[-1].removesuffix('mm'))
                entry = dict(tilt_deg=tilt, direction_deg=direction, roll_delta_deg=roll,
                             path_order=kind, orientation_profile='front_continuous' if continuous_front else mode,
                             offset_m=requested_offset * factor)
                if front_lift_mm:
                    entry['front_lift_mm'] = front_lift_mm
                try:
                    candidate = []
                    for edge, seam, points, q in order:
                        if factor != 1.:
                            clearance = np.array([0., 0., self.profile.path_vertical_clearance(edge)])
                            if getattr(edge, 'radial_offset_center', None) is not None:
                                points = edge.radial_tool_path(seam, entry['offset_m']) + clearance
                            else:
                                origin = seam
                                if getattr(edge, 'level_tcp', False):
                                    origin = seam.copy()
                                    origin[:, 2] = seam[:, 2].max()
                                points = origin + (points - origin - clearance) * factor + clearance
                        if mode == 'radial':
                            orientation = radial_orientations(
                                q, seam, edge.radial_offset_center, edge.outward, tilt, roll)
                        elif mode == 'orbit':
                            orientation = orbit_orientations(
                                q, seam, edge.radial_offset_center, edge.outward, tilt, roll)
                        elif mode in ('pipe_plate', 'pipe_plate_smooth') or mode.startswith('pipe_standoff_'):
                            reverse = kind.endswith('_reverse')
                            ring = seam[::-1] if reverse else seam
                            orientation = pipe_plate_orientations(
                                q, ring, edge.radial_offset_center, edge.outward, smooth=mode != 'pipe_plate')
                            if reverse:
                                orientation = orientation[::-1]
                        elif mode == 'sweep':
                            orientation = swept_orientations(q, seam, tilt, direction, roll)
                        elif mode == 'aimed':
                            orientation = aimed_orientations(q, seam, points, tilt, direction, roll)
                        else:
                            orientation = tilted_orientation(q, tilt, direction, roll)
                        if mode == 'wave_aimed':
                            # Tilt the torch along an aiming line through the seam
                            # while keeping the programmed weld height.
                            away = -rotation(orientation)[:, 2]
                            points = seam + ((points[:, 2] - seam[:, 2]) / away[2])[:, None] * away
                        if continuous_front:
                            points = points + (0., 0., front_lift_mm / 1000.)
                            direction_to_seam = seam - points
                            minimum_alignment = math.cos(math.radians(50.))
                            if np.any(direction_to_seam @ rotation(orientation)[:, 2]
                                      < minimum_alignment * np.linalg.norm(direction_to_seam, axis=1)):
                                raise ValueError('Torch axis must point approximately toward the seam')
                        elif not steered_front and (
                                self.profile.real or getattr(edge, 'segment_normals', None) is not None):
                            if mode.startswith('pipe_standoff_'):
                                rise = .005 if mode == 'pipe_standoff_5mm' else .010
                                points = pipe_target_standoff(
                                    orientation, seam, points, edge.radial_offset_center, rise)
                            elif front_lift_mm:
                                points = points + (0., 0., front_lift_mm / 1000.)
                            orientation = target_seam_orientations(
                                orientation, q, seam, points, self.args.max_tilt)
                        candidate.append((edge, seam, points, orientation))
                except ValueError as error:
                    entry.update(status='failed', error=str(error),
                                 stage_errors=[dict(stage='aim', error=str(error))])
                    attempts.append(entry)
                    planning_progress(self, 'search', len(attempts), len(search), len(complete))
                    continue
                for selection, (edge, seam, points, q) in zip(self.report.get('selection', []), candidate):
                    selection.update(seam=seam.tolist(), tool_path=points.tolist(),
                                     orientation_xyzw=(q[0] if q.ndim == 2 else q).tolist())
                    if q.ndim == 2:
                        selection['waypoint_orientations_xyzw'] = q.tolist()
                    if kind != 'forward' and selection.get('probe_contacts'):
                        selection['probe_contacts'] = probe_contacts(self.geometry, edge, seam)
                try:
                    paths_to_plan = candidate
                    if steered_front or mode.startswith('front_sections_'):
                        edge, seam, _, _ = candidate[0]
                        paths_to_plan = self.front_sections(
                            edge, seam, order[0][3], roll, self.args.max_tilt,
                            offset=entry['offset_m'],
                            vertical_clearance=self.profile.path_vertical_clearance(edge) + front_lift_mm / 1000.,
                            steered=steered_front)
                        entry['section_count'] = len(paths_to_plan)
                        self.report['section_tool_paths'] = [
                            dict(id=segment.id, tool_path=points.tolist(),
                                 orientation_xyzw=orientations[0].tolist())
                            for segment, _, points, orientations in paths_to_plan
                        ]
                    plan_options = {'steered_front': True} if steered_front else {}
                    if factor != 1.:
                        plan_options['offset'] = entry['offset_m']
                    stages = self.plan_fixed(paths_to_plan, **plan_options)
                    quality=trajectory_quality(stages,values,self.profile.joints)
                    clearance = self.body_clearance.minimum(stages, start.joint_state)
                    entry['table_clearance'] = clearance
                    if clearance['clearance_m'] < TABLE_CLEARANCE_M:
                        raise RuntimeError(f"Insufficient tabletop clearance for {clearance['link']} "
                                           f"in {clearance['stage']}: {clearance['clearance_m']*1000:.1f} mm "
                                           f"(requires {TABLE_CLEARANCE_M*1000:.0f} mm)")
                    entry.update(status='planned',quality=quality)
                    complete.append(dict(stages=stages,quality=quality,report=deepcopy(self.report),paths=paths_to_plan,
                        cartesian=deepcopy(self.cartesian_targets),joint=deepcopy(self.joint_targets),orientation=entry))
                except (RuntimeError,ValueError) as error:
                    entry.update(status='failed',error=str(error))
                    entry['stage_errors'] = self.report.get('stage_errors', [])
                attempts.append(entry)
                planning_progress(self, 'search', len(attempts), len(search), len(complete))
        finally:
            self.display=publisher;self.optimization_start=None;self.orientation_deadline=None
            self.anchor_only = False
        if len(attempts) == len(search):
            stop_reason = 'all_candidates'
        elif limit_complete and len(complete) >= 12:
            stop_reason = 'candidate_limit'
        else:
            stop_reason = 'timeout'
        search_summary = dict(attempted=len(attempts), total=len(search), complete=len(complete),
                              timeout_sec=budget, elapsed_sec=round(time.monotonic() - search_started, 3),
                              stop_reason=stop_reason)
        if not complete:
            self.report=original;self.report['orientation_attempts']=attempts
            self.report['orientation_search'] = search_summary
            diagnostics = self.descent_diagnostics
            self.report['descent_diagnostics'] = diagnostics
            stages = [failure['stage'] for attempt in attempts for failure in attempt['stage_errors']]
            reached = next((stage for stage in ('lift', 'weld', 'descent', 'seam_first', 'approach', 'probe')
                            if stage in stages), None)
            reason = {'lift': 'post-weld lift failed', 'weld': 'weld pass failed',
                      'descent': 'descent to weld start failed', 'seam_first': 'no collision-free branch from the seam',
                      'approach': 'approach failed',
                      'probe': 'CAD probing failed'}
            detail = reason.get(reached, 'no complete candidate within the search budget')
            margins = [attempt['table_clearance'] for attempt in attempts if 'table_clearance' in attempt]
            if margins:
                closest = max(margins, key=lambda m: m['clearance_m'])
                detail = (f"best tabletop clearance {closest['clearance_m']*1000:.1f} mm "
                          f"at {closest['link']} / floor during {closest['stage']}; "
                          f"requires {TABLE_CLEARANCE_M*1000:.0f} mm")
            if reached == 'probe' and not margins:
                motion_order = {'approach': 0, 'contact': 1, 'standoff': 1, 'retract': 2}
                furthest = max((failure for attempt in attempts for failure in attempt['stage_errors']
                                if failure['stage'] == 'probe'),
                               key=lambda failure: (failure['point'], motion_order[failure['motion']]))
                detail += f" ({furthest['point']} / {furthest['motion']}): {furthest['error']}"
            contacts = sorted({tuple(pair) for check in diagnostics
                               for pair in check.get('endpoint_contacts', [])})
            if contacts:
                detail += '; sampled descent target contacts: ' + ', '.join(
                    f'{first} / {second}' for first, second in contacts[:4])
            if stop_reason == 'timeout':
                raise RuntimeError(f'Orientation search reached its {budget:g} s time limit after '
                                   f'{len(attempts)}/{len(search)} attempts: {detail}. See planning report.')
            raise RuntimeError(f'No complete route after {len(attempts)} orientation attempts: {detail}. See planning report.')
        actual=self.fresh_state();current=dict(zip(actual.joint_state.name,actual.joint_state.position))
        if max(abs(current[j]-values[j]) for j in self.profile.joints)>.005:
            raise RuntimeError('Robot moved during route comparison; plan again')
        scene=self.call(GetPlanningScene,'/get_planning_scene',GetPlanningScene.Request()).scene
        if (sorted(scene.world.collision_objects,key=lambda o:o.id)!=sorted(self.initial_scene.world.collision_objects,key=lambda o:o.id)
                or scene.robot_state.attached_collision_objects!=self.initial_scene.robot_state.attached_collision_objects
                or getattr(scene, 'allowed_collision_matrix', None)
                != getattr(self.initial_scene, 'allowed_collision_matrix', None)):
            raise RuntimeError('Collision scene changed during route comparison; plan again')
        self.check_world_collisions_enabled(scene)
        self.get_logger().info('Planning whole-body collision validation for the selected route')
        validation_failures = []
        for best in sorted(complete, key=lambda item: (
                'section_count' in item['orientation'],
                abs(item['orientation']['offset_m'] - requested_offset),
                item['orientation'].get('front_lift_mm', 0),
                item['quality']['cost'])):
            self.report = best['report']
            self.report.update(orientation_attempts=attempts, orientation_search=search_summary,
                               descent_diagnostics=self.descent_diagnostics,
                               chosen_orientation=best['orientation'], optimization=dict(
                                   quality=best['quality'], complete_candidates=len(complete),
                                   scope='best sampled complete route; no global optimality guarantee'),
                               validation_failures=validation_failures)
            state = start
            total = len(best['stages'])
            planning_progress(self, 'verify', total=total)
            try:
                for completed, (name, trajectory) in enumerate(best['stages'], start=1):
                    self.check_body_path(name, trajectory, state.joint_state)
                    state = self.end_state(state, trajectory)
                    planning_progress(self, 'verify', completed, total)
                validate_replay = getattr(self, 'validate_candidate_replay', None)
                if validate_replay is not None:
                    validate_replay(best['stages'])
            except RuntimeError as error:
                validation_failures.append(dict(orientation=best['orientation'], error=str(error)))
                continue
            self.cartesian_targets = best['cartesian']
            self.joint_targets = best['joint']
            self.planned_paths = best['paths']
            publisher.publish(DisplayTrajectory(model_id=self.profile.model, trajectory_start=start,
                                                trajectory=[trajectory for _, trajectory in best['stages']]))
            return best['stages']
        raise RuntimeError(validation_failures[-1]['error'])

    def plan_probe(self, state, edge, contacts, orientation):
        """Plan every probe approach, target and retreat before allowing motion."""
        stages = []
        targets = np.asarray([contact['position_m'] for contact in contacts], dtype=float).reshape(-1, 3)
        profile = profile_of(self)
        gaps = probe_standoffs(contacts, profile)
        targets[:, 2] += gaps
        chosen_probe_angles = []
        deadline = getattr(self, 'orientation_deadline', None)
        tabletop_check = getattr(self, 'body_clearance', None)
        probe_angles = (orientation, *probe_orientations())
        for index, (contact, target, gap) in enumerate(zip(contacts, targets, gaps)):
            point_id = f"{contact['station']}{contact['side']}"
            prefix = f'{edge.id}:probe:{point_id}'
            normal = np.asarray(contact['normal'])
            approach_reference = target + (0., 0., PROBE_STANDOFF_M - gap)
            pre = approach_reference + self.args.clearance * normal
            positions = [pre]
            if (getattr(self.args, 'offset', math.inf) <= CLOSE_WELD_OFFSET_M
                    and not getattr(edge, 'level_tcp', False)
                    and self.args.clearance > CLOSE_PROBE_APPROACH_M):
                positions.insert(0, approach_reference + CLOSE_PROBE_APPROACH_M * normal)

            def plan_stroke(approach, approached, position, q, destination):
                nonlocal motion
                local_stages = [(f'{prefix}:approach', approach)]
                local_waypoints = {}
                for motion, endpoint in (('standoff', destination), ('retract', position)):
                    name = f'{prefix}:{motion}'
                    waypoints = [pose_message(endpoint, q)]
                    trajectory = self.cartesian(approached, waypoints, speed_limit=PROBE_SPEED_M_S)
                    local_waypoints[name] = waypoints
                    local_stages.append((name, trajectory))
                    approached = self.end_state(approached, trajectory)
                if tabletop_check is not None:
                    clearance = tabletop_check.minimum(local_stages, state.joint_state)
                    if clearance['clearance_m'] < TABLE_CLEARANCE_M:
                        raise RuntimeError('CAD probing violates the minimum tabletop clearance')
                return approached, local_stages, local_waypoints

            variants = ((q, position) for q in probe_angles for position in positions)
            failure = None
            for q, position in variants:
                motion = 'approach'
                try:
                    approach = self.approach(state, position, q)
                    approached = self.end_state(state, approach)
                    selected_gap = gap
                    try:
                        result = plan_stroke(approach, approached, position, q, target)
                    except RuntimeError:
                        if not profile.real or gap >= PROBE_STANDOFF_M:
                            raise
                        if deadline is not None and time.monotonic() >= deadline:
                            raise
                        selected_gap = PROBE_STANDOFF_M
                        result = plan_stroke(approach, approached, position, q, approach_reference)
                except RuntimeError as error:
                    failure = error
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    continue

                if profile.real:
                    # Keep the verified stroke as a fallback if smaller gaps fail.
                    nominal = np.asarray(contact['position_m'], dtype=float)
                    for step in range(1, math.ceil(selected_gap / JAKA_PROBE_GAP_STEP_M - 1e-9)):
                        if deadline is not None and time.monotonic() >= deadline:
                            break
                        smaller_gap = step * JAKA_PROBE_GAP_STEP_M
                        lower = nominal + (0., 0., smaller_gap)
                        if tabletop_check is not None and lower[2] - tabletop_check.tabletop < TABLE_CLEARANCE_M:
                            continue
                        try:
                            result = plan_stroke(approach, approached, position, q, lower)
                        except RuntimeError:
                            continue
                        selected_gap = smaller_gap
                        break
                gaps[index] = selected_gap
                targets[index, 2] = contact['position_m'][2] + selected_gap
                state, local_stages, local_waypoints = result
                stages.extend(local_stages)
                self.cartesian_targets.update(local_waypoints)
                chosen_probe_angles.append(np.asarray(q).tolist())
                failure = None
                break
            if failure is not None:
                self.report.setdefault('stage_errors', []).append(dict(
                    stage='probe', seam=edge.id, point=point_id, motion=motion, error=str(failure)))
                raise RuntimeError(f'CAD probing {point_id} {motion} failed: {failure}') from failure
        self.report.setdefault('probing', []).append({
            'seam': edge.id, 'points': contacts,
            'mode': 'standoff',
            'vertical_clearance_m': 0.,
            'standoff_m': PROBE_STANDOFF_M - (JAKA_PROBE_LOWERING_M if profile.real else 0.),
            'gap_resolution_m': JAKA_PROBE_GAP_STEP_M if profile.real else None,
            'point_standoffs_m': gaps.tolist(),
            'tcp_targets_xyz_m': targets.tolist(),
            'orientations_xyzw': chosen_probe_angles,
        })
        return state, stages

    def plan_weld_from_start(self, state, seed, edge, points, waypoints, orientation, approach_positions,
                             *, wrap_goal=False):
        """Search a collision-free welding branch before committing to a joint approach."""
        weld_start = self.inverse_kinematics(seed, points[0], orientation)
        weld_waypoints = waypoints[1:]
        level_z = float(points[-1, 2]) if getattr(edge, 'level_tcp', False) else None
        preview = self.cartesian(weld_start, weld_waypoints, retime=False)
        if getattr(edge, 'radial_offset_center', None) is not None and getattr(self.args, 'offset', math.inf) <= CLOSE_WELD_OFFSET_M:
            clearance = self.body_clearance.minimum([(edge.id, preview)], weld_start.joint_state)
            if clearance['clearance_m'] < TABLE_CLEARANCE_M:
                raise RuntimeError(f"Insufficient tabletop clearance at {clearance['link']}: "
                                   f"{clearance['clearance_m'] * 1000:.1f} mm")
        for position in approach_positions:
            try:
                retreat = self.cartesian(weld_start, [pose_message(position, orientation)], retime=False)
                target = self.end_state(weld_start, retreat).joint_state
                goal = dict(zip(target.name, target.position))
                goals = [goal]
                if wrap_goal:
                    nearest_goal = goal.copy()
                    current = dict(zip(state.joint_state.name, state.joint_state.position))
                    for joint in ('joint_1', 'joint_5', 'joint_6'):
                        equivalents = (goal[joint] + turns * math.tau for turns in (0, -1, 1))
                        nearest_goal[joint] = min((angle for angle in equivalents if -6.28 <= angle <= 6.28),
                                                  key=lambda angle: abs(angle - current[joint]))
                    if nearest_goal != goal:
                        goals.insert(0, nearest_goal)
                for candidate in goals:
                    try:
                        approach = self.joint_motion(state, candidate)
                        approached = self.end_state(state, approach)
                        descent = self.cartesian(approached, waypoints[:1])
                        reached = self.end_state(approached, descent)
                        weld = self.cartesian(reached, weld_waypoints, level_z=level_z)
                        return approach, descent, weld, reached, weld_waypoints
                    except RuntimeError:
                        if time.monotonic() >= self.orientation_deadline:
                            raise
            except RuntimeError:
                if time.monotonic() >= self.orientation_deadline:
                    raise
        if self.profile.real and (getattr(edge, 'radial_offset_center', None) is not None or ':section_' in edge.id):
            raise RuntimeError('No collision-free staged descent to the seam')
        # A blocked straight descent may still admit a collision-free joint
        # approach. The welding pass still starts at the same TCP waypoint.
        target = weld_start.joint_state
        approach = self.joint_motion(state, dict(zip(target.name, target.position)))
        reached = self.end_state(state, approach)
        weld = self.cartesian(reached, weld_waypoints, level_z=level_z)
        self.report.setdefault('joint_approach_fallbacks', []).append(edge.id)
        return approach, None, weld, reached, weld_waypoints

    def plan_fixed(self, paths, *, steered_front=False, offset=None):
        if offset is None:
            offset = getattr(self.args, 'offset', math.inf)
        start = deepcopy(self.optimization_start) if getattr(self,'optimization_start',None) is not None else self.fresh_state()
        if self.return_pose is None:
            positions = dict(zip(start.joint_state.name, start.joint_state.position))
            self.return_pose = {'units': 'rad', 'source': 'job_start',
                                'joint_positions': {j: positions[j] for j in profile_of(self).joints}}
        state = deepcopy(start)
        stages = []
        for path_index, (edge, seam, points, route_orientation) in enumerate(paths):
            continuous_front = profile_of(self).real and edge.id == 'seam_tee_base_front'
            close_ring = (getattr(edge, 'radial_offset_center', None) is not None
                          and offset <= CLOSE_WELD_OFFSET_M)
            pose_sequence = np.asarray(route_orientation)
            orientation = pose_sequence[0] if pose_sequence.ndim == 2 else pose_sequence
            end_orientation = pose_sequence[-1] if pose_sequence.ndim == 2 else pose_sequence
            self.get_logger().info(f"Planning {edge.id}")
            if getattr(self.args, 'probe', False) or getattr(self.args, 'probe_standoff', False):
                contacts = probe_contacts(self.geometry, edge, seam)
                if contacts:
                    state, probe_stages = self.plan_probe(state, edge, contacts, orientation)
                    stages.extend(probe_stages)
            pre = points[0] + self.args.clearance * edge.outward
            orientations = pose_sequence if pose_sequence.ndim == 2 else [orientation] * len(points)
            waypoints = [pose_message(point, q) for point, q in zip(points, orientations)]
            lift_after_weld = profile_of(self).real or getattr(self, 'lift_after_weld', False)
            final_lift = lift_after_weld and path_index == len(paths)-1
            sectional = ':section_' in edge.id
            separate_retract = not final_lift and sectional
            if not final_lift and not separate_retract:
                waypoints.append(pose_message(points[-1] + self.args.clearance * edge.outward, end_orientation))
            # A reachable start pose can have several IK branches. Search for
            # one that supports the entire contour before moving the robot.
            seeds = [state]
            for elbow in (() if profile_of(self).real else (-1.5, 1.5)):
                for wrist in (-1.57, 1.57):
                    seed = deepcopy(state)
                    values = dict(zip(seed.joint_state.name, seed.joint_state.position))
                    values.update(zip(profile_of(self).joints, (-3.14, -1.57, elbow, -1.57, wrist, 0.0)))
                    seed.joint_state = JointState(name=list(values), position=list(values.values()))
                    seeds.append(seed)
            last_error = None
            split_descent = lift_after_weld
            axial_ring = profile_of(self).real and getattr(edge, 'radial_offset_center', None) is not None
            approaches = [('surface_normal', pre)]
            if split_descent:
                retreat_axis = -rotation(orientation)[:, 2]
                axial_pre = points[0] + self.args.clearance * retreat_axis
                if axial_ring:
                    if retreat_axis[2] <= 0:
                        raise RuntimeError('TCP approach axis has no upward component')
                    heights = sorted({.25, .15, self.args.clearance}, reverse=True)
                    approaches = [('tool_axis', points[0] + (height / retreat_axis[2]) * retreat_axis)
                                  for height in heights if height >= self.args.clearance]
                elif np.linalg.norm(axial_pre-pre) > 1e-4:
                    approaches.append(('tool_axis', axial_pre))
            anchored = (split_descent and getattr(edge, 'kind', None) == 'weld'
                        and not getattr(edge, 'level_tcp', False)
                        and getattr(self.args, 'orientation_mode', None) == 'auto')
            approach_seeds = seeds[:2] if getattr(self, 'orientation_deadline', None) is not None else seeds
            variants = [(seed, name, position) for seed in approach_seeds for name, position in approaches]
            if anchored:
                if sectional:
                    high_pre = points[0] + (0., 0., max(.10, self.args.clearance))
                    variants[:0] = [(seed, 'overhead', high_pre) for seed in approach_seeds]
                if self.profile.real:
                    # Sample wrist configurations apart from the measured JAKA posture.
                    wrist_turns = (-math.pi / 2, math.pi / 2)
                    if close_ring:
                        wrist_turns += (-math.pi, math.pi)
                    for wrist_turn in wrist_turns:
                        seed = deepcopy(state)
                        wrist_index = seed.joint_state.name.index(self.profile.joints[-1])
                        seed.joint_state.position[wrist_index] += wrist_turn
                        seeds.append(seed)
                vertical_pre = points[0] + (0., 0., self.args.clearance)
                retreat_positions = [vertical_pre] + [position for _, position in approaches
                                                     if not np.allclose(position, vertical_pre)]
                if axial_ring:
                    retreat_positions = [position for _, position in approaches]
                elif sectional:
                    retreat_positions = [high_pre, *retreat_positions]
                elif close_ring:
                    # Give the arm room to change elbow posture above a close circular joint.
                    overhead = [points[0] + (0., 0., height) for height in (.15, .25)
                                if height > self.args.clearance]
                    retreat_positions = overhead + retreat_positions
                anchored_variants = [(seed, 'seam_first', retreat_positions) for seed in seeds]
                if sectional:
                    variants += anchored_variants
                else:
                    variants = anchored_variants if getattr(self, 'anchor_only', False) else anchored_variants + variants
            if steered_front:
                above = points[0] + (0., 0., max(.06, self.args.clearance))
                retreat_positions = [above, vertical_pre, high_pre, axial_pre]
                seeds = [*seeds, deepcopy(start)]
                for source in (state, start):
                    for turn in (-math.pi / 2, math.pi / 2, math.pi):
                        seed = deepcopy(source)
                        index = seed.joint_state.name.index('joint_6')
                        angle = seed.joint_state.position[index] + turn
                        seed.joint_state.position[index] = math.atan2(math.sin(angle), math.cos(angle))
                        seeds.append(seed)
                variants = [(seed, 'seam_first', retreat_positions) for seed in seeds] + variants[:len(approaches)]
            descent = None
            for attempt, (seed, approach_kind, pre_position) in enumerate(variants, 1):
                if getattr(self,'orientation_deadline',None) is not None and time.monotonic()>=self.orientation_deadline:
                    raise RuntimeError('Orientation search time budget exhausted')
                stage = 'approach'
                try:
                    if approach_kind == 'seam_first':
                        stage = 'seam_first'
                        approach, descent, weld, weld_start, weld_waypoints = self.plan_weld_from_start(
                            state, seed, edge, points, waypoints, orientation, pre_position,
                            wrap_goal=steered_front or continuous_front)
                        break
                    approach = self.approach(state, pre_position, orientation, seed)
                    approached = self.end_state(state, approach)
                    weld_start = approached
                    weld_waypoints = waypoints
                    if split_descent:
                        stage = 'descent'
                        descent = self.cartesian(approached, waypoints[:1])
                        weld_start = self.end_state(approached, descent)
                        weld_waypoints = waypoints[1:]
                    stage = 'weld'
                    if split_descent and getattr(edge, 'level_tcp', False):
                        weld = self.cartesian(weld_start, weld_waypoints, level_z=float(points[-1, 2]))
                    else:
                        weld = self.cartesian(weld_start, weld_waypoints)
                    break
                except RuntimeError as error:
                    last_error = error
                    self.report.setdefault('stage_errors', []).append(dict(
                        stage=stage, seam=edge.id, approach=approach_kind, error=str(error)))
                    diagnostics = getattr(self, 'descent_diagnostics', None)
                    if stage == 'descent' and diagnostics is not None and len(diagnostics) < 4:
                        check = dict(seam=edge.id, approach=approach_kind, fraction=self.report.get('last_cartesian_fraction'))
                        try:
                            check.update(self.inspect_descent_target(approached, waypoints[0]))
                        except RuntimeError as diagnostic_error:
                            check['diagnostic_error'] = str(diagnostic_error)
                        diagnostics.append(check)
                        self.get_logger().info(f'Descent target diagnostic: {check}')
                    self.get_logger().warning(f"{stage} attempt {attempt}/{len(variants)}: {error}")
            else:
                raise RuntimeError(f"No complete approach and contour found: {last_error}")
            stages.append((f"{edge.id}:approach", approach))
            if steered_front:
                target = approach.joint_trajectory
                self.joint_targets[f"{edge.id}:approach"] = dict(zip(target.joint_names, target.points[-1].positions))
            if descent is not None:
                descent_name = f"{edge.id}:descent"
                self.cartesian_targets[descent_name] = waypoints[:1]
                stages.append((descent_name, descent))
            elif approach_kind == 'seam_first':
                target = weld_start.joint_state
                self.joint_targets[f"{edge.id}:approach"] = dict(zip(target.name, target.position))
            stage_name = f"{edge.id}:pass_and_retract"
            self.cartesian_targets[stage_name] = weld_waypoints
            stages.append((stage_name, weld))
            state = self.end_state(weld_start, weld)
            if separate_retract:
                name = f'{edge.id}:retract'
                offsets = [-self.args.clearance * rotation(end_orientation)[:, 2], self.args.clearance * edge.outward]
                if steered_front:
                    offsets.insert(0, np.array([0., 0., max(.06, self.args.clearance)]))
                for offset in offsets:
                    target = [pose_message(points[-1] + offset, end_orientation)]
                    try:
                        retract = self.cartesian(state, target)
                    except RuntimeError as error:
                        last_error = error
                        continue
                    self.cartesian_targets[name] = target
                    stages.append((name, retract))
                    state = self.end_state(state, retract)
                    break
                else:
                    self.report.setdefault('stage_errors', []).append(
                        dict(stage='retract', seam=edge.id, error=str(last_error)))
                    raise RuntimeError(f'No collision-free retract from {edge.id}: {last_error}')
        if lift_after_weld:
            # End above the last welding point, with unchanged TCP orientation.
            # This stage must be reachable before any job motion is allowed.
            real = profile_of(self).real
            lift_height = JAKA_LIFT_HEIGHT_M if real else .25
            lift_speed = {"tcp_speed": JAKA_LIFT_SPEED_M_S} if real else {}
            self.get_logger().info(f"Planning vertical lift of {lift_height:.2f} m after welding")
            target = points[-1].copy()
            target[2] += lift_height
            lift_waypoints = [pose_message(target, end_orientation)]
            try:
                finish = self.cartesian(state, lift_waypoints, **lift_speed)
            except RuntimeError as error:
                self.report.setdefault('stage_errors', []).append(dict(stage='lift', error=str(error)))
                raise RuntimeError(f'Completion lift failed: {error}') from error
            self.cartesian_targets["workpiece:lift"] = lift_waypoints
            stages.append(("workpiece:lift", finish))
            self.report["completion"] = {"mode": "vertical_lift", "height_m": lift_height,
                                         "target_xyz": target.tolist(),
                                         "orientation_xyzw": end_orientation.tolist()}
            state = self.end_state(state, finish)
        if not profile_of(self).real:
            self.get_logger().info("Planning return to the saved joint configuration")
            targets = dict(self.return_pose['joint_positions'])
            finish = self.joint_motion(state, targets)
            self.joint_targets["workpiece:return"] = targets
            stages.append(("workpiece:return", finish))
            self.report["return_pose"] = deepcopy(self.return_pose)
        self.report["stages"] = [{"name": name, "points": len(t.joint_trajectory.points),
                                  "duration_sec": t.joint_trajectory.points[-1].time_from_start.sec
                                  + t.joint_trajectory.points[-1].time_from_start.nanosec/1e9}
                                 for name, t in stages]
        self.display.publish(DisplayTrajectory(model_id=profile_of(self).model, trajectory_start=start,
                                               trajectory=[t for _, t in stages]))
        self.report["status"] = "planned"
        return stages

    def wait_for_isaac_publisher(self, timeout=10.0):
        profile = profile_of(self)
        deadline = time.monotonic() + timeout
        waiting = False
        while True:
            publishers = self.get_publishers_info_by_topic(profile.source_topic)
            names = [p.node_name for p in publishers]
            self.report["isaac_joint_state_publishers"] = names
            if any(profile.publisher_matches(name) for name in names):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"Isaac OmniGraph publisher on /joint_states was not discovered within {timeout:g}s. "
                    f"Discovered publishers: {', '.join(names) or 'none'}. "
                    "Check Play in Isaac Sim, the joint-state graph and Windows/WSL DDS connection.")
            if not waiting:
                self.get_logger().info("Waiting for discovery of the Isaac /joint_states publisher...")
                waiting = True
            rclpy.spin_once(self, timeout_sec=min(0.2, remaining))

    def execute(self, stages):
        if self.profile.real:
            self.wait_for_robot_publisher()
        else:
            self.wait_for_isaac_publisher()
        action = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        if not action.wait_for_server(timeout_sec=10):
            raise RuntimeError("MoveIt execute action unavailable")
        capture = None
        if self.profile.real:
            try:
                capture = self.feedback_capture = FeedbackCapture(self.remote_parameter('moveit_server', 'ip'))
                self.report['jaka_feedback'] = capture.report
            except RuntimeError as error:
                self.report['jaka_feedback'] = dict(status='unavailable', error=str(error))
        else:
            capture = self.feedback_capture = IsaacFeedbackCapture(self.profile.joint_states, self.profile.joints)
            self.report['isaac_feedback'] = capture.report
        for name, trajectory in stages:
            if getattr(self.args, 'scan_report', None):
                # Use the installed bridge and its separate numerical environment.
                from ament_index_python.packages import get_package_prefix
                bridge = Path(get_package_prefix('ur10_isaac_moveit_config'))/'lib/ur10_isaac_moveit_config/scan_job.py'
                python = Path(self.args.scan_report).resolve()
                workspace = next((p for p in python.parents if (p/'.venv-rangevision/bin/python').is_file()), None)
                if workspace is None:
                    raise RuntimeError('Scan processing environment unavailable')
                check = subprocess.run([str(workspace/'.venv-rangevision/bin/python'), str(bridge), 'check',
                    '--report', self.args.scan_report, '--calibration', self.args.scan_calibration,
                    '--scanner-url', self.args.scanner_url], capture_output=True, text=True, timeout=30)
                if check.returncode:
                    raise RuntimeError('Scan approval invalid before execution: '+check.stderr[-1500:])
            scene = self.call(GetPlanningScene, "/get_planning_scene", GetPlanningScene.Request()).scene
            current = next((o for o in scene.world.collision_objects if o.id == self.args.object), None)
            if current != self.workpiece:
                raise RuntimeError("Workpiece changed since planning; replan before execution")
            if getattr(self,'planning_floor',None) is not None:
                floor=next((o for o in scene.world.collision_objects if o.id=='floor'),None)
                if floor!=self.planning_floor:
                    raise RuntimeError('Collision floor changed or was removed since planning; replan before execution')
            trajectory = self.prepare_execution(name, trajectory)
            if self.body_clearance is not None:
                self.check_world_collisions_enabled(scene)
                self.check_body_path(name, trajectory, self.latest_state)
                clearance = self.body_clearance.minimum([(name, trajectory)], self.latest_state)
                self.report.setdefault('execution_table_clearance', []).append(clearance)
                if clearance['clearance_m'] < TABLE_CLEARANCE_M:
                    raise RuntimeError(f"Replanned {name}: {clearance['link']} / floor clearance "
                                       f"{clearance['clearance_m']*1000:.1f} mm; "
                                       f"requires {TABLE_CLEARANCE_M*1000:.0f} mm")
                final_scene = self.call(GetPlanningScene, "/get_planning_scene", GetPlanningScene.Request()).scene
                if ({obj.id: obj for obj in final_scene.world.collision_objects}
                        != {obj.id: obj for obj in scene.world.collision_objects}
                        or final_scene.robot_state.attached_collision_objects != scene.robot_state.attached_collision_objects
                        or final_scene.allowed_collision_matrix != scene.allowed_collision_matrix):
                    raise RuntimeError('Collision scene changed during final verification; replan before execution')
            self.get_logger().info(f"Executing {name}")
            outcome = dict(status='failed')
            if capture:
                capture.begin(name, trajectory.joint_trajectory)
            try:
                future = action.send_goal_async(ExecuteTrajectory.Goal(trajectory=trajectory))
                rclpy.spin_until_future_complete(self, future, timeout_sec=10)
                if not future.done() or not future.result().accepted:
                    outcome['status'] = 'goal_rejected_or_timed_out'
                    raise RuntimeError(f"Execution goal rejected or timed out: {name}")
                handle = self.active_goal = future.result()
                if self.profile.real:
                    path = trajectory.joint_trajectory
                    display = DisplayTrajectory(model_id=self.profile.model, trajectory=[trajectory],
                        trajectory_start=RobotState(joint_state=JointState(
                            name=list(path.joint_names), position=list(path.points[0].positions))))
                    self.display.publish(display)
                    self.execution_display.publish(display)
                result = handle.get_result_async()
                duration = trajectory.joint_trajectory.points[-1].time_from_start
                rclpy.spin_until_future_complete(self, result, timeout_sec=duration.sec + duration.nanosec/1e9 + 30)
                if not result.done():
                    outcome['status'] = 'timed_out'
                    cancel = handle.cancel_goal_async()
                    rclpy.spin_until_future_complete(self, cancel, timeout_sec=5)
                    outcome['cancel_acknowledged'] = bool(cancel.done() and cancel.result()
                                                         and cancel.result().goals_canceling)
                    raise RuntimeError(f"Execution timed out and cancellation requested: {name}")
                response = result.result()
                error_code = response.result.error_code.val
                outcome.update(moveit_error_code=error_code, action_status=response.status)
                if error_code != 1:
                    raise RuntimeError(f"Execution failed: {name}, code {error_code}")
                outcome['status'] = 'completed'
            except KeyboardInterrupt:
                outcome['status'] = 'interrupted'
                raise
            finally:
                if self.profile.real:
                    self.execution_display.publish(DisplayTrajectory(model_id=self.profile.model))
                if capture:
                    capture.end(outcome)
            if name == "workpiece:return":
                self.verify_return_pose()
            self.report.setdefault("completed_stages", []).append(name)
            self.active_goal = None
        self.report["status"] = "executed"

    def verify_return_pose(self):
        actual = self.settled_state()
        values = dict(zip(actual.joint_state.name, actual.joint_state.position))
        targets = self.return_pose['joint_positions']
        if any(name not in values for name in targets):
            raise RuntimeError("Cannot verify saved return pose: missing joint feedback")
        errors = {name: abs(values[name]-target) for name, target in targets.items()}
        self.report['return_pose_actual'] = {name: values[name] for name in targets}
        self.report['return_pose_errors_rad'] = errors
        worst = max(errors, key=errors.get)
        if errors[worst] > .01:
            raise RuntimeError(f"Saved return pose was not reached: {worst} error {errors[worst]:.6f} rad")

    def wait_for_robot_publisher(self, timeout=10.):
        deadline = time.monotonic()+timeout
        while True:
            names = [p.node_name for p in self.get_publishers_info_by_topic(self.profile.source_topic)]
            self.report['robot_joint_state_publishers'] = names
            if names and all(self.profile.publisher_matches(n) for n in names):
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Expected only {self.profile.publisher} on {self.profile.source_topic}; got {names}')
            rclpy.spin_once(self, timeout_sec=.1)


def arguments():
    parser = argparse.ArgumentParser(description="Welding contour planning for Isaac UR10 or physical JAKA")
    parser.add_argument('--robot', choices=['isaac_ur10', 'jaka_real'], default='isaac_ur10')
    parser.add_argument('--robot-config', help='JSON overrides for robot names, links and topics')
    parser.add_argument('--return-pose', help='JSON joint return configuration for the selected robot')
    parser.add_argument("--object", default="welding_workpiece")
    parser.add_argument("--list", action="store_true", help="List detected edges and exit")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--edge", action="append", default=[], help="Alternative: select individual edge IDs")
    selection.add_argument("--face", help="Face ID from --list (default z_plus)")
    parser.add_argument("--begin", type=float, default=0.0, help="Beginning fraction of the contour/edge")
    parser.add_argument("--end", type=float, default=1.0, help="End fraction of the contour/edge")
    parser.add_argument("--offset", type=float, default=0.03, help="tool0 standoff along face normal (edge bisector in edge mode), m; default 0.03")
    parser.add_argument("--clearance", type=float, default=0.05, help="Additional approach/retract clearance, m")
    parser.add_argument("--step", type=float, default=0.005, help="Cartesian interpolation step, m")
    parser.add_argument("--roll", type=float, default=0.0, help="Tool rotation about its Z axis, degrees")
    parser.add_argument('--orientation-mode', choices=['auto','fixed'], default='auto')
    parser.add_argument('--tilt',type=float,default=0.,help='TCP inclination from the surface normal, degrees')
    parser.add_argument('--tilt-direction',type=float,default=0.,help='Inclination direction in the nominal tool XY plane, degrees')
    parser.add_argument('--max-tilt',type=float,default=60.,help='Maximum inclination during automatic search, degrees')
    parser.add_argument('--orientation-timeout', type=float,
                        help='Approximate planning budget in seconds (5-300); 0 tests all candidates if needed. '
                             'Default: 0 for the automatic front tee seam, 120 otherwise.')
    parser.add_argument("--speed", type=float, default=0.02, help="Maximum pass speed, m/s")
    parser.add_argument("--scaling", type=float, default=0.05, help="Joint velocity/acceleration factor")
    parser.add_argument("--mode", choices=["preview", "plan", "execute"], default="preview")
    parser.add_argument("--native-ur10", action="store_true",
                        help="Plan directly in the UR10 model for diagnostics")
    probing = parser.add_mutually_exclusive_group()
    probe_help = (f"Probe both CAD planes at a vertical offset of {PROBE_STANDOFF_M * 1000:g} mm "
                  f"in Isaac or {(PROBE_STANDOFF_M - JAKA_PROBE_LOWERING_M) * 1000:g} mm for JAKA "
                  f"({NEAR_PROBE_STANDOFF_M * 1000:g} mm nearest the base)")
    probing.add_argument("--probe", action="store_true", help=probe_help)
    probing.add_argument("--probe-standoff", action="store_true",
                         help=probe_help)
    parser.add_argument("--once", action="store_true", help="Exit after publishing preview")
    parser.add_argument("--output", default="diagnostics/welding", help="Directory for JSON reports")
    parser.add_argument('--scan-report')
    parser.add_argument('--use-scene-workpiece',action='store_true',help='Use the current MoveIt/RViz workpiece directly, as reviewed by the operator')
    parser.add_argument('--scan-calibration')
    parser.add_argument('--scanner-url', default='http://127.0.0.1:8158')
    args = parser.parse_args()
    if args.scan_report and not args.scan_calibration:
        parser.error('--scan-report requires --scan-calibration')
    if args.use_scene_workpiece and args.scan_report:
        parser.error('Choose current scene geometry or scan receipt, not both')
    if args.orientation_timeout is None:
        args.orientation_timeout = 0. if (
            args.orientation_mode == 'auto' and args.face == 'seam_tee_base_front') else 120.
    if (not all(math.isfinite(v) for v in (args.tilt,args.tilt_direction,args.max_tilt,args.orientation_timeout))
            or not 0<=args.tilt<=args.max_tilt<=60
            or (args.orientation_timeout != 0 and not 5 <= args.orientation_timeout <= 300)):
        parser.error('Require 0<=tilt<=max-tilt<=60 degrees and orientation-timeout 0 or 5..300 seconds')
    finite = [args.begin, args.end, args.offset, args.clearance, args.step, args.roll, args.speed, args.scaling]
    if (not all(math.isfinite(v) for v in finite) or not 0 <= args.begin < args.end <= 1
            or not 0 < args.offset <= 0.5 or not 0 < args.clearance <= 0.5
            or not 0.001 <= args.step <= 0.02 or not 0 < args.speed <= 0.1
            or not 0 < args.scaling <= 1.0):
        parser.error("Require 0<=begin<end<=1; offset/clearance (0,0.5]; step [0.001,0.02]; speed (0,0.1]; scaling (0,1]")
    return args


def main(runner_type=None):
    args = arguments()
    # Keep the ROS context alive long enough to cancel an action on Ctrl+C.
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    if runner_type is None and args.robot == 'isaac_ur10' and not args.native_ur10:
        from .jaka_replay import JakaReplayRunner
        runner_type = JakaReplayRunner
    node = (runner_type or WeldingRunner)(args)
    node.report['planning_source']='moveit_scene' if args.use_scene_workpiece else 'scan_receipt' if args.scan_report else 'default_scene'
    code = 0
    lifetime = ExitStack()
    try:
        if args.mode == "execute" and profile_of(node).real:
            lifetime.enter_context(welding_operation())
        elif args.mode != "preview" and not args.list and hasattr(node, 'welding_profile'):
            lifetime.enter_context(welding_operation(scope='isaac-jaka'))
        edges = node.read_object()
        geometry = node.geometry
        node.report['shape'] = geometry.shape
        if args.list:
            names = geometry.selectable_seams or tuple(geometry.contours)
            for name in names:
                contour = geometry.contour(name)
                points = contour.vertices
                center = np.mean(points[:-1] if np.allclose(points[0], points[-1]) else points, axis=0)
                print(f"face {name:8s} length {contour.length:.3f} m  center {center.round(4).tolist()}")
            if not geometry.selectable_seams:
                print("Edges:")
                for edge in edges:
                    print(f"{edge.id:24s} {edge.length:.3f} m  {edge.start.round(4).tolist()} -> {edge.end.round(4).tolist()}")
            return 0
        if geometry.selectable_seams and (args.edge or (args.face and args.face not in geometry.selectable_seams)):
            raise ValueError(f"Select a weld seam with --face: {', '.join(geometry.selectable_seams)}")
        if args.edge:
            selected = geometry.select(args.edge)
            seams = selected
        else:
            face = args.face or (geometry.selectable_seams[0] if geometry.selectable_seams else
                                'z_plus' if 'z_plus' in geometry.contours else next(iter(geometry.contours)))
            parent=geometry.contour(face).face_id or face
            selected = [e for e in edges if parent in e.faces]
            seams = [geometry.contour(face)]
        paths = [(edge, *edge.path(args.begin, args.end, args.offset, args.step, math.radians(args.roll)))
                 for edge in seams]
        profile = getattr(node, 'welding_profile', profile_of(node))
        paths = [(edge, seam, points + (0., 0., profile.path_vertical_clearance(edge)), orientation)
                 for edge, seam, points, orientation in paths]
        node.report['vertical_clearance_m'] = profile.vertical_clearance_m
        if args.mode=='preview':
            paths=[(edge,seam,points,tilted_orientation(q,args.tilt,args.tilt_direction)) for edge,seam,points,q in paths]
        node.report["selection"] = [{"edge": edge.id, "begin": args.begin, "end": args.end,
                                     "vertical_clearance_m": profile.path_vertical_clearance(edge),
                                     "probe_contacts": probe_contacts(geometry, edge, seam),
                                     "seam": seam.tolist(), "tool_path": points.tolist(),
                                     "orientation_xyzw": q.tolist()} for edge, seam, points, q in paths]
        node.report["settings"] = {k: getattr(args, k) for k in ("offset", "clearance", "step", "speed", "scaling", "roll",
            'orientation_mode','tilt','tilt_direction','max_tilt','orientation_timeout','probe','probe_standoff')}
        node.publish_markers(edges, selected, paths)
        if args.mode == "preview":
            node.report["status"] = "preview"
            node.get_logger().info("Preview published on /welding/markers. No motion requested. Ctrl+C to exit.")
            if not args.once:
                rclpy.spin(node)
        else:
            stages = node.plan(paths)
            planning_progress(node, 'ready', 1, 1)
            if args.mode == "execute":
                node.execute(stages)
            node.get_logger().info(f"Welding operation {node.report['status']}")
        # Allow transient publishers to match existing RViz subscribers.
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.report["status"] = "interrupted"
        code = 0 if args.mode == "preview" else 130
    except Exception as error:
        node.report.update(status="failed", error=str(error))
        node.get_logger().error(str(error))
        code = 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if node.active_goal is not None:
            cancel = node.active_goal.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=5)
        capture = getattr(node, 'feedback_capture', None)
        if capture is not None:
            capture.close()
        lifetime.close()
        if not args.list:
            directory = Path(args.output)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
            path.write_text(json.dumps(node.report, indent=2) + "\n")
            print(f"Report: {path}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code
