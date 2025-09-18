#!/usr/bin/env python3
# one_action_token_for_debug.py  (gripper 없음)

################################################################################
################################################################################
################################################################################
################################################################################
################################################################################
################################################################################
################################################################################
# when i do piper_no_gripper , it's good#
################################################################################
################################################################################
################################################################################
################################################################################
################################################################################

import argparse
import time as pytime

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time

import tf2_ros
from tf2_ros import TransformException
import tf_transformations as tft

from geometry_msgs.msg import PoseStamped
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    MotionPlanRequest, Constraints, PositionConstraint,
    OrientationConstraint, PlanningOptions
)

ERROR_MAP = {
    1: "SUCCESS",
    -1: "FAILURE",
    -2: "PLANNING_FAILED",
    -4: "INVALID_MOTION_PLAN",
    -5: "UNABLE_TO_AQUIRE_SENSOR_DATA",
}

class OneShotDeltaPose(Node):
    def __init__(self, args):
        super().__init__("oneshot_delta_pose")

        self.group_name = args.group
        self.base_frame = args.base_frame
        self.ee_link    = args.ee_link

        self.dx     = args.dx
        self.dy     = args.dy
        self.dz     = args.dz
        self.droll  = args.dr
        self.dpitch = args.dp
        self.dyaw   = args.dyaw

        self.pos_tol = args.pos_tol
        self.ori_tol = args.ori_tol

        self.client = ActionClient(self, MoveGroup, "/move_action")
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.get_logger().info("⏳ Waiting for /move_action server...")
        self.client.wait_for_server()

        # 스핀 시작 후 200ms 뒤 한 번만 실행
        self._kick = self.create_timer(0.2, self._kickoff)

    def _kickoff(self):
        self._kick.cancel()
        self.send_once()

    def _lookup_current_pose(self) -> PoseStamped:
        # 최대 10초, 100ms 간격으로 재시도
        deadline = self.get_clock().now() + Duration(seconds=10.0)
        last_err = None
        tries = 0
        while self.get_clock().now() < deadline:
            tries += 1
            try:
                # can_transform으로 짧게 확인 후 lookup (각 0.2s 타임아웃)
                if self.tf_buffer.can_transform(
                    self.base_frame, self.ee_link, Time(),
                    timeout=Duration(seconds=0.2)
                ):
                    tf = self.tf_buffer.lookup_transform(
                        self.base_frame, self.ee_link, Time(),
                        timeout=Duration(seconds=0.2)
                    )
                    curr = PoseStamped()
                    curr.header.frame_id = self.base_frame
                    curr.header.stamp = self.get_clock().now().to_msg()
                    curr.pose.position.x = tf.transform.translation.x
                    curr.pose.position.y = tf.transform.translation.y
                    curr.pose.position.z = tf.transform.translation.z
                    curr.pose.orientation = tf.transform.rotation
                    if tries > 1:
                        self.get_logger().info(f"TF ready after {tries} tries.")
                    return curr
            except TransformException as e:
                last_err = e
            pytime.sleep(0.1)

        raise TransformException(
            last_err or f"Timeout waiting for transform {self.base_frame} <- {self.ee_link}"
        )

    def send_once(self):
        # 1) 현재 EE pose
        try:
            curr = self._lookup_current_pose()
        except TransformException as e:
            self.get_logger().error(f"TF lookup failed: {e}")
            self.destroy_node()   # 노드만 종료 (shutdown 금지)
            return

        # 2) Δpose 적용: 위치는 base, 회전은 EE(local)
        target = PoseStamped()
        target.header.frame_id = self.base_frame
        target.header.stamp = self.get_clock().now().to_msg()
        target.pose = curr.pose

        target.pose.position.x += self.dx
        target.pose.position.y += self.dy
        target.pose.position.z += self.dz

        q_curr = [
            curr.pose.orientation.x,
            curr.pose.orientation.y,
            curr.pose.orientation.z,
            curr.pose.orientation.w,
        ]
        q_delta = tft.quaternion_from_euler(self.droll, self.dpitch, self.dyaw)
        q_new = tft.quaternion_multiply(q_curr, q_delta)  # EE 기준

        target.pose.orientation.x = q_new[0]
        target.pose.orientation.y = q_new[1]
        target.pose.orientation.z = q_new[2]
        target.pose.orientation.w = q_new[3]

        # 3) Constraints
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.SPHERE
        prim.dimensions = [self.pos_tol]

        pc = PositionConstraint()
        pc.header = target.header
        pc.link_name = self.ee_link
        pc.constraint_region.primitives.append(prim)
        pc.constraint_region.primitive_poses.append(target.pose)
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header = target.header
        oc.link_name = self.ee_link
        oc.orientation = target.pose.orientation
        oc.absolute_x_axis_tolerance = self.ori_tol
        oc.absolute_y_axis_tolerance = self.ori_tol
        oc.absolute_z_axis_tolerance = self.ori_tol
        oc.weight = 1.0

        goal = Constraints()
        goal.position_constraints.append(pc)
        goal.orientation_constraints.append(oc)

        req = MotionPlanRequest()
        req.group_name = self.group_name
        req.goal_constraints.append(goal)
        req.num_planning_attempts = 1
        req.allowed_planning_time = 2.0

        opts = PlanningOptions()
        opts.plan_only = False

        goal_msg = MoveGroup.Goal()
        goal_msg.request = req
        goal_msg.planning_options = opts

        self.get_logger().info(
            f"📤 Δpose -> dx={self.dx:.3f}, dy={self.dy:.3f}, dz={self.dz:.3f}, "
            f"rpy(EE)=[{self.droll:.3f}, {self.dpitch:.3f}, {self.dyaw:.3f}], "
            f"pos_tol={self.pos_tol:.4f}, ori_tol={self.ori_tol:.4f}"
        )
        self.client.send_goal_async(goal_msg).add_done_callback(self._on_goal_sent)

    def _on_goal_sent(self, fut):
        handle = fut.result()
        if not handle or not handle.accepted:
            self.get_logger().error("❌ Goal rejected")
            self.destroy_node()
            return
        self.get_logger().info("✅ Goal accepted. Waiting for result...")
        handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, fut):
        result = fut.result().result
        code = result.error_code.val
        msg = ERROR_MAP.get(code, "UNKNOWN")
        if code == 1:
            self.get_logger().info(f"✅ MoveIt result: {msg} ({code})")
        else:
            self.get_logger().error(f"❌ MoveIt result: {msg} ({code})")
        self.destroy_node()

def parse_args():
    ap = argparse.ArgumentParser(description="Send one Δ pose to /move_action (MoveIt) — gripperless")
    ap.add_argument("--group", default="arm")
    ap.add_argument("--base_frame", default="base_link")
    ap.add_argument("--ee_link", default="link6")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--dz", type=float, default=0.0)
    ap.add_argument("--dr", type=float, default=0.0, help="roll (rad, EE-frame)")
    ap.add_argument("--dp", type=float, default=0.0, help="pitch (rad, EE-frame)")
    ap.add_argument("--dyaw", type=float, default=0.0, help="yaw (rad, EE-frame)")
    ap.add_argument("--pos_tol", type=float, default=0.001, help="position sphere radius [m]")
    ap.add_argument("--ori_tol", type=float, default=0.05, help="orientation tolerance [rad]")
    return ap.parse_args()

def main():
    args = parse_args()
    rclpy.init()
    node = OneShotDeltaPose(args)
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == "__main__":
    main()
