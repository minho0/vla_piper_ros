#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import MotionPlanRequest, Constraints, PositionConstraint, OrientationConstraint, PlanningOptions

import tf2_ros
from tf2_ros import TransformException


class RelativeMove(Node):
    def __init__(self):
        super().__init__('relative_move_5mm')
        # === Piper SRDF 기준 ===
        self.group_name = "arm"
        self.base_frame = "base_link"
        self.ee_link = "link6"

        self.client = ActionClient(self, MoveGroup, '/move_action')
        self.tf_buffer = tf2_ros.Buffer(cache_time=rclpy.duration.Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # 1회만 요청 보내기
        self.timer = self.create_timer(1.0, self.send_once)

    def send_once(self):
        self.timer.cancel()

        if not self.client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("MoveGroup action server not available (/move_action). demo.launch.py가 켜져있는지 확인하세요.")
            return

        # 최신 TF에서 EE 현재 위치를 base_frame 기준으로 조회
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.ee_link, Time())  # latest
        except TransformException as e:
            self.get_logger().error(f"TF lookup failed: {e}. (base={self.base_frame}, ee={self.ee_link})")
            return

        # 목표 pose = 현재 pose에서 z축으로 +0.005m
        target = PoseStamped()
        target.header.frame_id = self.base_frame
        target.pose.position.x = tf.transform.translation.x - 0.03
        target.pose.position.y = tf.transform.translation.y - 0.01
        target.pose.position.z = tf.transform.translation.z - 0.05
        target.pose.orientation = tf.transform.rotation  # 방향 유지

        # === Goal Constraints 만들기 ===
        # PositionConstraint: 아주 작은 구(SPHERE)로 목표 위치를 지정 (허용오차 ~1mm)
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.SPHERE
        prim.dimensions = [0.001]  # radius = 1mm

        pc = PositionConstraint()
        pc.header = target.header
        pc.link_name = self.ee_link
        pc.constraint_region.primitives.append(prim)
        pc.constraint_region.primitive_poses.append(target.pose)
        pc.weight = 1.0

        # OrientationConstraint: 현재 자세를 유지 (작은 오차 허용)
        oc = OrientationConstraint()
        oc.header = target.header
        oc.link_name = self.ee_link
        oc.orientation = target.pose.orientation
        oc.absolute_x_axis_tolerance = 0.02  # ~1.1°
        oc.absolute_y_axis_tolerance = 0.02
        oc.absolute_z_axis_tolerance = 0.02
        oc.weight = 1.0

        req = MotionPlanRequest()
        req.group_name = self.group_name
        req.num_planning_attempts = 1
        req.allowed_planning_time = 5.0
        goal = Constraints()
        goal.position_constraints.append(pc)
        goal.orientation_constraints.append(oc)
        req.goal_constraints.append(goal)

        # 실행 옵션: plan_only=False면 계획 후 바로 실행
        opts = PlanningOptions()
        opts.plan_only = False
        opts.replan = False
        opts.look_around = False

        goal_msg = MoveGroup.Goal()
        goal_msg.request = req
        goal_msg.planning_options = opts

        self.get_logger().info("Sending MoveIt goal: EE +5mm (z) ...")
        send_future = self.client.send_goal_async(goal_msg)
        send_future.add_done_callback(self._on_goal_sent)

    def _on_goal_sent(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("MoveIt goal was rejected.")
            return
        self.get_logger().info("MoveIt goal accepted. Executing...")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_result)

    def _on_result(self, future):
        result = future.result().result
        # result.error_code.val (1=SUCCESS)
        code = result.error_code.val
        if code == 1:
            self.get_logger().info("✅ Execution SUCCESS (moved +5mm on z).")
        else:
            self.get_logger().error(f"❌ Execution failed. error_code={code}")
        rclpy.shutdown()


def main():
    rclpy.init()
    node = RelativeMove()
    rclpy.spin(node)


if __name__ == '__main__':
    main()
