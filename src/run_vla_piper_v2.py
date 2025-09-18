#!/usr/bin/env python3
import os, sys, select, termios, tty
import time
from pathlib import Path
from typing import List, Union
from types import SimpleNamespace

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.time import Time
from rclpy.duration import Duration 

from std_msgs.msg import Header
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

from geometry_msgs.msg import PoseStamped
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    MotionPlanRequest, Constraints, PositionConstraint,
    OrientationConstraint, PlanningOptions
)
import tf_transformations
import math

import tf2_ros
from tf2_ros import TransformException

# --- OpenVLA utils ---
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model


class PiperVLANode(Node):
    """
    한 노드 안에서:
      1) 카메라 토픽(/piper/camera/image_raw) subscribe
      2) OpenVLA 모델로 액션 추론
      3) MoveIt ActionClient(/move_action)로 goal 전송
    """

    def __init__(self, model_family="openvla", pretrained_checkpoint="openvla/openvla-7b"):
        super().__init__('piper_vla_moveit')

        # === 로봇 MoveIt 설정 ===
        self.group_name = "arm"
        self.base_frame = "base_link"
        self.ee_link    = "link6"

        self.client = ActionClient(self, MoveGroup, '/move_action')
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.instruction = "pick up the banana"

        self.pos_tol = 0.010            # 10 mm
        self.ori_tol = math.radians(5)  # 5°

        # 시작하자마자 한 번만 입력 받기
        try:
            print("\n [INFO] 💻💻 Please type the Instruction:  ", end="", flush=True)
            line = sys.stdin.readline()  # input() 써도 됨
            if line and line.strip():
                self.instruction = line.strip()
                print(f"[OK] instruction -> {self.instruction}")
            else:
                print(f"[SKIP] empty, keep default -> {self.instruction}")
        except Exception as e:
            print(f"[WARN] instruction prompt failed: {e}; keep default -> {self.instruction}")

        # === OpenVLA 모델 ===
        self.cfg = SimpleNamespace(
            model_family=model_family,
            pretrained_checkpoint=pretrained_checkpoint,

            # 아래 필드가 없으면 openvla_utils/robot_utils에서 AttributeError 발생
            load_in_8bit=False,
            load_in_4bit=False,
            center_crop=False,         # Bridge 평가에선 False
            unnorm_key="bridge_orig",  # 액션 unnormalize 키
            attn_impl="sdpa",         # flash-attn 충돌 회피; 속도 괜찮으면 "sdpa"도 가능
        )

        # self.model = get_model(
        #     type("cfg", (), {"model_family": model_family, "pretrained_checkpoint": pretrained_checkpoint})
        # )
        # self.processor = get_processor(type("cfg", (), {"model_family": model_family}))
        # self.resize_size = get_image_resize_size(type("cfg", (), {"model_family": model_family}))

        self.model = get_model(self.cfg)
        self.processor = get_processor(self.cfg)
        self.resize_size = get_image_resize_size(self.cfg)

        # === 카메라 subscribe ===
        self.bridge = CvBridge()
        self.create_subscription(Image, "/robot1/D455_1/color/image_raw", self._on_image, 10)

        # 상태
        self.latest_image = None
        self.goal_in_flight = False

        # 루프 타이머 (5Hz)
        self.timer = self.create_timer(0.2, self._tick)

        self.get_logger().info("⏳ Waiting for /move_action...")
        self.client.wait_for_server()   

    def _on_image(self, msg: Image):
        self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _tick(self):
        if self.latest_image is None:
            self.get_logger().info("Waiting camera image...")
            return

        if self.goal_in_flight:
            return  # 실행중이면 큐 적재 안함

        # === 1) OpenVLA 액션 추론 ===
        if isinstance(self.resize_size, int):
            dsize = (self.resize_size, self.resize_size)
        else:
            dsize = tuple(self.resize_size)
        obs = {"full_image": cv2.resize(self.latest_image, dsize)}
        task_label = self.instruction

        t0 = time.time()
        action = get_action(self.cfg, self.model, obs, task_label, processor=self.processor)
        t1 = time.time()
        inference_time = (t1 - t0) * 1000.0 

        # 액션 벡터 파싱
        dx, dy, dz = float(action[0]), float(action[1]), float(action[2])
        dqx, dqy, dqz= float(action[3]), float(action[4]), float(action[5])
        gripper_cmd = float(action[6])  # 0=open, 1=close

        self.get_logger().info(
            f"Predicted action: dx={dx:.3f}, dy={dy:.3f}, dz={dz:.3f}, "
            f"rpy=({dqx:.3f},{dqy:.3f},{dqz:.3f}), gripper={gripper_cmd:.2f}\n"
            f"inference={inference_time:.1f} ms"
        )

        # === 2) 현재 EE pose ===
        curr = self._lookup_current_pose()
        if curr is None:
            # 첫 프레임들 들어오는 동안 한두 번은 스킵될 수 있음
            self.get_logger().debug("TF not ready yet; skip this cycle")
            return

        # === 3) 목표 pose 적용 ===
        target = PoseStamped()
        target.header.frame_id = self.base_frame
        target.header.stamp = self.get_clock().now().to_msg()
        target.pose = curr.pose

        target.pose.position.x += dx
        target.pose.position.y += dy
        target.pose.position.z += dz

        q_curr = [curr.pose.orientation.x, curr.pose.orientation.y, curr.pose.orientation.z, curr.pose.orientation.w]
        q_delta = tf_transformations.quaternion_from_euler(dqx, dqy, dqz)
        q_new = tf_transformations.quaternion_multiply(q_curr, q_delta)  # EE(local) 기준
        target.pose.orientation.x, target.pose.orientation.y, target.pose.orientation.z, target.pose.orientation.w = q_new

        # === 4) Constraints 작성 ===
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
        req.allowed_planning_time = 2.5

        opts = PlanningOptions()
        opts.plan_only = False

        goal_msg = MoveGroup.Goal()
        goal_msg.request = req
        goal_msg.planning_options = opts

        # === 5) Goal 발행 ===
        self.goal_in_flight = True
        self.client.send_goal_async(goal_msg).add_done_callback(self._on_goal_sent)

    def _lookup_current_pose(self) -> PoseStamped | None:
        """TF가 아직이면 None 반환 (루프 한 사이클 스킵)."""
        try:
            # 100ms 정도만 짧게 기다리기 (루프 블로킹 최소화)
            if not self.tf_buffer.can_transform(
                self.base_frame, self.ee_link, Time(),
                timeout=Duration(seconds=0.1)
            ):
                return None

            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_link, Time(),
                timeout=Duration(seconds=0.1)
            )
            curr = PoseStamped()
            curr.header.frame_id = self.base_frame
            curr.header.stamp = self.get_clock().now().to_msg()
            curr.pose.position.x = tf.transform.translation.x
            curr.pose.position.y = tf.transform.translation.y
            curr.pose.position.z = tf.transform.translation.z
            curr.pose.orientation = tf.transform.rotation
            return curr
        except TransformException:
            return None

    def _on_goal_sent(self, fut):
        handle = fut.result()
        if not handle or not handle.accepted:
            self.get_logger().error("MoveIt goal rejected")
            self.goal_in_flight = False
            return
        handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, fut):
        result = fut.result().result

        ERROR_MAP = {
            1: "SUCCESS",
            -1: "FAILURE",
            -2: "PLANNING_FAILED",
            -4: "INVALID_MOTION_PLAN",
            -5: "UNABLE_TO_AQUIRE_SENSOR_DATA",
        }

        code = result.error_code.val
        msg = ERROR_MAP.get(code, "UNKNOWN")

        if code == 1:
            self.get_logger().info(f"✅ MoveIt result: {msg} ({code})")
        else:
            self.get_logger().error(f"❌ MoveIt result: {msg} ({code})")

        self.goal_in_flight = False

def main():
    rclpy.init()
    node = PiperVLANode()
    rclpy.spin(node)


if __name__ == '__main__':
    main()
