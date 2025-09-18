#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer

from moveit_msgs.action import MoveGroup


class DummyMoveGroupServer(Node):
    def __init__(self):
        super().__init__("dummy_move_group_server")

        # /move_action 서버 열기
        self._server = ActionServer(
            self,
            MoveGroup,
            "/move_action",
            execute_callback=self.execute_callback,
        )
        self.get_logger().info("✅ Dummy MoveGroup Action Server started on /move_action")

    async def execute_callback(self, goal_handle):
        """항상 SUCCESS 코드 반환"""
        self.get_logger().info("📥 Received a fake MoveGroup goal, auto-accepting...")

        # 바로 성공 처리
        goal_handle.succeed()

        result = MoveGroup.Result()
        result.error_code.val = 1  # SUCCESS
        self.get_logger().info("📤 Returning SUCCESS to client")
        return result


def main(args=None):
    rclpy.init(args=args)
    node = DummyMoveGroupServer()
    rclpy.spin(node)


if __name__ == "__main__":
    main()
