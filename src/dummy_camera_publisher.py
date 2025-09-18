#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np


class DummyCameraPublisher(Node):
    def __init__(self):
        super().__init__('dummy_camera_publisher')
        self.publisher_ = self.create_publisher(Image, '/piper/camera/image_raw', 10)
        self.bridge = CvBridge()

        # 1Hz 주기로 publish
        self.timer = self.create_timer(1.0, self.timer_callback)
        self.get_logger().info("Publishing dummy images on /piper/camera/image_raw")

    def timer_callback(self):
        # 480x640 흰색 배경 이미지 (BGR)
        dummy_img = np.ones((480, 640, 3), dtype=np.uint8) * 255

        # OpenCV → ROS Image 변환
        img_msg = self.bridge.cv2_to_imgmsg(dummy_img, encoding="bgr8")

        self.publisher_.publish(img_msg)
        self.get_logger().info("Published one dummy image")


def main(args=None):
    rclpy.init(args=args)
    node = DummyCameraPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()