"""Check for local ROS command sources before an arm-only HOME move."""
import time

import rclpy

SIDES = ("left", "right")
HAND_BRINGUP = {"allegro_hand", "allegro_hand_position_controller", "controller_manager",
                "joint_state_broadcaster", "robot_state_publisher"}


def conflicts(nodes, published):
    blocked = set()
    for name, namespace in nodes:
        for side in SIDES:
            root = "/" + side
            if namespace == root and name in HAND_BRINGUP:
                continue
            if namespace == root or namespace.startswith(root + "/"):
                blocked.add(f"{namespace}/{name}")
    for side in SIDES:
        for topic in ("allegro_hand_position_controller/commands", "arm/joint_states", "allegro/target_joints"):
            name = f"/{side}/{topic}"
            if name in published:
                blocked.add(name)
    return sorted(blocked)


def require_home_graph():
    rclpy.init(domain_id=42)
    node = rclpy.create_node("home_motion_check")
    try:
        # Allow discovery of existing endpoints before taking the snapshot.
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        topics = {name for name, _ in node.get_topic_names_and_types()
                  if name.startswith(("/left/", "/right/")) and node.count_publishers(name)}
        blocked = conflicts(node.get_node_names_and_namespaces(), topics)
        if blocked:
            raise SystemExit("양팔 복귀와 충돌하는 노드 또는 명령 토픽: " + ", ".join(blocked))
    finally:
        node.destroy_node()
        rclpy.shutdown()
