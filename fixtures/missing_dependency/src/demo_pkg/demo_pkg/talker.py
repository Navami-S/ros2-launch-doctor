import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from demo_pkg.formatting.packet import format_packet


class Talker(Node):
    def __init__(self) -> None:
        super().__init__('talker')
        self.publisher_ = self.create_publisher(String, 'chatter', 10)
        self.count = 0
        self.timer = self.create_timer(0.5, self._on_timer)

    def _on_timer(self) -> None:
        msg = String()
        msg.data = format_packet(self.count)
        self.publisher_.publish(msg)
        self.get_logger().info(f'PUBLISHED: {msg.data}')
        self.count += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Talker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
