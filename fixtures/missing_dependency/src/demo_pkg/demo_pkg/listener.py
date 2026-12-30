import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Listener(Node):
    def __init__(self) -> None:
        super().__init__('listener')
        self.subscription = self.create_subscription(
            String,
            'chatter',
            self._on_msg,
            10,
        )

    def _on_msg(self, msg: String) -> None:
        self.get_logger().info(f'RECEIVED: {msg.data}')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Listener()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
