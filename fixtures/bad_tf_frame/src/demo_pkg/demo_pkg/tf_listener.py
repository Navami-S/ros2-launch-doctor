import rclpy
from rclpy.node import Node
import tf2_ros


class TfFrameMonitor(Node):
    def __init__(self) -> None:
        super().__init__('tf_listener')
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.5, self._on_timer)

    def _on_timer(self) -> None:
        try:
            self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            self.get_logger().info('TF_OK: map->base_link')
        except tf2_ros.TransformException as exc:
            self.get_logger().warning(f'TF_WAIT: {exc}')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TfFrameMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
