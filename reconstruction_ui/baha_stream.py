"""Manual preview-only ROS subscriber. No camera control or recording."""
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


latest = None
changed = threading.Condition()
clients = threading.BoundedSemaphore(3)


def receive(msg):
    global latest
    jpeg = bytes(msg.data)
    if not 4 <= len(jpeg) <= 4 * 1024**2 or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        return
    with changed:
        latest = (time.monotonic(), jpeg)
        changed.notify_all()


def stream_jpegs(handler):
    """Send each latest ROS JPEG unchanged, with a four-byte length prefix."""
    previous = None
    while True:
        with changed:
            changed.wait_for(lambda: latest is not previous, timeout=2)
            sample = latest
        if not sample or time.monotonic() - sample[0] > 3:
            return
        if sample is previous:
            continue
        previous = sample
        jpeg = sample[1]
        handler.wfile.write(struct.pack("!I", len(jpeg)))
        handler.wfile.write(jpeg)
        handler.wfile.flush()


class Preview(BaseHTTPRequestHandler):
    def do_POST(self):
        if (self.path != "/stream" or self.headers.get("X-Baha-Client") != "workbench"
                or self.headers.get("Origin") or self.headers.get("Host") != "127.0.0.1:18766"):
            return self.send_error(403)
        if not latest or time.monotonic() - latest[0] > 3 or not clients.acquire(False):
            return self.send_error(503)
        try:
            self.connection.settimeout(6)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/x-baha-jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            stream_jpegs(self)
        except OSError:
            pass
        finally:
            clients.release()


if __name__ == "__main__":
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    parent = os.getppid()
    rclpy.init()
    node = rclpy.create_node("baha_preview")
    node.create_subscription(CompressedImage, "/stereo/rgb_left/compressed", receive, qos_profile_sensor_data)
    with ThreadingHTTPServer(("127.0.0.1",18766), Preview) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        print("Original JPEG preview 127.0.0.1:18766, waiting for left RGB", flush=True)
        try:
            while rclpy.ok() and os.getppid() == parent:
                rclpy.spin_once(node,timeout_sec=1)
        finally:
            server.shutdown()
            node.destroy_node()
            rclpy.try_shutdown()
