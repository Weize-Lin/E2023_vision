
import cv2
import numpy as np
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from hobot_vio import libsrcampy


# ==================== 参数配置 ====================

W, H = 1280, 720
DETECT_W, DETECT_H = 640, 360

SCALE_X = W / DETECT_W
SCALE_Y = H / DETECT_H

MIN_AREA = 312
JPEG_QUALITY = 90

latest_frame = None

kernel = np.ones((3, 3), np.uint8)


# ==================== 矩形识别 ====================

def detect_target(frame):

    t0 = time.perf_counter()

    # 缩小图像，仅用于矩形识别
    small = cv2.resize(
        frame,
        (DETECT_W, DETECT_H),
        interpolation=cv2.INTER_AREA
    )

    t1 = time.perf_counter()

    # 灰度转换
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    t2 = time.perf_counter()

    # 高斯滤波
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    t3 = time.perf_counter()

    # Otsu 二值化
    _, binary = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    t4 = time.perf_counter()

    # 形态学闭运算
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )

    t5 = time.perf_counter()

    # 轮廓搜索
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    t6 = time.perf_counter()

    # 筛选矩形
    candidates = []

    for c in contours:

        area = cv2.contourArea(c)

        if area < MIN_AREA:
            continue

        perimeter = cv2.arcLength(c, True)

        approx = cv2.approxPolyDP(
            c, 0.02 * perimeter, True
        )

        if len(approx) != 4:
            continue

        if not cv2.isContourConvex(approx):
            continue

        candidates.append((area, approx))

    if candidates:

        _, target = max(
            candidates,
            key=lambda x: x[0]
        )

        points = target.reshape(4, 2).astype(np.float32)

        # 将识别坐标映射回原始分辨率
        points[:, 0] *= SCALE_X
        points[:, 1] *= SCALE_Y

        points = points.astype(np.int32)

        # 绘制矩形
        cv2.polylines(
            frame,
            [points],
            True,
            (0, 255, 0),
            2
        )

        # 绘制四个角点
        for i, (x, y) in enumerate(points):

            cv2.circle(
                frame, (x, y),
                5, (0, 0, 255), -1
            )

            cv2.putText(
                frame,
                f"P{i+1}",
                (x+8, y-8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 0, 0), 2
            )

        # 计算中心坐标
        cx, cy = points.mean(axis=0).astype(int)

        cv2.circle(
            frame, (cx, cy),
            6, (0, 0, 255), -1
        )

        cv2.putText(
            frame,
            f"Center: ({cx}, {cy})",
            (cx+10, cy-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

    else:

        cv2.putText(
            frame,
            "No target",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    t7 = time.perf_counter()

    timing = (
        f"Resize: {(t1-t0)*1000:.1f} ms | "
        f"Gray: {(t2-t1)*1000:.1f} ms | "
        f"Blur: {(t3-t2)*1000:.1f} ms | "
        f"Otsu: {(t4-t3)*1000:.1f} ms | "
        f"Morphology: {(t5-t4)*1000:.1f} ms | "
        f"Contours: {(t6-t5)*1000:.1f} ms | "
        f"Detect: {(t7-t6)*1000:.1f} ms | "
        f"Total: {(t7-t0)*1000:.1f} ms | "
        f"Count: {len(contours)}"
    )

    return frame, timing


# ==================== 网页服务器 ====================

class Handler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path == "/":

            html = """
            <html>
            <head>
                <title>E2023 Vision Monitor</title>
            </head>

            <body style="background:#222;
                         color:white;
                         text-align:center;">

                <h2>E2023 Vision Monitor</h2>

                <img src="/stream"
                     style="max-width:95%;">

                <p>RDK X3 | IMX219 | OpenCV</p>

            </body>
            </html>
            """

            self.send_response(200)
            self.send_header(
                "Content-Type", "text/html"
            )
            self.end_headers()

            self.wfile.write(html.encode())
            return

        if self.path != "/stream":
            self.send_error(404)
            return

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )

        self.end_headers()

        previous = None

        try:

            while True:

                jpg = latest_frame

                if jpg is not None and jpg is not previous:

                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n".encode()
                        + b"\r\n"
                    )

                    self.wfile.write(header)
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")

                    previous = jpg

                time.sleep(0.005)

        except (BrokenPipeError, ConnectionResetError):
            pass


# ==================== 摄像头初始化 ====================

cam = libsrcampy.Camera()

ret = cam.open_cam(0, 0, 30, W, H)

if ret != 0:
    raise RuntimeError("Camera initialization failed")


# ==================== 启动服务器 ====================

server = None

try:

    server = ThreadingHTTPServer(
        ("192.168.127.10", 8000),
        Handler
    )

    threading.Thread(
        target=server.serve_forever,
        daemon=True
    ).start()

    print("Web monitor: http://192.168.127.10:8000")

    # FPS 统计
    fps = 0.0
    last_time = None
    last_log_time = time.perf_counter()

    # ==================== 主循环 ====================

    while True:

        # 获取 NV12 图像
        raw = cam.get_img(2, W, H)

        if raw is None or len(raw) != W * H * 3 // 2:
            time.sleep(0.01)
            continue

        # NV12 转换为 BGR
        nv12 = np.frombuffer(raw, dtype=np.uint8)

        nv12 = nv12.reshape(
            H * 3 // 2, W
        )

        frame = cv2.cvtColor(
            nv12,
            cv2.COLOR_YUV2BGR_NV12
        )

        # 矩形识别
        frame, timing = detect_target(frame)

        # 计算实际帧率
        now = time.perf_counter()

        if last_time is not None:

            current_fps = 1 / max(
                now - last_time, 1e-6
            )

            fps = (
                0.9 * fps + 0.1 * current_fps
                if fps > 0 else current_fps
            )

        last_time = now

        # 每秒输出一次耗时，避免频繁打印
        if now - last_log_time >= 1:

            print(f"FPS: {fps:.1f} | {timing}")

            last_log_time = now

        # 显示帧率
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        # JPEG 编码
        ok, jpg = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if ok:
            latest_frame = jpg.tobytes()

except KeyboardInterrupt:

    print("Stopping...")

finally:

    if server is not None:
        server.shutdown()
        server.server_close()

    cam.close_cam()

    print("Camera closed.")
