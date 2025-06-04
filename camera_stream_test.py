
import cv2
import numpy as np
import time
from hobot_vio import libsrcampy
W, H = 1920, 1080
TOTAL_FRAMES = 150

cam = None
count = 0
start = time.perf_counter()

try:
    cam = libsrcampy.Camera()

    ret = cam.open_cam(0, 0, 30, W, H)
    if ret != 0:
        raise RuntimeError("Camera initialization failed")

    print("Camera started")

    while count < TOTAL_FRAMES:
        raw = cam.get_img(2)

        if raw is None:
            print("Failed to get frame")
            continue

        nv12 = np.frombuffer(raw, dtype=np.uint8)
        nv12 = nv12.reshape((H * 3 // 2, W))

        frame = cv2.cvtColor(
            nv12, cv2.COLOR_YUV2BGR_NV12
        )

        count += 1

        # 每隔一段时间保存一帧
        if count in (1, 30, 60, 90, 120, 150):
            filename = f"stream_{count:03d}.jpg"
            cv2.imwrite(filename, frame)
            print("Saved:", filename)

        if count % 30 == 0:
            elapsed = time.perf_counter() - start
            print(
                f"Frames: {count}, "
                f"Average FPS: {count / elapsed:.2f}"
            )

finally:
    if cam is not None:
        cam.close_cam()

elapsed = time.perf_counter() - start
print("Total frames:", count)
print("Average FPS:", count / elapsed)
print("Capture test finished")
