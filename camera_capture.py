
import time
from hobot_vio import libsrcampy

cam = libsrcampy.Camera()

ret = cam.open_cam(0, 0, 30, 1920, 1080)
print("Camera open:", ret)

if ret != 0:
    raise RuntimeError("Camera initialization failed")

try:
    time.sleep(1)

    img = cam.get_img(2)

    if img is not None:
        path = "/home/sunrise/project/E2023_vision/frame_001.img"

        with open(path, "wb") as f:
            f.write(img)

        print("Image saved:", path)
        print("Image bytes:", len(img))
    else:
        print("Failed to get image")

finally:
    cam.close_cam()
