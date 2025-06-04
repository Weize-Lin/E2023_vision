
import cv2
import numpy as np

W, H = 1920, 1080

# 读取摄像头采集的原始数据
with open("frame_001.img", "rb") as f:
    raw = f.read()

# 检查数据长度
expected_size = W * H * 3 // 2
assert len(raw) == expected_size, (
    f"数据长度不正确: {len(raw)}, expected: {expected_size}"
)

# NV12 转换为 OpenCV 图像
nv12 = np.frombuffer(raw, dtype=np.uint8)
nv12 = nv12.reshape((H * 3 // 2, W))

bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

# 保存 JPG
success = cv2.imwrite("frame_001.jpg", bgr)

if success:
    print("转换成功！")
    print("图像尺寸:", bgr.shape)
    print("保存位置: frame_001.jpg")
else:
    print("保存失败！")
