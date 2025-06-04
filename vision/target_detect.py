
import cv2
import numpy as np

# 读取摄像头图像
img = cv2.imread("stream_150.jpg")

if img is None:
    raise RuntimeError("Image not found")

# 1. 灰度化
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. 高斯滤波，减少噪声
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 3. 自适应阈值，将黑色区域提取出来
binary = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    51,
    7
)

# 4. 形态学闭运算，连接断开的边缘
kernel = np.ones((5, 5), np.uint8)
binary = cv2.morphologyEx(
    binary,
    cv2.MORPH_CLOSE,
    kernel
)

# 5. 寻找轮廓
contours, hierarchy = cv2.findContours(
    binary,
    cv2.RETR_LIST,
    cv2.CHAIN_APPROX_SIMPLE
)

candidates = []

# 6. 筛选四边形
for contour in contours:

    area = cv2.contourArea(contour)

    if area < 5000:
        continue

    perimeter = cv2.arcLength(contour, True)

    approx = cv2.approxPolyDP(
        contour,
        0.02 * perimeter,
        True
    )

    if len(approx) != 4:
        continue

    if not cv2.isContourConvex(approx):
        continue

    points = approx.reshape(4, 2)

    x, y, w, h = cv2.boundingRect(approx)
    ratio = w / h

    if not 0.4 < ratio < 2.5:
        continue

    candidates.append((area, points))

# 7. 选择面积最大的候选四边形
if candidates:

    candidates.sort(key=lambda x: x[0], reverse=True)

    area, points = candidates[0]

    # 按左上、右上、右下、左下排序
    s = points.sum(axis=1)
    d = np.diff(points, axis=1).flatten()

    ordered = np.array([
        points[np.argmin(s)],
        points[np.argmin(d)],
        points[np.argmax(s)],
        points[np.argmax(d)]
    ])

    # 绘制矩形
    cv2.polylines(
        img,
        [ordered],
        True,
        (0, 255, 0),
        5
    )

    # 绘制四个角点
    for i, (x, y) in enumerate(ordered):
        cv2.circle(img, (int(x), int(y)), 10, (0, 0, 255), -1)
        cv2.putText(
            img,
            f"P{i+1}",
            (int(x)+10, int(y)-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

    center = ordered.mean(axis=0)

    print("Target detected!")
    print("Corners:\n", ordered)
    print("Center:", center)
    print("Area:", area)

else:
    print("No rectangle detected")

# 8. 保存结果
cv2.imwrite("target_binary.jpg", binary)
cv2.imwrite("target_result.jpg", img)

print("Results saved.")
