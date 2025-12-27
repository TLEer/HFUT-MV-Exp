import cv2
import numpy as np
def detect(imgPath):
    image = cv2.imread(imgPath)
    image = np.copy(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    blur = cv2.GaussianBlur(blur, (5, 5), 0)

    canny = cv2.Canny(blur, 50, 150)

    height = canny.shape[0]
    width = canny.shape[1]
    polygons = np.array([
        [(round(0 * width), height), (round(width), height), (round(0.65 * width), round(height * 0.65)),
         (round(0.4 * width), round(height * 0.65))]
    ])
    print(polygons)
    mask = np.zeros_like(canny)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(canny, mask)
    cv2.imwrite("Mask.jpg", mask)
    cv2.imwrite("Masked.jpg", masked_image)

    lines = cv2.HoughLinesP(masked_image, 2, np.pi / 180, 100,
                            np.array([]), minLineLength=80, maxLineGap=75)

    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 10)
    ret = cv2.addWeighted(image, 0.8, line_image, 1, 1)

    return ret


# Usage
result = detect('road3.jpg')
cv2.imwrite('lanes_detected.jpg', result)
