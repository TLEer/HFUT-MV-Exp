import torch
import torchvision
import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import functional as F


model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()


def isBlue(image_crop):
    img_np = np.array(image_crop)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([140, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    blue_ratio = np.sum(mask > 0) / mask.size
    return blue_ratio > 0.1
def predict(image_path, th=0.7):

    img = Image.open(image_path).convert("RGB")
    image_tensor = F.to_tensor(img).unsqueeze(0)

    with torch.no_grad():
        pred = model(image_tensor)[0]

    BICYCLE_ID = 2

    res = []

    for i in range(len(pred['boxes'])):
        score = pred['scores'][i].item()
        label = pred['labels'][i].item()
        box = pred['boxes'][i].cpu().numpy().astype(int)

        # Filter by confidence and class (must be bicycle)
        if score > th and label == BICYCLE_ID:
            crop = img.crop((box[0], box[1], box[2], box[3]))
            if isBlue(crop):
                res.append(box)
                print(f"Found hello Bicycle with confidence {score:.2f} at {box}")
            else:
                print(f"Found bicycle at {box}")

    draw(img, res)


def draw(image, boxes):
    img_np = np.array(image)

    img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    for box in boxes:
        cv2.rectangle(img_cv, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 3)
        cv2.putText(img_cv, 'HALUO', (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    cv2.imwrite('HALUO.jpg', img_cv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


img_path = "bike3.jpg"
predict(img_path)
