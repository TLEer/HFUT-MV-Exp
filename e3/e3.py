import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 1 in, 32 out, 3x3 krnl
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        # 32 in 64 out, 3x3 krnl
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        #
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        # FC
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

def train_model(save_path='mnist_cnn.pt'):
    device = torch.device( "cpu")
    print(f"Training on: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=1.0)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)

    model.train()
    epochs = 3

    for epoch in range(epochs):
        for idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

            if idx % 100 == 0:
                print(f'Train Epoch: {epoch + 1} [{idx * len(data)}/{len(train_loader.dataset)}'
                      f'Loss: {loss.item():.6f}')

        scheduler.step()

    print("Training finished.")
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    return model


def imgSplit(image):

    # Invert the image and threshold
    _, thresh = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    vProj = np.sum(thresh, axis=0)

    # gap
    segments = []
    start = None
    thr = 0

    for x, val in enumerate(vProj):
        if val > thr and start is None:
            start = x
        elif val <= thr and start is not None:
            end = x
            if end - start > 3:
                roi = thresh[:, start:end]

                # Find the bounding box of the digit within this vertical strip
                contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    c = max(contours, key=cv2.contourArea)
                    x_c, y_c, w_c, h_c = cv2.boundingRect(c)

                    digit_crop = roi[y_c:y_c + h_c, x_c:x_c + w_c]
                    segments.append(digit_crop)
            start = None

    if start is not None:
        roi = thresh[:, start:]
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x_c, y_c, w_c, h_c = cv2.boundingRect(c)
            digit_crop = roi[y_c:y_c + h_c, x_c:x_c + w_c]
            segments.append(digit_crop)

    return segments

def prep(img_array):
    """
    Resizes a cropped digit to 28x28, centers it by mass, and normalizes it.
    """
    h, w = img_array.shape
    size = max(h, w) + 10
    place = np.zeros((size, size), dtype=np.uint8)

    y_pos = (size - h) // 2
    x_pos = (size - w) // 2
    place[y_pos:y_pos + h, x_pos:x_pos + w] = img_array

    fimg = cv2.resize(place, (28, 28), interpolation=cv2.INTER_AREA)
    fimg = fimg.astype('float32') / 255.0
    fimg = (fimg - 0.1307) / 0.3081

    ret = torch.from_numpy(fimg).unsqueeze(0).unsqueeze(0)
    return ret

def pred(image_path, model_path='mnist_cnn.pt'):
    # Load Model
    device = torch.device("cpu")
    model = Net().to(device)
    try:
        model.load_state_dict(torch.load(model_path))
        print("Model loaded")
    except FileNotFoundError:
        model = train_model(model_path)

    model.eval()
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    digit_imgs = imgSplit(img)

    idx = 0
    for imgs in digit_imgs:
        cv2.imshow("img" + idx * 'g', imgs)
        idx = idx + 1
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(f"Found {len(digit_imgs)} digits.")

    res = []

    for i, digit in enumerate(digit_imgs):
        tsinp = prep(digit)
        with torch.no_grad():
            output = model(tsinp)
            pred = output.argmax(dim=1, keepdim=True).item()
            res.append(pred)

    print("Predicted:", res)

pred("test_numbers.png")