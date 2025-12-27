import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


def conv2d(image, kernel):

    img_h, img_w = image.shape
    ker_h, ker_w = kernel.shape

    pad_h = ker_h // 2
    pad_w = ker_w // 2

    padImg = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    ret = np.zeros_like(image, dtype=np.float32)

    for i in range(img_h):
        for j in range(img_w):
            region = padImg[i: i + ker_h, j: j + ker_w]
            ret[i, j] = np.sum(region * kernel)

    return ret


def process_image(input_path):
    img = Image.open(input_path).convert('RGB')
    img = ImageOps.exif_transpose(img)
    img_array = np.array(img)

    krnl = np.array([[1, 0, -1],
                             [2, 0, -2],
                             [1, 0, -1]])

    gray = np.array(img.convert('L'))
    sobelOut = conv2d(gray, krnl)
    # Normalize
    sobelOut = np.abs(sobelOut)
    sobelOut = (sobelOut / sobelOut.max() * 255).astype(np.uint8)

    # Save processed image
    sobelSave = Image.fromarray(sobelOut)
    sobelSave.save('sobel_output.png')

    colors = ('r', 'g', 'b')
    plt.figure(figsize=(10, 5))
    for i, col in enumerate(colors):
        hist, bins = np.histogram(img_array[:, :, i], bins=256, range=(0, 256))
        plt.plot(hist, color=col, label=f'{col.upper()} channel')

    plt.title('Color Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig('color_histogram.png')
    plt.close()

    meangrad = np.mean(sobelOut)
    stdgrad = np.std(sobelOut)
    entropy = -np.sum((sobelOut / 255.0) * np.log2(sobelOut / 255.0 + 1e-7))

    feat = np.array([meangrad, stdgrad, entropy])
    np.save('texture_features.npy', feat)
    print(f"Features: {feat}")


process_image('e1.jpg')

