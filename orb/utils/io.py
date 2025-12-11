import os
import cv2
import torch
import numpy as np


def torch_transform(image):
    image = image / 255.0
    image = np.transpose(image, (2, 0, 1))
    return image

def read_cv2_image(image_path):
    if not os.path.exists(image_path): raise FileNotFoundError(f"Image file not found: {image_path}")
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def read_mask(mask_path):
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = mask > 0
    return mask

def tensorize(array, model_dtype, device):
    array = torch.from_numpy(array).to(device).to(model_dtype).unsqueeze(dim=0)
    return array
