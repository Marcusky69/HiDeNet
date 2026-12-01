import importlib.metadata

import cv2
import numpy as np
from PIL import Image


def ssim(prediction, target):
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    score = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return score.mean()


def calculate_ssim(target, reference):
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(reference, dtype=np.float64)
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")
    if img1.ndim == 2:
        return ssim(img1, img2)
    if img1.ndim == 3 and img1.shape[2] == 3:
        return np.mean([ssim(img1[:, :, channel], img2[:, :, channel]) for channel in range(3)])
    if img1.ndim == 3 and img1.shape[2] == 1:
        return ssim(np.squeeze(img1), np.squeeze(img2))
    raise ValueError("Wrong image dimensions.")


def calculate_psnr(target, reference):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(reference, dtype=np.float32)
    difference = img1 - img2
    return 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(difference)))


def calculate_lpips(prediction_path, reference_path, reference_size):
    import lpips
    import torch

    prediction = np.asarray(Image.open(prediction_path).convert("RGB"))
    reference = np.asarray(Image.open(reference_path).convert("RGB"))
    width, height = reference_size
    prediction = cv2.resize(prediction, (width, height))
    reference = cv2.resize(reference, (width, height))
    model = calculate_lpips.model
    with torch.no_grad():
        return float(model(lpips.im2tensor(reference), lpips.im2tensor(prediction)).item())


calculate_lpips.model = None


def metric_versions():
    import torch
    import torchvision

    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "opencv": cv2.__version__,
        "pillow": importlib.metadata.version("Pillow"),
        "lpips": importlib.metadata.version("lpips"),
        "psnr_ssim": "HiDeNet/measure.py algorithm (RGB uint8, PIL default resize; SSIM Gaussian 11x11 sigma=1.5)",
        "lpips_input": "LPIPS-Alex v0.1, RGB, cv2.resize default interpolation, [-1,1]",
    }


def evaluate_pair(prediction_path, reference_path):
    prediction = Image.open(prediction_path).convert("RGB")
    reference = Image.open(reference_path).convert("RGB")
    resized = prediction.resize(reference.size)
    pred_array = np.asarray(resized)
    ref_array = np.asarray(reference)
    return {
        "psnr": float(calculate_psnr(pred_array, ref_array)),
        "ssim": float(calculate_ssim(pred_array, ref_array)),
        "lpips_alex": calculate_lpips(prediction_path, reference_path, reference.size),
        "prediction_size": list(prediction.size),
        "reference_size": list(reference.size),
    }
