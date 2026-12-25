"""Stateless digital-image-processing operations used by the interactive lab."""

import base64
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pywt

from src.features._utils import to_gray_float
from src.features.noise import wavelet_denoise


def _encoded_png(image: np.ndarray, rgb: bool = False) -> str:
    values = np.asarray(image)
    if values.dtype != np.uint8:
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        low, high = float(values.min()), float(values.max())
        if high - low <= 1e-12:
            values = np.zeros(values.shape, dtype=np.uint8)
        else:
            values = np.round((values - low) * 255.0 / (high - low)).astype(np.uint8)
    if rgb:
        values = cv2.cvtColor(values, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", values)
    if not success:
        raise RuntimeError("Could not encode the DIP Lab output.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _luminance_histogram(image: np.ndarray) -> list[int]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    return histogram.astype(int).tolist()


def _fft_filter(
    gray: np.ndarray,
    operation: str,
    low_cut: float,
    high_cut: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if not 0 <= low_cut < high_cut <= 0.5:
        raise ValueError("Frequency cutoffs must satisfy 0 <= low < high <= 0.5.")
    height, width = gray.shape
    frequencies_y = np.fft.fftshift(np.fft.fftfreq(height))
    frequencies_x = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(frequencies_y[:, None] ** 2 + frequencies_x[None, :] ** 2)
    if operation == "fft_low_pass":
        mask = radius <= high_cut
    elif operation == "fft_high_pass":
        mask = radius >= low_cut
    else:
        mask = (radius >= low_cut) & (radius <= high_cut)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    return filtered, mask.astype(np.uint8) * 255


def run_dip_operation(
    image_rgb: np.ndarray,
    operation: str,
    kernel_size: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    low_cut: float = 0.08,
    high_cut: float = 0.2,
    wavelet_level: int = 2,
    denoise_strength: int = 10,
) -> Dict[str, object]:
    """Apply one validated DIP operation and return renderable results."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("DIP Lab requires a decoded 8-bit RGB image.")
    if not operation:
        raise ValueError("Choose a DIP operation.")

    gray = to_gray_float(image)
    display: np.ndarray
    auxiliary: Optional[np.ndarray] = None
    result: Dict[str, object] = {
        "operation": operation,
        "dimensions": {"width": int(image.shape[1]), "height": int(image.shape[0])},
    }

    if operation == "nlm_denoise":
        if not 1 <= denoise_strength <= 30:
            raise ValueError("Noise reduction strength must be between 1 and 30.")
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        denoised_bgr = cv2.fastNlMeansDenoisingColored(
            image_bgr,
            None,
            float(denoise_strength),
            float(denoise_strength),
            7,
            21,
        )
        display = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
    elif operation in {"gaussian", "median", "bilateral"}:
        if kernel_size < 1 or kernel_size > 31 or kernel_size % 2 == 0:
            raise ValueError("Kernel size must be an odd number from 1 to 31.")
        if operation == "gaussian":
            display = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        elif operation == "median":
            if kernel_size < 3:
                raise ValueError("Median filtering requires a kernel of at least 3.")
            display = cv2.medianBlur(image, kernel_size)
        else:
            display = cv2.bilateralFilter(image, kernel_size, 75, 75)
    elif operation == "sobel":
        gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        display = cv2.magnitude(gradient_x, gradient_y)
    elif operation == "laplacian":
        display = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    elif operation == "canny":
        if not 0 <= canny_low < canny_high <= 255:
            raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255.")
        gray_u8 = np.round(gray * 255).astype(np.uint8)
        display = cv2.Canny(gray_u8, canny_low, canny_high)
    elif operation == "histogram_equalization":
        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        display = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        result["histogram_before"] = _luminance_histogram(image)
        result["histogram_after"] = _luminance_histogram(display)
    elif operation in {"fft_low_pass", "fft_high_pass", "fft_band_pass"}:
        display, mask = _fft_filter(gray, operation, low_cut, high_cut)
        auxiliary = mask
        if operation == "fft_low_pass":
            display = np.clip(display * 255.0, 0, 255).astype(np.uint8)
        else:
            contrast = float(np.percentile(np.abs(display), 99.5))
            if contrast > 1e-12:
                display = np.clip(127.5 + display * (127.5 / contrast), 0, 255)
            else:
                display = np.full(display.shape, 127.5)
            display = np.round(display).astype(np.uint8)
        result["frequency_units"] = "cycles per pixel; Nyquist frequency is 0.5"
    elif operation == "wavelet":
        wavelet = pywt.Wavelet("db2")
        max_level = pywt.dwtn_max_level(gray.shape, wavelet)
        if wavelet_level < 1 or wavelet_level > min(max_level, 4):
            raise ValueError(
                f"Wavelet level must be between 1 and {min(max_level, 4)} "
                "for this image size."
            )
        coefficients = pywt.wavedec2(
            gray,
            wavelet,
            level=wavelet_level,
            mode="symmetric",
        )
        coefficient_image, _ = pywt.coeffs_to_array(coefficients)
        display = np.log1p(np.abs(coefficient_image))
    elif operation == "noise_residual":
        display = np.abs(gray - wavelet_denoise(gray))
    else:
        raise ValueError(f"Unknown DIP operation: {operation!r}.")

    result["image_png"] = _encoded_png(
        display,
        rgb=operation
        in {
            "gaussian",
            "median",
            "bilateral",
            "nlm_denoise",
            "histogram_equalization",
        },
    )
    if auxiliary is not None:
        result["mask_png"] = _encoded_png(auxiliary)
    return result
