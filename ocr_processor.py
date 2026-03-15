"""
ocr_processor.py
----------------
Handles receipt image preprocessing and OCR text extraction.
Pipeline: Load Image → Preprocess → OCR → Return raw text
"""

import cv2
import numpy as np
from PIL import Image
import pytesseract
import os
import platform

if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# On Linux (Streamlit Cloud), tesseract is on PATH automatically after packages.txt installs it

# ---------------------------------------------------------------------------
# Image Loading
# ---------------------------------------------------------------------------

def load_image_from_upload(uploaded_file) -> np.ndarray:
    """Load an image from a Streamlit UploadedFile object into a NumPy array."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return image


def load_image_from_path(image_path: str) -> np.ndarray:
    """Load an image from a file path into a NumPy array."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    return image


# ---------------------------------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Apply a series of preprocessing steps to improve OCR accuracy:
      1. Convert to grayscale
      2. Upscale small images for better OCR
      3. Denoise using Gaussian blur
      4. Enhance contrast via CLAHE
      5. Apply adaptive thresholding (binarization)
      6. Deskew the image to correct tilt

    Returns a preprocessed grayscale NumPy array.
    """
    # Step 1: Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Upscale small images to improve OCR accuracy
    height, width = gray.shape
    if width < 800:
        scale = 800 / width
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Step 3: Noise reduction
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # Step 4: Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Step 5: Adaptive thresholding — handles uneven lighting on receipts
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10
    )

    # Step 6: Deskew to correct tilted receipts
    deskewed = _deskew(binary)

    return deskewed


def _deskew(image: np.ndarray) -> np.ndarray:
    """
    Detect and correct image skew using moment-based angle calculation.
    Falls back to the original image if correction is unnecessary or fails.
    """
    try:
        coords = np.column_stack(np.where(image > 0))
        if len(coords) < 10:
            return image
        angle = cv2.minAreaRect(coords)[-1]
        # Normalize angle to the [-45, 45] range
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        # Only correct if the skew is meaningful
        if abs(angle) < 0.5:
            return image
        (h, w) = image.shape
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        return rotated
    except Exception:
        return image


# ---------------------------------------------------------------------------
# OCR Extraction
# ---------------------------------------------------------------------------

def extract_text_from_image(preprocessed_image: np.ndarray) -> str:
    """
    Run Tesseract OCR on the preprocessed image.
    PSM 6 assumes a single uniform block of text — well-suited for receipts.
    """
    custom_config = r'--oem 3 --psm 6'
    raw_text = pytesseract.image_to_string(preprocessed_image, config=custom_config)
    return raw_text


# ---------------------------------------------------------------------------
# Main Pipeline Entry Point
# ---------------------------------------------------------------------------

def run_ocr_pipeline(image_input) -> str:
    """
    Full OCR pipeline entry point. Accepts:
      - A Streamlit UploadedFile object
      - A file path string
      - A NumPy array (already loaded image)

    Returns the raw OCR text string.
    """
    if isinstance(image_input, str):
        image = load_image_from_path(image_input)
    elif isinstance(image_input, np.ndarray):
        image = image_input
    else:
        # Streamlit UploadedFile
        image = load_image_from_upload(image_input)

    preprocessed = preprocess_image(image)
    raw_text = extract_text_from_image(preprocessed)
    return raw_text


def get_preprocessed_pil_image(image_input) -> Image.Image:
    """
    Returns the preprocessed image as a PIL Image for display in Streamlit.
    """
    if isinstance(image_input, str):
        image = load_image_from_path(image_input)
    elif isinstance(image_input, np.ndarray):
        image = image_input
    else:
        image = load_image_from_upload(image_input)

    preprocessed = preprocess_image(image)
    return Image.fromarray(preprocessed)
