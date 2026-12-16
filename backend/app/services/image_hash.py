"""Perceptual image hashing (difference hash, 64 bits) to spot re-used product photos.

Idea: shrink the image to 9x8 grey pixels and record, for each pixel, whether it is brighter than its right
neighbour. Resizing, re-compressing or small brightness changes keep most of those 64 bits, so two copies of the
same photo differ in only a few bits (small Hamming distance), while different photos differ in about 32.

SECURITY: this module only hashes image BYTES it is given. The backend never downloads image URLs (a server that
fetches arbitrary URLs can be abused to reach internal addresses, "SSRF"). The extension would have to supply
bytes or hashes.
"""
import io

import numpy as np
from PIL import Image

HASH_BITS = 64
NEAR_DUPLICATE_MAX_DISTANCE = 10  # chosen in ml/product_image_hash_demo.py


def dhash(image) -> int:
    """64-bit difference hash of a PIL image or of image bytes."""
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def is_near_duplicate(a: int, b: int, max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE) -> bool:
    return hamming(a, b) <= max_distance
