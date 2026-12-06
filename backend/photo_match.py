"""Conservative same-photo matching for face crops and public rank thumbnails."""

import hashlib

import cv2
import numpy as np


def features(photo):
    image = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("invalid face image")
    if image.shape != (384, 384):
        image = cv2.resize(image, (384, 384))
    small = cv2.resize(image, (32, 32))
    dct = cv2.dct(np.float32(small))[:8, :8]
    median = np.median(dct.flatten()[1:])
    bits = dct.flatten() > median
    perceptual_hash = sum(int(bit) << index for index, bit in enumerate(bits))
    orb = cv2.ORB_create(nfeatures=500, fastThreshold=8)
    mask = np.zeros(image.shape, np.uint8)
    cv2.ellipse(mask, (192, 192), (125, 145), 0, 0, 360, 255, -1)
    _points, descriptors = orb.detectAndCompute(image, mask)
    return perceptual_hash, descriptors


def signature(photo):
    face_hash, descriptors = features(photo)
    return {"digest": hashlib.sha256(photo).digest(), "hash": face_hash,
            "descriptors": descriptors}


def same_face_photo(a, b):
    if a["digest"] == b["digest"]:
        return True
    if (a["hash"] ^ b["hash"]).bit_count() > 24:
        return False
    if a["descriptors"] is None or b["descriptors"] is None:
        return False
    if min(len(a["descriptors"]), len(b["descriptors"])) < 100:
        return False
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        a["descriptors"], b["descriptors"], k=2
    )
    good = sum(
        1 for pair in pairs if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
    )
    return good >= 80
