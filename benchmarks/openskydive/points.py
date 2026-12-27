# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Extract candidate icon centers from a screenshot. The model still decides whether and where to act."""

import base64
import io

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label


def icon_centers(frame):
    if not frame:
        return []

    gray = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame))).convert("L"), dtype=np.int16)
    h, w = gray.shape
    # Edges work on both dark and light backgrounds. Exclude long borders,
    # letters and tightly packed rows of text. No page-specific templates.
    edges = (np.abs(np.diff(gray, axis=0, prepend=gray[:1, :])) > 18) | (
        np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])) > 18
    )
    blobs, count = label(edges, structure=np.ones((3, 3)))
    sizes = np.bincount(blobs.ravel())
    boxes = []
    for i, (ys, xs) in enumerate(find_objects(blobs), 1):
        dx, dy = xs.stop - xs.start, ys.stop - ys.start
        if not (
            max(18, min(h, w) * 0.028) <= min(dx, dy) and max(dx, dy) <= min(h, w) * 0.23 and 0.58 <= dx / dy <= 1.72
        ):
            continue
        if sizes[i] < min(dx, dy) * 1.6:
            continue
        x, y = round(500 * (xs.start + xs.stop - 1) / w), round(500 * (ys.start + ys.stop - 1) / h)
        boxes.append((dx * dy, x, y))
    result = []
    for _, x, y in sorted(boxes, reverse=True):
        if not any(abs(x - u) < 8 and abs(y - v) < 8 for u, v in result):
            result.append((x, y))
        if len(result) >= 12:
            break
    return result
