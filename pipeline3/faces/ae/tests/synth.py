"""Invented images for the tests: no real face, no real person, no real class."""

import json
from pathlib import Path

import numpy as np

FACE_BOX = (0.2, 0.2, 0.8, 0.95)


def blob_images(person: np.ndarray, pose: np.ndarray, size: int = 16, mouth: np.ndarray | None = None,
                seed: int = 0) -> np.ndarray:
    """Two invented identities. Identity 0: a reddish blob. Identity 1: a bluish blob with a
    dark bar across it. `pose` (-1..1) moves the blob left or right: the planted pose variable.
    `mouth` darkens a spot under the centre."""
    rng = np.random.default_rng(seed)
    n = len(person)
    v, u = np.mgrid[0:size, 0:size].astype(float)
    cx = size / 2 + pose * size * 0.22
    cy = np.full(n, size / 2)
    r = size * 0.22
    d2 = ((u[None] - cx[:, None, None]) ** 2 + (v[None] - cy[:, None, None]) ** 2) / r ** 2
    blob = np.exp(-d2 * 1.5)
    col = np.where(person[:, None] == 0, [[0.95, 0.45, 0.30]], [[0.30, 0.50, 0.95]])
    img = 0.15 + 0.75 * blob[..., None] * col[:, None, None, :]
    bar = (np.abs(v[None] - (cy[:, None, None] - r * 0.3)) < size * 0.07) & \
          (np.abs(u[None] - cx[:, None, None]) < r * 1.1)
    img[bar & (person[:, None, None] == 1)] *= 0.35
    if mouth is not None:
        sp = (np.abs(v[None] - (cy[:, None, None] + r * 0.6)) < size * 0.06) & \
             (np.abs(u[None] - cx[:, None, None]) < r * 0.4)
        img[sp & mouth[:, None, None]] *= 0.4
    img += rng.normal(0, 0.01, img.shape)
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def write_npz(path: Path, images, person, class_id, split, speaking=None) -> Path:
    n = len(images)
    meta = {"face_box": list(FACE_BOX), "people": ["brady", "watson"],
            "splits": ["train", "val", "test"]}
    np.savez(path, images=images, person=person.astype(np.int8), class_id=class_id.astype(np.int32),
             split=split.astype(np.int8), t_s=np.arange(n, dtype=np.float32),
             speaking=(np.zeros(n, bool) if speaking is None else speaking),
             ring=np.zeros(n, bool), face_px=np.full(n, 30, np.float32),
             crop_px=np.full(n, 39, np.float32), fill=np.zeros(n, np.float32),
             sharp_face=np.ones(n, np.float32), meta=np.array(json.dumps(meta)))
    return path


def blob_dataset(path: Path, n: int = 1200, size: int = 16, seed: int = 0) -> Path:
    """Six invented classes: 0-3 train, 4 val, 5 test; both identities in each."""
    rng = np.random.default_rng(seed)
    person = np.tile([0, 1], n // 2)
    class_id = np.repeat(np.arange(6), int(np.ceil(n / 6)))[:n]
    split = np.select([class_id <= 3, class_id == 4], [0, 1], 2)
    pose = rng.uniform(-1, 1, n)
    speaking = rng.random(n) < 0.35
    images = blob_images(person, pose, size, speaking, seed)
    write_npz(path, images, person, class_id, split, speaking)
    np.save(path.with_suffix(".pose.npy"), pose)
    return path
