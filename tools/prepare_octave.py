#!/usr/bin/env python3
"""Prepare normalized SIFT correspondences and a five-point MSAC baseline for Octave."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import savemat
from scipy.spatial.transform import Rotation


def load_config():
    return json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())


def pairs_for_frame(left_path, right_path, cfg):
    detector = cv2.SIFT_create(nfeatures=cfg["features_per_view"])
    left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise ValueError(f"Could not read stereo pair {left_path} and {right_path}")
    points1, d1 = detector.detectAndCompute(left, None)
    points2, d2 = detector.detectAndCompute(right, None)
    if d1 is None or d2 is None:
        return np.empty((0, 4))
    limit = cfg["features_per_view"]
    points1, d1 = points1[:limit], d1[:limit]
    points2, d2 = points2[:limit], d2[:limit]
    center = np.asarray(cfg["principal_point_px"])
    focal = cfg["focal_length_px"]
    xy1 = (np.array([p.pt for p in points1]) - center) / focal
    xy2 = (np.array([p.pt for p in points2]) - center) / focal
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), np.finfo(np.float32).eps)
    d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), np.finfo(np.float32).eps)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    k = cfg["descriptor_neighbors"]
    forward = matcher.knnMatch(d1, d2, k=min(len(d2), k))
    backward = matcher.knnMatch(d2, d1, k=min(len(d1), k))
    pairs = [(m.queryIdx, m.trainIdx) for group in forward for m in group]
    pairs.extend((m.trainIdx, m.queryIdx) for group in backward for m in group)
    indices = np.asarray(pairs)
    return np.column_stack((xy1[indices[:, 0]], xy2[indices[:, 1]]))


def dropout_mask(count, cfg):
    missing = np.zeros(count, dtype=bool)
    for start, length in zip(cfg["dropout_starts_zero_based"], cfg["dropout_lengths"]):
        if start < 1 or start + length + cfg["recovery_frames"] > count:
            raise ValueError("Test clip too short for a configured outage and recovery")
        missing[start : start + length] = True
    return missing


def estimate_window(matches, begin, end, cfg):
    pixels = np.concatenate(matches[begin : end + 1]) * cfg["focal_length_px"]
    _, first_seen = np.unique(pixels, axis=0, return_index=True)
    pixels = pixels[np.sort(first_seen)]
    if len(pixels) < 5:
        return None
    K = np.diag([cfg["focal_length_px"], cfg["focal_length_px"], 1.0])
    params = cv2.UsacParams()
    params.score = cv2.SCORE_METHOD_MSAC
    params.sampler = cv2.SAMPLING_UNIFORM
    params.threshold = cfg["baseline_threshold_px"]
    params.maxIterations = cfg["baseline_iterations"]
    params.confidence = cfg["baseline_confidence"]
    params.randomGeneratorState = cfg["random_seed"] + end
    x = np.ascontiguousarray(pixels[:, :2])
    y = np.ascontiguousarray(pixels[:, 2:])
    E, mask = cv2.findEssentialMat(x, y, K, K, None, None, params)
    if E is None or E.shape != (3, 3) or mask is None or np.count_nonzero(mask) < 5:
        return None
    support, camera_rotation, _, _ = cv2.recoverPose(E, x, y, K, mask=mask.copy())
    if support <= 0.5 * np.count_nonzero(mask):
        return None
    return camera_rotation


def compare_msac(matches, cfg, missing, previous_windows):
    count = len(matches)
    estimates = np.empty((3, 3, count))
    updated = np.zeros((count, 1), dtype=bool)
    previous_gap = -1
    rotation = np.eye(3)
    for end, candidates in enumerate(matches):
        if missing[end]:
            previous_gap = end
        elif candidates.size:
            begin = max(previous_gap + 1, end - cfg["window_frames"] + 1)
            if (begin, end) not in previous_windows:
                previous_windows[begin, end] = estimate_window(matches, begin, end, cfg)
            estimate = previous_windows[begin, end]
            if estimate is not None:
                rotation = estimate
                updated[end] = True
        estimates[:, :, end] = rotation
    angles = Rotation.from_matrix(np.moveaxis(estimates, 2, 0)).as_euler("xyz", degrees=True)
    return {"rotations": estimates, "angles": angles, "updated": updated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config()
    cv2.setNumThreads(1)
    package = {"backend": f"OpenCV {cv2.__version__} SIFT and five-point MSAC"}
    for split in ("dev", "test"):
        directory = args.data / split
        left = sorted(directory.glob("*_left.jpg"))
        frames = np.array([int(path.name.split("_")[0]) for path in left])
        if not len(frames) or not np.all(np.diff(frames) == 1):
            raise ValueError(f"Expected a contiguous stereo clip in {directory}")
        right = [directory / f"{frame:03d}_right_drift.jpg" for frame in frames]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            matches = list(pool.map(lambda pair: pairs_for_frame(*pair, cfg), zip(left, right)))
        windows = {}
        baseline = compare_msac(matches, cfg, np.zeros(len(frames), dtype=bool), windows)
        cells = np.empty((len(matches), 1), dtype=object)
        for i, frame in enumerate(matches):
            cells[i, 0] = frame
        package[f"{split}_matches"] = cells
        package[f"{split}_frames"] = frames[:, None]
        package[f"{split}_drive"] = (directory / "drive.txt").read_text().strip()
        package[f"{split}_msac"] = baseline
        if split == "test":
            package["dropout_msac"] = compare_msac(matches, cfg, dropout_mask(len(frames), cfg), windows)
        print(f"{split}: {len(frames)} frames, median {np.median(list(map(len, matches))):.0f} candidates",
              flush=True)
    package["config_json"] = json.dumps(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(args.output, package, do_compression=True)


if __name__ == "__main__":
    main()
