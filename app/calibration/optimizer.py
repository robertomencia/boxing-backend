"""
Threshold Optimizer for Boxing Analysis

Uses scipy.optimize to find the best thresholds that minimize
the error between CV predictions and Aitor's ground truth.

This is NOT machine learning - it's parameter optimization.
But it's effective when you only have aggregate totals (not per-frame labels).
"""

import numpy as np
from scipy.optimize import minimize, differential_evolution
from typing import Dict, Tuple
import json
import os

from app.calibration.ground_truth import GROUND_TRUTH, VIDEO_FILES


def calculate_error(cv_results: Dict, ground_truth: Dict) -> float:
    """
    Calculate weighted error between CV results and ground truth.

    Weights are tuned to prioritize:
    1. Head/Body ratio (most important - this is the main problem)
    2. Total impacts
    3. Total punches
    """
    error = 0.0

    for boxer in ["blue", "red"]:
        gt = ground_truth[boxer]
        cv = cv_results.get(f"{boxer}_boxer", {})

        # Map CV fields to ground truth fields
        cv_total = cv.get("total_golpes", 0)
        cv_impacts = cv.get("impactos", 0)
        cv_head = cv.get("cabeza", 0)
        cv_body = cv.get("cuerpo", 0)
        cv_block = cv.get("bloqueados", 0)

        gt_total = gt["total_punches"]
        gt_impacts = gt["impacts"]
        gt_head = gt["head"]
        gt_body = gt["body"]
        gt_block = gt["block"]

        # Avoid division by zero
        eps = 1e-6

        # Error components with weights
        # 1. Head accuracy (weight: 3.0) - CRITICAL
        head_error = abs(cv_head - gt_head) / (gt_head + eps)

        # 2. Body accuracy (weight: 3.0) - CRITICAL
        body_error = abs(cv_body - gt_body) / (gt_body + eps)

        # 3. Head/Body ratio error (weight: 2.0)
        gt_ratio = gt_head / (gt_body + eps)
        cv_ratio = cv_head / (cv_body + eps)
        ratio_error = abs(cv_ratio - gt_ratio) / (gt_ratio + eps)

        # 4. Total impacts accuracy (weight: 1.5)
        impacts_error = abs(cv_impacts - gt_impacts) / (gt_impacts + eps)

        # 5. Total punches accuracy (weight: 1.0)
        total_error = abs(cv_total - gt_total) / (gt_total + eps)

        # 6. Block accuracy (weight: 0.5)
        block_error = abs(cv_block - gt_block) / (gt_block + eps)

        # Weighted sum
        boxer_error = (
            3.0 * head_error +
            3.0 * body_error +
            2.0 * ratio_error +
            1.5 * impacts_error +
            1.0 * total_error +
            0.5 * block_error
        )

        error += boxer_error

    return error


def evaluate_thresholds(
    thresholds: np.ndarray,
    video_results: Dict[str, Dict]
) -> float:
    """
    Evaluate a set of thresholds against all videos.

    thresholds = [
        PUNCH_COOLDOWN,      # 0
        VEL_THRESHOLD,       # 1
        DIST_THRESHOLD,      # 2
        MIN_EXTENSION,       # 3
        HEAD_RADIUS,         # 4
        BODY_RADIUS,         # 5
        BLOCK_THRESHOLD,     # 6
    ]
    """
    total_error = 0.0

    for video_id, gt in GROUND_TRUTH.items():
        if video_id in video_results:
            cv = video_results[video_id]
            error = calculate_error(cv, gt)
            total_error += error

    return total_error


def optimize_thresholds(
    video_results: Dict[str, Dict],
    method: str = "differential_evolution"
) -> Tuple[Dict, float]:
    """
    Find optimal thresholds using optimization.

    Args:
        video_results: Dict mapping video_id to CV results
        method: "differential_evolution" (global) or "nelder-mead" (local)

    Returns:
        Tuple of (optimal_thresholds_dict, final_error)
    """

    # Bounds for each threshold (for 1080p reference)
    # [min, max]
    bounds = [
        (30, 60),      # PUNCH_COOLDOWN (frames)
        (20, 60),      # VEL_THRESHOLD (pixels)
        (100, 200),    # DIST_THRESHOLD (pixels)
        (0.4, 0.7),    # MIN_EXTENSION (ratio)
        (70, 150),     # HEAD_RADIUS (pixels)
        (40, 120),     # BODY_RADIUS (pixels)
        (90, 180),     # BLOCK_THRESHOLD (pixels)
    ]

    def objective(x):
        return evaluate_thresholds(x, video_results)

    if method == "differential_evolution":
        # Global optimization - slower but finds global minimum
        result = differential_evolution(
            objective,
            bounds,
            maxiter=100,
            seed=42,
            disp=True,
            workers=1,  # Single thread (Windows compatibility)
            updating='immediate'
        )
    else:
        # Local optimization - faster but may get stuck
        x0 = np.array([45, 35, 140, 0.55, 100, 60, 120])  # Current values
        result = minimize(
            objective,
            x0,
            method='Nelder-Mead',
            options={'maxiter': 1000, 'disp': True}
        )

    optimal = result.x

    optimal_thresholds = {
        "BASE_PUNCH_COOLDOWN": int(round(optimal[0])),
        "BASE_VEL_THRESHOLD": int(round(optimal[1])),
        "BASE_DIST_THRESHOLD": int(round(optimal[2])),
        "BASE_MIN_EXTENSION": round(optimal[3], 2),
        "BASE_HEAD_RADIUS": int(round(optimal[4])),
        "BASE_BODY_RADIUS": int(round(optimal[5])),
        "BASE_BLOCK_THRESHOLD": int(round(optimal[6])),
    }

    return optimal_thresholds, result.fun


def print_comparison(cv_results: Dict, video_id: str):
    """Print comparison between CV and ground truth for a video."""
    gt = GROUND_TRUTH.get(video_id)
    if not gt:
        print(f"No ground truth for {video_id}")
        return

    print(f"\n{'='*60}")
    print(f"Video: {video_id}")
    print(f"{'='*60}")

    for boxer in ["blue", "red"]:
        gt_data = gt[boxer]
        cv_data = cv_results.get(f"{boxer}_boxer", {})

        print(f"\n{boxer.upper()} BOXER:")
        print(f"{'Metric':<20} {'Aitor':<10} {'CV':<10} {'Accuracy':<10}")
        print("-" * 50)

        metrics = [
            ("Total punches", "total_punches", "total_golpes"),
            ("Impacts", "impacts", "impactos"),
            ("Head", "head", "cabeza"),
            ("Body", "body", "cuerpo"),
            ("Block", "block", "bloqueados"),
        ]

        for name, gt_key, cv_key in metrics:
            gt_val = gt_data.get(gt_key, 0)
            cv_val = cv_data.get(cv_key, 0)
            acc = (cv_val / gt_val * 100) if gt_val > 0 else 0
            print(f"{name:<20} {gt_val:<10} {cv_val:<10} {acc:.1f}%")


if __name__ == "__main__":
    # Example usage - would need to run videos first to get results
    print("Threshold Optimizer")
    print("Run videos first with current thresholds, then optimize.")
