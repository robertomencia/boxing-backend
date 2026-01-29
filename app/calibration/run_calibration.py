"""
Run calibration process:
1. Process all ground truth videos with current thresholds
2. Compare results with Aitor's annotations
3. Optimize thresholds to minimize error
4. Output optimal threshold values

Usage:
    python -m app.calibration.run_calibration
"""

import json
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.calibration.ground_truth import GROUND_TRUTH, VIDEO_FILES
from app.calibration.optimizer import (
    calculate_error,
    print_comparison,
    optimize_thresholds
)


def load_existing_results() -> dict:
    """Load existing CV results from stats folder."""
    stats_folder = project_root / "outputs" / "stats"
    results = {}

    for video_id, file_id in VIDEO_FILES.items():
        # Try to find the stats file
        stats_file = stats_folder / f"{file_id}.json"

        if stats_file.exists():
            with open(stats_file, "r") as f:
                data = json.load(f)
                results[video_id] = data
                print(f"✓ Loaded results for {video_id}")
        else:
            print(f"✗ No results found for {video_id} ({file_id})")

    return results


def calculate_current_accuracy(results: dict):
    """Calculate and print current accuracy for all videos."""
    print("\n" + "="*70)
    print("CURRENT ACCURACY vs AITOR'S GROUND TRUTH")
    print("="*70)

    total_error = 0
    for video_id in GROUND_TRUTH.keys():
        if video_id in results:
            print_comparison(results[video_id], video_id)
            error = calculate_error(results[video_id], GROUND_TRUTH[video_id])
            total_error += error
            print(f"\nError score: {error:.2f}")

    print(f"\n{'='*70}")
    print(f"TOTAL ERROR: {total_error:.2f}")
    print(f"{'='*70}")

    return total_error


def run_optimization(results: dict):
    """Run threshold optimization."""
    print("\n" + "="*70)
    print("RUNNING THRESHOLD OPTIMIZATION")
    print("="*70)
    print("\nThis may take a few minutes...")

    optimal_thresholds, final_error = optimize_thresholds(
        results,
        method="differential_evolution"
    )

    print("\n" + "="*70)
    print("OPTIMAL THRESHOLDS FOUND")
    print("="*70)

    for key, value in optimal_thresholds.items():
        print(f"    {key} = {value}")

    print(f"\nFinal error: {final_error:.2f}")

    # Save to file
    output_file = project_root / "app" / "calibration" / "optimal_thresholds.json"
    with open(output_file, "w") as f:
        json.dump(optimal_thresholds, f, indent=2)
    print(f"\nSaved to: {output_file}")

    # Print code to copy
    print("\n" + "="*70)
    print("COPY THIS CODE TO analyzer.py (line ~321):")
    print("="*70)
    print(f"""
    # Umbrales base OPTIMIZADOS (calibrados con datos de Aitor)
    BASE_PUNCH_COOLDOWN = {optimal_thresholds['BASE_PUNCH_COOLDOWN']}
    BASE_VEL_THRESHOLD = {optimal_thresholds['BASE_VEL_THRESHOLD']}
    BASE_DIST_THRESHOLD = {optimal_thresholds['BASE_DIST_THRESHOLD']}
    BASE_MIN_EXTENSION = {optimal_thresholds['BASE_MIN_EXTENSION']}
    BASE_HEAD_RADIUS = {optimal_thresholds['BASE_HEAD_RADIUS']}
    BASE_BODY_RADIUS = {optimal_thresholds['BASE_BODY_RADIUS']}
    BASE_BLOCK_THRESHOLD = {optimal_thresholds['BASE_BLOCK_THRESHOLD']}
""")

    return optimal_thresholds


def main():
    print("="*70)
    print("BOXING CV CALIBRATION TOOL")
    print("="*70)

    # Load existing results
    print("\nLoading existing CV results...")
    results = load_existing_results()

    if not results:
        print("\n⚠ No results found!")
        print("Please process the videos first and then run this script.")
        print("\nExpected video files:")
        for video_id, file_id in VIDEO_FILES.items():
            print(f"  - outputs/stats/{file_id}.json")
        return

    # Calculate current accuracy
    current_error = calculate_current_accuracy(results)

    # Ask user if they want to optimize
    print("\n" + "="*70)
    response = input("Run optimization to find better thresholds? [y/N]: ")

    if response.lower() == 'y':
        optimal = run_optimization(results)
    else:
        print("Skipping optimization.")


if __name__ == "__main__":
    main()
