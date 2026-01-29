"""
Reclassify events from existing JSON files using different thresholds.
This allows fast optimization without re-processing videos.
"""

import json
from typing import Dict, Tuple
from pathlib import Path


def reclassify_events(
    events: list,
    head_radius: float,
    body_radius: float,
    block_threshold: float
) -> Tuple[Dict, Dict]:
    """
    Reclassify events using new thresholds.

    Returns:
        Tuple of (blue_stats, red_stats)
    """
    stats = {
        "blue": {"total": 0, "impactos": 0, "cabeza": 0, "cuerpo": 0, "bloqueados": 0, "fallados": 0},
        "red": {"total": 0, "impactos": 0, "cabeza": 0, "cuerpo": 0, "bloqueados": 0, "fallados": 0}
    }

    close_impact_threshold = (head_radius + body_radius) / 2 + 20

    for event in events:
        boxer = event.get("boxer", "").lower()
        if boxer not in stats:
            continue

        features = event.get("features", {})
        dist_to_head = features.get("dist_to_head")
        dist_to_body = features.get("dist_to_body")

        # Si no hay features, usar clasificación original
        if dist_to_head is None or dist_to_body is None:
            original_type = event.get("type", "MISS")
            stats[boxer]["total"] += 1
            if original_type == "HEAD":
                stats[boxer]["impactos"] += 1
                stats[boxer]["cabeza"] += 1
            elif original_type == "BODY":
                stats[boxer]["impactos"] += 1
                stats[boxer]["cuerpo"] += 1
            elif original_type == "BLOCK":
                stats[boxer]["bloqueados"] += 1
            else:
                stats[boxer]["fallados"] += 1
            continue

        stats[boxer]["total"] += 1
        min_dist = min(dist_to_head, dist_to_body)

        # Reclasificar usando nuevos umbrales
        head_hit = dist_to_head < head_radius
        body_hit = dist_to_body < body_radius

        if head_hit:
            stats[boxer]["impactos"] += 1
            stats[boxer]["cabeza"] += 1
        elif body_hit and not head_hit:
            stats[boxer]["impactos"] += 1
            stats[boxer]["cuerpo"] += 1
        elif min_dist <= close_impact_threshold:
            stats[boxer]["impactos"] += 1
            if dist_to_head <= dist_to_body:
                stats[boxer]["cabeza"] += 1
            else:
                stats[boxer]["cuerpo"] += 1
        elif min_dist <= block_threshold:
            stats[boxer]["bloqueados"] += 1
        else:
            stats[boxer]["fallados"] += 1

    return stats["blue"], stats["red"]


def format_stats_for_comparison(blue_stats: Dict, red_stats: Dict) -> Dict:
    """Format stats to match the JSON output format."""
    return {
        "blue_boxer": {
            "total_golpes": blue_stats["total"],
            "impactos": blue_stats["impactos"],
            "cabeza": blue_stats["cabeza"],
            "cuerpo": blue_stats["cuerpo"],
            "bloqueados": blue_stats["bloqueados"],
            "fallados": blue_stats["fallados"],
        },
        "red_boxer": {
            "total_golpes": red_stats["total"],
            "impactos": red_stats["impactos"],
            "cabeza": red_stats["cabeza"],
            "cuerpo": red_stats["cuerpo"],
            "bloqueados": red_stats["bloqueados"],
            "fallados": red_stats["fallados"],
        }
    }


def load_and_reclassify(
    json_path: str,
    head_radius: float,
    body_radius: float,
    block_threshold: float
) -> Dict:
    """Load JSON file and reclassify events."""
    with open(json_path, "r") as f:
        data = json.load(f)

    events = data.get("events", [])
    blue_stats, red_stats = reclassify_events(
        events, head_radius, body_radius, block_threshold
    )

    return format_stats_for_comparison(blue_stats, red_stats)


if __name__ == "__main__":
    # Test reclassification
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from app.calibration.ground_truth import VIDEO_FILES

    project_root = Path(__file__).parent.parent.parent

    # Test with different thresholds
    test_thresholds = [
        (100, 60, 120),   # Current
        (130, 50, 130),   # More head, less body
        (90, 70, 110),    # Less head, more body
    ]

    for head_r, body_r, block_t in test_thresholds:
        print(f"\n{'='*60}")
        print(f"HEAD_RADIUS={head_r}, BODY_RADIUS={body_r}, BLOCK={block_t}")
        print("="*60)

        for video_id, file_id in VIDEO_FILES.items():
            json_path = project_root / "outputs" / "stats" / f"{file_id}.json"
            if json_path.exists():
                result = load_and_reclassify(str(json_path), head_r, body_r, block_t)
                print(f"\n{video_id}:")
                print(f"  Blue: H={result['blue_boxer']['cabeza']}, B={result['blue_boxer']['cuerpo']}")
                print(f"  Red:  H={result['red_boxer']['cabeza']}, B={result['red_boxer']['cuerpo']}")
