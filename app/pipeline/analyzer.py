import cv2
import json
import numpy as np
import os
import sys
import tensorflow as tf
import tensorflow_hub as hub
from collections import defaultdict
from app.pipeline.overlay import (
    draw_skeleton, draw_keypoints, draw_bbox, draw_impact,
    draw_header, draw_boxer_label, draw_glove_tracking,
    draw_head_marker, draw_left_sidebar, draw_right_sidebar,
    draw_direction_indicator, draw_punch_direction
)
from app.pipeline.zones import head_zone, body_zone

# Load pose detection model
print("[ANALYZER] Loading pose detection model...", flush=True)
_detection_model = hub.load("https://tfhub.dev/google/movenet/multipose/lightning/1")
_detection_fn = _detection_model.signatures['serving_default']
print("[ANALYZER] Pose detection model loaded successfully", flush=True)

# Keypoint indices (17-point skeleton format)
# 0: head, 1-4: face features, 5-6: shoulders, 7-8: elbows, 
# 9-10: wrists, 11-12: hips, 13-16: legs


def detect_poses(frame):
    """
    Detect poses in a frame.
    Returns list of (keypoints, bbox, confidence) for each detected person.
    """
    h, w = frame.shape[:2]

    # Prepare frame for detection
    input_size = 256
    input_frame = cv2.resize(frame, (input_size, input_size))
    input_tensor = tf.expand_dims(input_frame, axis=0)
    input_tensor = tf.cast(input_tensor, tf.int32)

    # Run detection
    outputs = _detection_fn(input_tensor)
    keypoints_with_scores = outputs['output_0'].numpy()[0]

    results = []

    for person_idx in range(keypoints_with_scores.shape[0]):
        person_data = keypoints_with_scores[person_idx]

        # Extract skeleton points and confidence scores
        kp_data = person_data[:51].reshape(17, 3)
        bbox_data = person_data[51:56]

        # Validate detection quality
        avg_confidence = np.mean(kp_data[:, 2])
        if avg_confidence < 0.15:
            continue

        # Convert skeleton points to pixel coordinates
        keypoints = np.zeros((17, 2), dtype=np.float32)
        for i in range(17):
            y_norm, x_norm, conf = kp_data[i]
            if conf > 0.1:  # Only use confident keypoints
                keypoints[i] = [x_norm * w, y_norm * h]
            else:
                keypoints[i] = [np.nan, np.nan]

        # Convert bbox from normalized to pixel coordinates
        ymin, xmin, ymax, xmax, bbox_score = bbox_data
        bbox = np.array([
            xmin * w,  # x1
            ymin * h,  # y1
            xmax * w,  # x2
            ymax * h   # y2
        ])

        # If bbox is invalid, calculate from keypoints
        valid_kps = keypoints[~np.isnan(keypoints).any(axis=1)]
        if len(valid_kps) > 0 and (bbox[2] - bbox[0] < 10 or bbox[3] - bbox[1] < 10):
            padding = 20
            bbox = np.array([
                max(0, np.min(valid_kps[:, 0]) - padding),
                max(0, np.min(valid_kps[:, 1]) - padding),
                min(w, np.max(valid_kps[:, 0]) + padding),
                min(h, np.max(valid_kps[:, 1]) + padding)
            ])

        results.append({
            'keypoints': keypoints,
            'bbox': bbox,
            'confidence': avg_confidence
        })

    return results


def calculate_metrics(kps, prev_kps, prev_body_center, fps=30):
    """Calculate real-time metrics from keypoints"""
    metrics = {
        "left_hand_vel": 0.0,
        "right_hand_vel": 0.0,
        "punch_height": 0.5,
        "move_speed": 0.0,
        "power_index": 0.0,
        "stance_width": 0.5
    }

    if kps is None or len(kps) < 17:
        return metrics, None

    # Extract body position points
    left_wrist = kps[9]
    right_wrist = kps[10]
    left_hip = kps[11]
    right_hip = kps[12]
    left_ankle = kps[15]
    right_ankle = kps[16]
    head = kps[0]
    left_shoulder = kps[5]
    right_shoulder = kps[6]

    # Calculate body center
    if not np.any(np.isnan(left_hip)) and not np.any(np.isnan(right_hip)):
        body_center = (left_hip + right_hip) / 2
    else:
        body_center = None

    # Hand velocities
    if prev_kps is not None:
        prev_left = prev_kps[9]
        prev_right = prev_kps[10]

        if not np.any(np.isnan(left_wrist)) and not np.any(np.isnan(prev_left)):
            metrics["left_hand_vel"] = np.linalg.norm(left_wrist - prev_left) * (fps / 30.0)

        if not np.any(np.isnan(right_wrist)) and not np.any(np.isnan(prev_right)):
            metrics["right_hand_vel"] = np.linalg.norm(right_wrist - prev_right) * (fps / 30.0)

    # Punch height (normalized 0-1 based on shoulder to hip range)
    if not np.any(np.isnan(left_shoulder)) and not np.any(np.isnan(left_hip)):
        torso_height = abs(left_hip[1] - left_shoulder[1])
        if torso_height > 0:
            avg_hand_y = 0
            count = 0
            if not np.any(np.isnan(left_wrist)) and left_wrist[1] > 0:
                avg_hand_y += left_wrist[1]
                count += 1
            if not np.any(np.isnan(right_wrist)) and right_wrist[1] > 0:
                avg_hand_y += right_wrist[1]
                count += 1
            if count > 0:
                avg_hand_y /= count
                # Higher punch = lower Y value
                metrics["punch_height"] = 1.0 - min(max((avg_hand_y - left_shoulder[1]) / torso_height, 0), 1.0)

    # Move speed (body center movement)
    if body_center is not None and prev_body_center is not None:
        metrics["move_speed"] = np.linalg.norm(body_center - prev_body_center) * (fps / 30.0)

    # Power index (combination of hand velocity and body movement)
    max_hand_vel = max(metrics["left_hand_vel"], metrics["right_hand_vel"])
    metrics["power_index"] = min(max_hand_vel * 1.5 + metrics["move_speed"] * 0.5, 100)

    # Stance width (normalized based on hip width)
    if not np.any(np.isnan(left_ankle)) and not np.any(np.isnan(right_ankle)):
        if not np.any(np.isnan(left_hip)) and not np.any(np.isnan(right_hip)):
            hip_width = abs(right_hip[0] - left_hip[0])
            if hip_width > 0:
                ankle_width = abs(right_ankle[0] - left_ankle[0])
                metrics["stance_width"] = min(ankle_width / (hip_width * 2.5), 1.0)

    return metrics, body_center


def get_dominant_color(frame, box, kps):
    """
    Detect the dominant color of a person's torso (shirt area).
    Returns: 'red', 'blue', or 'unknown'
    """
    x1, y1, x2, y2 = map(int, box)

    # Try to use shoulder keypoints for better torso detection
    left_shoulder = kps[5] if len(kps) > 5 else None
    right_shoulder = kps[6] if len(kps) > 6 else None
    left_hip = kps[11] if len(kps) > 11 else None
    right_hip = kps[12] if len(kps) > 12 else None

    # Define torso region
    if (left_shoulder is not None and right_shoulder is not None and
        not np.any(np.isnan(left_shoulder)) and not np.any(np.isnan(right_shoulder)) and
        left_hip is not None and not np.any(np.isnan(left_hip))):
        # Use keypoints for precise torso area
        torso_x1 = max(0, int(min(left_shoulder[0], right_shoulder[0]) - 10))
        torso_x2 = min(frame.shape[1], int(max(left_shoulder[0], right_shoulder[0]) + 10))
        torso_y1 = max(0, int(min(left_shoulder[1], right_shoulder[1])))
        torso_y2 = min(frame.shape[0], int(left_hip[1]))
    else:
        # Fallback: use center of bounding box
        box_w = x2 - x1
        box_h = y2 - y1
        torso_x1 = x1 + int(box_w * 0.25)
        torso_x2 = x1 + int(box_w * 0.75)
        torso_y1 = y1 + int(box_h * 0.2)
        torso_y2 = y1 + int(box_h * 0.5)

    # Ensure valid region
    if torso_x2 <= torso_x1 or torso_y2 <= torso_y1:
        return 'unknown', 0

    # Extract torso region
    torso_region = frame[torso_y1:torso_y2, torso_x1:torso_x2]

    if torso_region.size == 0:
        return 'unknown', 0

    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)

    # Define color ranges in HSV
    # Red has two ranges (wraps around 0)
    red_lower1 = np.array([0, 100, 100])
    red_upper1 = np.array([10, 255, 255])
    red_lower2 = np.array([160, 100, 100])
    red_upper2 = np.array([180, 255, 255])

    # Blue range
    blue_lower = np.array([100, 100, 100])
    blue_upper = np.array([130, 255, 255])

    # Create masks
    red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
    red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)

    # Count pixels
    red_pixels = cv2.countNonZero(red_mask)
    blue_pixels = cv2.countNonZero(blue_mask)
    total_pixels = torso_region.shape[0] * torso_region.shape[1]

    # Determine dominant color (need at least 10% coverage)
    min_coverage = total_pixels * 0.08

    if red_pixels > blue_pixels and red_pixels > min_coverage:
        return 'red', red_pixels / total_pixels
    elif blue_pixels > red_pixels and blue_pixels > min_coverage:
        return 'blue', blue_pixels / total_pixels
    else:
        return 'unknown', 0


def analyze_video(input_path, output_video, output_json):
    """Función principal de análisis de video con overlay profesional"""
    # Asegurar que las carpetas de salida existen
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[ANALYZER] Starting analysis: {total_frames} frames @ {fps:.1f} fps", flush=True)
    sys.stdout.flush()

    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[ANALYZER] Starting analysis: {total_frames} frames @ {fps:.1f} fps", flush=True)
    sys.stdout.flush()

    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # Track per-position stats (left=0, right=1)
    stats = [defaultdict(int), defaultdict(int)]

    # Event log - lista de todos los golpes con timestamps
    events = []

    # Previous frame data for both boxers
    prev_hands = [
        {"left": None, "right": None},
        {"left": None, "right": None}
    ]
    prev_kps = [None, None]
    prev_body_center = [None, None]
    prev_vel = [{"left": 0.0, "right": 0.0}, {"left": 0.0, "right": 0.0}]
    prev_dist_center = [None, None]
    last_punch_frame = [{"left": -999, "right": -999}, {"left": -999, "right": -999}]

    # Persistencia de boxeadores - guardar última detección válida
    last_valid_red = None  # (box, kps, frame_detected)
    last_valid_blue = None
    PERSISTENCE_FRAMES = 15  # Keep boxer visible for N frames without detection

    frame_count = 0
    MIN_BBOX_AREA = 8000

    # Initialize analysis parameters
    REFERENCE_HEIGHT = 1080
    REFERENCE_BOXER_SIZE = 200

    # Scale parameters based on video resolution
    scale_factor = h / REFERENCE_HEIGHT

    # Base parameters
    BASE_PUNCH_COOLDOWN = 50
    BASE_VEL_THRESHOLD = 35
    BASE_DIST_THRESHOLD = 150
    BASE_MIN_EXTENSION = 0.50
    BASE_HEAD_RADIUS = 115
    BASE_BODY_RADIUS = 50
    BASE_BLOCK_THRESHOLD = 135

    # Apply scaling
    PUNCH_COOLDOWN = int(BASE_PUNCH_COOLDOWN)
    PUNCH_VEL_THRESHOLD = BASE_VEL_THRESHOLD * scale_factor
    PUNCH_DIST_THRESHOLD = BASE_DIST_THRESHOLD * scale_factor
    MIN_EXTENSION = BASE_MIN_EXTENSION
    HEAD_RADIUS = BASE_HEAD_RADIUS * scale_factor
    BODY_RADIUS = BASE_BODY_RADIUS * scale_factor
    BLOCK_THRESHOLD = BASE_BLOCK_THRESHOLD * scale_factor

    print(f"[ANALYZER] Detection parameters initialized (scale={scale_factor:.2f})", flush=True)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        current_time = frame_count / fps

        if frame_count % 30 == 0:
            print(f"[ANALYZER] Processing frame {frame_count}/{total_frames} ({100*frame_count/total_frames:.1f}%)", flush=True)
            sys.stdout.flush()

        # Draw header
        frame = draw_header(frame, current_time, frame_count, total_frames)

        # Detect poses
        detections = detect_poses(frame)

        if not detections:
            out.write(frame)
            continue

        # Extract skeleton points and detection boxes
        kps = np.array([d['keypoints'] for d in detections])
        boxes = np.array([d['bbox'] for d in detections])

        # DETECT BOXERS BY COLOR (red and blue shirts)
        # Additional filters: must be standing (not sitting), in center of frame
        red_candidates = []
        blue_candidates = []

        for i in range(len(detections)):
            box = boxes[i]
            area = (box[2] - box[0]) * (box[3] - box[1])
            box_center_x = (box[0] + box[2]) / 2
            box_center_y = (box[1] + box[3]) / 2
            box_height = box[3] - box[1]
            box_width = box[2] - box[0]

            # Must be large enough
            if area < MIN_BBOX_AREA:
                continue

            # FILTER 1: Must be in central horizontal zone (not at far edges)
            margin_x = w * 0.08  # 8% margin
            if box_center_x < margin_x or box_center_x > w - margin_x:
                continue

            # FILTER 2: Aspect ratio check - standing person is taller than wide
            aspect_ratio = box_height / box_width if box_width > 0 else 0
            if aspect_ratio < 0.9:  # Más permisivo - boxeadores agachados tienen ratio menor
                continue

            # FILTER 3: Bottom of bbox should be in lower 70% of frame (feet on ground)
            if box[3] < h * 0.4:  # If bottom edge is too high, skip
                continue

            # FILTER 4: Top of bbox shouldn't be too low (not just legs)
            if box[1] > h * 0.5:  # If top edge is in bottom half, skip
                continue

            # Detect shirt color
            detected_color, confidence = get_dominant_color(frame, box, kps[i])

            if detected_color == 'red':
                red_candidates.append((i, confidence, area, box_center_x))
            elif detected_color == 'blue':
                blue_candidates.append((i, confidence, area, box_center_x))

        # Select best candidates - prefer larger area and better color confidence
        red_boxer = None
        blue_boxer = None

        if red_candidates:
            # Sort by confidence * area (prefer confident + large)
            red_candidates.sort(key=lambda x: x[1] * x[2], reverse=True)
            red_boxer = red_candidates[0][0]

        if blue_candidates:
            blue_candidates.sort(key=lambda x: x[1] * x[2], reverse=True)
            blue_boxer = blue_candidates[0][0]

        # FILTER 5: If both detected, they should be relatively close to each other
        # (both in the ring, not one in ring and one in audience)
        if red_boxer is not None and blue_boxer is not None:
            red_center_x = (boxes[red_boxer][0] + boxes[red_boxer][2]) / 2
            blue_center_x = (boxes[blue_boxer][0] + boxes[blue_boxer][2]) / 2
            horizontal_distance = abs(red_center_x - blue_center_x)

            # If they're too far apart (more than 70% of frame width), something's wrong
            if horizontal_distance > w * 0.7:
                # Keep the one closer to center, discard the other
                frame_center = w / 2
                red_dist_to_center = abs(red_center_x - frame_center)
                blue_dist_to_center = abs(blue_center_x - frame_center)

                if red_dist_to_center > blue_dist_to_center:
                    red_boxer = None
                else:
                    blue_boxer = None

        # Use persistence if boxer is not detected in current frame
        if red_boxer is not None:
            last_valid_red = (boxes[red_boxer].copy(), kps[red_boxer].copy(), frame_count)
        elif last_valid_red is not None and (frame_count - last_valid_red[2]) <= PERSISTENCE_FRAMES:
            # Use last valid detection
            boxes = np.vstack([boxes, [last_valid_red[0]]]) if len(boxes) > 0 else np.array([last_valid_red[0]])
            kps = np.vstack([kps, [last_valid_red[1]]]) if len(kps) > 0 else np.array([last_valid_red[1]])
            red_boxer = len(boxes) - 1

        if blue_boxer is not None:
            last_valid_blue = (boxes[blue_boxer].copy(), kps[blue_boxer].copy(), frame_count)
        elif last_valid_blue is not None and (frame_count - last_valid_blue[2]) <= PERSISTENCE_FRAMES:
            # Use last valid detection
            boxes = np.vstack([boxes, [last_valid_blue[0]]]) if len(boxes) > 0 else np.array([last_valid_blue[0]])
            kps = np.vstack([kps, [last_valid_blue[1]]]) if len(kps) > 0 else np.array([last_valid_blue[1]])
            blue_boxer = len(boxes) - 1

        # Need both boxers detected
        if red_boxer is None or blue_boxer is None:
            out.write(frame)
            continue

        # Build boxer data - RED is position 0, BLUE is position 1
        all_kps = [kps[red_boxer], kps[blue_boxer]]
        all_boxes = [boxes[red_boxer], boxes[blue_boxer]]

        colors = [(0, 0, 255), (255, 0, 0)]  # BGR: Red, Blue
        labels = ["RED", "BLUE"]

        # Create boxer_data structure for easier access
        boxer_data = [
            {
                "index": red_boxer,
                "box": all_boxes[0],
                "kps": all_kps[0],
                "color": "red"
            },
            {
                "index": blue_boxer,
                "box": all_boxes[1],
                "kps": all_kps[1],
                "color": "blue"
            }
        ]

        # Process each boxer
        current_metrics = [{}, {}]

        for position in range(2):
            boxer = boxer_data[position]
            i = boxer["index"]
            bbox = boxer["box"]
            boxer_kps = boxer["kps"]
            color = colors[position]
            label = labels[position]

            # Calculate metrics
            metrics, body_center = calculate_metrics(
                boxer_kps,
                prev_kps[position],
                prev_body_center[position],
                fps
            )
            current_metrics[position] = metrics
            prev_body_center[position] = body_center

            # Draw
            frame = draw_bbox(frame, bbox, color, 3)
            frame = draw_boxer_label(frame, bbox, label, color)
            frame = draw_skeleton(frame, boxer_kps, color, 2)
            frame = draw_keypoints(frame, boxer_kps, color, 4)
            frame = draw_head_marker(frame, boxer_kps, color)

            # Get both hands
            left_hand = boxer_kps[9] if len(boxer_kps) > 9 else None
            right_hand = boxer_kps[10] if len(boxer_kps) > 10 else None

            frame = draw_glove_tracking(frame, left_hand, right_hand, color)

            # Store current keypoints for next frame
            prev_kps[position] = boxer_kps.copy()

        # Punch detection for both boxers, both hands
        for position in range(2):
            boxer = boxer_data[position]
            boxer_kps = boxer["kps"]
            color = colors[position]

            opponent_position = 1 - position
            opponent_kps = boxer_data[opponent_position]["kps"]

            # Get opponent head position
            rival_head = opponent_kps[0] if not np.any(np.isnan(opponent_kps[0])) else None

            # Get opponent body position
            rival_body = None
            left_shoulder = opponent_kps[5] if not np.any(np.isnan(opponent_kps[5])) else None
            right_shoulder = opponent_kps[6] if not np.any(np.isnan(opponent_kps[6])) else None
            left_hip = opponent_kps[11] if not np.any(np.isnan(opponent_kps[11])) else None
            right_hip = opponent_kps[12] if not np.any(np.isnan(opponent_kps[12])) else None

            # Calculate body center
            torso_points = []
            if left_shoulder is not None:
                torso_points.append(left_shoulder)
            if right_shoulder is not None:
                torso_points.append(right_shoulder)
            if left_hip is not None:
                torso_points.append(left_hip)
            if right_hip is not None:
                torso_points.append(right_hip)

            if len(torso_points) >= 2:
                rival_body = np.mean(torso_points, axis=0)
            elif left_shoulder is not None:
                # Fallback: usar hombro pero desplazado hacia abajo
                rival_body = left_shoulder + np.array([0, 50])  # 50px más abajo

            hand_configs = {
                "left": {"wrist": 9, "elbow": 7, "shoulder": 5},
                "right": {"wrist": 10, "elbow": 8, "shoulder": 6}
            }

            for hand_name, config in hand_configs.items():
                wrist_idx = config["wrist"]
                elbow_idx = config["elbow"]
                shoulder_idx = config["shoulder"]

                hand = boxer_kps[wrist_idx] if len(boxer_kps) > wrist_idx else None
                elbow = boxer_kps[elbow_idx] if len(boxer_kps) > elbow_idx else None
                shoulder = boxer_kps[shoulder_idx] if len(boxer_kps) > shoulder_idx else None

                if hand is None or np.any(np.isnan(hand)) or hand[0] <= 0 or hand[1] <= 0:
                    continue

                if prev_hands[position][hand_name] is None:
                    prev_hands[position][hand_name] = hand.copy()
                    continue

                vel = np.linalg.norm(hand - prev_hands[position][hand_name])
                prev_hands[position][hand_name] = hand.copy()
                prev_vel[position][hand_name] = vel

                if frame_count - last_punch_frame[position][hand_name] < PUNCH_COOLDOWN:
                    continue

                dist_center = None
                dist_to_head = None
                if rival_body is not None:
                    dist_center = np.linalg.norm(hand - rival_body)
                if rival_head is not None:
                    dist_to_head = np.linalg.norm(hand - rival_head)

                arm_extended = True
                if (shoulder is not None and elbow is not None and
                    not np.any(np.isnan(shoulder)) and not np.any(np.isnan(elbow))):
                    upper_arm = np.linalg.norm(elbow - shoulder)
                    forearm = np.linalg.norm(hand - elbow)
                    full_extension = np.linalg.norm(hand - shoulder)

                    if upper_arm + forearm > 0:
                        extension_ratio = full_extension / (upper_arm + forearm)
                        arm_extended = extension_ratio > MIN_EXTENSION

                min_dist = min(dist_center if dist_center else 999, dist_to_head if dist_to_head else 999)

                if (vel > PUNCH_VEL_THRESHOLD and
                    min_dist < PUNCH_DIST_THRESHOLD and
                    arm_extended):

                    if prev_dist_center[position] is not None and dist_center is not None:
                        if dist_center > prev_dist_center[position] - 3:
                            prev_dist_center[position] = dist_center
                            continue

                    # Check impact zones
                    head_hit = rival_head is not None and head_zone(hand, rival_head, radius=HEAD_RADIUS)
                    body_hit = rival_body is not None and body_zone(hand, rival_body, radius=BODY_RADIUS)

                    last_punch_frame[position][hand_name] = frame_count
                    stats[position]["total"] += 1
                    label = "MISS"

                    # Calculate extension ratio
                    extension_ratio = 0.0
                    if (shoulder is not None and elbow is not None and
                        not np.any(np.isnan(shoulder)) and not np.any(np.isnan(elbow))):
                        upper_arm = np.linalg.norm(elbow - shoulder)
                        forearm = np.linalg.norm(hand - elbow)
                        full_extension = np.linalg.norm(hand - shoulder)
                        if upper_arm + forearm > 0:
                            extension_ratio = full_extension / (upper_arm + forearm)

                    # Create event record
                    event = {
                        "frame": int(frame_count),
                        "time_seconds": round(float(current_time), 2),
                        "time_formatted": f"{int(current_time // 60):02d}:{current_time % 60:05.2f}",
                        "boxer": labels[position].lower(),
                        "hand": hand_name,
                        "velocity": round(float(vel), 1),
                        "distance": round(float(min_dist), 1),
                        "position": {
                            "x": round(float(hand[0]), 1),
                            "y": round(float(hand[1]), 1)
                        },
                        # Additional metrics
                        "features": {
                            "dist_to_head": round(float(dist_to_head), 1) if dist_to_head else None,
                            "dist_to_body": round(float(dist_center), 1) if dist_center else None,
                            "extension_ratio": round(float(extension_ratio), 3),
                        }
                    }

                    # Classify punch type: HEAD, BODY, BLOCK or MISS
                    if head_hit:
                        stats[position]["impactos"] += 1
                        stats[position]["cabeza"] += 1
                        label = "HEAD"
                        event["type"] = "HEAD"
                        event["impact"] = True
                        print(f"[PUNCH] {labels[position]} {hand_name.upper()}: HEAD @ frame {frame_count} (dist={min_dist:.0f}, vel={vel:.0f})")
                    elif body_hit:
                        stats[position]["impactos"] += 1
                        stats[position]["cuerpo"] += 1
                        label = "BODY"
                        event["type"] = "BODY"
                        event["impact"] = True
                        print(f"[PUNCH] {labels[position]} {hand_name.upper()}: BODY @ frame {frame_count} (dist={min_dist:.0f}, vel={vel:.0f})")
                    elif min_dist <= BLOCK_THRESHOLD:
                        stats[position]["bloqueados"] += 1
                        label = "BLOCK"
                        event["type"] = "BLOCK"
                        event["impact"] = False
                        print(f"[PUNCH] {labels[position]} {hand_name.upper()}: BLOCK @ frame {frame_count} (dist={min_dist:.0f}, vel={vel:.0f})")
                    else:
                        stats[position]["fallados"] += 1
                        label = "MISS"
                        event["type"] = "MISS"
                        event["impact"] = False
                        print(f"[PUNCH] {labels[position]} {hand_name.upper()}: MISS @ frame {frame_count} (dist={min_dist:.0f}, vel={vel:.0f})")

                    events.append(event)

                    frame = draw_impact(frame, hand, label, vel)

                    if rival_body is not None:
                        frame = draw_punch_direction(frame, hand, rival_body, color)

                if dist_center is not None:
                    prev_dist_center[position] = dist_center

        # Draw sidebars
        frame = draw_left_sidebar(frame, stats[0], current_metrics[0], colors[0])
        frame = draw_right_sidebar(frame, stats[1], current_metrics[1], colors[1])
        frame = draw_direction_indicator(frame, "right")

        out.write(frame)

    cap.release()
    out.release()

    print(f"[ANALYZER] Analysis complete! Processed {frame_count} frames")
    print(f"[ANALYZER] RED boxer stats: {dict(stats[0])}")
    print(f"[ANALYZER] BLUE boxer stats: {dict(stats[1])}")

    # Calculate scores
    for i in range(2):
        stats[i]["score"] = stats[i].get("cabeza", 0) + stats[i].get("cuerpo", 0) * 1.5

    # Convert to serializable format
    stats_serializable = {
        "blue_boxer": {
            "total_golpes": int(stats[1].get("total", 0)),
            "impactos": int(stats[1].get("impactos", 0)),
            "cabeza": int(stats[1].get("cabeza", 0)),
            "cuerpo": int(stats[1].get("cuerpo", 0)),
            "cuerpo_score": float(stats[1].get("cuerpo", 0) * 1.5),
            "sin_impacto": int(stats[1].get("fallados", 0) + stats[1].get("bloqueados", 0)),
            "bloqueados": int(stats[1].get("bloqueados", 0)),
            "fallados": int(stats[1].get("fallados", 0)),
            "score": float(stats[1].get("score", 0))
        },
        "red_boxer": {
            "total_golpes": int(stats[0].get("total", 0)),
            "impactos": int(stats[0].get("impactos", 0)),
            "cabeza": int(stats[0].get("cabeza", 0)),
            "cuerpo": int(stats[0].get("cuerpo", 0)),
            "cuerpo_score": float(stats[0].get("cuerpo", 0) * 1.5),
            "sin_impacto": int(stats[0].get("fallados", 0) + stats[0].get("bloqueados", 0)),
            "bloqueados": int(stats[0].get("bloqueados", 0)),
            "fallados": int(stats[0].get("fallados", 0)),
            "score": float(stats[0].get("score", 0))
        },
        "video_info": {
            "total_frames": frame_count,
            "fps": fps,
            "duration_seconds": frame_count / fps if fps > 0 else 0
        },
        "events": events
    }

    with open(output_json, "w") as f:
        json.dump(stats_serializable, f, indent=2)

    print(f"[ANALYZER] Saved results to {output_json}")

    # Print summary
    print("\n" + "="*50)
    print("ANALYSIS STATISTICS")
    print("="*50)

    for boxer_key, boxer_name in [("red_boxer", "RED BOXER"), ("blue_boxer", "BLUE BOXER")]:
        s = stats_serializable[boxer_key]
        print(f"\n{boxer_name}")
        print(f"Total punches: {s['total_golpes']}")
        print(f"Successful strikes: {s['impactos']}")
        print(f"  → Head: {s['cabeza']}")
        print(f"  → Body: {s['cuerpo']} = {s['cuerpo_score']:.1f}")
        print(f"Blocked/Missed: {s['sin_impacto']}")
        print(f"  → Blocked: {s['bloqueados']}")
        print(f"  → Missed: {s['fallados']}")
        print(f"TOTAL SCORE: {s['score']:.1f}")

    return stats_serializable
