import cv2
import numpy as np

COLORS = {
    "HEAD": (0, 255, 0),       # Green
    "BODY": (0, 165, 255),     # Orange
    "BLOCK": (180, 180, 180),  # Gray for blocked
    "MISS": (120, 120, 120)    # Dark gray for missed near
}

# Skeleton joint connections (17 keypoints)
SKELETON = [
    (5, 6),   # Shoulders
    (5, 7), (7, 9),   # Left arm: shoulder -> elbow -> wrist
    (6, 8), (8, 10),  # Right arm: shoulder -> elbow -> wrist
    (5, 11), (6, 12), # Torso sides
    (11, 12),         # Hips
    (11, 13), (13, 15),  # Left leg
    (12, 14), (14, 16)   # Right leg
]

# Head connections (drawn separately for better control)
HEAD_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # Nose to eyes, eyes to ears
]


def draw_header(frame, current_time, current_frame, total_frames=None):
    """Draw professional header with time and frame info"""
    h, w = frame.shape[:2]

    # Header background
    header_height = 30
    cv2.rectangle(frame, (0, 0), (w, header_height), (40, 40, 40), -1)

    # Cyan accent line
    cv2.line(frame, (0, header_height), (w, header_height), (255, 200, 0), 2)

    # Time and frame text (centered)
    time_text = f"Time: {current_time:.1f}s / Frame: {current_frame}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(time_text, font, 0.6, 2)[0]
    text_x = (w - text_size[0]) // 2
    cv2.putText(frame, time_text, (text_x, 22), font, 0.6, (255, 255, 255), 2)

    return frame


def draw_skeleton(frame, kps, color=(200, 200, 200), thickness=2):
    """Draw skeleton connecting keypoints with professional styling"""
    # Draw body skeleton
    for start, end in SKELETON:
        if start < len(kps) and end < len(kps):
            pt1 = kps[start]
            pt2 = kps[end]
            if not (np.any(np.isnan(pt1)) or np.any(np.isnan(pt2))):
                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                    cv2.line(frame, tuple(pt1.astype(int)), tuple(pt2.astype(int)), color, thickness)
    return frame


def draw_keypoints(frame, kps, color=(0, 255, 255), radius=4):
    """Draw pose keypoints on frame with professional styling"""
    # Only draw important keypoints (skip face details for cleaner look)
    important_kps = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # Body keypoints

    for i, kp in enumerate(kps):
        if i in important_kps and not np.any(np.isnan(kp)):
            if kp[0] > 0 and kp[1] > 0:
                pt = tuple(kp.astype(int))
                cv2.circle(frame, pt, radius, color, -1)
                cv2.circle(frame, pt, radius + 1, (255, 255, 255), 1)
    return frame


def draw_head_marker(frame, kps, color):
    """Draw head position marker (circle around head area)"""
    # Use nose (0) as head center
    if len(kps) > 0:
        head = kps[0]
        if not np.any(np.isnan(head)) and head[0] > 0 and head[1] > 0:
            pt = tuple(head.astype(int))
            # Draw head circle
            cv2.circle(frame, pt, 25, color, 2)
            # Small cross in center
            cv2.line(frame, (pt[0]-8, pt[1]), (pt[0]+8, pt[1]), color, 1)
            cv2.line(frame, (pt[0], pt[1]-8), (pt[0], pt[1]+8), color, 1)
    return frame


def draw_bbox(frame, bbox, color=(255, 0, 255), thickness=3):
    """Draw bounding box on frame with label"""
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    return frame


def draw_boxer_label(frame, bbox, label, color):
    """Draw boxer label above bounding box"""
    x1, y1, x2, y2 = map(int, bbox)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Label background
    text_size = cv2.getTextSize(label, font, 0.8, 2)[0]
    label_x = x1 + (x2 - x1) // 2 - text_size[0] // 2
    label_y = y1 - 10

    cv2.rectangle(frame, (label_x - 5, label_y - 25), (label_x + text_size[0] + 5, label_y + 5), color, -1)
    cv2.putText(frame, label, (label_x, label_y), font, 0.8, (255, 255, 255), 2)
    return frame


def draw_glove_tracking(frame, left_hand, right_hand, color, show_trails=True):
    """Draw glove tracking circles for both hands"""
    glove_color = color

    # Left hand (wrist keypoint 9)
    if left_hand is not None and not np.any(np.isnan(left_hand)):
        if left_hand[0] > 0 and left_hand[1] > 0:
            pt = tuple(left_hand.astype(int))
            # Outer circle
            cv2.circle(frame, pt, 18, glove_color, 2)
            # Inner filled circle
            cv2.circle(frame, pt, 8, glove_color, -1)
            # Cross marker
            cv2.line(frame, (pt[0]-12, pt[1]), (pt[0]+12, pt[1]), glove_color, 2)
            cv2.line(frame, (pt[0], pt[1]-12), (pt[0], pt[1]+12), glove_color, 2)

    # Right hand (wrist keypoint 10)
    if right_hand is not None and not np.any(np.isnan(right_hand)):
        if right_hand[0] > 0 and right_hand[1] > 0:
            pt = tuple(right_hand.astype(int))
            # Outer circle
            cv2.circle(frame, pt, 18, glove_color, 2)
            # Inner filled circle
            cv2.circle(frame, pt, 8, glove_color, -1)
            # Cross marker
            cv2.line(frame, (pt[0]-12, pt[1]), (pt[0]+12, pt[1]), glove_color, 2)
            cv2.line(frame, (pt[0], pt[1]-12), (pt[0], pt[1]+12), glove_color, 2)

    return frame


def draw_hand_trail(frame, hand, color=(255, 255, 0), radius=8):
    """Highlight the hand position - kept for backwards compatibility"""
    if hand is not None and not np.any(np.isnan(hand)):
        if hand[0] > 0 and hand[1] > 0:
            hand_int = tuple(hand.astype(int))
            cv2.circle(frame, hand_int, radius, color, -1)
            cv2.circle(frame, hand_int, radius, (255, 255, 255), 2)


def draw_impact(frame, hand, label, velocity):
    """Draw impact with label and velocity"""
    c = COLORS.get(label, (0, 0, 255))

    if hand is None or np.any(np.isnan(hand)):
        return frame

    hand_int = tuple(hand.astype(int))

    # Large impact circle with glow effect
    cv2.circle(frame, hand_int, 30, c, 3)
    cv2.circle(frame, hand_int, 25, c, -1)
    cv2.circle(frame, hand_int, 25, (255, 255, 255), 2)

    # Label with background
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"{label} ({velocity:.1f})"
    text_size = cv2.getTextSize(text, font, 0.7, 2)[0]
    text_x = int(hand[0]) - text_size[0] // 2
    text_y = int(hand[1]) - 45

    cv2.rectangle(frame, (text_x - 5, text_y - 22), (text_x + text_size[0] + 5, text_y + 5), c, -1)
    cv2.putText(frame, text, (text_x, text_y), font, 0.7, (0, 0, 0), 2)
    return frame


def draw_punch_direction(frame, hand, target, color):
    """Draw arrow showing punch direction"""
    if hand is None or target is None:
        return frame
    if np.any(np.isnan(hand)) or np.any(np.isnan(target)):
        return frame

    pt1 = tuple(hand.astype(int))
    pt2 = tuple(target.astype(int))

    # Draw arrow
    cv2.arrowedLine(frame, pt1, pt2, color, 2, tipLength=0.3)
    return frame


def draw_metric_bar(frame, x, y, width, height, value, max_value, label, color, show_value=True):
    """Draw a single metric bar with label"""
    # Background bar
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (100, 100, 100), 1)

    # Fill bar
    fill_ratio = min(value / max_value, 1.0) if max_value > 0 else 0
    fill_width = int(width * fill_ratio)
    if fill_width > 0:
        cv2.rectangle(frame, (x, y), (x + fill_width, y + height), color, -1)

    # Label and value
    font = cv2.FONT_HERSHEY_SIMPLEX
    if show_value:
        text = f"{label}: {value:.1f}"
    else:
        text = label
    cv2.putText(frame, text, (x + width + 5, y + height - 2), font, 0.4, (255, 255, 255), 1)

    return frame


def draw_left_sidebar(frame, stats, metrics, color):
    """Draw left sidebar with boxer stats (same style as right sidebar)"""
    h, w = frame.shape[:2]

    sidebar_x = 5
    sidebar_y = 40
    bar_width = 100
    bar_height = 14
    bar_spacing = 25

    # Background panel
    panel_width = 125
    panel_height = 180
    overlay = frame.copy()
    cv2.rectangle(overlay, (sidebar_x - 5, sidebar_y - 5),
                  (sidebar_x + panel_width, sidebar_y + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Border
    cv2.rectangle(frame, (sidebar_x - 5, sidebar_y - 5),
                  (sidebar_x + panel_width, sidebar_y + panel_height), color, 2)

    # Metrics to display (same format as right sidebar)
    metrics_list = [
        ("L Hand Vel", metrics.get("left_hand_vel", 0), 100.0),
        ("R Hand Vel", metrics.get("right_hand_vel", 0), 100.0),
        ("Punch Height", metrics.get("punch_height", 0.5), 1.0),
        ("Move Speed", metrics.get("move_speed", 0), 50.0),
        ("Power Index", metrics.get("power_index", 0), 100.0),
        ("Stance Width", metrics.get("stance_width", 0.5), 1.0),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, (name, value, max_val) in enumerate(metrics_list):
        y_pos = sidebar_y + 15 + i * bar_spacing

        # Label
        cv2.putText(frame, name, (sidebar_x, y_pos), font, 0.35, (200, 200, 200), 1)

        # Bar background
        bar_y = y_pos + 3
        cv2.rectangle(frame, (sidebar_x, bar_y), (sidebar_x + bar_width, bar_y + bar_height), (40, 40, 40), -1)

        # Fill
        fill_ratio = min(value / max_val, 1.0) if max_val > 0 else 0
        fill_width = int(bar_width * fill_ratio)
        if fill_width > 0:
            cv2.rectangle(frame, (sidebar_x, bar_y), (sidebar_x + fill_width, bar_y + bar_height), color, -1)

        # Value text
        if max_val <= 1.0:
            value_text = f"{value:.1f}"
        else:
            value_text = f"{value:.0f}"
        cv2.putText(frame, value_text, (sidebar_x + bar_width + 3, bar_y + bar_height - 2),
                   font, 0.35, (255, 255, 255), 1)

    return frame


def draw_right_sidebar(frame, stats, metrics, color):
    """Draw right sidebar with metrics (similar to reference image)"""
    h, w = frame.shape[:2]

    sidebar_x = w - 130
    sidebar_y = 40
    bar_width = 100
    bar_height = 14
    bar_spacing = 25

    # Background panel
    panel_width = 125
    panel_height = 180
    overlay = frame.copy()
    cv2.rectangle(overlay, (sidebar_x - 5, sidebar_y - 5),
                  (sidebar_x + panel_width, sidebar_y + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Border
    cv2.rectangle(frame, (sidebar_x - 5, sidebar_y - 5),
                  (sidebar_x + panel_width, sidebar_y + panel_height), color, 2)

    # Metrics to display
    metrics_list = [
        ("L Hand Vel", metrics.get("left_hand_vel", 0), 100.0),
        ("R Hand Vel", metrics.get("right_hand_vel", 0), 100.0),
        ("Punch Height", metrics.get("punch_height", 0.5), 1.0),
        ("Move Speed", metrics.get("move_speed", 0), 50.0),
        ("Power Index", metrics.get("power_index", 0), 100.0),
        ("Stance Width", metrics.get("stance_width", 0.5), 1.0),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, (name, value, max_val) in enumerate(metrics_list):
        y_pos = sidebar_y + 15 + i * bar_spacing

        # Label
        cv2.putText(frame, name, (sidebar_x, y_pos), font, 0.35, (200, 200, 200), 1)

        # Bar background
        bar_y = y_pos + 3
        cv2.rectangle(frame, (sidebar_x, bar_y), (sidebar_x + bar_width, bar_y + bar_height), (40, 40, 40), -1)

        # Fill
        fill_ratio = min(value / max_val, 1.0) if max_val > 0 else 0
        fill_width = int(bar_width * fill_ratio)
        if fill_width > 0:
            cv2.rectangle(frame, (sidebar_x, bar_y), (sidebar_x + fill_width, bar_y + bar_height), color, -1)

        # Value text
        if max_val <= 1.0:
            value_text = f"{value:.1f}"
        else:
            value_text = f"{value:.0f}"
        cv2.putText(frame, value_text, (sidebar_x + bar_width + 3, bar_y + bar_height - 2),
                   font, 0.35, (255, 255, 255), 1)

    return frame


def draw_stats_panel(frame, fighter_id, stats, player_color, pos_x=10, pos_y=30, hand_vel=0.0, max_vel=60.0, metrics=None):
    """Draw stats panel for a fighter - Updated version with metrics support"""
    total = stats.get("total", 0)
    impactos = stats.get("impactos", 0)
    cabeza = stats.get("cabeza", 0)
    cuerpo = stats.get("cuerpo", 0)
    fallados = stats.get("fallados", 0)
    bloqueados = stats.get("bloqueados", 0)
    score = cabeza + cuerpo * 1.5

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size = 0.5

    # Panel background with transparency
    panel_width = 180
    panel_bottom = pos_y + 150
    overlay = frame.copy()
    cv2.rectangle(overlay, (pos_x - 5, pos_y - 25), (pos_x + panel_width, panel_bottom), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Border
    cv2.rectangle(frame, (pos_x - 5, pos_y - 25), (pos_x + panel_width, panel_bottom), player_color, 2)

    # Title
    cv2.putText(frame, fighter_id, (pos_x, pos_y), font, font_size + 0.1, player_color, 2)

    # Stats
    stats_text = [
        f"Total: {total}",
        f"Score: {score:.1f}",
        f"Impactos: {impactos}",
        f"  Cabeza: {cabeza}",
        f"  Cuerpo: {cuerpo} (x1.5)",
        f"Sin impacto: {fallados + bloqueados}",
        f"  Bloqueados: {bloqueados}",
        f"  Fallados: {fallados}"
    ]

    y_offset = pos_y + 18
    for text in stats_text:
        cv2.putText(frame, text, (pos_x + 5, y_offset), font, font_size - 0.1, (255, 255, 255), 1)
        y_offset += 16

    return frame


def draw_direction_indicator(frame, position="right"):
    """Draw direction indicator arrow in corner"""
    h, w = frame.shape[:2]

    if position == "right":
        # Bottom right corner
        center_x = w - 50
        center_y = h - 80
        color = (0, 0, 255)  # Red
    else:
        center_x = 50
        center_y = h - 80
        color = (255, 0, 0)  # Blue

    # Draw triangle arrow pointing up-right
    pts = np.array([
        [center_x, center_y - 30],
        [center_x + 25, center_y + 15],
        [center_x - 25, center_y + 15]
    ], np.int32)

    cv2.polylines(frame, [pts], True, color, 3)

    return frame
