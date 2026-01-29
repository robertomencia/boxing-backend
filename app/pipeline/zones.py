import numpy as np


def head_zone(hand, head, radius=100):
    """
    Check if hand is in head impact zone.
    Radio 100 para capturar más golpes a cabeza.
    """
    if hand is None or head is None:
        return False
    if np.any(np.isnan(hand)) or np.any(np.isnan(head)):
        return False
    return np.linalg.norm(hand - head) < radius


def body_zone(hand, body, radius=85):
    """
    Check if hand is in body impact zone.
    Radio 85 para impactos al torso.
    """
    if hand is None or body is None:
        return False
    if np.any(np.isnan(hand)) or np.any(np.isnan(body)):
        return False
    return np.linalg.norm(hand - body) < radius
