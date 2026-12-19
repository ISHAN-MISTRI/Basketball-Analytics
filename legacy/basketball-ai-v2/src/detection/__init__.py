"""Detection module — BasketballDetector, IoS helpers."""
from .detector import (
    BasketballDetector,
    compute_ios,
    match_jerseys_to_players,
    CLASS_NAMES,
    CLASS_COLORS,
    PLAYER_CLASS_IDS,
    JERSEY_CLASS_IDS,
    BALL_CLASS_IDS,
    ACTION_CLASS_IDS,
    NUM_CLASSES,
)

__all__ = [
    "BasketballDetector",
    "compute_ios",
    "match_jerseys_to_players",
    "CLASS_NAMES",
    "CLASS_COLORS",
    "PLAYER_CLASS_IDS",
    "JERSEY_CLASS_IDS",
    "BALL_CLASS_IDS",
    "ACTION_CLASS_IDS",
    "NUM_CLASSES",
]
