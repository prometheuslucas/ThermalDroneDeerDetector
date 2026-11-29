"""
data/class_policy.py
---------------------
Single Responsibility: decide what to do with each YOLO class ID found
in merged label files.

Why this exists
----------------
Datasets merged from multiple Roboflow exports can use the same
numeric class ID for different real-world categories, and some
exports include categories you don't want treated as deer at all
(person, fox). The old DeerDataset blindly collapsed every box to
"deer" regardless of its class ID -- which silently taught the model
that humans are deer, in any merged file where a person class existed.

This makes the policy explicit and visible in config.yaml instead of
buried as an unstated assumption in the data loader.
"""

from typing import Iterable, Optional


class ClassPolicy:
    """
    Resolves a raw YOLO class ID to "is this a deer box or not".

    Args:
        deer_class_ids (iterable of int): Class IDs that should be treated as deer (e.g. {0, 2} if your
            merged labels use 0=deer and 2=roe-deer).
        ignore_class_ids (iterable of int): Class IDs that should be dropped entirely (e.g. {1} for person).
            The box is removed; if that was the only box in the image, the
            image becomes a background frame -- which is fine, and often
            a genuinely useful hard negative.

    Any class ID encountered that is in NEITHER list is treated as
    ignored, with a one-time printed warning -- unaudited classes are
    never silently assumed to be deer.
    """

    def __init__(
        self,
        deer_class_ids: Optional[Iterable[int]] = None,
        ignore_class_ids: Optional[Iterable[int]] = None,
    ):
        self.deer_class_ids   = set(deer_class_ids) if deer_class_ids else {0}
        self.ignore_class_ids = set(ignore_class_ids) if ignore_class_ids else set()
        self._warned_ids: set[int] = set()

    @classmethod
    def from_config(cls, cfg: dict) -> "ClassPolicy":
        """Build a ClassPolicy from the top-level config dict."""
        policy_cfg = cfg.get("class_policy", {})
        return cls(
            deer_class_ids=policy_cfg.get("deer_class_ids", [0]),
            ignore_class_ids=policy_cfg.get("ignore_class_ids", []),
        )

    def is_deer(self, class_id: int) -> bool:
        """True if a box with this class ID should be kept as a deer box."""
        if class_id in self.deer_class_ids:
            return True
        if class_id in self.ignore_class_ids:
            return False
        if class_id not in self._warned_ids:
            print(
                f"  WARNING: class id {class_id} is not listed in "
                f"deer_class_ids or ignore_class_ids -- dropping it. "
                f"Add it to config.yaml's class_policy once you know "
                f"what it represents."
            )
            self._warned_ids.add(class_id)
        return False
