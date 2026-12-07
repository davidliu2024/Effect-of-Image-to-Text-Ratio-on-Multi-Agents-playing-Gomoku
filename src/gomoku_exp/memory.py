"""Agent memory (proposal 4.4). Memory lives in Python, not in the model: it is
pasted into every stateless prompt. It is written only in the learning
update (State 4) and is frozen at all other times."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MemorySlot:
    game_index: int            # learning game number, 0-based
    fmt: str                   # "image" or "text"
    board_text: str | None     # stone list (text format)
    image_path: str | None     # JPEG path (image format)
    outcome: str               # outcome label
    report: str                # referee report (R-Total or R-Detail)


class MemoryFrozenError(RuntimeError):
    pass


class AgentMemory:
    def __init__(self, k: int = 4) -> None:
        self.k = k
        self._slots: list[MemorySlot] = []
        self._frozen = False

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> tuple[MemorySlot, ...]:
        self._frozen = True
        return self.snapshot()

    def unfreeze(self) -> None:
        self._frozen = False

    def snapshot(self) -> tuple[MemorySlot, ...]:
        return tuple(self._slots)

    def add(self, slot: MemorySlot) -> None:
        if self._frozen:
            raise MemoryFrozenError("Memory is frozen: it may only be written in the learning update.")
        self._slots = (self._slots + [slot])[-self.k:]

    def __len__(self) -> int:
        return len(self._slots)

    def to_dict(self) -> dict:
        return {"k": self.k, "slots": [asdict(s) for s in self._slots]}

    @classmethod
    def from_dict(cls, data: dict) -> "AgentMemory":
        mem = cls(data["k"])
        mem._slots = [MemorySlot(**s) for s in data["slots"]]
        return mem


def slot_format(h_rule: str, game_index: int, rep: int) -> str:
    """Format of the slot holding learning game `game_index`.

    text  -> always the stone list; image -> always the JPEG;
    mixed -> alternating image / text, starting with image in even replicates
    and with text in odd replicates (a different order each replicate).
    """
    if h_rule == "text":
        return "text"
    if h_rule == "image":
        return "image"
    if h_rule == "mixed":
        start_image = rep % 2 == 0
        return "image" if (game_index % 2 == 0) == start_image else "text"
    raise ValueError(f"Unknown H rule {h_rule!r}")
