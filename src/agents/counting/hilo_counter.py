"""
hilo_counter.py — Hi-Lo card counting system.

Hi-Lo assigns tags to each seen card:
  +1 : 2, 3, 4, 5, 6       (low cards — favour player when gone)
   0 : 7, 8, 9              (neutral)
  -1 : 10, J, Q, K, A       (high cards)

Running count / decks remaining = true count.
True count > 0  →  shoe is rich in high cards  →  player advantage.
"""

from __future__ import annotations

from src.env.deck import Card


# Map numeric card value → Hi-Lo tag
_HILO_TAG: dict[int, int] = {
    2: +1, 3: +1, 4: +1, 5: +1, 6: +1,
    7:  0, 8:  0, 9:  0,
    10: -1, 11: -1,  # 11 = Ace
}


class HiLoCounter:
    """
    Stateful Hi-Lo card counter.

    Usage
    -----
    counter = HiLoCounter()
    counter.reset()               # call at each shoe shuffle
    counter.see_card(card)        # called for every face-up card
    tc = counter.true_count(shoe) # query before each hand
    """

    def __init__(self) -> None:
        self._running: int = 0

    def reset(self) -> None:
        """Reset at shoe shuffle."""
        self._running = 0

    def see_card(self, card: Card) -> None:
        """Update running count for a face-up card."""
        if card.face_up:
            self._running += _HILO_TAG.get(card.numeric, 0)

    def true_count(self, decks_remaining: float) -> float:
        """True count = running count / decks remaining."""
        return self._running / max(decks_remaining, 0.5)

    @property
    def running_count(self) -> int:
        return self._running
