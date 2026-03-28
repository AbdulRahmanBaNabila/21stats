"""
renderer.py — Pygame-based blackjack table visualisation.

Runs at 1 hand every 5 seconds with smooth deal animations.
Toggle key [H] switches between:
  - Agent mode  : the configured RL agent selects actions.
  - Human mode  : keyboard controls (H=Hit, S=Stand, D=Double, P=Split).

Controls:
  H  : Hit  (human mode)
  S  : Stand (human mode)
  D  : Double down (human mode)
  P  : Split (human mode)
  T  : Toggle human / agent mode
  Q  : Quit
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import pygame

from src.env.blackjack_env import BlackjackEnv
from src.env.rules import HIT, STAND, DOUBLE, SPLIT, ACTION_NAMES, hand_value
from src.agents.base_agent import BaseAgent


# ── Colours ───────────────────────────────────────────────────────────────────

GREEN_FELT  = (35, 120, 40)
DARK_GREEN  = (20, 80, 25)
WHITE       = (255, 255, 255)
BLACK       = (10, 10, 10)
RED         = (220, 50, 50)
GOLD        = (212, 175, 55)
LIGHT_GREY  = (200, 200, 200)
CARD_BACK   = (30, 30, 180)
TEXT_SHADOW = (0, 0, 0)

# ── Layout ────────────────────────────────────────────────────────────────────

WINDOW_W, WINDOW_H = 1100, 700
CARD_W, CARD_H = 70, 100
CARD_RADIUS = 8
DEALER_Y = 80
PLAYER_Y = 400
FPS = 60
HAND_DURATION = 5.0   # seconds per hand


class Renderer:
    """
    Full pygame visualisation of a blackjack hand.

    Parameters
    ----------
    agent      : trained RL agent (used in agent mode).
    env        : the shared BlackjackEnv instance.
    agent_name : display label.
    """

    def __init__(
        self,
        agent: BaseAgent,
        env: BlackjackEnv,
        agent_name: str = "RL Agent",
    ) -> None:
        pygame.init()
        pygame.display.set_caption("21Beater — Blackjack RL Visualiser")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont("Arial", 22, bold=True)
        self.font_md = pygame.font.SysFont("Arial", 16)
        self.font_sm = pygame.font.SysFont("Arial", 13)

        self.agent = agent
        self.env = env
        self.agent_name = agent_name
        self.human_mode = False

        self._stats = {"wins": 0, "losses": 0, "pushes": 0, "hands": 0}
        self._message = ""
        self._message_colour = WHITE

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        running = True
        while running:
            # ── New hand setup ──────────────────────────────────────────────
            self.agent.reset_episode()
            states = self.env.reset(bets=[1.0])
            state = states[0]
            self._message = ""

            # Animate deal.
            self._animate_deal()

            hand_done = False
            hand_idx = 0
            pending_reward = 0.0

            while not hand_done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        hand_done = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q:
                            running = False
                            hand_done = True
                        elif event.key == pygame.K_t:
                            self.human_mode = not self.human_mode
                            mode = "Human" if self.human_mode else "Agent"
                            self._message = f"Switched to {mode} mode"

                        if self.human_mode and not hand_done:
                            action = None
                            valid = self.env.valid_actions_for(0, hand_idx)
                            if event.key == pygame.K_h and HIT in valid:
                                action = HIT
                            elif event.key == pygame.K_s and STAND in valid:
                                action = STAND
                            elif event.key == pygame.K_d and DOUBLE in valid:
                                action = DOUBLE
                            elif event.key == pygame.K_p and SPLIT in valid:
                                action = SPLIT

                            if action is not None:
                                hand_done, hand_idx, pending_reward = \
                                    self._apply_action(state, hand_idx, action)
                                state = self.env.get_state(0, min(hand_idx, len(self.env.player_hands[0]) - 1))

                # Agent mode — auto-act with delay between actions.
                if not self.human_mode and not hand_done:
                    valid = self.env.valid_actions_for(0, hand_idx)
                    action = self.agent.select_action(state, valid)
                    self._message = f"Agent: {ACTION_NAMES[action]}"
                    self._draw_frame()
                    time.sleep(0.8)
                    hand_done, hand_idx, pending_reward = \
                        self._apply_action(state, hand_idx, action)
                    state = self.env.get_state(0, min(hand_idx, len(self.env.player_hands[0]) - 1))

                self._draw_frame()
                self.clock.tick(FPS)

            if not running:
                break

            # Dealer plays.
            rewards = self.env.resolve_dealer()
            total_r = sum(rewards[0])
            self.agent.on_episode_end()

            self._stats["hands"] += 1
            if total_r > 0:
                self._stats["wins"] += 1
                self._message = "YOU WIN!"
                self._message_colour = GOLD
            elif total_r < 0:
                self._stats["losses"] += 1
                self._message = "DEALER WINS"
                self._message_colour = RED
            else:
                self._stats["pushes"] += 1
                self._message = "PUSH"
                self._message_colour = LIGHT_GREY

            self._draw_frame(reveal_hole=True)
            time.sleep(HAND_DURATION * 0.6)

        pygame.quit()

    # ── Action processing ─────────────────────────────────────────────────────

    def _apply_action(
        self, state, hand_idx: int, action: int
    ) -> Tuple[bool, int, float]:
        next_state, reward, done, info = self.env.step(0, hand_idx, action)
        self.agent.update(state, action, reward, next_state if not done else None, done)
        pending = reward
        if done:
            hand_idx += 1
            # Check if more hands remain (after split).
            if hand_idx >= len(self.env.player_hands[0]):
                return True, hand_idx, pending
            # Next hand not done yet.
            return False, hand_idx, pending
        return False, hand_idx, pending

    # ── Animation ─────────────────────────────────────────────────────────────

    def _animate_deal(self) -> None:
        """Simple slide-in animation for initial deal."""
        hands = self.env.player_hands[0]
        for _ in range(12):       # ~0.2 s
            self._draw_frame(partial_deal=True)
            self.clock.tick(FPS)

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _draw_frame(self, reveal_hole: bool = False, partial_deal: bool = False) -> None:
        screen = self.screen
        screen.fill(GREEN_FELT)

        # Table oval.
        pygame.draw.ellipse(screen, DARK_GREEN, (100, 50, WINDOW_W - 200, WINDOW_H - 100))
        pygame.draw.ellipse(screen, GOLD, (100, 50, WINDOW_W - 200, WINDOW_H - 100), 3)

        # Title.
        self._blit_text("21Beater", self.font_lg, GOLD, (WINDOW_W // 2, 25), center=True)

        # Dealer cards.
        dealer_cards = self.env.dealer_hand
        self._draw_hand(dealer_cards, WINDOW_W // 2, DEALER_Y, reveal_hole=reveal_hole)
        dv, _ = hand_value([c for c in dealer_cards if c.face_up])
        self._blit_text(f"Dealer: {dv}", self.font_md, WHITE, (WINDOW_W // 2, DEALER_Y + CARD_H + 15), center=True)

        # Player cards.
        player_hands = self.env.player_hands[0]
        x_positions = self._hand_x_positions(len(player_hands))
        for i, (hand, x) in enumerate(zip(player_hands, x_positions)):
            self._draw_hand(hand.cards, x, PLAYER_Y)
            pv, _ = hand_value(hand.cards)
            colour = RED if pv > 21 else WHITE
            self._blit_text(f"You: {pv}", self.font_md, colour, (x, PLAYER_Y + CARD_H + 15), center=True)

        # Mode indicator.
        mode_str = "[ HUMAN MODE ]" if self.human_mode else f"[ {self.agent_name} ]"
        self._blit_text(mode_str, self.font_md, GOLD, (10, WINDOW_H - 90))

        # Controls hint.
        if self.human_mode:
            hints = "H=Hit  S=Stand  D=Double  P=Split  T=Toggle"
        else:
            hints = "T=Toggle to Human  Q=Quit"
        self._blit_text(hints, self.font_sm, LIGHT_GREY, (10, WINDOW_H - 65))

        # Stats.
        h = self._stats["hands"]
        w, l, p = self._stats["wins"], self._stats["losses"], self._stats["pushes"]
        wr = w / h if h else 0
        stats_str = f"Hands: {h}   W: {w}  L: {l}  P: {p}   WR: {wr:.1%}"
        self._blit_text(stats_str, self.font_sm, LIGHT_GREY, (10, WINDOW_H - 40))

        # Message.
        if self._message:
            self._blit_text(self._message, self.font_lg, self._message_colour,
                            (WINDOW_W // 2, WINDOW_H // 2 - 20), center=True)

        # Valid actions (human mode).
        if self.human_mode and self.env.player_hands[0]:
            valid = self.env.valid_actions_for(0, 0)
            valid_str = "  ".join(
                f"[{k}] {v}"
                for k, v in [("H", "Hit"), ("S", "Stand"), ("D", "Double"), ("P", "Split")]
                if {"H": HIT, "S": STAND, "D": DOUBLE, "P": SPLIT}[k] in valid
            )
            self._blit_text(valid_str, self.font_md, WHITE, (WINDOW_W // 2, WINDOW_H - 55), center=True)

        pygame.display.flip()

    def _draw_hand(
        self,
        cards: list,
        cx: int,
        y: int,
        reveal_hole: bool = False,
    ) -> None:
        n = len(cards)
        total_w = n * CARD_W + (n - 1) * 10
        start_x = cx - total_w // 2
        for i, card in enumerate(cards):
            x = start_x + i * (CARD_W + 10)
            self._draw_card(card, x, y, face_up=card.face_up or reveal_hole)

    def _draw_card(self, card, x: int, y: int, face_up: bool = True) -> None:
        rect = pygame.Rect(x, y, CARD_W, CARD_H)
        if face_up:
            pygame.draw.rect(self.screen, WHITE, rect, border_radius=CARD_RADIUS)
            pygame.draw.rect(self.screen, BLACK, rect, 2, border_radius=CARD_RADIUS)
            colour = RED if card.suit in ("♥", "♦") else BLACK
            self._blit_text(card.rank, self.font_md, colour, (x + 5, y + 5))
            self._blit_text(card.suit, self.font_md, colour, (x + 5, y + 22))
            self._blit_text(card.rank, self.font_md, colour, (x + CARD_W - 20, y + CARD_H - 38))
        else:
            pygame.draw.rect(self.screen, CARD_BACK, rect, border_radius=CARD_RADIUS)
            pygame.draw.rect(self.screen, GOLD, rect, 2, border_radius=CARD_RADIUS)

    def _hand_x_positions(self, n: int) -> List[int]:
        spacing = min(220, (WINDOW_W - 200) // max(n, 1))
        start = WINDOW_W // 2 - spacing * (n - 1) // 2
        return [start + i * spacing for i in range(n)]

    def _blit_text(
        self,
        text: str,
        font: pygame.font.Font,
        colour: Tuple,
        pos: Tuple[int, int],
        center: bool = False,
    ) -> None:
        surf = font.render(text, True, colour)
        rect = surf.get_rect()
        if center:
            rect.center = pos
        else:
            rect.topleft = pos
        self.screen.blit(surf, rect)
