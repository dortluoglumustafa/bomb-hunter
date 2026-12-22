"""Bomb Hunter: you vs a Bayesian bot. Run:  .venv/bin/python game.py

Controls (while aiming):
  drag mouse      press = ellipse centre, drag = size and direction of the long axis
  mouse wheel     make the ellipse thinner / rounder
  Q / E           rotate
  Enter           dig
  H               show / hide the rules of the particle model
"""

import math
import sys

import numpy as np
import pygame

import bot
import config as C
import ellipse
import school
import world

# --- colours (R, G, B) ---
BG = (24, 28, 36)
SCHOOL_FILL = (58, 66, 82)
SCHOOL_EDGE = (150, 160, 180)
PARTICLE = (235, 235, 235)
PLAYER_COL = (80, 200, 255)
BOT_COL = (255, 200, 60)
BOMB_COL = (255, 70, 70)
LABEL_COLS = {world.BOMB: (255, 90, 90), world.DECOY: (255, 160, 40), world.BACKGROUND: (130, 130, 130)}
TEXT = (230, 230, 230)
DIM = (150, 150, 160)

FIELD_PX = (int(C.FIELD_W * C.SCALE), int(C.FIELD_H * C.SCALE))
SCREEN_PX = (FIELD_PX[0] + C.PANEL_W, FIELD_PX[1])


def to_px(p):
    """metres -> pixels"""
    return int(p[0] * C.SCALE), int(p[1] * C.SCALE)


def to_m(px):
    """pixels -> metres"""
    return px[0] / C.SCALE, px[1] / C.SCALE


def draw_school(surf):
    """Fill every shape of the school (the outline is drawn separately)."""
    for x0, y0, x1, y1 in school.RECTS:
        pygame.draw.rect(surf, SCHOOL_FILL, pygame.Rect(*to_px((x0, y0)), (x1 - x0) * C.SCALE, (y1 - y0) * C.SCALE))
    cx, cy, r = school.HALL
    pygame.draw.circle(surf, SCHOOL_FILL, to_px((cx, cy)), r * C.SCALE)
    cx, cy, r = school.SEMI
    pygame.draw.circle(surf, SCHOOL_FILL, to_px((cx, cy)), r * C.SCALE, draw_top_left=True, draw_bottom_left=True)


def school_outline_surface():
    """Pre-compute the school's boundary once, as a transparent overlay:
    a boundary pixel is inside the school but has a neighbour outside it."""
    w, h = FIELD_PX
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    inside = school.contains(xs / C.SCALE, ys / C.SCALE)
    edge = inside & ~(np.roll(inside, 1, 0) & np.roll(inside, -1, 0) & np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
    surf = pygame.Surface(FIELD_PX, pygame.SRCALPHA)
    for y, x in zip(*np.nonzero(edge)):
        surf.set_at((x, y), SCHOOL_EDGE)
    return surf


def load_font(size, bold=False):
    """A monospace system font (keeps the score table aligned); falls back to
    pygame's built-in font if the system fonts can't be read."""
    try:
        return pygame.font.SysFont("menlo,dejavusansmono,consolas,monospace", size, bold=bold)
    except OSError:
        return pygame.font.Font(None, int(size * 1.3))


def draw_ellipse(surf, ell, colour, alpha=50):
    pts = [to_px(p) for p in ellipse.outline(ell)]
    overlay = pygame.Surface(FIELD_PX, pygame.SRCALPHA)
    pygame.draw.polygon(overlay, (*colour, alpha), pts)
    surf.blit(overlay, (0, 0))
    pygame.draw.polygon(surf, colour, pts, 2)


class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Bomb Hunter: you vs the Bayesian bot")
        self.screen = pygame.display.set_mode(SCREEN_PX)
        self.font = load_font(16)
        self.big = load_font(26, bold=True)
        self.outline = school_outline_surface()
        self.rng = np.random.default_rng()
        self.show_help = False
        self.new_match()

    # ---------- game flow ----------
    def new_match(self):
        self.round_no = 0
        self.scores = {"you": 0.0, "bot": 0.0}
        self.history = []            # (your points, bot points, bot's p) per round
        self.new_round()

    def new_round(self):
        self.round_no += 1
        self.r = world.new_round(self.rng)
        self.player_ell = None       # (cx, cy, a, b, angle)
        self.ratio = 0.6             # b / a of the player's ellipse
        self.dragging = False
        self.state = "aim"

    def dig(self):
        # Show a "thinking" frame, because the MCMC takes about a second.
        self.draw(thinking=True)
        pygame.display.flip()
        rounds_left = C.ROUNDS - self.round_no + 1
        ell, p, samples = bot.decide(self.r["particles"], self.rng,
                                     self.scores["bot"], self.scores["you"], rounds_left)
        self.bot_ell, self.bot_p, self.samples = ell, p, samples

        bomb = [self.r["bomb"]]
        you = bot.points(self.player_ell) if ellipse.contains(self.player_ell, bomb)[0] else 0.0
        them = bot.points(ell) if ellipse.contains(ell, bomb)[0] else 0.0
        self.scores["you"] += you
        self.scores["bot"] += them
        self.history.append((float(you), float(them), p))
        self.state = "reveal"

    # ---------- input ----------
    def handle(self, ev):
        if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
            pygame.quit()
            sys.exit()
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_h:
            self.show_help = not self.show_help

        if self.state == "aim":
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and ev.pos[0] < FIELD_PX[0]:
                cx, cy = to_m(ev.pos)
                self.player_ell = (cx, cy, 0.5, 0.5 * self.ratio, 0.0)
                self.dragging = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                self.dragging = False
            elif ev.type == pygame.MOUSEMOTION and self.dragging:
                cx, cy = self.player_ell[:2]
                mx, my = to_m(ev.pos)
                a = max(math.hypot(mx - cx, my - cy), 0.5)
                angle = math.atan2(my - cy, mx - cx)   # drag direction = long axis
                self.player_ell = (cx, cy, a, a * self.ratio, angle)
            elif ev.type == pygame.MOUSEWHEEL and self.player_ell:
                self.ratio = min(1.0, max(0.1, self.ratio + 0.05 * ev.y))
                cx, cy, a, _, angle = self.player_ell
                self.player_ell = (cx, cy, a, a * self.ratio, angle)
            elif ev.type == pygame.KEYDOWN and self.player_ell and ev.key in (pygame.K_q, pygame.K_e):
                cx, cy, a, b, angle = self.player_ell
                angle += math.radians(-5 if ev.key == pygame.K_q else 5)
                self.player_ell = (cx, cy, a, b, angle)
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_RETURN and self.player_ell:
                self.dig()

        elif self.state == "reveal" and ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
            if self.round_no >= C.ROUNDS:
                self.state = "final"
            else:
                self.new_round()

        elif self.state == "final" and ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
            self.new_match()

    # ---------- drawing ----------
    def text(self, s, pos, col=TEXT, font=None):
        self.screen.blit((font or self.font).render(s, True, col), pos)

    def draw(self, thinking=False):
        scr = self.screen
        scr.fill(BG)
        draw_school(scr)
        scr.blit(self.outline, (0, 0))

        revealed = self.state in ("reveal", "final")
        if revealed:
            # The bot's posterior samples: where it believes the bomb could be.
            # Only every 40th of the 40000, drawing all of them would slow the game down
            for s in self.samples[::40]:
                scr.set_at(to_px(s), BOT_COL)
        for pt, lab in zip(self.r["particles"], self.r["labels"]):
            col = LABEL_COLS[lab] if revealed else PARTICLE
            pygame.draw.circle(scr, col, to_px(pt), 3)

        if self.player_ell:
            draw_ellipse(scr, self.player_ell, PLAYER_COL)
        if revealed:
            # bomb first (thin X), then the bot's ellipse on top: it is often tiny
            bx, by = to_px(self.r["bomb"])
            pygame.draw.line(scr, BOMB_COL, (bx - 10, by - 10), (bx + 10, by + 10), 2)
            pygame.draw.line(scr, BOMB_COL, (bx - 10, by + 10), (bx + 10, by - 10), 2)
            draw_ellipse(scr, self.bot_ell, BOT_COL)

        self.draw_panel(thinking)
        if self.show_help:
            self.draw_help()
        if self.state == "final":
            self.draw_final()

    def draw_panel(self, thinking):
        x0 = FIELD_PX[0] + 16
        y = 16
        pygame.draw.rect(self.screen, (34, 38, 48), (FIELD_PX[0], 0, C.PANEL_W, SCREEN_PX[1]))
        self.text(f"Round {self.round_no} / {C.ROUNDS}", (x0, y), font=self.big); y += 44
        self.text(f"You {self.scores['you']:9.1f}", (x0, y), PLAYER_COL, self.big); y += 32
        self.text(f"Bot {self.scores['bot']:9.1f}", (x0, y), BOT_COL, self.big); y += 48

        if self.player_ell:
            a = ellipse.area(self.player_ell)
            self.text(f"your dig area   {a:7.1f} m²", (x0, y)); y += 22
            self.text(f"points if found {bot.points(self.player_ell):7.1f}", (x0, y)); y += 34

        if thinking:
            self.text("Bot is thinking (MCMC)...", (x0, y), BOT_COL); y += 30
        elif self.state == "aim":
            for line in ["Drag: place your ellipse", "Wheel: thinner / rounder",
                         "Q / E: rotate", "Enter: dig", "H: rules"]:
                self.text(line, (x0, y), DIM); y += 22
            y += 12
        else:
            you, them, p = self.history[-1]
            self.text("You " + (f"FOUND it   +{you:.1f}" if you else "missed     +0"), (x0, y), PLAYER_COL); y += 22
            self.text("Bot " + (f"FOUND it   +{them:.1f}" if them else "missed     +0"), (x0, y), BOT_COL); y += 22
            self.text(f"bot aimed for p = {p:.0%}", (x0, y), DIM); y += 22
            self.text(f"bot dug {ellipse.area(self.bot_ell):.1f} m²", (x0, y), DIM); y += 30
            self.text("red=bomb  orange=decoy", (x0, y), DIM); y += 20
            self.text("grey=background", (x0, y), DIM); y += 20
            self.text("yellow dots = bot's samples", (x0, y), DIM); y += 30
            if self.state == "reveal":
                self.text("SPACE: continue", (x0, y))
            y += 34

        # history table
        self.text("rnd    you      bot   p", (x0, y), DIM); y += 20
        for i, (you, them, p) in enumerate(self.history, 1):
            self.text(f"{i:>3} {you:7.1f}  {them:7.1f}  {p:.2f}", (x0, y)); y += 18

    def draw_help(self):
        lines = [
            "THE PARTICLE MODEL (the bot knows exactly this)",
            "",
            "Bomb b: uniformly random inside the school.",
            f"Total particles K ~ Poisson({C.MEAN_PARTICLES}). Each particle is, at random:",
            f"  from the bomb:   Gaussian around b, sigma = {C.SIGMA_BOMB} m",
            f"  from a decoy:    Gaussian around a random point c, sigma = {C.SIGMA_DECOY} m",
            "  background:      uniform over the whole field",
            f"The three proportions are random each round; the bomb's is >= {C.W_BOMB_MIN:.0%}.",
            "You cannot tell the sources apart: all particles look the same.",
            "",
            f"Points if the bomb is inside your ellipse: school area / (dug area + {C.SCORE_OVERHEAD:.0f} m²).",
            "Tip: the bomb cloud is TIGHT; the decoy cloud is wide.",
            "",
            "H: close",
        ]
        box = pygame.Surface((760, 24 * len(lines) + 30), pygame.SRCALPHA)
        box.fill((10, 12, 18, 235))
        self.screen.blit(box, (120, 120))
        for i, line in enumerate(lines):
            self.text(line, (140, 135 + 24 * i))

    def draw_final(self):
        box = pygame.Surface((600, 200), pygame.SRCALPHA)
        box.fill((10, 12, 18, 235))
        self.screen.blit(box, (200, 270))
        you, them = self.scores["you"], self.scores["bot"]
        verdict = "YOU WIN!" if you > them else ("DRAW" if you == them else "THE BOT WINS")
        self.text(verdict, (230, 290), font=self.big)
        self.text(f"You {you:.1f}   Bot {them:.1f}", (230, 340))
        self.text("R: play again    Esc: quit", (230, 400), DIM)

    def run(self):
        clock = pygame.time.Clock()
        while True:
            for ev in pygame.event.get():
                self.handle(ev)
            self.draw()
            pygame.display.flip()
            clock.tick(60)


if __name__ == "__main__":
    Game().run()
