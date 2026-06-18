"""
================================================================================
 PONG ENV — Environnement OFFICIEL de la competition (le JEU, partage par tous)
================================================================================
Ce fichier ne contient QUE le jeu (aucun reseau de neurones). Tout le monde
s'entraine et s'affronte dessus, sans le modifier. Chaque concurrent code SON
agent a part (voir pong_agent.py pour le modele d'agent).

Caracteristiques (Pong standard) :
  - Frame 210x160 (rendu type Atari), canal 0 = niveaux de gris
  - 2 raquettes controlables nativement -> combats EQUITABLES par construction
  - Tailles STANDARD (raquette 16 px, balle 2x4 px)
  - La balle ACCELERE a chaque echange ; l'angle depend de l'endroit touche
  - Service (spawn) ALEATOIRE en position et en angle
  - Raquette assez rapide pour suivre la balle (jeu defendable -> apprenable)

Helper fourni : preprocess(frame) -> vecteur 80x80 binaire (a la Karpathy).
Chaque agent est libre de l'utiliser ou de faire son propre pretraitement.
================================================================================
"""

import numpy as np

UP, DOWN = 2, 3
D = 80 * 80   # taille du vecteur si on utilise preprocess()


# ── Pretraitement (helper) : frame -> vecteur binaire 6400 ──────────────────────
def preprocess(frame: np.ndarray) -> np.ndarray:
    frame = frame[35:195]          # zone de jeu (coupe bords)
    frame = frame[::2, ::2, 0]     # sous-echantillonne x2, canal 0
    frame[frame == 144] = 0
    frame[frame == 109] = 0
    frame[frame != 0]   = 1
    return frame.astype(np.float32).ravel()


# ── Le jeu ──────────────────────────────────────────────────────────────────────
class PongEnv:
    H, W       = 210, 160
    TOP, BOT   = 34, 194
    PADDLE_H   = 16
    PADDLE_W   = 4
    RIGHT_X    = 140
    LEFT_X     = 16
    BALL_W     = 2
    BALL_H     = 4
    BG, FG     = 144, 200
    PADDLE_SPEED     = 8          # raquette assez rapide pour suivre la balle
    BALL_SPEED_START = 4.0
    BALL_SPEED_INC   = 0.3
    BALL_SPEED_MAX   = 9.0        # plafond < vitesse raquette -> defense possible
    POINTS_TO_WIN    = 21

    def __init__(self, rng: np.random.Generator = None, points_to_win: int = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.points_to_win = points_to_win if points_to_win is not None else self.POINTS_TO_WIN
        self.reset()

    def reset(self):
        self.score_l = self.score_r = 0
        self.pad_r = self.pad_l = (self.TOP + self.BOT) // 2 - self.PADDLE_H // 2
        self._serve()
        return self.frame()

    def _serve(self):
        self.bx = float(self.W // 2)
        self.by = float(self.rng.uniform(self.TOP + 20, self.BOT - 20))   # spawn aleatoire
        self.speed = self.BALL_SPEED_START
        ang  = self.rng.uniform(-0.5, 0.5)
        dirx = self.rng.choice([-1.0, 1.0])
        self.vx = dirx * self.speed * np.cos(ang)
        self.vy = self.speed * np.sin(ang)

    def _move(self, which, action):
        d = -self.PADDLE_SPEED if action == UP else (self.PADDLE_SPEED if action == DOWN else 0)
        if which == "r":
            self.pad_r = int(np.clip(self.pad_r + d, self.TOP, self.BOT - self.PADDLE_H))
        else:
            self.pad_l = int(np.clip(self.pad_l + d, self.TOP, self.BOT - self.PADDLE_H))

    def step(self, action_r, action_l):
        """Avance d'un pas. Retourne (frame, reward_r, done).
        reward_r = +1 si A (droite) marque, -1 si B (gauche) marque, sinon 0."""
        self._move("r", action_r)
        self._move("l", action_l)

        self.bx += self.vx
        self.by += self.vy
        if self.by <= self.TOP:
            self.by = float(self.TOP); self.vy = abs(self.vy)
        elif self.by + self.BALL_H >= self.BOT:
            self.by = float(self.BOT - self.BALL_H); self.vy = -abs(self.vy)

        reward_r = 0.0
        if (self.vx > 0
                and self.bx + self.BALL_W >= self.RIGHT_X
                and self.bx < self.RIGHT_X + self.PADDLE_W
                and self.by + self.BALL_H > self.pad_r
                and self.by < self.pad_r + self.PADDLE_H):
            self.bx = float(self.RIGHT_X - self.BALL_W); self._bounce("r")
        elif (self.vx < 0
                and self.bx <= self.LEFT_X + self.PADDLE_W
                and self.bx + self.BALL_W > self.LEFT_X
                and self.by + self.BALL_H > self.pad_l
                and self.by < self.pad_l + self.PADDLE_H):
            self.bx = float(self.LEFT_X + self.PADDLE_W); self._bounce("l")

        if self.bx < 0:
            self.score_r += 1; reward_r = 1.0; self._serve()
        elif self.bx > self.W:
            self.score_l += 1; reward_r = -1.0; self._serve()

        done = max(self.score_l, self.score_r) >= self.points_to_win
        return self.frame(), reward_r, done

    def _bounce(self, which):
        pad = self.pad_r if which == "r" else self.pad_l
        rel = (self.by + self.BALL_H / 2 - (pad + self.PADDLE_H / 2)) / (self.PADDLE_H / 2)
        rel = float(np.clip(rel, -1, 1))
        self.speed = min(self.speed + self.BALL_SPEED_INC, self.BALL_SPEED_MAX)
        direction = -1.0 if which == "r" else 1.0
        self.vx = direction * self.speed * np.cos(rel * 0.7)
        self.vy = self.speed * np.sin(rel * 0.7)

    def frame(self) -> np.ndarray:
        buf = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        buf[:, :, 0] = self.BG
        bx, by = int(self.bx), int(self.by)
        buf[max(self.TOP, by):min(self.BOT, by + self.BALL_H),
            max(0, bx):min(self.W, bx + self.BALL_W), 0] = self.FG
        buf[self.pad_r:self.pad_r + self.PADDLE_H,
            self.RIGHT_X:self.RIGHT_X + self.PADDLE_W, 0] = self.FG
        buf[self.pad_l:self.pad_l + self.PADDLE_H,
            self.LEFT_X:self.LEFT_X + self.PADDLE_W, 0] = self.FG
        return buf

    def frame_left(self) -> np.ndarray:
        """Image vue par le joueur de GAUCHE : miroir horizontal (sa raquette parait a droite)."""
        return self.frame()[:, ::-1, :]


# ── Adversaire de reference pour l'entrainement : ball-follower ─────────────────
def ball_follower_action(env: PongEnv, side: str = "l") -> int:
    """Suit la balle (defenseur). Bouge a la meme vitesse qu'un joueur."""
    pad = env.pad_l if side == "l" else env.pad_r
    pad_c  = pad + env.PADDLE_H / 2
    ball_c = env.by + env.BALL_H / 2
    if ball_c < pad_c - 2: return UP
    if ball_c > pad_c + 2: return DOWN
    return 0
