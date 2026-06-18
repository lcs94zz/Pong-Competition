"""
================================================================================
 PONG ARENA — Tournoi 1 contre 1 entre deux ROBOTS (code + poids)
================================================================================
Chaque concurrent fournit DEUX fichiers :
  - un fichier agent ".py" (son code/robot : architecture libre, voir pong_agent.py)
  - un fichier de poids ".pt"
Le fichier agent doit definir une classe `Agent(weights_path)` avec :
  reset()  et  act(frame) -> 2 (HAUT) ou 3 (BAS)   (frame = image brute 210x160x3)

L'arene importe les deux agents, les fait jouer sur le jeu officiel (pong_env.py)
et declare le gagnant. Combat EQUITABLE (memes regles, controles identiques).

--------------------------------------------------------------------------------
 COMMENT FAIRE (cote organisateur)
--------------------------------------------------------------------------------
  1. Mettre les fichiers .py et .pt de chaque concurrent dans le dossier.
  2. Renseigner ci-dessous, pour A et B : le nom, le fichier agent, le fichier poids.
  3. Lancer :  python pong_arena.py   (ou  python pong_arena.py --render)

Fichiers necessaires ensemble : pong_arena.py + pong_env.py + les agents (.py + .pt)
================================================================================
"""

import sys, os, importlib.util
import numpy as np

from pong_env import PongEnv


# ============================================================================
#  >>>>>>>>>>  CONFIGURATION DU MATCH  <<<<<<<<<<
# ============================================================================
#  Pour chaque joueur : nom affiche, fichier AGENT (.py), fichier POIDS (.pt)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PLAYER_A = {
    "nom":    "Joueur A",
    "agent":  "agent_template.py",                  # <-- le .py du joueur A (son code)
    "poids":  os.path.join("checkpoints", "joueur_A.pt"),   # <-- ses poids
}
PLAYER_B = {
    "nom":    "Joueur B",
    "agent":  "agent_template.py",                  # <-- le .py du joueur B (son code)
    "poids":  os.path.join("checkpoints", "joueur_B.pt"),
}

NOMBRE_DE_PARTIES = 200          # chaque partie va jusqu'a 21 points


# ── Chargement dynamique d'un agent depuis son fichier .py ──────────────────────
def load_agent(agent_py, weights_pt, tag):
    agent_path   = agent_py if os.path.isabs(agent_py) else os.path.join(BASE_DIR, agent_py)
    weights_path = weights_pt if os.path.isabs(weights_pt) else os.path.join(BASE_DIR, weights_pt)
    if not os.path.exists(agent_path):
        raise FileNotFoundError(f"Fichier agent introuvable : {agent_path}")
    spec = importlib.util.spec_from_file_location(f"agent_{tag}", agent_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent(weights_path)


def run_match(agent_a, agent_b, n_episodes, render=False, seed=0):
    rng = np.random.default_rng(seed)
    screen = clock = font = None
    if render:
        import pygame
        pygame.init(); pygame.display.set_caption("Pong Arena")
        screen = pygame.display.set_mode((PongEnv.W * 3, PongEnv.H * 3))
        clock = pygame.time.Clock(); font = pygame.font.SysFont(None, 30)

    wins_a = wins_b = 0; pts_a = pts_b = 0
    for ep in range(1, n_episodes + 1):
        env = PongEnv(rng)
        agent_a.reset(); agent_b.reset()
        frame = env.frame(); done = False
        while not done:
            act_a = agent_a.act(frame)               # A voit l'image normale (droite)
            act_b = agent_b.act(env.frame_left())    # B voit l'image miroir (gauche)
            frame, _, done = env.step(act_a, act_b)
            if render:
                _render(screen, font, clock, env)
        if env.score_r > env.score_l: wins_a += 1
        else:                         wins_b += 1
        pts_a += env.score_r; pts_b += env.score_l
        print(f"  Partie {ep:3d}/{n_episodes} : "
              f"{PLAYER_A['nom']} {env.score_r:2d} - {env.score_l:2d} {PLAYER_B['nom']}  "
              f"| victoires : {wins_a} - {wins_b}")
    if render:
        import pygame; pygame.quit()
    return wins_a, wins_b, pts_a, pts_b


def _render(screen, font, clock, env):
    import pygame
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            pygame.quit(); sys.exit(0)
    f = env.frame()[:, :, 0]
    disp = np.where(f > 150, 255, 0).astype(np.uint8)
    surf = pygame.surfarray.make_surface(np.stack([disp.T] * 3, axis=2))
    screen.blit(pygame.transform.scale(surf, (env.W * 3, env.H * 3)), (0, 0))
    txt = font.render(f"{PLAYER_A['nom']} {env.score_r} - {env.score_l} {PLAYER_B['nom']}",
                      True, (255, 255, 0))
    screen.blit(txt, (10, 10)); pygame.display.flip(); clock.tick(60)


def main():
    render = "--render" in sys.argv
    print("=" * 64)
    print(f"  TOURNOI PONG : {PLAYER_A['nom']}  VS  {PLAYER_B['nom']}")
    print(f"  {NOMBRE_DE_PARTIES} parties | A=droite  B=gauche")
    print("=" * 64)

    agent_a = load_agent(PLAYER_A["agent"], PLAYER_A["poids"], "a")
    agent_b = load_agent(PLAYER_B["agent"], PLAYER_B["poids"], "b")
    wins_a, wins_b, pts_a, pts_b = run_match(agent_a, agent_b, NOMBRE_DE_PARTIES, render)

    print("=" * 64)
    print(f"  RESULTAT FINAL apres {NOMBRE_DE_PARTIES} parties")
    print(f"    {PLAYER_A['nom']} : {wins_a} parties gagnees ({pts_a} points)")
    print(f"    {PLAYER_B['nom']} : {wins_b} parties gagnees ({pts_b} points)")
    print("-" * 64)
    if   wins_a > wins_b: print(f"  >>> {PLAYER_A['nom']} GAGNE <<<")
    elif wins_b > wins_a: print(f"  >>> {PLAYER_B['nom']} GAGNE <<<")
    else:                 print(f"  >>> EGALITE ({wins_a}-{wins_b}) <<<")
    print("=" * 64)


if __name__ == "__main__":
    main()
