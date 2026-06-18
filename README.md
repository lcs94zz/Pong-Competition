# 🏓 Compétition Pong — Environnement & Arène

Un environnement Pong **commun** sur lequel chacun entraîne **son propre robot**
(par Policy Gradients / RL, architecture libre), puis les robots s'affrontent en
1 contre 1 dans une **arène équitable**.

## 📂 Fichiers

| Fichier | Rôle |
|---|---|
| `pong_env.py` | **Le jeu officiel** (commun, ne se modifie pas) |
| `pong_arena.py` | **Le tournoi** : fait s'affronter deux robots, déclare le gagnant |
| `agent_template.py` | **Squelette d'agent** à remplir avec ton architecture |
| `requirements.txt` | Dépendances (`pip install -r requirements.txt`) |

## ⚙️ Installation

```bash
pip install numpy torch        # + pygame pour l'affichage (--render / --watch)
```

---

## 👥 Pour les concurrents — entraîne ton robot

- **Ne modifie jamais `pong_env.py`** (le jeu est commun à tous).
- **Tu es libre de ton architecture et de ton entraînement.** Copie
  `agent_template.py`, mets-y ton réseau, et entraîne-le comme tu veux (RL /
  Policy Gradients) sur `pong_env.py`.

**Le contrat à respecter** (sinon l'arène ne peut pas charger ton robot) — ton
fichier agent `.py` doit définir :

```python
class Agent:
    def __init__(self, weights_path):   # construis ton réseau, charge tes poids
        ...
    def reset(self):                    # début de partie
        ...
    def act(self, frame) -> int:        # frame = image 210x160x3 ; renvoie 2 (HAUT) ou 3 (BAS)
        ...
```

**L'API du jeu pour écrire ton entraînement :**

```python
from pong_env import PongEnv, ball_follower_action, preprocess, UP, DOWN
env = PongEnv()
frame = env.reset()
frame, reward_r, done = env.step(action_droite, action_gauche)
#   reward_r = +1 si la droite marque, -1 si la gauche marque
#   tu contrôles la droite ; ball_follower_action(env, "l") = un adversaire pour t'entraîner
#   preprocess(frame) = helper image -> vecteur binaire 6400 (façon Karpathy)
```

**Tu soumets** : ton fichier agent `.py` + ton fichier de poids `.pt`.

---

## 🎓 Pour l'organisateur — lancer un match

1. Place les fichiers de chaque concurrent (`.py` + `.pt`) dans le dossier.
2. En haut de `pong_arena.py`, renseigne pour A et B : le nom, le fichier agent, les poids :
   ```python
   PLAYER_A = {"nom": "Alice", "agent": "agent_alice.py", "poids": "alice.pt"}
   PLAYER_B = {"nom": "Bob",   "agent": "agent_bob.py",   "poids": "bob.pt"}
   ```
3. Lance :
   ```bash
   python pong_arena.py            # tournoi (résultat dans le terminal)
   python pong_arena.py --render   # en regardant les parties en direct
   ```
4. 200 parties à 21 points → `>>> Alice GAGNE <<<`.

L'arène est **équitable** (mêmes règles, contrôles identiques des deux côtés ;
le joueur de gauche voit l'image en miroir pour jouer dans les mêmes conditions).

---

## 🎮 Détails de l'environnement

- Observation : image `210x160x3` (uint8). Actions : `2` = HAUT, `3` = BAS.
- Récompense : `+1` quand tu marques, `-1` quand tu encaisses.
- Tailles standard ; la balle **accélère** à chaque échange ; l'angle dépend de
  l'endroit touché sur la raquette ; le service est **aléatoire**.
