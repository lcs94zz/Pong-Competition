"""
================================================================================
 MODELE D'AGENT — squelette a REMPLIR avec TON architecture et TON entrainement
================================================================================
C'est CE fichier (+ ton fichier de poids .pt) que tu soumets pour la competition.
Tu es LIBRE de tout ce qu'il y a a l'interieur (reseau, pretraitement, strategie).
La SEULE contrainte : respecter l'interface ci-dessous, sinon l'arene ne pourra
pas charger ton robot.

INTERFACE OBLIGATOIRE :
    Agent(weights_path)        # charge ton modele
    agent.reset()              # debut de partie (remets ta memoire a zero)
    agent.act(frame) -> int    # frame = image brute 210x160x3 ; renvoie 2 (HAUT) ou 3 (BAS)

Ce squelette joue AU HASARD (a remplacer par ton modele). Il tourne tel quel,
pour que tu verifies que ton fichier se charge bien dans l'arene.
================================================================================
"""

import numpy as np
from pong_env import UP, DOWN          # 2 (HAUT) et 3 (BAS)
# import torch                          # decommente si tu utilises PyTorch
# from pong_env import preprocess, D    # helper de pretraitement (optionnel)


class Agent:
    def __init__(self, weights_path):
        # TODO: construis TON reseau et charge tes poids depuis weights_path.
        # Exemple PyTorch :
        #   self.model = MonReseau()
        #   ckpt = torch.load(weights_path, map_location="cpu")
        #   self.model.load_state_dict(ckpt["model"]); self.model.eval()
        self.rng = np.random.default_rng(0)   # (a supprimer une fois ton modele en place)

    def reset(self):
        # TODO: remets a zero ta memoire interne (ex: la frame precedente pour le diff).
        pass

    def act(self, frame):
        # frame = image brute 210x160x3 (uint8). Doit renvoyer 2 (HAUT) ou 3 (BAS).
        # TODO: remplace ce hasard par la decision de TON modele entraine.
        return int(self.rng.choice([UP, DOWN]))
