"""
Goals intermédiaires : suivre une démo de référence au lieu de viser son
image finale.

Avec un goal lointain (fin de la tâche, ~100 frames), le CEM fait 19 à 32 %
pire que « ne pas bouger » ; avec un goal à portée de son horizon (4 pas =
20 frames), il est autour de 1 (BILAN_c4). À chaque replanification, le
goal devient donc la frame de la démo de référence `lookahead` pas après
celle qui ressemble le plus à la scène courante.

Localisation monotone : la frame la plus proche n'est cherchée que dans
[index courant, index courant + window]. Le début et la fin d'une démo se
ressemblent (bras au repos) : une recherche globale sauterait à la fin.
Conséquence : si la scène recule (objet lâché), le tracker ne revient pas
en arrière.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


class SubgoalTracker:
    """
    Args:
        z_ref     : (T, N, D) latents fusionnés de la démo de référence, un
                    par pas du modèle (frames espacées de frameskip)
        lookahead : goal = frame de référence `lookahead` pas après la
                    position courante (≈ horizon du CEM)
        window    : pas de référence examinés au-delà de la position
                    courante pour se relocaliser (défaut : 2 × lookahead)
        start     : position de départ dans la démo (0 = début de la tâche)
    """

    def __init__(self, z_ref: torch.Tensor, lookahead: int,
                 window: Optional[int] = None, start: int = 0):
        if z_ref.dim() != 3 or len(z_ref) < 2:
            raise ValueError(f"z_ref attendu (T ≥ 2, N, D), reçu {tuple(z_ref.shape)}")
        if lookahead < 1:
            raise ValueError("lookahead ≥ 1")
        self.z_ref = z_ref
        self.ref_unit = F.normalize(z_ref.reshape(len(z_ref), -1).float(), dim=-1)
        self.lookahead = lookahead
        self.window = 2 * lookahead if window is None else window
        self.start = start
        self.index = start

    def __len__(self) -> int:
        return len(self.z_ref)

    def reset(self) -> None:
        self.index = self.start

    @torch.no_grad()
    def locate(self, z: torch.Tensor) -> int:
        """Avance la position sur la frame de référence la plus proche de z
        (cosinus, comme le coût du CEM), dans la fenêtre."""
        lo = self.index
        hi = min(len(self), lo + self.window + 1)
        q = F.normalize(z.reshape(-1).float().to(self.ref_unit.device), dim=0)
        self.index = lo + int((self.ref_unit[lo:hi] @ q).argmax())
        return self.index

    @property
    def goal_index(self) -> int:
        return min(self.index + self.lookahead, len(self) - 1)

    def update(self, z: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Relocalise sur z et renvoie (latent goal (N, D), son index)."""
        self.locate(z)
        g = self.goal_index
        return self.z_ref[g], g

    @property
    def done(self) -> bool:
        """Scène localisée sur la dernière frame de la démo."""
        return self.index >= len(self) - 1

    @property
    def progress(self) -> float:
        return self.index / (len(self) - 1)
