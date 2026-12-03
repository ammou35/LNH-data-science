"""Partie 4 : Feature Engineering II.

Enrichit chaque tir de la partie 2 avec le contexte du jeu : temps, type de tir, événement
précédent, rebond, vitesse et (bonus) avantage numérique.

Organisation du fichier
    _secs, _game_seconds, _chrono   temps "MM:SS" -> secondes, tri chronologique des événements
    _Penalty, PenaltyTracker        (bonus) suivi des pénalités -> patineurs sur la glace
    _game_rows                      JSON d'un match -> une ligne par tir avec son contexte
    Tache4                          une méthode par question (question1 ... question5)
    load_feat_eng_2_df              cache Parquet par saison + point d'entrée  <- LA fonction à utiliser
    compare_with_situation          (bonus) accord avec le situationCode
    features_markdown               liste des caractéristiques pour le blogue

Utilisation
    # dataframe final (avec cache, rapide) : ce qu'utilise l'entraînement (models/data.py)
    from ift6758.features.feat_eng_2 import load_feat_eng_2_df
    df = load_feat_eng_2_df(2016, 2022)

    # question par question (sans cache)
    t = Tache4(2017, 2017)
    t.question1(); t.question2(); t.question3(); t.question4()
    df = t.result()
    t.question5()                    # envoi du match 2017021065 dans Wandb

    # en ligne de commande (depuis data_science_project/)
    uv run python -m ift6758.features.feat_eng_2 --compare-situation --features-md
    uv run python -m ift6758.features.feat_eng_2 --log-wpg-wsh      # question 5 (Wandb)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ift6758.data.nhl import REGULAR, get_data_dir
from ift6758.data.tidy_data import infer_attack_direction
from ift6758.features.feat_eng_1_fast import NET_X, _iter_game_files, load_feat_eng_1_df

# Événements pour lesquels on produit une ligne (comme à la partie 2)
SHOT_TYPES = ("shot-on-goal", "goal")
# Une période = 20 min. La prolongation (période 4) commence donc à 3 x 1200 = 3600 s.
PERIOD_SECONDS = 20 * 60

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "feat_eng_2"
CACHE_VERSION = 2  # incrémenter si la logique change : les anciens caches sont ignorés

# Description lisible de chaque caractéristique (pour la liste demandée dans le blogue, Q5).
# L'ordre de ce dictionnaire est aussi l'ordre des colonnes du dataframe final.
FEATURES = {
    "game_seconds": "Secondes écoulées depuis le début du match",
    "period": "Période du match (4 = prolongation)",
    "x": "Coordonnée x du tir (pi)",
    "y": "Coordonnée y du tir (pi)",
    "distance": "Distance entre le tir et le filet attaqué (pi)",
    "angle": "Angle du tir par rapport au filet (degrés, 0 = en face)",
    "shot_type": "Type de tir (wrist, slap, snap, backhand, tip-in...)",
    "last_event_type": "Type de l'événement précédent (faceoff, hit, shot-on-goal...)",
    "last_event_x": "Coordonnée x de l'événement précédent",
    "last_event_y": "Coordonnée y de l'événement précédent",
    "time_since_last_event": "Secondes écoulées depuis l'événement précédent",
    "distance_from_last_event": "Distance entre l'événement précédent et le tir (pi)",
    "rebound": "Vrai si l'événement précédent est un tir cadré (shot-on-goal)",
    "angle_change": "Changement d'angle depuis le tir précédent si rebond, sinon 0 (degrés)",
    "speed": "Distance depuis l'événement précédent / temps écoulé (pi/s)",
    "pp_elapsed_seconds": "[Bonus] Secondes depuis le début de l'avantage numérique en cours (0 sinon)",
    "friendly_skaters": "[Bonus] Patineurs (hors gardien) de l'équipe qui tire, selon le suivi des pénalités",
    "opposing_skaters": "[Bonus] Patineurs (hors gardien) de l'équipe adverse, selon le suivi des pénalités",
    "empty_net": "Filet adverse désert (du situationCode, partie 2)",
    "is_goal": "Cible : 1 si le tir est un but",
}


# ======================================================================================
# 1. Temps et ordre chronologique
# ======================================================================================
def _secs(mmss) -> int | None:
    """"MM:SS" -> secondes. None si absent ou mal formé.

    Ex. "15:45" -> 945. On utilise try/except plutôt que de vérifier le format à la main :
    None.split -> AttributeError, "abc".split(":") -> ValueError au déballage.
    """
    try:
        m, s = mmss.split(":")
        return int(m) * 60 + int(s)
    except (AttributeError, ValueError):
        return None


def _game_seconds(play: dict) -> int | None:
    """Secondes depuis le début du match : (période - 1) x 1200 + secondes dans la période.

    Ex. période 2, "03:15" -> 1200 + 195 = 1395. Permet de comparer deux événements de
    périodes différentes (ex. tir en début de 2e période, événement précédent en fin de 1re).
    """
    period = (play.get("periodDescriptor") or {}).get("number")
    t = _secs(play.get("timeInPeriod"))
    return None if period is None or t is None else (period - 1) * PERIOD_SECONDS + t


def _chrono(plays: list[dict]) -> list[dict]:
    """Trie les événements par temps de jeu, puis sortOrder pour départager la même seconde.

    L'ordre du JSON ne suffit pas : dans les anciennes saisons, certains événements sont
    listés en retard (ex. un « period-end » à 20:00 avant un tir à 15:43), ce qui donnerait
    un temps depuis l'événement précédent négatif.
    """
    def key(p):
        gs = _game_seconds(p)
        # (temps du match, sortOrder) : Python compare les tuples élément par élément,
        # donc sortOrder ne sert que si deux événements ont la même seconde.
        # Temps inconnu -> -1 : l'événement est placé au début (rare).
        return (gs if gs is not None else -1, p.get("sortOrder", 0))
    return sorted(plays, key=key)


# ======================================================================================
# 2. Bonus (Q4) : suivi des pénalités -> nombre de patineurs et durée de l'avantage numérique
# ======================================================================================
# Ce qui réduit le nombre de patineurs : pénalités mineures (MIN, BEN = mineure de banc),
# majeures (MAJ) et de match (MAT). Les inconduites (MIS, GMI) et les tirs de pénalité (PS)
# n'enlèvent pas de joueur sur la glace (un remplaçant entre).
_MINOR_CODES = {"MIN", "BEN"}
_MAJOR_CODES = {"MAJ", "MAT"}


class _Penalty:
    """Une pénalité en cours (ou en attente) pour une équipe.

    Petit objet qui regroupe les infos d'une pénalité. start/end sont en secondes du match
    et restent None tant que la pénalité attend son tour (équipe déjà à 3 patineurs).
    """

    def __init__(self, team: int, kind: str, duration_s: int):
        self.team = team
        self.kind = kind            # "minor" (2 ou 4 min) ou "major" (5 min)
        self.duration = duration_s
        self.start = None           # rempli quand la pénalité commence vraiment à être purgée
        self.end = None

    def begin(self, t: int):
        """La pénalité commence à être purgée à t : elle finira à t + durée."""
        self.start, self.end = t, t + self.duration


class PenaltyTracker:
    """Reconstitue le nombre de patineurs de chaque équipe à partir des pénalités seulement.

    Règles prises en compte (livre des règlements de la LNH, simplifié) :
      - 5 patineurs par équipe ; une pénalité qui compte retire un patineur.
      - Jamais moins de 3 patineurs : une 3e pénalité attend qu'une autre se termine
        (pénalités « différées »), puis commence à ce moment-là.
      - Un but en avantage numérique met fin à la mineure de l'équipe pénalisée qui se termine
        le plus tôt. Double mineure (4 min) : si le but arrive dans la 1re moitié, il reste
        2 minutes complètes ; dans la 2e moitié, la pénalité se termine.
        Les majeures ne se terminent pas sur un but.
      - Pénalités coïncidentes (même seconde, une pour chaque équipe, même type) : elles
        s'annulent (les joueurs sont remplacés)... SAUF une seule mineure de chaque côté à
        forces égales 5 contre 5 : on joue alors à 4 contre 4 (règle 19.1).
      - Prolongation de saison régulière (période 4 depuis 2015-16) : 3 contre 3 ; une
        pénalité DONNE un patineur à l'adversaire (4 contre 3) au lieu d'en retirer un.
        Quand elle se termine, on joue à 4 contre 4 jusqu'au prochain arrêt de jeu.
      - Le joueur pénalisé est encore au banc à la seconde exacte où sa pénalité se termine.
    Limites connues (causes de désaccord avec le situationCode, à discuter dans le blogue) :
      - gardien retiré pour un 6e attaquant : invisible sans le situationCode ;
      - pénalités qui ne se terminent pas normalement, cas rares (pénalité de match + mineure,
        règles différentes selon les saisons), événements mal horodatés dans les données.
    """

    def __init__(self, home_id: int, away_id: int, regular_season_ot: bool):
        # Un tracker par match : il « rejoue » le match événement par événement.
        self.home_id, self.away_id = home_id, away_id
        # True en saison régulière (prolongation à 3 contre 3) ; False en séries (5 contre 5)
        self.regular_season_ot = regular_season_ot
        self.serving = {home_id: [], away_id: []}   # pénalités en cours
        self.pending = {home_id: [], away_id: []}   # pénalités en attente (déjà 2 en cours)
        self.pp_start = None                         # début de l'avantage numérique en cours
        self.period = 1
        self.ot_floor = 0  # prolongation : 4 contre 4 après la fin d'une pénalité, jusqu'à l'arrêt de jeu

    # --- état ---
    def _counts(self) -> tuple[int, int]:
        """(patineurs locaux, patineurs visiteurs) selon les pénalités en cours.

        Ex. 1 pénalité en cours pour l'équipe locale -> (4, 5).
        Les pénalités en attente ne comptent pas : l'équipe est déjà au minimum de 3.
        """
        n_home, n_away = len(self.serving[self.home_id]), len(self.serving[self.away_id])
        if self.regular_season_ot and self.period == 4:
            # 3 contre 3 ; chaque pénalité nette ajoute un patineur à l'adversaire.
            # Quand une pénalité se termine, le joueur revient : 4 contre 4 jusqu'au prochain arrêt.
            home = max(3 + max(0, n_away - n_home), self.ot_floor)
            away = max(3 + max(0, n_home - n_away), self.ot_floor)
            return home, away
        # Temps réglementaire (et prolongation des séries) : 5 moins les pénalités en cours
        return 5 - n_home, 5 - n_away

    def skaters(self, team: int) -> tuple[int, int]:
        """(patineurs de l'équipe, patineurs de l'adversaire).

        Passe du point de vue local/visiteur au point de vue de l'équipe qui tire :
        c'est ce qui donne friendly_skaters / opposing_skaters.
        """
        home, away = self._counts()
        return (home, away) if team == self.home_id else (away, home)

    def _refresh_pp(self, t: int):
        """Démarre le chronomètre d'avantage numérique, ou le remet à zéro à forces égales.

        Appelée après chaque changement (nouvelle pénalité, fin de pénalité, but).
        Si un avantage est déjà en cours et qu'une 2e pénalité s'ajoute (5 contre 3), on ne
        remet PAS le chronomètre à zéro : l'énoncé demande de continuer à compter.
        """
        home, away = self._counts()
        if home != away and self.pp_start is None:
            self.pp_start = t
        elif home == away:
            self.pp_start = None

    def pp_elapsed(self, t: int) -> int:
        """Secondes depuis le début de l'avantage numérique en cours ; 0 à forces égales."""
        return 0 if self.pp_start is None else t - self.pp_start

    # --- évolution dans le temps ---
    def _start_or_queue(self, pen: _Penalty, t: int):
        """Commence la pénalité tout de suite, ou la met en attente si l'équipe a déjà 2
        joueurs au banc (une équipe ne descend jamais sous 3 patineurs)."""
        if len(self.serving[pen.team]) < 2:
            pen.begin(t)
            self.serving[pen.team].append(pen)
        else:
            self.pending[pen.team].append(pen)

    def advance(self, t: int):
        """Fait expirer, dans l'ordre, toutes les pénalités terminées avant t.

        Appelée avant chaque événement : on « avance l'horloge » jusqu'à t.
        On traite les fins une par une, de la plus ancienne à la plus récente, parce qu'une
        fin peut déclencher le début d'une pénalité en attente (qui finira plus tard).
        """
        while True:
            # « < t » et non « <= t » : à la seconde exacte où la pénalité se termine, le joueur
            # est encore au banc (c'est ce que montrent les données de la LNH)
            ending = [p for team in self.serving for p in self.serving[team] if p.end < t]
            if not ending:
                break
            p = min(ending, key=lambda q: q.end)  # la pénalité qui finit le plus tôt
            if self.regular_season_ot and self.period == 4:
                self.ot_floor = max(self._counts())  # ex. 4 contre 3 -> 4 contre 4
            self.serving[p.team].remove(p)
            if self.pending[p.team]:  # une pénalité en attente commence quand celle-ci finit
                self._start_or_queue(self.pending[p.team].pop(0), p.end)
            self._refresh_pp(p.end)

    def faceoff(self):
        """Mise au jeu = le jeu a été arrêté : fin du 4 contre 4 temporaire en prolongation."""
        self.ot_floor = 0

    def add_penalties(self, events: list[dict], t: int):
        """Ajoute les pénalités annoncées à la même seconde t (gère les coïncidentes).

        Étapes :
          1. convertir chaque événement « penalty » en _Penalty (ou l'ignorer s'il ne retire
             pas de patineur : inconduite, tir de pénalité...) ;
          2. décider si on joue à 4 contre 4 (une mineure de chaque côté à 5 contre 5) ;
          3. sinon, annuler les paires identiques entre les deux équipes ;
          4. commencer (ou mettre en attente) ce qui reste.
        """
        # 1. Événements -> pénalités qui comptent
        new = []
        for e in events:
            d = e.get("details") or {}
            # eventOwnerTeamId = l'équipe PÉNALISÉE ; duration en minutes (2, 4, 5, 10...)
            code, team, minutes = d.get("typeCode"), d.get("eventOwnerTeamId"), d.get("duration") or 0
            if team not in self.serving or minutes <= 0:  # équipe inconnue ou sans durée
                continue
            if code in _MINOR_CODES:
                new.append(_Penalty(team, "minor", minutes * 60))
            elif code in _MAJOR_CODES:
                new.append(_Penalty(team, "major", minutes * 60))
        if not new:
            return

        # 2. Cas du 4 contre 4 : aucune pénalité en cours ET exactement une mineure de 2 min
        #    de chaque côté à la même seconde
        home = [p for p in new if p.team == self.home_id]
        away = [p for p in new if p.team == self.away_id]
        full_strength = not any(self.serving.values()) and not any(self.pending.values())
        four_on_four = (full_strength and len(home) == 1 and len(away) == 1
                        and home[0].kind == away[0].kind == "minor"
                        and home[0].duration == away[0].duration == 120)
        # 3. Sinon, les paires identiques s'annulent (ex. deux majeures pour une bagarre)
        if not four_on_four:
            # annule les paires identiques (même type, même durée), une pour chaque équipe
            for h in list(home):
                match = next((a for a in away if a.kind == h.kind and a.duration == h.duration), None)
                if match:
                    home.remove(h)
                    away.remove(match)
        # 4. Ce qui reste change le nombre de patineurs
        for p in home + away:
            self._start_or_queue(p, t)
        self._refresh_pp(t)

    def goal(self, scoring_team: int, t: int):
        """Un but en avantage numérique termine la mineure adverse qui finit le plus tôt.

        Rien ne change si l'équipe qui marque n'était pas en avantage (forces égales ou
        but en désavantage numérique), ou si l'adversaire ne purge que des majeures.
        """
        mine, theirs = self.skaters(scoring_team)
        if mine <= theirs:  # pas en avantage numérique : aucune pénalité ne se termine
            return
        other = self.away_id if scoring_team == self.home_id else self.home_id
        minors = [p for p in self.serving[other] if p.kind == "minor"]
        if not minors:
            return
        p = min(minors, key=lambda q: q.end)
        if p.duration == 240 and p.end - t > 120:   # double mineure, 1re moitié
            p.end = t + 120
        else:
            p.end = t - 1  # le but termine la pénalité tout de suite (voir advance : « < t »)
        self.advance(t)
        self._refresh_pp(t)


# ======================================================================================
# 3. Extraction d'un match : une ligne par tir, avec le contexte
# ======================================================================================
def _game_rows(game: dict) -> list[dict]:
    """Parcourt tous les événements d'un match dans l'ordre et produit une ligne par tir.

    C'est ici qu'on récupère ce que la partie 2 n'a pas : le type de tir, l'événement
    précédent (n'importe quel type) et l'état des pénalités au moment du tir.
    Les calculs (distance depuis l'événement précédent, vitesse...) sont faits plus tard,
    une fois pour toute la saison, dans build_season.
    """
    home_id, away_id = game["homeTeam"]["id"], game["awayTeam"]["id"]
    tracker = PenaltyTracker(home_id, away_id, regular_season_ot=game.get("gameType") == 2)

    plays = _chrono(game.get("plays", []))  # TOUS les événements, dans l'ordre du jeu
    rows, prev = [], None                   # prev = événement précédent (équivalent de shift(1))
    # Boucle while (et non for) : pour les pénalités, on avance i de plusieurs événements d'un coup
    i = 0
    while i < len(plays):
        play = plays[i]
        t = _game_seconds(play)
        if t is None:
            prev, i = play, i + 1
            continue
        # Mettre le tracker à l'heure : période courante, puis fin des pénalités expirées
        tracker.period = (play.get("periodDescriptor") or {}).get("number") or tracker.period
        tracker.advance(t)

        if play.get("typeDescKey") == "faceoff":
            tracker.faceoff()

        # Toutes les pénalités de la même seconde sont traitées ensemble (coïncidentes)
        if play.get("typeDescKey") == "penalty":
            group = [play]
            while (i + 1 < len(plays) and plays[i + 1].get("typeDescKey") == "penalty"
                   and _game_seconds(plays[i + 1]) == t):
                i += 1
                group.append(plays[i])
            tracker.add_penalties(group, t)
            prev, i = group[-1], i + 1
            continue

        # Un tir ou un but : on produit une ligne
        if play.get("typeDescKey") in SHOT_TYPES:
            d = play.get("details") or {}
            p = prev or {}  # {} pour le tout premier événement (pas d'événement précédent)
            pd_ = p.get("details") or {}
            team = d.get("eventOwnerTeamId")
            # Patineurs AVANT le but (le but lui-même peut ensuite terminer une pénalité)
            friendly, opposing = tracker.skaters(team) if team in (home_id, away_id) else (None, None)
            rows.append({
                "game_id": game["id"],
                "event_id": play.get("eventId"),
                "game_seconds": t,
                "shot_type": d.get("shotType"),
                # zone + côté défendu : servent à la direction d'attaque (angle du tir précédent)
                "zone": d.get("zoneCode"),
                "home_team_defending_side": play.get("homeTeamDefendingSide"),
                "situation": play.get("situationCode"),  # pour la comparaison du bonus seulement
                "last_event_type": p.get("typeDescKey"),
                "last_event_x": pd_.get("xCoord"),
                "last_event_y": pd_.get("yCoord"),
                "last_event_game_seconds": _game_seconds(p) if prev else None,
                "pp_elapsed_seconds": tracker.pp_elapsed(t),
                "friendly_skaters": friendly,
                "opposing_skaters": opposing,
            })
            # Un but en avantage numérique peut terminer une pénalité (après avoir écrit la ligne)
            if play["typeDescKey"] == "goal" and team in (home_id, away_id):
                tracker.goal(team, t)

        # Cet événement devient l'événement précédent du suivant (y compris les tirs : rebonds)
        prev, i = play, i + 1
    return rows


# ======================================================================================
# 4. Tache4 : une méthode par question
# ======================================================================================
# Colonnes finales, dans l'ordre : identifiants, caractéristiques (ordre de FEATURES), cible,
# puis les colonnes de comparaison du bonus (sc_* : jamais utilisées pour entraîner).
FINAL_COLUMNS = ["season", "game_id", "event_id", "team_id", "is_home_team", "event_type",
                 *[c for c in FEATURES if c != "is_goal"], "is_goal",
                 "sc_friendly_skaters", "sc_opposing_skaters", "sc_goalie_pulled"]


class Tache4:
    """Construit les caractéristiques de la partie 4, une question à la fois.

    __init__   charge les tirs de la partie 2 et lit une seule fois les JSON bruts
    question1  temps du match, type de tir (période, x, y, distance, angle viennent de la partie 2)
    question2  événement précédent : type, coordonnées, temps écoulé, distance
    question3  rebond, changement d'angle, vitesse
    question4  (bonus) avantage numérique et nombre de patineurs, + colonnes de comparaison
    question5  envoi du match 2017021065 dans Wandb
    result     le dataframe final, colonnes dans l'ordre de FINAL_COLUMNS

    Les questions 2 à 4 utilisent les colonnes des questions précédentes : les appeler dans l'ordre.
    """

    # __init__ : charge les données une seule fois.
    #   self.df      : les tirs de la partie 2 (distance, angle, is_goal, empty_net + identifiants) ;
    #                  chaque question y ajoute ses colonnes.
    #   self.context : pour chaque tir, ce que seuls les JSON bruts contiennent (type de tir,
    #                  événement précédent, état des pénalités), lu en UN seul passage sur tous
    #                  les événements de chaque match (_game_rows).
    def __init__(self, start: int = 2016, end: int = 2022, game_type: str = REGULAR, data_dir=None):
        self.start, self.end, self.game_type = start, end, game_type

        # Tirs de la partie 2 ; all_columns=True : identifiants nécessaires pour les jointures
        self.df = load_feat_eng_1_df(start, end, game_type, data_dir=data_dir, verbose=False,
                                     all_columns=True)

        # Contexte : même principe qu'à la partie 2, on accumule toutes les lignes dans une liste
        rows = []
        for season in range(start, end + 1):
            for f in _iter_game_files(season, game_type, data_dir):
                rows.extend(_game_rows(json.loads(f.read_text())))
        self.context = pd.DataFrame(rows)

    # _add_context : ajoute à self.df certaines colonnes du contexte, tir par tir.
    # how="left" : on garde exactement les tirs de la partie 2 (ceux sans coordonnées en sont
    # déjà retirés). validate="one_to_one" : erreur si un tir apparaissait deux fois.
    def _add_context(self, columns: list[str]):
        keys = ["game_id", "event_id"]
        self.df = self.df.merge(self.context[keys + columns], on=keys, how="left", validate="one_to_one")

    # question1 : temps du match en secondes et type de tir.
    # period, x, y, distance et angle sont déjà dans les tirs de la partie 2.
    def question1(self):
        self._add_context(["game_seconds", "shot_type"])

    # question2 : informations sur l'événement juste avant le tir (n'importe quel type).
    # Distance : coordonnées brutes des deux événements (même repère), pas besoin de la direction.
    def question2(self):
        self._add_context(["last_event_type", "last_event_x", "last_event_y", "last_event_game_seconds"])
        df = self.df
        df["time_since_last_event"] = (df["game_seconds"] - df["last_event_game_seconds"]).astype("Float64")
        df["distance_from_last_event"] = np.sqrt((df["x"] - df["last_event_x"]) ** 2
                                                 + (df["y"] - df["last_event_y"]) ** 2)

    # question3 : rebond, changement d'angle et vitesse (utilise les colonnes de question2).
    def question3(self):
        # zone + côté défendu : nécessaires pour trouver le filet attaqué (direction d'attaque)
        self._add_context(["zone", "home_team_defending_side"])
        df = self.df

        # rebond = l'événement juste avant est un tir cadré (le gardien l'a arrêté)
        df["rebound"] = df["last_event_type"].eq("shot-on-goal").fillna(False).astype(bool)

        # Angle du tir précédent par rapport au MÊME filet que le tir actuel :
        # on a besoin de la direction d'attaque (même fonction que la partie 2).
        attack_dir = infer_attack_direction(df.assign(season=df["season"].astype(int)))
        last_dx = NET_X - df["last_event_x"] * attack_dir
        last_angle = np.rad2deg(np.arctan2(np.abs(df["last_event_y"]), last_dx))
        # changement d'angle seulement pour les rebonds, 0 sinon (définition de l'énoncé)
        df["angle_change"] = np.where(df["rebound"], np.abs(df["angle"] - last_angle), 0.0)

        # vitesse : distance / temps ; un temps de 0 s donnerait une division par zéro -> manquant
        t = df["time_since_last_event"].where(df["time_since_last_event"] > 0)
        df["speed"] = df["distance_from_last_event"] / t

    # question4 (bonus) : avantage numérique et nombre de patineurs, calculés par le suivi des
    # pénalités (PenaltyTracker, SANS le situationCode). On ajoute aussi, pour la comparaison
    # demandée seulement, les nombres lus dans le situationCode (colonnes sc_*).
    def question4(self):
        self._add_context(["pp_elapsed_seconds", "friendly_skaters", "opposing_skaters", "situation"])
        df = self.df

        # situationCode = [gardien visiteur][patineurs visiteurs][patineurs locaux][gardien local] ;
        # nombre de patineurs selon le situationCode, du point de vue de l'équipe qui tire
        code = df["situation"].astype("string")
        ok = code.str.fullmatch(r"\d{4}").fillna(False)
        away_sk = pd.to_numeric(code.str[1].where(ok), errors="coerce")
        home_sk = pd.to_numeric(code.str[2].where(ok), errors="coerce")
        home = df["is_home_team"].astype("boolean")
        df["sc_friendly_skaters"] = np.where(home, home_sk, away_sk)
        df["sc_opposing_skaters"] = np.where(home, away_sk, home_sk)
        df.loc[~ok | home.isna(), ["sc_friendly_skaters", "sc_opposing_skaters"]] = np.nan
        # gardien retiré (chiffre du gardien = 0) d'un côté ou de l'autre : cause connue de désaccord
        df["sc_goalie_pulled"] = (code.str[0].eq("0") | code.str[3].eq("0")).fillna(False).astype(bool) & ok

    # result : le dataframe final, seulement les colonnes utiles, dans l'ordre de FINAL_COLUMNS
    # (les colonnes d'aide comme zone ou situation sont retirées).
    def result(self) -> pd.DataFrame:
        return self.df[FINAL_COLUMNS]

    # run_all : les questions 1 à 4 dans l'ordre, puis le dataframe final.
    def run_all(self) -> pd.DataFrame:
        self.question1()
        self.question2()
        self.question3()
        self.question4()
        return self.result()

    # question5 : envoie les tirs du match 2017021065 (Winnipeg - Washington, 12 mars 2018),
    # avec toutes les caractéristiques, comme Table Wandb. Il faut avoir appelé les questions 1 à 4
    # et chargé la saison 2017. L'énoncé demande exactement ce nom d'artefact et un seul envoi.
    def question5(self, game_id: int = 2017021065, name: str = "wpg_v_wsh_2017021065"):
        log_wpg_wsh_table(self.result(), game_id, name)


# ======================================================================================
# 5. Cache et point d'entrée
# ======================================================================================
# build_season : une saison complète, sans cache (les 4 questions avec Tache4).
def build_season(season: int, game_type: str = REGULAR, data_dir=None) -> pd.DataFrame:
    return Tache4(season, season, game_type, data_dir).run_all()


# _cache_path : fichier cache d'une saison, ex. processed/feat_eng_2/2017_regular_v2.parquet.
def _cache_path(season, game_type, cache_dir) -> Path:
    cache_dir = Path(cache_dir or os.environ.get("FEAT_ENG_2_CACHE", DEFAULT_CACHE_DIR))
    return cache_dir / f"{season}_{game_type}_v{CACHE_VERSION}.parquet"


# load_season : une saison, avec cache. Lit le Parquet s'il existe, sinon construit puis sauvegarde.
# rebuild=True : ignore le cache (à faire après avoir modifié le code sans changer CACHE_VERSION).
def load_season(season: int, game_type: str = REGULAR, data_dir=None, cache_dir=None,
                rebuild: bool = False) -> pd.DataFrame:
    path = _cache_path(season, game_type, cache_dir)
    if path.exists() and not rebuild:
        return pd.read_parquet(path)                # cas rapide : déjà calculé
    df = build_season(season, game_type, data_dir)  # cas lent (1re fois)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Écriture atomique : on écrit dans un fichier temporaire, puis on le renomme.
    # Si le programme est interrompu pendant l'écriture, le cache n'est jamais à moitié écrit.
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return df


# load_feat_eng_2_df : POINT D'ENTRÉE, dataframe de la partie 4 pour les saisons start..end
# (incluses). Utilisé par l'entraînement (models/data.py, --data feat_eng_2).
# Par défaut 2016-2022 : la saison 2023-24 (test) n'est chargée qu'à la partie 7.
def load_feat_eng_2_df(start: int = 2016, end: int = 2022, game_type: str = REGULAR,
                       data_dir=None, cache_dir=None, rebuild: bool = False,
                       verbose: bool = True) -> pd.DataFrame:
    # Charge chaque saison (cache ou construction) et les empile en un seul tableau
    df = pd.concat([load_season(s, game_type, data_dir, cache_dir, rebuild)
                    for s in range(start, end + 1)], ignore_index=True)
    if verbose:
        print(f"{len(df)} tirs, saisons {start}-{end} ({game_type}), {len(FEATURES) - 1} caractéristiques.")
    return df


# ======================================================================================
# 6. Bonus : comparaison avec le situationCode
# ======================================================================================
def compare_with_situation(df: pd.DataFrame) -> pd.DataFrame:
    """Pourcentage de tirs où le suivi des pénalités donne les mêmes nombres que le situationCode,
    et causes principales de désaccord. Retourne un petit tableau (à mettre dans le blogue).

    Un tir « est d'accord » si les DEUX nombres (équipe qui tire et adversaire) sont égaux.
    Les tirs sans situationCode valide sont exclus du calcul.
    """
    ok = df["sc_friendly_skaters"].notna() & df["friendly_skaters"].notna()
    d = df[ok]
    agree = (d["friendly_skaters"] == d["sc_friendly_skaters"]) & (d["opposing_skaters"] == d["sc_opposing_skaters"])
    bad = d[~agree]

    # Classement des désaccords, dans cet ordre (chaque tir dans une seule catégorie) :
    # gardien retiré pour un attaquant supplémentaire : invisible pour le suivi des pénalités
    pulled = bad["sc_goalie_pulled"]
    overtime = ~pulled & (bad["period"] >= 4)
    other = ~pulled & ~overtime

    print(f"Accord avec le situationCode : {agree.mean():.2%} de {len(d)} tirs")
    summary = pd.DataFrame({
        "cause": ["gardien retiré (attaquant supplémentaire)", "prolongation", "autres (pénalités)"],
        "tirs": [int(pulled.sum()), int(overtime.sum()), int(other.sum())],
    })
    summary["% des désaccords"] = (100 * summary["tirs"] / max(len(bad), 1)).round(1)
    print(summary.to_string(index=False))
    return summary


# ======================================================================================
# 7. Question 5 : le match Winnipeg - Washington dans Wandb
# ======================================================================================
def log_wpg_wsh_table(df: pd.DataFrame, game_id: int = 2017021065, name: str = "wpg_v_wsh_2017021065"):
    """Envoie les tirs du match 2017021065 (toutes les caractéristiques) comme Table Wandb.

    L'énoncé demande exactement ce nom d'artefact et un seul envoi : ne pas relancer pour rien.
    """
    # import ici : wandb n'est nécessaire que pour cette question
    import wandb

    game = df[df["game_id"] == game_id]
    if game.empty:
        raise ValueError(f"Match {game_id} absent : téléchargez la saison 2017 d'abord.")
    # Espace et projet lus dans les variables d'environnement (jamais la clé dans le code)
    run = wandb.init(entity=os.environ.get("WANDB_ENTITY"),
                     project=os.environ.get("WANDB_PROJECT", "milestone-2"),
                     name=name, job_type="dataset", tags=["part4", "q5"],
                     config={"game_id": game_id, "features": list(FEATURES)})
    artifact = wandb.Artifact(name, type="dataset")
    # astype(object) + where(..., None) : wandb.Table n'accepte pas pd.NA (types « nullable »)
    artifact.add(wandb.Table(dataframe=game.astype(object).where(game.notna(), None)), name)
    run.log_artifact(artifact)
    print(f"{len(game)} tirs envoyés. Run : {run.url}")
    run.finish()


def features_markdown() -> str:
    """Liste des caractéristiques au format Markdown, prête à coller dans le blogue."""
    lines = ["| Colonne | Description |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in FEATURES.items()]
    return "\n".join(lines)


# Exécuté seulement quand on lance le fichier directement (pas lors d'un import)
if __name__ == "__main__":
    # Ligne de commande : uv run python -m ift6758.features.feat_eng_2 [options]
    import argparse

    p = argparse.ArgumentParser(description="Partie 4 : construire / vérifier les caractéristiques.")
    p.add_argument("--start", type=int, default=2016)
    p.add_argument("--end", type=int, default=2022)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--compare-situation", action="store_true", help="bonus : accord avec le situationCode")
    p.add_argument("--features-md", action="store_true", help="afficher la liste pour le blogue")
    p.add_argument("--log-wpg-wsh", action="store_true", help="question 5 : envoyer le match dans Wandb")
    a = p.parse_args()

    if a.log_wpg_wsh:
        log_wpg_wsh_table(load_feat_eng_2_df(2017, 2017, rebuild=a.rebuild))
    else:
        data = load_feat_eng_2_df(a.start, a.end, rebuild=a.rebuild)
        if a.compare_situation:
            compare_with_situation(data)
    if a.features_md:
        print(features_markdown())
