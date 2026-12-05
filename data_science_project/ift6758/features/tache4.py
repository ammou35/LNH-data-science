import pandas as pd
import numpy as np
import wandb
import ift6758.data.tidy_data as tidy_data

from pathlib import Path
from datetime import timedelta
from ift6758.data import season_to_pandas, save_to_csv, load_season, infer_attack_direction
from ift6758.visualizations.simple_viz import compute_distance

def convert_time_in_seconds(column):
    if pd.isna(column):
        return np.nan
    minutes, sec = map(int, column.split(":"))
    time_in_seconds = timedelta(minutes=minutes, seconds=sec)
    return int(time_in_seconds.total_seconds())

class Tache4:
    def __init__(self, data_dir = Path(tidy_data.__file__).resolve().parent):
        self.raw_dir = data_dir / "raw"
        self.processed_dir = data_dir / "processed"

        # remplacer par la fonction du script de nathan
        dataframes = []
        for season in range(2016, 2024):
            filepath = Path(self.processed_dir / f"shots_{season}.csv")
            if (filepath.is_file()):
                df = pd.read_csv(filepath)
            else:
                print(f"Creation du tidy df de la saison {season}...")
                df = season_to_pandas(season, data_dir=self.raw_dir)

                print(f"Saison {season} faite")
                print(f"Sauvegarde de shots_{season}...")
                save_to_csv(df, f"shots_{season}", self.processed_dir)
            dataframes.append(df)

        self.df = pd.concat(dataframes)

    def question1(self):
        df = self.df

        time_in_seconds = df["time_in_period"].map(convert_time_in_seconds)
        df["game_seconds"] = (df["period"] - 1) * 1200 + time_in_seconds

        # period, shot_type x et y figurent déjà dans le dataframe

        df["shot_distance"] = compute_distance(df)["distance"]
        direction = infer_attack_direction(df)
        df["shot_angle"] = np.degrees(np.arctan2(np.abs(df["y"]), 89 - df["x"] * direction))

        self.df = df

    def question2(self):
        raw_seasons = []

        for season in range(2016, 2024):
            games = load_season(season, data_dir=self.raw_dir)
            for game in games:
                game_df = pd.json_normalize(game["plays"])
                shifted_game = game_df.shift(1)

                # ajout du type et des coordonnées liées à l'évenement précédent
                df = pd.DataFrame({
                    'game_id': game["id"],
                    'event_id': game_df["eventId"],
                    'last_event_type': shifted_game["typeDescKey"],
                    'last_event_x': shifted_game["details.xCoord"],
                    'last_event_y': shifted_game["details.yCoord"],
                    'last_event_time': shifted_game["timeInPeriod"],
                    'last_event_period': shifted_game["periodDescriptor.number"]
                })

                keep = game_df["typeDescKey"].isin(["shot-on-goal", "goal"])
                raw_seasons.append(df.loc[keep])

        raw_df = pd.concat(raw_seasons)
        df = pd.merge(self.df, raw_df, on=("game_id", "event_id"), how="left")

        now_time = df['time_in_period'].map(convert_time_in_seconds, na_action="ignore")
        prev_time = df['last_event_time'].map(convert_time_in_seconds, na_action="ignore")

        # ajout de durée depuis le dernier évènement en fonction de si même période ou différente
        df["time_since_last_event"] = (df["period"] - df["last_event_period"]) * 1200 + now_time - prev_time
        df['distance_from_last_event'] = np.sqrt((df['x'] - df['last_event_x'])**2 + (df['y'] - df['last_event_y'])**2)

        self.df = df

    def question3(self):
        df = self.df

        df['rebound'] = df['last_event_type'] == "shot-on-goal"

        direction = infer_attack_direction(df)
        current_angle = np.degrees(np.arctan2(df["y"] * direction, 89 - df["x"] * direction))
        last_angle = np.degrees(np.arctan2(df["last_event_y"] * direction, 89 - df["last_event_x"] * direction))
        difference = np.abs(current_angle - last_angle)
        df["shot_angle_change"] = np.minimum(difference, 360 - difference).where(df["rebound"], 0)

        df['speed'] = df['distance_from_last_event'] / df['time_since_last_event'].replace(0, np.nan)

        self.df = df

    def question4(self):
        rows = []
        total = 0
        correct = 0

        for season in range(2016, 2024):
            games = load_season(season, data_dir=self.raw_dir)

            for game in games:
                home_team = game["homeTeam"]["id"]
                away_team = game["awayTeam"]["id"]
                penalties = []
                power_play_start = None
                power_play_team = None
                events_by_time = {}

                for event in game["plays"]:
                    period = event["periodDescriptor"]["number"]
                    seconds = (period - 1) * 1200 + convert_time_in_seconds(event["timeInPeriod"])
                    if seconds not in events_by_time:
                        events_by_time[seconds] = []

                    events_by_time[seconds].append(event)

                for seconds in sorted(events_by_time):
                    events = events_by_time[seconds]
                    period = events[0]["periodDescriptor"]["number"]

                    for penalty in penalties.copy():
                        while penalty in penalties and penalty["end"] <= seconds:
                            if penalty["remaining_parts"] == 2:
                                penalty["remaining_parts"] = 1
                                penalty["end"] += 120
                            else:
                                penalties.remove(penalty)

                    for event in events:
                        if event["typeDescKey"] != "penalty":
                            continue

                        details = event.get("details", {})
                        team = details.get("eventOwnerTeamId")
                        penalty_type = details.get("typeCode")
                        duration = details.get("duration")

                        if team not in (home_team, away_team):
                            continue

                        if penalty_type in ("MIN", "BEN") and duration in (2, 4):
                            penalties.append({
                                "team": team,
                                "end": seconds + 120,
                                "remaining_parts": duration // 2,
                                "minor": True
                            })

                        elif penalty_type in ("MAJ", "MAT") and duration == 5:
                            penalties.append({
                                "team": team,
                                "end": seconds + 300,
                                "remaining_parts": 1,
                                "minor": False
                            })

                    home_penalties = 0
                    away_penalties = 0

                    for penalty in penalties:
                        if penalty["team"] == home_team:
                            home_penalties += 1
                        else:
                            away_penalties += 1

                    current_power_play = None

                    if home_penalties < away_penalties:
                        current_power_play = home_team
                    elif away_penalties < home_penalties:
                        current_power_play = away_team

                    if current_power_play != power_play_team:
                        power_play_team = current_power_play
                        power_play_start = seconds if power_play_team is not None else None

                    for event in events:
                        if event["typeDescKey"] not in ("shot-on-goal", "goal"):
                            continue

                        shooting_team = event["details"]["eventOwnerTeamId"]

                        if period == 4 and game["gameType"] == 2:
                            home_skaters = 3 + max(0, away_penalties - home_penalties)
                            away_skaters = 3 + max(0, home_penalties - away_penalties)
                        else:
                            home_skaters = max(3, 5 - home_penalties)
                            away_skaters = max(3, 5 - away_penalties)

                        if shooting_team == home_team:
                            friendly = home_skaters
                            opposing = away_skaters
                        else:
                            friendly = away_skaters
                            opposing = home_skaters

                        advantage_time = 0
                        if power_play_start is not None:
                            advantage_time = seconds - power_play_start

                        rows.append({
                            "game_id": game["id"],
                            "event_id": event["eventId"],
                            "advantage_seconds": advantage_time,
                            "friendly_skaters": friendly,
                            "opposing_skaters": opposing
                        })

                        situation = event.get("situationCode")

                        if isinstance(situation, str) and len(situation) == 4 and situation.isdigit():
                            actual_home = int(situation[2])
                            actual_away = int(situation[1])

                            if shooting_team == home_team:
                                expected = (actual_home, actual_away)
                            else:
                                expected = (actual_away, actual_home)

                            total += 1
                            if (friendly, opposing) == expected:
                                correct += 1

                        if event["typeDescKey"] == "goal" and friendly > opposing:
                            penalized_team = away_team if shooting_team == home_team else home_team

                            for penalty in penalties.copy():
                                if penalty["team"] == penalized_team and penalty["minor"]:
                                    if penalty["remaining_parts"] == 2:
                                        penalty["remaining_parts"] = 1
                                        penalty["end"] = seconds + 120
                                    else:
                                        penalties.remove(penalty)
                                    break

                            # un avantage peut se terminer après le but
                            home_penalties = sum(p["team"] == home_team for p in penalties)
                            away_penalties = sum(p["team"] == away_team for p in penalties)

                            if home_penalties == away_penalties:
                                power_play_team = None
                                power_play_start = None

        bonus = pd.DataFrame(rows)
        self.df = self.df.merge(bonus, on=["game_id", "event_id"], how="left")

        if total > 0:
            print(f"Concordance avec situationCode : {100 * correct / total:.2f}%")

    def question5(self):
        run = wandb.init(project="milestone-2")

        # create a wandb Artifact for each meaningful step
        artifact = wandb.Artifact(
            "wpg_v_wsh_2017021065",
            type="dataset"
        )

        # add data
        df = self.df.loc[self.df["game_id"].astype(str) == "2017021065"].copy()
        my_table = wandb.Table(dataframe=df)
        artifact.add(my_table, "wpg_v_wsh_2017021065")
        run.log_artifact(artifact)

        print(run.url)
        run.finish()

