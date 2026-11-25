import pandas as pd
import numpy as np
import wandb
import ift6758.data.tidy_data as tidy_data

from pathlib import Path
from datetime import timedelta
from ift6758.data import season_to_pandas, save_to_csv, load_season, infer_attack_direction
from ift6758.visualizations.simple_viz import compute_distance

def convert_time_in_seconds(column):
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
                try:
                    print(f"Creation du tidy df de la saison {season}...")
                    df = season_to_pandas(season, data_dir=self.raw_dir)
                except:
                    print("Erreur")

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

        df["shot_distance"] = compute_distance(df)
        direction = infer_attack_direction(df)
        df["shot_angle"] = np.degrees(np.arctan2(df["y"] * direction, 89 - df["x"] * direction))

        self.df = df

    def question2(self):
        raw_seasons = []

        for season in range(2016, 2024):
            games = load_season(season, data_dir=self.raw_dir) + load_season(season, "playoffs", data_dir=self.raw_dir)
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
        df['time_since_last_event'] = now_time - prev_time
        df.loc[df['period'] != df['last_event_period'], 'time_since_last_event'] = (1200 - prev_time + now_time)

        df['distance_from_last_event'] = np.sqrt((df['x'] - df['last_event_x'])**2 + (df['y'] - df['last_event_y'])**2)

        self.df = df

    def question3(self):
        df = self.df

        df['rebound'] = df['last_event_type'] == "shot-on-goal"
        direction = infer_attack_direction(df)
        df['shot_angle_change'] = df['shot_angle'] + np.degrees(np.arctan2(df["last_event_y"]*direction,
                                                                           89 - df["last_event_x"] * direction)) # + ou - -> À VÉRIFIER
        df.loc[df['rebound'], 'shot_angle_change'] = 0
        df['speed'] = df['distance_from_last_event'] / df['time_since_last_event'].replace(0, np.nan)

        self.df = df

    def question4(self):
        pass

    def question5(self):
        run = wandb.init(project="my_project")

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

