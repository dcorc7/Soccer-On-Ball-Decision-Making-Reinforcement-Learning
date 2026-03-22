import os

import polars as pl
import pickle as pkl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import OneHotEncoder  
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Tuple, Literal


class WinProbabilityRewardModel:
    def __init__(self,
                 model_type: Literal['logistic_regression', 'random_forest', 'ada_boost', 'mlp', 'knn'] = 'mlp',
                 build_dataset: bool = True,
                 data_input_path: str = "data/cleaned_data/logistic_reward_dataset.parquet"):

        # Ensure the necessary data is present
        if not build_dataset and not os.path.isfile(data_input_path):
            raise FileNotFoundError(f"Data input path does not exist: {data_input_path}. Please run with build_dataset = True")
        
        self.model_type = model_type
        self.build_dataset = build_dataset
        self.data_input_path = data_input_path
        
        # Define the basic Logistic Model
        # Does not currently support hyperparameter tuning -- that was done manually
        if model_type == 'logistic_regression':
            self.model = LogisticRegression(class_weight={'WIN': 1, 'DRAW': 1.35, 'LOSS': 1.1})
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight={'WIN': 1, 'DRAW': 1.46, 'LOSS': 1.15}
            )
        elif model_type == 'ada_boost':
            self.model = AdaBoostClassifier(n_estimators=100)
        elif model_type == 'knn':
            self.model = KNeighborsClassifier(n_neighbors=701)
        elif model_type == 'mlp':
            self.model = MLPClassifier(hidden_layer_sizes=(50, 25), max_iter=500)
        
    def prepare_data(self):
        if not self.build_dataset:
            self.features_and_targets = pl.scan_parquet(self.data_input_path)
        
        else:
            self.load_and_preprocess_data()
            self.save_dataset()

        self.machine_clean()


    def load_and_preprocess_data(
        self,
        data_input_path: str = "data/cleaned_data/master_epl_dataset.parquet",
    ) -> pl.LazyFrame:
        """
        Function to load and preprocess the events data for logistic reward modeling. Via a 3 stage pipeline:
        1) Compute match results per team per match (WIN/LOSS/DRAW)
        2) Compute running goals totals per team and opponent per event
        3) Build final features DataFrame with:
           - event_id
           - event_num_in_game
           - total_rp_diff
           - match_result
           - start_adj_x
           - start_adj_y

        """
        if not os.path.isfile(data_input_path):
            raise FileNotFoundError(f"Data input path does not exist: {data_input_path}. Please build the master dataset first.")

        # Load once as lazy
        events = (
            pl.scan_parquet(data_input_path)
            .with_columns(
                [
                    pl.col("team_id").cast(pl.Int64),
                    pl.col("home_team_id").cast(pl.Int64),
                    pl.col("away_team_id").cast(pl.Int64),
                ]
            )
            .pipe(self._assign_goal_values)
        )

        # -----------------------------------------------------------
        # 1) MATCH RESULTS  (PIPE #1)
        # -----------------------------------------------------------
        self._build_match_results(events)

        # -----------------------------------------------------------
        # 2) RUNNING GOALS  (PIPE #2)
        # -----------------------------------------------------------
        self._build_running_goals_totals(events)
    
        # -----------------------------------------------------------
        # 3) FINAL FEATURES AND TARGETS (PIPE #3)
        # -----------------------------------------------------------
        self.features_and_targets = self._build_final_features(events)
        
        return self.features_and_targets

    def machine_clean(self) -> pl.LazyFrame:
        """
        Clean and prepare the Feature and Target data for ML model training:
        """
        # Make the self.df suitable for ML model training
        self.features = (
            (self.features_and_targets
            .pipe(self._remove_feature_nulls))
            .select(
                [
                    "event_num_in_game",
                    "total_rp_diff",
                    "start_adj_x",
                    "start_adj_y",
                    "team_attacking_rating",
                    "team_defending_rating",
                    "opponent_attacking_rating",
                    "opponent_defending_rating",
                ]
            )
        ).collect()

        self.targets = self.features_and_targets.pipe(self._remove_feature_nulls).select("match_result").collect()

        # Convert to pandas/numpy
        X = self.features.to_pandas().values
        y = self.targets.to_pandas().squeeze().values

        self.X = X
        self.y = y

        # Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        self.X_val, self.X_test, self.y_val, self.y_test = train_test_split(
            self.X_test, self.y_test, test_size=0.5, random_state=42
        )
        # Standardize numerical features and One-Hot Encode categorical features
        self.n_feats = self.X_train.shape[1]
        self.num_cols = list(range(0, self.n_feats))

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.num_cols),
            ],
        )

        # Full pipe not required, but helpful in case of future additions
        self.pipeline = Pipeline([("preprocessor", preprocessor)])

        # Fit pipeline 
        self.X_train = self.pipeline.fit_transform(self.X_train)
        
        # Format y
        self.y_train = np.asarray(self.y_train).ravel()
        self.y_val = np.asarray(self.y_val).ravel()
        self.y_test = np.asarray(self.y_test).ravel()

        # Save scaler & selector to disk
        models_dir = os.path.join("data", "models", "wp_reward_model", f"{self.model_type}_reward")
        os.makedirs(models_dir, exist_ok=True)
        scl_path = os.path.join(models_dir, f"pipeline_{self.model_type}.pkl")
        with open(scl_path, "wb") as f:
            pkl.dump(self.pipeline, f)

    def fit(self):
        if self.model_type == 'mlp':
            # For the mlp, use sample weights here
            weight_dict = {'WIN': 1, 'DRAW': 1.33, 'LOSS': 1.1}
            sample_weights = np.array([weight_dict[label] for label in self.y_train])
            self.model.fit(self.X_train, self.y_train, sample_weight=sample_weights)
        elif self.model_type  == 'knn':
            self.X_train[:, 0] = self.X_train[:, 0] * 20
            self.X_train[:, 1] = self.X_train[:, 1] * 25
            self.model.fit(self.X_train, self.y_train)
        else:
            self.model.fit(self.X_train, self.y_train)

    def final_fit(self):
         # Fit pipeline 
        X = self.pipeline.fit_transform(self.X)
        
        # Format y
        y = np.asarray(self.y).ravel()

        models_dir = os.path.join("data", "models", "wp_reward_model", f"final_{self.model_type}_reward")
        os.makedirs(models_dir, exist_ok=True)
        scl_path = os.path.join(models_dir, f"pipeline_final_{self.model_type}.pkl")
        with open(scl_path, "wb") as f:
            pkl.dump(self.pipeline, f)
        if self.model_type == 'mlp':
            # For the mlp, use sample weights here
            weight_dict = {'WIN': 1, 'DRAW': 1.33, 'LOSS': 1.1}
            sample_weights = np.array([weight_dict[label] for label in y])
            self.model.fit(X, y, sample_weight=sample_weights)
        elif self.model_type  == 'knn':
            X[:, 0] = X[:, 0] * 20
            X[:, 1] = X[:, 1] * 25
            self.model.fit(X, y)
        else:
            self.model.fit(X, y)

        # Save model to disk
        model_dir_path = os.path.join("data", "models", "wp_reward_model", f"final_{self.model_type}_reward")
        model_path = os.path.join(model_dir_path, f"final_{self.model_type}_reward_model.pkl")
        with open(model_path, "wb") as f:
            pkl.dump(self.model, f)

    def cross_validate(self, cv: int, n_jobs: int = 1, scoring_type: Literal['accuracy', 'neg_log_loss']='accuracy'):
        scores = cross_val_score(
            self.model, self.X_train, self.y_train, cv=cv, n_jobs=n_jobs, scoring=scoring_type
        )
        print(f"Cross-validation scores: {scores}")
        print(f"Mean CV score: {scores.mean()}")

    def confusion_matrix(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        normalize: Literal['true', 'pred', 'all', None] = None,
    ) -> None:
        """
        Compute and display the confusion matrix.

        Args:
            predictions: Predicted labels (1D NumPy array).
            targets: True labels (1D NumPy array).
            normalize: Normalization mode for the confusion matrix. Options:
                - 'true': Normalize by the true labels.
                - 'pred': Normalize by the predicted labels.
                - 'all': Normalize by the total number of samples.
                - None: No normalization.
        """
        # Compute the confusion matrix
        cm = confusion_matrix(y_true=targets, y_pred=predictions, normalize=normalize)

        unique_labels = np.unique(targets)

        
        # Display the confusion matrix with label names
        fig, ax = plt.subplots()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=unique_labels)
        disp.plot(cmap="Blues", ax=ax)

        save_path = os.path.join("data", "models", "wp_reward_model", "training_pics")
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(f"data/models/wp_reward_model/training_pics/{self.model_type}_confusion_matrix.png", dpi=300, bbox_inches="tight")



    def predict(self, features: pl.DataFrame, prediction_type: Literal['labels', 'probabilities']) -> pl.Series:
        # Accept polars DataFrame or numpy array
        if isinstance(features, pl.DataFrame):
            X = features.to_pandas().values
        else:
            X = np.asarray(features)

        # Apply pipeline if present
        if hasattr(self, "pipeline") and self.pipeline is not None:
            X = self.pipeline.transform(X)

        if prediction_type == 'labels':
            predictions = self.model.predict(X)
        elif prediction_type == 'probabilities':
            predictions = self.model.predict_proba(X)
        else:
            raise ValueError(f"Unknown prediction type: {prediction_type}")

        return pl.Series(predictions)
    
    def score(self, predictions: pl.DataFrame, targets: pl.Series, accuracy_type:Literal['accuracy', 'log_loss']) -> float:
        if accuracy_type == 'accuracy':
            score_value = accuracy_score(targets.to_numpy(), predictions.to_numpy())
        elif accuracy_type == 'log_loss':
            score_value = log_loss(targets.to_numpy(), predictions.to_numpy())
        else:
            raise ValueError(f"Unknown accuracy type: {accuracy_type}")
        
        return score_value
    
    def save_dataset(self) -> None:
        """
        Save the prepared dataset to disk.
        """
        if isinstance(self.features_and_targets, pl.LazyFrame):
            self.features_and_targets.collect().write_parquet(self.data_input_path)
        else:
            self.features_and_targets.write_parquet(self.data_input_path)

    def save_model(self, model_path: str) -> None:
        """
        Save the trained model to disk.

        Args:
            model_path: Path to save the model (including filename).
        """
        with open(model_path, "wb") as f:
            pkl.dump(self.model, f)

    def _assign_goal_values(self, events: pl.LazyFrame) -> pl.LazyFrame:
        return events.with_columns(
            pl.when(pl.col("action_type") == "GOAL")
            .then(1)
            .when(pl.col("action_type") == "OWN_GOAL")
            .then(-1)
            .otherwise(0)
            .alias("relative_points")
        )

    def _create_opponent_column(self, events: pl.LazyFrame) -> pl.LazyFrame:
        return events.with_columns(
            pl.when(pl.col("team_id") == pl.col("home_team_id"))
            .then(pl.col("away_team_id"))
            .otherwise(pl.col("home_team_id"))
            .alias("opponent_team_id")
        )

    def _build_match_results(self, events: pl.LazyFrame) -> pl.LazyFrame:
        match_results = (
            events.select(
                [
                    "match_id",
                    "team_id",
                    "home_team_id",
                    "away_team_id",
                    "relative_points",
                ]
            )
            .group_by(["match_id", "team_id", "home_team_id", "away_team_id"])
            .agg(
                pl.sum("relative_points").alias("team_pts")
            )  # total points per team per match
            .filter(pl.col("team_id") != -999)
            # Assign opponent team ID depending on which team the action is based on
            .pipe(self._create_opponent_column)
        )

        # Take a column subset of the full match result dataset to represent all
        # off the opponents totals. This will be joined back to the main match_results
        # to determine WIN/LOSS/DRAW for each team.
        opponent_totals = match_results.select(
            [
                "match_id",
                pl.col("team_id").alias("opponent_team_id"),
                pl.col("team_pts").alias("opp_pts"),
            ]
        )

        # Join the 'opponents' totals back to the main match_results where the opponent_id col
        # equals the opponent_team_id in the match results (for the same match_id)
        match_results = (
            match_results.join(
                opponent_totals, on=["match_id", "opponent_team_id"], how="left"
            )
            # Calculate final match result based on team_pts vs opp_pts
            .with_columns(
                pl.when(pl.col("team_pts") > pl.col("opp_pts"))
                .then(pl.lit("WIN"))
                .when(pl.col("team_pts") < pl.col("opp_pts"))
                .then(pl.lit("LOSS"))
                .otherwise(pl.lit("DRAW"))
                .alias("match_result")
            )
            .select(["match_id", "team_id", "match_result"])
            .unique()
        )

        self.match_results = match_results
        return match_results

    def _build_running_goals_totals(
        self, events: pl.LazyFrame
    ) -> Tuple[pl.LazyFrame, pl.LazyFrame]:
        events_with_current_score = (
        events.sort(["match_id", "event_num_in_game"])
        .with_columns([
            (
                pl.col("relative_points")
                .cum_sum()
                .over(["match_id", "team_id"])
                .alias("team_rp_inclusive")
            ),
            (
                pl.col("relative_points")
                .shift(1)
                .cum_sum()
                .over(["match_id", "team_id"])
                .fill_null(0)
                .alias("team_rp_before")  # First calculate cumsum per team
            )
        ])
        .select(
            [
                "event_id",
                "match_id",
                "event_num_in_game",
                pl.col("team_id"),
                "team_rp_inclusive",
                "team_rp_before",
            ]
        )
        .with_columns(pl.col("team_id").cast(pl.Int64))
    )


        self.events_with_current_score = events_with_current_score

        return events_with_current_score

    def _build_final_features(self, events: pl.LazyFrame) -> pl.LazyFrame:
        fifa_team_ratings = pl.scan_csv('data/raw_data/fifa_team_ratings.csv')
        
        final_events_df = (
            events
            .join(self.match_results, on=["match_id", "team_id"], how="left")
            .pipe(self._create_opponent_column)
            # Attach team's cumulative score
            .join(
                self.events_with_current_score,
                left_on=["event_id", "team_id"],
                right_on=["event_id", "team_id"],
                how="left",
            )
            # Attach opponent's cumulative score
            # Join on match_id + opponent_team_id, then use join_asof to get the most recent score
            .join_asof(
                self.events_with_current_score.rename({"team_id": "opponent_team_id", "team_rp_inclusive": "opponent_rp_inclusive", "team_rp_before": "opponent_rp_before"}),
                by=["match_id", "opponent_team_id"],
                on="event_num_in_game",
                strategy="backward",
            )
            .with_columns( # Only possible to have nulls at the beginning of a match or plays we will later drop
                pl.col('team_rp_before').fill_null(0),
                pl.col('opponent_rp_inclusive').fill_null(pl.col('team_rp_before') * -1),
            )
            .with_columns(
                (pl.col("team_rp_before") - pl.col("opponent_rp_inclusive")).alias("total_rp_diff") # opp is inclusive bc of asof join backward
            )
            # .join(fifa_team_ratings, left_on="team_id", right_on="team_id", how="left")
            # .rename({"attacking_rating": "team_attacking_rating", "defending_rating": "team_defending_rating"})
            # .join(fifa_team_ratings, left_on="opponent_team_id", right_on="team_id", how="left")
            # .rename({"attacking_rating": "opponent_attacking_rating", "defending_rating": "opponent_defending_rating"})
            .with_columns(# Fill null ratings with mean ratings -- only the last row which will be dropped later anyways
                pl.col('team_attacking_rating').fill_null(pl.col('team_attacking_rating').mean()),
                pl.col('team_defending_rating').fill_null(pl.col('team_defending_rating').mean()),
                pl.col('opponent_attacking_rating').fill_null(pl.col('opponent_attacking_rating').mean()),
                pl.col('opponent_defending_rating').fill_null(pl.col('opponent_defending_rating').mean()),
            )
            .select(
                [
                    "event_id",
                    "event_num_in_game",
                    "total_rp_diff",
                    "match_result",
                    "start_adj_x",
                    "start_adj_y",
                    "team_attacking_rating",
                    "team_defending_rating",
                    "opponent_attacking_rating",
                    "opponent_defending_rating",
                ]
            )
        )

        self.features_and_targets = final_events_df
        return final_events_df
    
    def _remove_feature_nulls(self, df: pl.LazyFrame) -> pl.LazyFrame:
        return df.filter(
                pl.col("match_result").is_not_null(),
                pl.col('total_rp_diff').is_not_null(),
                pl.col("start_adj_x") != -999,
                pl.col("start_adj_y") != -999,
            )
    
    def plot_prediction_confidence(self, val_with_pred: pd.DataFrame) -> None:
        sample = val_with_pred.sample(10000)

        plt.figure(figsize=(9,7))

        # color map for classes
        colors = {
            "WIN": "blue",
            "DRAW": "green",
            "LOSS": "red"
        }

        for label, group in sample.groupby("target"):
            x = group[0]
            y = group["max_prob"]

            # scatter
            plt.scatter(
                x, y,
                alpha=0.4,
                label=label,
                color=colors.get(label, "gray"),
            )

            # regression line for each group
            m, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 500)
            plt.plot(xs, m*xs + b, color=colors.get(label, "gray"))

        plt.xlabel("Column 0")
        plt.ylabel("max_col")
        plt.title(f"Scatter Colored by Target with Regression Lines -- Log Loss: {self.val_log_loss:.4f}")
        plt.legend()
        
        save_path = os.path.join("data", "models", "wp_reward_model", "training_pics")
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"{self.model_type}_confidence_by_time.png"), dpi=300, bbox_inches="tight")

    def evaluate_model(self, save_model: bool = True) -> None:
        # Conduct accuracy evaluation and CM
        val_predictions_label = self.predict(
            pl.DataFrame(self.X_val), prediction_type='labels'
        ) 
        val_with_pred = pd.DataFrame(np.hstack((self.X_val, np.array(val_predictions_label).reshape(-1,1))))
        val_with_pred['target'] = self.y_val

        # Plot the confusion matrix
        self.confusion_matrix(
            targets=self.y_val, predictions=val_predictions_label
        )

        # Conduct the log loss evaluation
        val_predictions = self.predict(
            pl.DataFrame(self.X_val), prediction_type='probabilities'
        )
        self.val_log_loss = self.score(
            val_predictions, pl.Series(self.y_val), accuracy_type='log_loss'
        )
        print(f"Validation Log Loss: {self.val_log_loss}")

        val_predictions_proba = np.array(val_predictions)  # Shape: (n_samples, 3)
        val_with_pred = pd.DataFrame(np.hstack((self.X_val, val_predictions_proba)))
        val_with_pred['target'] = self.y_val
        val_with_pred['max_prob'] = val_predictions_proba.max(axis=1)  # Max probability per sample

        self.plot_prediction_confidence(pd.DataFrame(val_with_pred))

        if save_model:
            self.save_model(model_path=f"data/models/wp_reward_model/{self.model_type}_reward/{self.model_type}_reward_model.pkl")
