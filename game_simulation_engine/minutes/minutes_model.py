from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from game_simulation_engine.minutes.minutes_distribution import MinutesDistribution
from game_simulation_engine.minutes.minutes_report import score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]


class XGBoostMinutesModel:
    SAVED_MODEL_PATH = ROOT / "models" / "saved_models" / "xgb_minutes_model.joblib"
    SAVED_MINUTES_DISTRIBUTION_PATH = MinutesDistribution.SAVED_PATH
    TRAIN_SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
    VALID_SEASONS = ["2025-26"]
    TEST_SEASONS = ["2026-27"]

    BASE_PARAMS = dict(
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="mae",
    )
    PARAM_GRID = [
        {"max_depth": depth, "min_child_weight": weight}
        for depth in (3, 5)
        for weight in (1, 10)
    ]
    # Counted in game days, not calendar days, so a window that ends just after
    # the offseason still validates on real games.
    INNER_VALID_GAME_DAYS = 20

    def __init__(self, features: pd.DataFrame):
        # The table returned by MinuteFeaturesBuilder.build().
        self.features = features
        self.game_dates = pd.to_datetime(features["game_date"])
        self.target = "min"
        self.feature_columns = [
            "starting",
            "start_rate_last_10",
            "min_ewm_5",
            "min_ewm_10",
            "min_ewm_20",
            "season_average",
            "standard_deviation_season_average",
            "share_of_team_minutes_last_10",
            "minutes_rank_by_team_last_10",
            "is_back_to_back",
            "days_since_last_game",
            "is_home",
            "coach_rotation_last_10",
            "depth_rank_by_position",
            "vacated_min_same_position",
            "n_out_same_position",
        ]
        self.model = None

    def _xy(self, mask):
        rows = self.features[mask]
        return rows[self.feature_columns], rows[self.target]

    def _split(self, seasons):
        return self._xy(self.features["season_year"].isin(seasons))

    def _research_mask(self):
        """Every season except the holdout. Walk-forward never looks past this."""
        return self.features["season_year"].isin(
            self.TRAIN_SEASONS + self.VALID_SEASONS
        )

    def fit(self, train_seasons=None, valid_seasons=None):
        if train_seasons is None:
            train_seasons = self.TRAIN_SEASONS
        if valid_seasons is None:
            valid_seasons = self.VALID_SEASONS
        X_train, y_train = self._split(train_seasons)
        X_valid, y_valid = self._split(valid_seasons)
        self.model = XGBRegressor(
            n_estimators=1000,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=42,
            early_stopping_rounds=10,
        )
        self.model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        return self

    def walk_forward_anchored(self, min_train_seasons=3, params=None, on_month=None):
        """Refit every month on all games since the first season."""
        windows = self._monthly_windows(min_train_seasons)
        return self._walk_forward(windows, params, on_month)

    def walk_forward_rolling(
        self, train_days=3 * 365, min_train_seasons=3, params=None, on_month=None
    ):
        """Refit every month on only the last `train_days` days of games."""
        windows = self._monthly_windows(min_train_seasons, train_days)
        return self._walk_forward(windows, params, on_month)

    def final_audit(self, train_days=None):
        """Train on research seasons and score the holdout once.

        A numeric ``train_days`` matches the rolling walk-forward window.
        """
        holdout = self.features["season_year"].isin(self.TEST_SEASONS)
        train = self._research_mask()
        if train_days is not None:
            holdout_start = self.game_dates[holdout].min()
            train &= self.game_dates >= holdout_start - pd.Timedelta(days=train_days)
        chosen = self._tune(train)
        return {**chosen, **self.evaluate(self.features[holdout])}

    def _monthly_windows(self, min_train_seasons=3, train_days=None):
        """Return monthly train and score windows."""
        research = self._research_mask()
        dates = self.game_dates[research]
        seasons = self.TRAIN_SEASONS + self.VALID_SEASONS
        first_scored = dates[
            self.features.loc[research, "season_year"] == seasons[min_train_seasons]
        ].min()
        months = sorted(dates[dates >= first_scored].dt.to_period("M").unique())

        windows = []
        for month in months:
            cutoff = month.to_timestamp()
            month_end = (month + 1).to_timestamp()
            if train_days is None:
                train_start = dates.min()
            else:
                train_start = cutoff - pd.Timedelta(days=train_days)
            windows.append((train_start, cutoff, month_end))
        return windows

    def _walk_forward(self, windows, params=None, on_month=None):
        """Refit and score one month at a time.

        ``params=None`` tunes each window; a dict reuses fixed parameters.
        ``on_month`` runs after each month. All scored rows are retained.
        """
        research = self._research_mask()
        results = []
        predictions = []
        for done, (train_start, cutoff, month_end) in enumerate(windows, start=1):
            train = (
                research & (self.game_dates >= train_start) & (self.game_dates < cutoff)
            )
            month = (
                research & (self.game_dates >= cutoff) & (self.game_dates < month_end)
            )
            if params is None:
                chosen = self._tune(train)
            else:
                chosen = params
                self._train(train, params)
            month_rows = self.features[month]
            results.append(
                {
                    "month": cutoff.strftime("%Y-%m"),
                    "train_start": train_start.date(),
                    "n_train_rows": int(train.sum()),
                    **chosen,
                    **self.evaluate(month_rows),
                }
            )
            predictions.append(month_rows.assign(pred=self.predict(month_rows)))
            if on_month is not None:
                on_month(done, len(windows), cutoff.strftime("%Y-%m"))
        self.predictions = pd.concat(predictions)
        return pd.DataFrame(results)

    def _tune(self, train_mask):
        """Tune on the window's last game days, then refit the full window."""
        inner_train, inner_valid = self._inner_split(train_mask)
        X_inner, y_inner = self._xy(inner_train)
        X_check, y_check = self._xy(inner_valid)

        best_score, chosen = None, None
        for params in self.PARAM_GRID:
            candidate = XGBRegressor(
                **self.BASE_PARAMS,
                **params,
                n_estimators=1000,
                early_stopping_rounds=50,
            )
            candidate.fit(
                X_inner, y_inner, eval_set=[(X_check, y_check)], verbose=False
            )
            if best_score is None or candidate.best_score < best_score:
                best_score = candidate.best_score
                chosen = {**params, "n_estimators": candidate.best_iteration + 1}

        self._train(train_mask, chosen)
        return chosen

    def _train(self, train_mask, params):
        X, y = self._xy(train_mask)
        self.model = XGBRegressor(**self.BASE_PARAMS, **params)
        self.model.fit(X, y)

    def _inner_split(self, train_mask):
        game_days = np.sort(self.game_dates[train_mask].unique())
        first_check_day = game_days[-self.INNER_VALID_GAME_DAYS]
        inner_valid = train_mask & (self.game_dates >= first_check_day)
        inner_train = train_mask & (self.game_dates < first_check_day)
        return inner_train, inner_valid

    def predict(self, rows):
        """Predicted minutes for each row of `rows`, a slice of self.features."""
        if self.model is None:
            raise RuntimeError(
                "No trained model. Call fit(), a walk-forward method, "
                "or final_audit() first."
            )
        return pd.Series(
            self.model.predict(rows[self.feature_columns]), index=rows.index
        )

    def evaluate(self, rows):
        """Compare model MAE with each baseline on the same games."""
        return score(rows.assign(pred=self.predict(rows)))

    def save_model(self, path=None):
        """Write the fitted regressor."""
        if self.model is None:
            raise RuntimeError(
                "No trained model. Call fit(), a walk-forward method, "
                "or final_audit() first."
            )
        if path is None:
            path = self.SAVED_MODEL_PATH
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        return path

    def save_minutes_distribution(self, path=None, min_pool_size=30):
        """Build and save minute residuals from walk-forward predictions."""
        if not hasattr(self, "predictions") or self.predictions.empty:
            raise RuntimeError(
                "No walk-forward predictions. Run a walk-forward method first."
            )
        distribution = MinutesDistribution.from_predictions(
            self.predictions,
            min_pool_size=min_pool_size,
        )
        self.minutes_distribution = distribution
        if path is None:
            path = self.SAVED_MINUTES_DISTRIBUTION_PATH
        return distribution.save(path)
