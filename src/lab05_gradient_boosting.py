"""Experiments for laboratory work 5: gradient boosting."""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier as SklearnBoostClassifier
from sklearn.ensemble import GradientBoostingRegressor as SklearnBoostRegressor
from sklearn.model_selection import RandomizedSearchCV

from src.data import RANDOM_STATE, prepare_task, split_task
from src.evaluation import (
    classification_metrics,
    probability_for_positive_class,
    regression_metrics,
    result_row,
    save_lab_results,
)
from src.experiments import (
    cv_for,
    hypothesis_result,
    model_pipeline,
    primary_cv_score,
    save_experiment_details,
    scoring_for,
    selection_record,
)
from src.models.gradient_boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)


def _evaluate_classifier(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    return result_row(
        5,
        "Gradient boosting",
        "classification",
        implementation,
        variant,
        classification_metrics(
            data.y_test,
            prediction,
            probability_for_positive_class(model, data.X_test),
        ),
    )


def _evaluate_regressor(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    return result_row(
        5,
        "Gradient boosting",
        "regression",
        implementation,
        variant,
        regression_metrics(data.y_test, prediction),
    )


def _evaluate_sklearn_classifier(model, raw, variant: str):
    model.fit(raw.X_train, raw.y_train)
    prediction = model.predict(raw.X_test)
    return result_row(
        5,
        "Gradient boosting",
        "classification",
        "sklearn",
        variant,
        classification_metrics(
            raw.y_test.to_numpy(),
            prediction,
            probability_for_positive_class(model, raw.X_test),
        ),
    )


def _evaluate_sklearn_regressor(model, raw, variant: str):
    model.fit(raw.X_train, raw.y_train)
    prediction = model.predict(raw.X_test)
    return result_row(
        5,
        "Gradient boosting",
        "regression",
        "sklearn",
        variant,
        regression_metrics(raw.y_test.to_numpy(), prediction),
    )


def run() -> list[dict[str, object]]:
    classification_raw = split_task("classification")
    classification_improved_raw = split_task(
        "classification", improved_features=True
    )
    regression_raw = split_task("regression")
    regression_improved_raw = split_task("regression", improved_features=True)
    classification = prepare_task("classification")
    classification_improved = prepare_task("classification", improved_features=True)
    regression = prepare_task("regression")
    regression_improved = prepare_task("regression", improved_features=True)
    rows = []
    hypotheses = []
    selection = {}

    baseline_classifier = SklearnBoostClassifier(
        n_estimators=50, max_depth=2, random_state=RANDOM_STATE
    )
    classifier_base_cv = primary_cv_score(
        baseline_classifier, classification_raw, "classification"
    )
    classifier_feature_cv = primary_cv_score(
        SklearnBoostClassifier(
            n_estimators=50, max_depth=2, random_state=RANDOM_STATE
        ),
        classification_improved_raw,
        "classification",
    )
    rows.append(
        _evaluate_sklearn_classifier(
            model_pipeline(classification_raw, baseline_classifier),
            classification_raw,
            "baseline",
        )
    )
    classifier_search = RandomizedSearchCV(
        model_pipeline(
            classification_improved_raw,
            SklearnBoostClassifier(random_state=RANDOM_STATE),
        ),
        {
            "model__n_estimators": [50, 100],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [1, 2, 3],
            "model__min_samples_leaf": [5, 20],
            "model__subsample": [0.8, 1.0],
        },
        n_iter=10,
        scoring=scoring_for("classification"),
        cv=cv_for("classification"),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    classifier_search.fit(
        classification_improved_raw.X_train,
        classification_improved_raw.y_train,
    )
    best_classifier = classifier_search.best_estimator_.named_steps["model"]
    rows.append(
        _evaluate_sklearn_classifier(
            classifier_search.best_estimator_, classification_improved_raw, "improved"
        )
    )
    rows.append(
        _evaluate_classifier(
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            classification,
            "custom",
            "baseline",
        )
    )
    rows.append(
        _evaluate_classifier(
            GradientBoostingClassifier(
                n_estimators=best_classifier.n_estimators,
                learning_rate=best_classifier.learning_rate,
                max_depth=best_classifier.max_depth,
                min_samples_leaf=best_classifier.min_samples_leaf,
                subsample=best_classifier.subsample,
                random_state=RANDOM_STATE,
            ),
            classification_improved,
            "custom",
            "improved",
        )
    )
    hypotheses.extend(
        [
            hypothesis_result(
                5,
                "classification",
                "Агрегат RISK_EVENTS повышает F1 бустинга",
                "f1",
                classifier_base_cv,
                classifier_feature_cv,
                "Одинаковый бустинг на исходных и расширенных признаках, 5 CV-фолдов",
            ),
            hypothesis_result(
                5,
                "classification",
                "Подбор learning rate, глубины, числа деревьев и subsample повышает F1",
                "f1",
                classifier_feature_cv,
                classifier_search.best_score_,
                "Лучший RandomizedSearchCV против базового бустинга на тех же признаках",
            ),
        ]
    )
    selection["classification"] = selection_record(
        classifier_search, "classification"
    )

    baseline_regressor = SklearnBoostRegressor(
        n_estimators=50, max_depth=2, random_state=RANDOM_STATE
    )
    regressor_base_cv = primary_cv_score(
        baseline_regressor, regression_raw, "regression"
    )
    regressor_feature_cv = primary_cv_score(
        SklearnBoostRegressor(
            n_estimators=50, max_depth=2, random_state=RANDOM_STATE
        ),
        regression_improved_raw,
        "regression",
    )
    rows.append(
        _evaluate_sklearn_regressor(
            model_pipeline(regression_raw, baseline_regressor),
            regression_raw,
            "baseline",
        )
    )
    regressor_search = RandomizedSearchCV(
        model_pipeline(
            regression_improved_raw,
            SklearnBoostRegressor(random_state=RANDOM_STATE, loss="huber"),
        ),
        {
            "model__n_estimators": [50, 100],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [1, 2, 3],
            "model__min_samples_leaf": [5, 20],
            "model__subsample": [0.8, 1.0],
        },
        n_iter=10,
        scoring=scoring_for("regression"),
        cv=cv_for("regression"),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    regressor_search.fit(
        regression_improved_raw.X_train, regression_improved_raw.y_train
    )
    best_regressor = regressor_search.best_estimator_.named_steps["model"]
    rows.append(
        _evaluate_sklearn_regressor(
            regressor_search.best_estimator_, regression_improved_raw, "improved"
        )
    )
    rows.append(
        _evaluate_regressor(
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            regression,
            "custom",
            "baseline",
        )
    )
    rows.append(
        _evaluate_regressor(
            GradientBoostingRegressor(
                n_estimators=best_regressor.n_estimators,
                learning_rate=best_regressor.learning_rate,
                max_depth=best_regressor.max_depth,
                min_samples_leaf=best_regressor.min_samples_leaf,
                subsample=best_regressor.subsample,
                random_state=RANDOM_STATE,
            ),
            regression_improved,
            "custom",
            "improved",
        )
    )
    hypotheses.extend(
        [
            hypothesis_result(
                5,
                "regression",
                "Возраст автомобиля и пробег в год снижают MAE бустинга",
                "mae",
                regressor_base_cv,
                regressor_feature_cv,
                "Одинаковый бустинг на исходных и расширенных признаках, 5 CV-фолдов",
            ),
            hypothesis_result(
                5,
                "regression",
                "Huber loss и подбор параметров снижают MAE",
                "mae",
                regressor_feature_cv,
                -regressor_search.best_score_,
                "Лучший Huber RandomizedSearchCV против базового squared-error бустинга",
            ),
        ]
    )
    selection["regression"] = selection_record(regressor_search, "regression")

    save_lab_results(5, rows)
    save_experiment_details(5, hypotheses, selection)
    return rows


if __name__ == "__main__":
    for row in run():
        print(row)

