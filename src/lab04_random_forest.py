"""Experiments for laboratory work 4: random forests."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier as SklearnForestClassifier
from sklearn.ensemble import RandomForestRegressor as SklearnForestRegressor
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
    grouped_search_score,
    hypothesis_result,
    model_pipeline,
    primary_cv_score,
    save_experiment_details,
    scoring_for,
    selection_record,
)
from src.models.random_forest import RandomForestClassifier, RandomForestRegressor


def _evaluate_classifier(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    return result_row(
        4,
        "Random forest",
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
        4,
        "Random forest",
        "regression",
        implementation,
        variant,
        regression_metrics(data.y_test, prediction),
    )


def _evaluate_sklearn_classifier(model, raw, variant: str):
    model.fit(raw.X_train, raw.y_train)
    prediction = model.predict(raw.X_test)
    return result_row(
        4,
        "Random forest",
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
        4,
        "Random forest",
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

    baseline_classifier = SklearnForestClassifier(
        n_estimators=30, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
    )
    classifier_base_cv = primary_cv_score(
        baseline_classifier, classification_raw, "classification"
    )
    classifier_feature_cv = primary_cv_score(
        SklearnForestClassifier(
            n_estimators=30, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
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
            SklearnForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        ),
        {
            "model__n_estimators": [30, 50],
            "model__max_depth": [8, 12, None],
            "model__min_samples_leaf": [1, 5],
            "model__max_features": ["sqrt", 0.7],
            "model__class_weight": [None, "balanced"],
        },
        n_iter=12,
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
            RandomForestClassifier(random_state=RANDOM_STATE),
            classification,
            "custom",
            "baseline",
        )
    )
    rows.append(
        _evaluate_classifier(
            RandomForestClassifier(
                n_estimators=best_classifier.n_estimators,
                max_depth=best_classifier.max_depth,
                min_samples_leaf=best_classifier.min_samples_leaf,
                max_features=best_classifier.max_features,
                class_weight=best_classifier.class_weight,
                random_state=RANDOM_STATE,
            ),
            classification_improved,
            "custom",
            "improved",
        )
    )
    unbalanced_cv = grouped_search_score(
        classifier_search, "model__class_weight", None, "classification"
    )
    balanced_cv = grouped_search_score(
        classifier_search, "model__class_weight", "balanced", "classification"
    )
    hypotheses.extend(
        [
            hypothesis_result(
                4,
                "classification",
                "Агрегат RISK_EVENTS повышает F1 леса",
                "f1",
                classifier_base_cv,
                classifier_feature_cv,
                "Одинаковый случайный лес на исходных и расширенных признаках, 5 CV-фолдов",
            ),
            hypothesis_result(
                4,
                "classification",
                "Балансировка классов повышает F1 леса",
                "f1",
                unbalanced_cv,
                balanced_cv,
                "Лучшие кандидаты RandomizedSearchCV без балансировки и с class_weight='balanced'",
            ),
            hypothesis_result(
                4,
                "classification",
                "Подбор структуры ансамбля повышает F1",
                "f1",
                classifier_feature_cv,
                classifier_search.best_score_,
                "Лучший RandomizedSearchCV против базового леса на тех же признаках",
            ),
        ]
    )
    selection["classification"] = selection_record(
        classifier_search, "classification"
    )

    baseline_regressor = SklearnForestRegressor(
        n_estimators=30, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
    )
    regressor_base_cv = primary_cv_score(
        baseline_regressor, regression_raw, "regression"
    )
    regressor_feature_cv = primary_cv_score(
        SklearnForestRegressor(
            n_estimators=30, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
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
            SklearnForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        ),
        {
            "model__n_estimators": [30, 50],
            "model__max_depth": [8, 12, None],
            "model__min_samples_leaf": [1, 5],
            "model__max_features": ["sqrt", 0.7, 1.0],
        },
        n_iter=12,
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
            RandomForestRegressor(random_state=RANDOM_STATE),
            regression,
            "custom",
            "baseline",
        )
    )
    rows.append(
        _evaluate_regressor(
            RandomForestRegressor(
                n_estimators=best_regressor.n_estimators,
                max_depth=best_regressor.max_depth,
                min_samples_leaf=best_regressor.min_samples_leaf,
                max_features=best_regressor.max_features,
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
                4,
                "regression",
                "Возраст автомобиля и пробег в год снижают MAE леса",
                "mae",
                regressor_base_cv,
                regressor_feature_cv,
                "Одинаковый случайный лес на исходных и расширенных признаках, 5 CV-фолдов",
            ),
            hypothesis_result(
                4,
                "regression",
                "Подбор структуры ансамбля снижает MAE",
                "mae",
                regressor_feature_cv,
                -regressor_search.best_score_,
                "Лучший RandomizedSearchCV против базового леса на тех же признаках",
            ),
        ]
    )
    selection["regression"] = selection_record(regressor_search, "regression")

    save_lab_results(4, rows)
    save_experiment_details(4, hypotheses, selection)
    return rows


if __name__ == "__main__":
    for row in run():
        print(row)

