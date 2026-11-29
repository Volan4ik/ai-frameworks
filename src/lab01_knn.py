"""Experiments for laboratory work 1: K-nearest neighbours."""

from __future__ import annotations

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from src.data import prepare_task, split_task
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
from src.models.knn import KNNClassifier, KNNRegressor


def _evaluate_classifier(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    score = probability_for_positive_class(model, data.X_test)
    return result_row(
        1,
        "KNN",
        "classification",
        implementation,
        variant,
        classification_metrics(data.y_test, prediction, score),
    )


def _evaluate_regressor(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    return result_row(
        1,
        "KNN",
        "regression",
        implementation,
        variant,
        regression_metrics(data.y_test, prediction),
    )


def _evaluate_sklearn_classifier(model, raw, variant: str):
    model.fit(raw.X_train, raw.y_train)
    prediction = model.predict(raw.X_test)
    score = probability_for_positive_class(model, raw.X_test)
    return result_row(
        1,
        "KNN",
        "classification",
        "sklearn",
        variant,
        classification_metrics(raw.y_test.to_numpy(), prediction, score),
    )


def _evaluate_sklearn_regressor(model, raw, variant: str):
    model.fit(raw.X_train, raw.y_train)
    prediction = model.predict(raw.X_test)
    return result_row(
        1,
        "KNN",
        "regression",
        "sklearn",
        variant,
        regression_metrics(raw.y_test.to_numpy(), prediction),
    )


def run() -> list[dict[str, object]]:
    """Run baseline, tuned sklearn and matching custom KNN experiments."""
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

    classifier_default = KNeighborsClassifier()
    classifier_base_cv = primary_cv_score(
        classifier_default, classification_raw, "classification"
    )
    classifier_feature_cv = primary_cv_score(
        classifier_default, classification_improved_raw, "classification"
    )
    rows.append(
        _evaluate_sklearn_classifier(
            model_pipeline(classification_raw, classifier_default),
            classification_raw,
            "baseline",
        )
    )
    classifier_search = GridSearchCV(
        model_pipeline(classification_improved_raw, KNeighborsClassifier()),
        {
            "model__n_neighbors": [5, 11, 21, 31],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        scoring=scoring_for("classification"),
        cv=cv_for("classification"),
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
        _evaluate_classifier(KNNClassifier(), classification, "custom", "baseline")
    )
    rows.append(
        _evaluate_classifier(
            KNNClassifier(
                n_neighbors=best_classifier.n_neighbors,
                weights=best_classifier.weights,
                p=best_classifier.p,
            ),
            classification_improved,
            "custom",
            "improved",
        )
    )
    hypotheses.extend(
        [
            hypothesis_result(
                1,
                "classification",
                "Агрегат RISK_EVENTS улучшает представление страхового риска",
                "f1",
                classifier_base_cv,
                classifier_feature_cv,
                "Сравнение одинакового KNN до и после добавления признака на 5 CV-фолдах",
            ),
            hypothesis_result(
                1,
                "classification",
                "Подбор k, весов и метрики расстояния повышает F1",
                "f1",
                classifier_feature_cv,
                classifier_search.best_score_,
                "Лучший результат GridSearchCV против KNN по умолчанию на тех же признаках",
            ),
        ]
    )
    selection["classification"] = selection_record(
        classifier_search, "classification"
    )

    regressor_default = KNeighborsRegressor()
    regressor_base_cv = primary_cv_score(
        regressor_default, regression_raw, "regression"
    )
    regressor_feature_cv = primary_cv_score(
        regressor_default, regression_improved_raw, "regression"
    )
    rows.append(
        _evaluate_sklearn_regressor(
            model_pipeline(regression_raw, regressor_default),
            regression_raw,
            "baseline",
        )
    )
    regressor_search = GridSearchCV(
        model_pipeline(regression_improved_raw, KNeighborsRegressor()),
        {
            "model__n_neighbors": [3, 5, 9, 15],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        scoring=scoring_for("regression"),
        cv=cv_for("regression"),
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
    rows.append(_evaluate_regressor(KNNRegressor(), regression, "custom", "baseline"))
    rows.append(
        _evaluate_regressor(
            KNNRegressor(
                n_neighbors=best_regressor.n_neighbors,
                weights=best_regressor.weights,
                p=best_regressor.p,
            ),
            regression_improved,
            "custom",
            "improved",
        )
    )
    hypotheses.extend(
        [
            hypothesis_result(
                1,
                "regression",
                "Возраст автомобиля и пробег в год снижают MAE",
                "mae",
                regressor_base_cv,
                regressor_feature_cv,
                "Сравнение одинакового KNN до и после feature engineering на 5 CV-фолдах",
            ),
            hypothesis_result(
                1,
                "regression",
                "Подбор k, весов и метрики расстояния снижает MAE",
                "mae",
                regressor_feature_cv,
                -regressor_search.best_score_,
                "Лучший результат GridSearchCV против KNN по умолчанию на тех же признаках",
            ),
        ]
    )
    selection["regression"] = selection_record(regressor_search, "regression")

    save_lab_results(1, rows)
    save_experiment_details(1, hypotheses, selection)
    return rows


if __name__ == "__main__":
    for row in run():
        print(row)

