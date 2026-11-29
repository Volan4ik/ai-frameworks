"""Experiments for laboratory work 2: logistic and linear regression."""

from __future__ import annotations

from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV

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
    grouped_search_score,
    hypothesis_result,
    model_pipeline,
    primary_cv_score,
    save_experiment_details,
    scoring_for,
    selection_record,
)
from src.models.linear_models import LinearRegressor, LogisticClassifier


def _evaluate_classifier(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    score = probability_for_positive_class(model, data.X_test)
    return result_row(
        2,
        "Logistic regression",
        "classification",
        implementation,
        variant,
        classification_metrics(data.y_test, prediction, score),
    )


def _evaluate_regressor(model, data, implementation: str, variant: str):
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    return result_row(
        2,
        "Linear regression",
        "regression",
        implementation,
        variant,
        regression_metrics(data.y_test, prediction),
    )


def _evaluate_sklearn_classifier(model, raw, variant: str):
    model.fit(raw.X_train, raw.y_train)
    prediction = model.predict(raw.X_test)
    return result_row(
        2,
        "Logistic regression",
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
        2,
        "Linear regression",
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

    classifier_default = LogisticRegression(max_iter=3000)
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
        model_pipeline(
            classification_improved_raw, LogisticRegression(max_iter=3000)
        ),
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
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
        _evaluate_classifier(LogisticClassifier(), classification, "custom", "baseline")
    )
    rows.append(
        _evaluate_classifier(
            LogisticClassifier(
                l2=1 / best_classifier.C,
                class_weight=best_classifier.class_weight,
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
                2,
                "classification",
                "Агрегат RISK_EVENTS повышает F1 логистической регрессии",
                "f1",
                classifier_base_cv,
                classifier_feature_cv,
                "Одинаковая логистическая регрессия на исходных и расширенных признаках, 5 CV-фолдов",
            ),
            hypothesis_result(
                2,
                "classification",
                "Балансировка классов повышает F1",
                "f1",
                unbalanced_cv,
                balanced_cv,
                "Лучшие CV-кандидаты GridSearchCV отдельно без балансировки и с class_weight='balanced'",
            ),
            hypothesis_result(
                2,
                "classification",
                "Подбор L2-регуляризации и весов классов повышает F1",
                "f1",
                classifier_feature_cv,
                classifier_search.best_score_,
                "Лучший GridSearchCV против параметров по умолчанию на тех же признаках",
            ),
        ]
    )
    selection["classification"] = selection_record(
        classifier_search, "classification"
    )

    regressor_default = LinearRegression()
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
        model_pipeline(regression_improved_raw, Ridge()),
        {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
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
    rows.append(
        _evaluate_regressor(LinearRegressor(), regression, "custom", "baseline")
    )
    rows.append(
        _evaluate_regressor(
            LinearRegressor(l2=best_regressor.alpha),
            regression_improved,
            "custom",
            "improved",
        )
    )
    hypotheses.extend(
        [
            hypothesis_result(
                2,
                "regression",
                "Возраст автомобиля и пробег в год снижают MAE линейной модели",
                "mae",
                regressor_base_cv,
                regressor_feature_cv,
                "LinearRegression на исходных и расширенных признаках, 5 CV-фолдов",
            ),
            hypothesis_result(
                2,
                "regression",
                "L2-регуляризация Ridge снижает MAE",
                "mae",
                regressor_feature_cv,
                -regressor_search.best_score_,
                "Лучший Ridge из GridSearchCV против LinearRegression на тех же признаках",
            ),
        ]
    )
    selection["regression"] = selection_record(regressor_search, "regression")

    save_lab_results(2, rows)
    save_experiment_details(2, hypotheses, selection)
    return rows


if __name__ == "__main__":
    for row in run():
        print(row)

