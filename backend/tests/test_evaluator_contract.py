import inspect
from backend.core import evaluate
from backend.metrics import evaluate as metrics_evaluate
from backend.forecasting import evaluate as forecasting_evaluate
from frontend.dashboard import evaluate as dashboard_evaluate

def test_evaluator_contract():
    assert evaluate is metrics_evaluate is forecasting_evaluate
    assert list(inspect.signature(evaluate).parameters)==["actual","prediction"]
    assert list(inspect.signature(dashboard_evaluate).parameters) == [
        "actual",
        "prediction",
    ]

    cases = [
        ([1, 2, float("nan")], [1, 4, 3]),
        ([0, 0], [1, -1]),
        ([float("nan")], [1]),
    ]
    for actual, prediction in cases:
        backend_result = evaluate(actual, prediction)
        assert dashboard_evaluate(actual, prediction) == backend_result

    result = evaluate(*cases[0])
    assert set(result) == {"observations", "MAE", "RMSE", "WAPE %", "Bias"}
    assert result["observations"] == 2
