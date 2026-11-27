"""Run pre-call term-deposit predictions from a JSON customer record."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def predict_record(record: dict[str, Any], model: Any) -> dict[str, Any]:
    """Validate one record and return its predicted class and positive probability."""
    if not isinstance(record, dict):
        raise ValueError("Input JSON must contain one customer object.")

    # duration is ignored even if a caller accidentally includes it.
    record = {key: value for key, value in record.items() if key != "duration"}
    required_features = getattr(model, "required_features_", None)
    if required_features is None:
        raise ValueError("The model artifact does not contain its required feature list.")

    missing_features = [name for name in required_features if name not in record]
    if missing_features:
        missing_list = ", ".join(missing_features)
        raise ValueError(f"Missing required input feature(s): {missing_list}")

    # Extra keys are ignored; columns are ordered to match model training.
    customer = pd.DataFrame(
        [{name: record[name] for name in required_features}],
        columns=required_features,
    )
    probability_yes = float(model.predict_proba(customer)[0, 1])
    threshold = float(getattr(model, "decision_threshold_", 0.5))
    prediction = "yes" if probability_yes >= threshold else "no"
    return {
        "prediction": prediction,
        "probability_yes": probability_yes,
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict term-deposit subscription from pre-call features."
    )
    parser.add_argument("input_json", type=Path, help="Path to one customer JSON object")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).with_name("model.joblib"),
        help="Path to the fitted joblib Pipeline (default: model.joblib beside this script)",
    )
    arguments = parser.parse_args()

    try:
        record = json.loads(arguments.input_json.read_text(encoding="utf-8"))
        model = joblib.load(arguments.model)
        result = predict_record(record, model)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()