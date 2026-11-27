# Bank Marketing Propensity Classifier

## Requirements

Python 3.10 or newer. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Run

From the project directory, execute the training notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace training.ipynb
```

Alternatively, open `training.ipynb` and run all cells. The notebook reads only `bank additional/bank-additional/bank-additional.csv` and writes the model, metrics, and figures into this directory.

Make a prediction:

```bash
python predict.py example_input.json
```

Example output:

```json
{
	"prediction": "no",
	"probability_yes": 0.3984,
	"threshold": 0.5
}
```

The input object must include all 19 pre-call features and must not include `duration`. If supplied accidentally, `duration` is ignored.

## Dataset and decisions

Source: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), using the `bank-additional.csv` file only.

`duration` is excluded because it records the length of the current call and is unavailable when planning that call. The target is mapped as `no = 0`, `yes = 1`. A stratified 80/20 split with seed 42 is used; model comparison uses five-fold stratified cross-validation on training data only. Balanced Logistic Regression is selected by training-CV average precision and recall. The average-precision gap to Random Forest is within one standard deviation, so the two are statistically comparable. Logistic Regression was preferred for its higher recall on the "yes" class (0.618 vs 0.432), which suits outreach where missing a likely subscriber is costly, and for its simplicity and interpretability. Its operating threshold remains 0.5; the test-set threshold table is a workload sensitivity analysis, not threshold tuning.

## Cross-validation results

Mean ± standard deviation across five training folds:

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (most frequent) | 0.8904 ± 0.0007 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.1096 ± 0.0007 |
| Logistic Regression (balanced) | 0.8161 ± 0.0128 | 0.3233 ± 0.0214 | 0.6180 ± 0.0619 | 0.4237 ± 0.0263 | 0.7666 ± 0.0355 | 0.4262 ± 0.0668 |
| Random Forest (balanced) | 0.8765 ± 0.0125 | 0.4348 ± 0.0540 | 0.4323 ± 0.0837 | 0.4323 ± 0.0657 | 0.7621 ± 0.0373 | 0.4127 ± 0.0708 |

## Final test metrics

| Metric | Value |
|---|---:|
| Accuracy | 0.8337 |
| Precision (yes) | 0.3423 |
| Recall (yes) | 0.5667 |
| F1 (yes) | 0.4268 |
| ROC-AUC | 0.7599 |
| Average precision | 0.4091 |

These metrics use the held-out 824-row test partition once at threshold 0.5. The confusion matrix contains 636 true negatives, 98 false positives, 39 false negatives, and 51 true positives.

## Limitations

The positive class is about 11%, so accuracy alone is misleading. This is a small, historical dataset; relationships and category frequencies may not transfer to current customers. `campaign` and macro-economic indicators require point-in-time definitions in production to ensure they are truly available before scoring. The model estimates association, not the causal effect of contacting a customer or incremental campaign uplift. Choose an outreach threshold with business capacity and costs, and monitor drift and performance after deployment. The test partition contains only 90 positive cases, so test metrics carry substantial variance; cross-validation standard deviations show the same instability.

## Special reasoning question

A feature can be correlated with an outcome and still be unusable if it is not known when a prediction must be made. `duration` is highly informative about subscription, but it is measured during the current call; using it for call-planning would leak future information and cannot be reproduced at decision time.

## AI Assistance

GitHub Copilot was used to generate and refine code and drafts. All outputs were reviewed and tested by me.