# Home-lending propensity model: from score to decision

End-to-end propensity modelling for a retail-banking offer (e.g. a home-loan application, refinance or rate offer):
problem framing, leakage checks, model iteration, explainability, **out-of-time validation**, calibration, a
contact policy with a business case, a **fairness audit**, and the **experiment design** needed to prove the model's
incremental value.

Data: the UCI [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) dataset (41,188 telemarketing
contacts, May 2008 to Nov 2010, 11.3% take-up), used as an open stand-in for a lending propensity problem.

![Take-up rate and interest rates over time](plots/take_up_over_time.png)

## Key findings

| Question | Finding |
|---|---|
| How good is the model? | Random-split ROC-AUC 0.82 (gradient boosting), PR-AUC 0.49. Top decile converts at 4.6× the average. |
| Does it hold up on later customers? | **No.** Trained on earlier contacts and tested on the latest 20%, gradient boosting drops to ROC-AUC 0.65 and logistic regression (0.75) becomes the better model. Predicted take-up is 11% against an actual 31%. |
| What drives the random-split score? | Mostly *when* the customer was contacted. Within a fixed macro-economic snapshot, AUC falls to ~0.54. |
| Is the contact policy fair by age? | Probabilities are calibrated within each age band, but selection rates range from 15% (45-59) to 84% (60+), and recall from 57% to 97%. Removing `age` changes almost nothing because `job` is a proxy. Age-band thresholds narrow recall to 58-70% for ~10% less profit. |
| What would prove the model's value? | A randomised holdout among selected customers. With ~1,650 selected and a 10% holdout, only an 11-point uplift is detectable; ~20,000 selected are needed to detect ~3 points. |

## Notebook contents

[`notebooks/home_lending_propensity.ipynb`](notebooks/home_lending_propensity.ipynb)

1. Data and target · 2. EDA · 3. Features and leakage (`duration` removed) · 4. Model iteration (baseline →
logistic regression → random forest → gradient boosting) · **4b. Out-of-time and walk-forward validation** ·
5. Explainability (SHAP vs surrogate models) · 6. Macro cohort diagnostic · 7. Calibration · 8. Lift and gains ·
9. ROI and contact depth · **10. Fairness audit by age band** · **11. Experiment design (holdout, power, uplift)** ·
12. Talking points

## Caveats

- The ROI section uses illustrative unit economics ($8 per contact, $80 per conversion) and the random split, so it is
  an optimistic upper bound (see 4b).
- Offline lift measures propensity, not uplift; every customer in the data was contacted.
- The organic take-up rate in the power calculations (30%) is an assumption.
- Term-deposit telemarketing stands in for a lending product; the method transfers, the numbers do not.

## How to run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download bank-additional-full.csv from the UCI link above into data/
.venv/bin/jupyter lab notebooks/home_lending_propensity.ipynb
```

The notebook runs top to bottom in under a minute and writes its charts to `plots/`.
