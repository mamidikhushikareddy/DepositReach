# Campaign Ranking Experiment Plan

## Decision to support

Given a fixed follow-up calling capacity, does the Random Forest rank historical subscribers more effectively than random selection and a simpler Logistic Regression benchmark?

## Hypotheses

- H1: The Random Forest top decile has a higher subscription rate than the full validation population (lift greater than 1.0).
- H2: The Random Forest top-decile lift exceeds the Logistic Regression top-decile lift on validation data.
- H3: The selected ranking retains useful lift on the untouched test split.

The first two hypotheses are used for the model promotion gate. H3 is reported only after selection and is not used to tune or promote the candidate.

## Evaluation design

1. Split the deduplicated source into stratified 70% train, 15% validation, and 15% test partitions.
2. Fit all preprocessing and estimators on the training partition only.
3. Compare Random Forest and Logistic Regression on validation using average precision, ROC-AUC, Brier score, and top-5%/10%/20% lift and capture.
4. Promote the Random Forest to the MLflow `champion` alias only if its top-10% validation lift is at least the configured minimum and exceeds Logistic Regression.
5. Report final comparative metrics on the untouched test split. Do not adjust the model or gate based on test results.

## Features intentionally excluded

`duration`, `contact`, `day`, `month`, and `campaign` describe the completed current campaign or contact timing and are unavailable for the intended pre-call ranking point. The model uses customer-profile fields and prior-campaign history.

## Interpretation limits

This dataset contains historical completed contacts, not a randomized sample of all eligible bank customers. It does not include a year field, call costs, margins, or revenue. The holdout is therefore an internal ranking comparison, not evidence of future-period performance, causal campaign lift, or financial ROI. An operational evaluation requires a later-period sample and a controlled campaign test.
