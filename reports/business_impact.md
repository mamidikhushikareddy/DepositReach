# Campaign capacity evaluation

## Business challenge
Campaign teams have fewer calling slots than prospects. This evaluation tests whether pre-call customer and prior-campaign history can improve the number of historical subscribers reached within a fixed call budget.

## Model selection on validation data

| Model | Average precision | ROC-AUC | Brier score | Top-10% lift |
|---|---:|---:|---:|---:|
| Random Forest | 0.742 | 0.741 | 0.203 | 1.95x |
| Logistic Regression | 0.712 | 0.716 | 0.212 | 1.90x |

Model selection and promotion use validation results. Final performance below is reported from the separate test split.

## Global model signals

Permutation importance measures how much validation average precision changes when one feature is shuffled. It describes model reliance in this sample; it is not causal evidence.

| Feature | Average precision decrease when shuffled |
|---|---:|
| poutcome | 0.0603 |
| housing | 0.0396 |
| pdays | 0.0207 |
| age | 0.0188 |
| balance | 0.0183 |
| marital | 0.0098 |
| loan | 0.0085 |
| job | 0.0038 |
| education | 0.0022 |
| default | 0.0001 |

## Final Random Forest test outcomes

- Test records: 1,675
- Actual subscriber rate: 47.4%
- At 10% capacity: 147 actual subscribers reached in 168 calls.
- Random selection would reach about 79.6 subscribers on average; measured test-set lift is 1.85x.

| Call capacity | Calls in ranked slice | Subscribers reached | Random baseline expected | Lift vs random | Share of all subscribers reached |
|---:|---:|---:|---:|---:|---:|
| Top 5% | 84 | 80 | 39.8 | 2.01x | 10.1% |
| Top 10% | 168 | 147 | 79.6 | 1.85x | 18.5% |
| Top 20% | 335 | 277 | 158.8 | 1.74x | 34.9% |

## Interpretation and limits

The source records completed historical contacts, not a randomized sample of every eligible bank customer. Current-contact fields (`contact`, `day`, `month`, `campaign`) and post-contact call duration are excluded from the pre-call feature set. A stratified random holdout measures internal ranking performance; it does not prove future-period performance or causal campaign impact. The source data has no campaign cost, margin, or revenue, so this report makes no financial ROI claim. Validate on a later period and run a controlled test with current eligible prospects before operational use.
