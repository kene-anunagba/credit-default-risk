# Credit Default Risk

**Question:** which credit card clients are likely to miss their next payment, and how cautious should a bank be about flagging them?

This project uses SQL and Python on 30,000 real credit card accounts from a bank in Taiwan (April to September 2005).

![Default rate by repayment status](charts/default_by_repayment_status.png)

## Key findings

1. **Two months late is the turning point.** 14% of clients who were up to date missed the next payment, compared with 69% of those two months late. Clients two or more months late were 10% of the portfolio but 33% of all defaults.
2. **Gradient boosting beat logistic regression** on 6,000 unseen clients (AUC 0.780 against 0.741).
3. **The usual 0.50 cut-off is expensive.** If a missed default costs five times as much as a false alarm, a cut-off of 0.15 lowers total cost by 26%. It catches 80% of defaulters instead of 36%.
4. **That caution has a price.** At 0.15 the model flags half of all clients, and only 35% of those flagged go on to default. It suits a cheap action, such as a payment reminder, and not a harsh one, such as cutting a credit limit.
5. **Personal details were not needed.** Adding sex, age, marital status and education moved AUC only from 0.780 to 0.783, so the model leaves them out.

## Results on unseen clients

| Approach | AUC | Defaulters caught | Flagged clients who default | Total cost* |
|---|---|---|---|---|
| Gradient boosting, cut-off 0.15 | 0.780 | 80% | 35% | **3,324** |
| Logistic regression, cut-off 0.18 | 0.741 | 63% | 42% | 3,637 |
| Simple rule: flag anyone late now | - | 50% | 50% | 3,999 |
| Flag nobody | - | 0% | - | 6,635 |

\* One false alarm costs 1 and one missed default costs 5. This ratio is my assumption, not the bank's figure.

![Cost by cut-off](charts/cost_by_cutoff.png)

The best cut-off depends on that assumption:

| A missed default costs | Cut-off | Defaulters caught | Clients flagged |
|---|---|---|---|
| 2x a false alarm | 0.32 | 53% | 21% |
| 3x | 0.27 | 56% | 24% |
| 5x | 0.15 | 80% | 50% |
| 8x | 0.12 | 88% | 63% |
| 10x | 0.09 | 93% | 74% |

## Is it fair?

US lenders cannot use sex or marital status in credit decisions, and can use age only in limited ways, so none of these are in the model. I then checked the results by group, because leaving a column out does not guarantee equal treatment.

| Group | Actual default rate | Defaulters caught | Good payers wrongly flagged |
|---|---|---|---|
| Men | 23.4% | 81% | 44% |
| Women | 21.3% | 79% | 41% |
| Age 21-29 | 22.3% | 82% | 47% |
| Age 30-39 | 20.6% | 79% | 38% |
| Age 40-49 | 23.3% | 77% | 41% |
| Age 50+ | 24.6% | 79% | 45% |

Good payers under 30 are wrongly flagged more often than those in their thirties. A bank would need to look into that before using the model.

## How it works

1. `explore.py` loads the data into SQLite and runs the queries in [`queries.sql`](queries.sql).
2. `model.py` builds features such as months late and share of limit used, then trains both models.
3. The cut-off is chosen with five-fold cross-validation on the training data. The test data (20%) is kept for the final results.

More charts: [model comparison](charts/roc_curve.png) · [what the model relies on](charts/feature_importance.png) · [predicted against actual risk](charts/calibration.png)

## Run it

```bash
pip install -r requirements.txt
python explore.py
python model.py
```

Charts are saved in `charts/` and tables in `results/`.

## Limits

- The data is from one bank in Taiwan in 2005, during a credit card debt crisis. The model should not be used on today's US customers.
- It covers people who already had a card. It says nothing about applicants who were turned down.
- "Default" here means missing the next month's payment, not a final loss.
- The cost ratio is an assumption. Real figures for losses and contact costs would change the cut-off.

## Data

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The file in `data/` is a CSV copy. Columns are renamed in `common.py`.
