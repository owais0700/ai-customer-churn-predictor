# AI Customer Churn Predictor

Predicts which customers are about to leave a subscription business — and says why, and what to do about it. The model is a **random forest of 41 decision trees written from scratch in pure Python**: no scikit-learn, no numpy, no external APIs.

**▶ Live demo:** https://owais0700.github.io/ai-customer-churn-predictor/

**Author:** Raja Owais Khan — BSc AI Graduate, IUST, Srinagar
[GitHub @owais0700](https://github.com/owais0700) · [Portfolio](https://owais0700.github.io/)

## What it does

- Scores any customer with a **churn probability** and a low / medium / high risk band.
- Lists the **warning signs** in plain English (month-to-month contract, many support tickets, late payments…).
- Suggests a **retention action** matched to the risk — fix the open issues first, offer a loyalty discount, or leave them alone.
- Ships a **REST API**, a CLI demo, and a **browser demo running the same trained forest** (the trees are exported to JavaScript, so the demo is the real model, not a mock-up).

## How it works

A **decision tree** keeps asking the yes/no question that best separates customers who left from customers who stayed — for example "support tickets > 3?" — measured by how much each question lowers **Gini impurity**. One tree alone memorises its training data, so a **random forest** trains 41 trees, each on a bootstrap sample of the customers and allowed only a random subset of features at each split. Averaging the trees gives a steadier probability than any single tree.

Each customer is eight numbers: tenure, monthly bill, support tickets, late payments, contract type, data usage, discount, and number of services.

**Feature importance** is measured by permutation: shuffle one feature, watch accuracy drop. On the held-out test set, tenure matters most, then support tickets and discount — which matches common sense, a good sanity check.

## Sample data

`data/customers.json` holds **600 invented customers** (21% churned), generated with a fixed seed by the rule written openly in `src/data.py`: churn rises with tickets, late payments and month-to-month contracts, and falls with tenure, services and discounts. No real customer data is in this project. Swap in your own file in the same format and everything else works unchanged.

## Run it

Python 3.8+, nothing to install (`requirements.txt` is empty of dependencies on purpose).

```bash
python3 -m src.demo                     # CLI demo: high, low and medium risk customers
python3 -m src.evaluate                 # held-out metrics + feature importance
python3 -m src.api                      # REST API on http://localhost:8000
python3 -m unittest discover -s tests -v
```

## API

| Endpoint | What it returns |
|---|---|
| `GET /health` | Status, tree count, feature list |
| `POST /predict` | Churn probability, risk band, warning signs, suggested action |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "tenure_months": 3, "monthly_charges": 1499, "support_tickets_6m": 6,
  "late_payments_12m": 4, "contract_type": 0, "usage_gb": 18,
  "discount_percent": 0, "services_count": 1}'
```

```json
{"churn_probability": 0.747, "risk_band": "high", "contract": "month-to-month",
 "risk_drivers": ["month-to-month contract — free to leave any time", "..."],
 "suggested_action": "Call them, fix the open issues first, then offer a loyalty discount."}
```

## Results (real numbers from `python3 -m src.evaluate`)

Trained on 451 customers, tested on 149 the model never saw (stratified split, fixed seed):

| Metric | Value |
|---|---|
| Accuracy | 0.8322 |
| Precision | 0.6667 |
| Recall | 0.3871 |
| F1 | 0.4898 |
| ROC-AUC | 0.8352 |
| Unit tests | 19 passed |

Honest caveat: recall at the 0.5 threshold is modest — the model ranks customers well (ROC-AUC 0.835) but is cautious about calling churn outright. For a retention team that is usually the right trade-off to tune by threshold: flag the top-risk customers you can afford to call, rather than everyone above 50%. And because the data is invented with a known rule, these numbers show the maths works — they are not a claim about any real business.

## Project structure

```
ai-customer-churn-predictor/
├── data/
│   └── customers.json     # 600 invented sample customers
├── src/
│   ├── features.py        # feature order + input validation
│   ├── data.py            # sample generation, loading, stratified split
│   ├── tree.py            # decision tree from scratch (Gini splits)
│   ├── forest.py          # random forest: bagging + feature randomness
│   ├── model.py           # prediction, risk drivers, suggested action
│   ├── evaluate.py        # accuracy / precision / recall / ROC-AUC
│   ├── api.py             # REST API (stdlib http.server)
│   └── demo.py            # CLI demo
├── tests/
│   └── test_churn.py      # 19 tests
├── docs/
│   └── index.html         # live demo (same trained forest in JavaScript)
└── requirements.txt       # no dependencies
```

## Concepts shown

Decision trees · Gini impurity · random forest (bagging + feature subsampling) · bootstrap sampling · stratified train/test split · precision vs recall · ROC-AUC by ranking · permutation feature importance · model export to the browser · REST API design · unit testing

---

Built by Raja Owais Khan, BSc AI Graduate, IUST, Srinagar.
