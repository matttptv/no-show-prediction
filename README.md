# Medical no-show prediction

**[Open the live dashboard](https://medical-no-show.streamlit.app)**

One in five patients in this dataset missed their appointment. A clinic cannot call everyone to confirm, so which patients should it call first?

I used 110,527 real appointments from public clinics in Vitória, Brazil, to build a model that puts the riskiest patients at the top of the call list.

![Dashboard](reports/figures/dashboard.png)

## Result

The clinic calls 20% of its booked patients (3,469 calls). Results on a week the model was not trained on:

| Who to call | No-shows reached | Share of calls |
|---|---|---|
| Random patients | 902 | 26% |
| Longest wait first | 1,044 | 30% |
| Most past no-shows first | 1,105 | 32% |
| **Model** | **1,299** | **37%** |

The model finds 18% more no-shows than the best simple rule in this week, and 9% to 19% more across four periods.

The two lists disagree on 1,813 appointments each. In those, 36% of the model's patients missed, against 26% of the rule's, which is the same as calling at random.

ROC AUC is 0.605 (95% interval 0.596 to 0.613), so the signal is modest. It is enough to order a call list, but not to decide anything about one patient.

![Results](reports/figures/results.png)

## What the data shows

Waiting time matters most. Only 5% of same-day bookings are missed, against more than 32% of those booked over two weeks ahead.

Patients who got an SMS miss more visits (28% against 17%), which looks like the SMS does harm. But SMS only goes to visits booked at least three days ahead, and those are missed more often anyway. With similar waiting times, patients with an SMS miss fewer visits (Simpson's paradox). This was not a controlled experiment, so it does not prove that SMS works.

![SMS](reports/figures/sms.png)

## Method

1. Drop 6 impossible rows: 5 booked after the visit and 1 with a negative age.
2. Keep visits booked at least one day ahead (71,959), because a same-day booking leaves no time to call.
3. Build features known the evening before: waiting time, age, sex, health conditions, SMS, weekday and the patient's history on earlier days.
4. Split by date: train on 29 April to 20 May, choose on 24 to 31 May, test on 1 to 8 June 2016.
5. Compare logistic regression with splines and LightGBM. On validation they were close (PR AUC 0.377 and 0.366), so I kept the simpler one.

## Checks

`python -m noshow.audit` repeats the result in other conditions:

| Check | Result |
|---|---|
| Four periods, always training on the past | ROC AUC 0.605 to 0.616 |
| Same four periods, against the past no-shows rule | 9% to 19% more no-shows, 15% overall |
| Two bookings of one patient on one day count as one call | 38% of calls reach a no-show |
| Calls split by day | 37%, 1,277 no-shows |
| Interval drawing patients instead of rows | ROC AUC 0.594 to 0.616 |

## Limits

- Six weeks of data, one city, 2016. It needs recent data before any real use.
- There is nothing about distance, transport or type of visit.
- Patient history starts with the file: 65% of the rows before June have no history, against 40% in the test week.
- Predictions are a little high in the test week (28% predicted, 26% observed).
- ROC AUC is lower for children and for people over 60 (0.57 for both). Scores by group are in [`reports/metrics.json`](reports/metrics.json).
- Nobody was called. Measuring how many visits a call saves needs an experiment.

## Sensitive data

- Welfare status, alcoholism and neighbourhood are not used. Adding the first two to LightGBM changed validation ROC AUC by less than 0.005.
- Sex and health conditions are used, but they add almost nothing: 844 no-shows found without them on validation, against 845 with them. Health data needs a strong reason under GDPR, so I would remove them before any real use.
- The score is for offering help. It should not be used to refuse or overbook a patient.

## Data pipeline

```
CSV  ->  raw_appointments  ->  appointments  ->  features  ->  model  ->  dashboard and API
         all text              typed, checked    SQL windows
```

- PostgreSQL runs in Docker. The load is one transaction, so a failure leaves the old tables in place.
- Constraints in `appointments` reject impossible rows.
- Patient history is a window function that stops at the previous day.
- The features also exist in pandas, and a test compares both versions on all 71,959 visits.
- Training runs go to MLflow. A new model becomes `champion` only if its validation PR AUC is at least 0.002 higher.

![MLflow](reports/figures/mlflow.png)

## API

```bash
python -m uvicorn noshow.api:app    # docs at localhost:8000/docs
```

`POST /call-list` takes the appointments and the number of calls, and returns who to call first:

```json
{"received": 2, "call_list": [{"position": 1, "id": "B", "risk": 0.3747}]}
```

It has no authentication, so it is for local use only.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

docker compose up -d --wait             # PostgreSQL
python -m noshow.db                     # download, load and build the features
python -m noshow.train --db --track     # train and record the run in MLflow
pytest
streamlit run app.py
```

The dashboard also works without Docker, with the model and the demo data in this repository.

Other commands:

```bash
python -m noshow.db sms_effect          # run a query from sql/analysis
python -m noshow.audit                  # checks above
python -m noshow.plots                  # figures
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Structure

```
app.py               dashboard
dashboard/           dashboard texts and style
sql/                 tables, features and analysis queries
src/noshow/data.py       download and clean
src/noshow/db.py         load PostgreSQL
src/noshow/features.py   features in pandas
src/noshow/train.py      split, compare, test and save
src/noshow/tracking.py   MLflow runs and registry
src/noshow/audit.py      checks on the result
src/noshow/api.py        API
src/noshow/plots.py      figures
tests/
```

## Data

[Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments), published on Kaggle by Joni Hoppen. The [copy on OpenML](https://www.openml.org/d/43439) is listed as CC BY-NC-SA 4.0. `data/demo/test_week.csv` comes from it, has no patient identifiers and keeps the same licence.

## Author

Antonio Matheus, [github.com/matttptv](https://github.com/matttptv)
