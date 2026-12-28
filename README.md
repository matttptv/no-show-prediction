# Medical no-show prediction

One in five patients in this dataset missed their appointment. A clinic cannot call everyone, so **which patients should it call first?**

This project ranks booked patients by risk, using 110,527 real appointments from public clinics in Vitória, Brazil.

![Dashboard](reports/figures/dashboard.png)

## Result

If the clinic calls 20% of its booked patients, on a test week the model never saw:

| Who to call | Calls that reach a real no-show |
|---|---|
| Random patients | 26% |
| Longest wait first | 30% |
| **This model** | **37%** |

The model reaches 1,299 no-shows with 3,469 calls. The simple "longest wait" rule reaches 1,044 with the same effort.

The signal is modest: ROC AUC is **0.605** (95% interval 0.596 to 0.613). The data has no information about distance, transport or type of visit. The model is useful for ordering a call list, not for deciding about one patient.

![Results](reports/figures/results.png)

## What the data shows

**Waiting time matters.** Visits booked for the same day have a 5% no-show rate. Above two weeks it passes 32%.

**The SMS trap.** Patients who got an SMS miss *more* visits (28% against 17%). But SMS is mostly sent for visits booked further ahead, which are missed more often anyway. When waiting times are similar, patients with an SMS miss *fewer* visits. This is Simpson's paradox. It is still not proof that SMS works, because it was not a controlled experiment.

![SMS](reports/figures/sms.png)

## Method

1. **Clean.** Drop 6 impossible rows: 5 booked after the visit and 1 with a negative age.
2. **Define the target.** Keep visits booked at least one day ahead (71,959). A same-day booking leaves no time to call.
3. **Build features** known the evening before: waiting time, age, health conditions, SMS, weekday, and the patient's history on *earlier days only*.
4. **Split by date.** Train on 29 April to 20 May, choose the model on 24 to 31 May, test once on 1 to 8 June 2016.
5. **Compare.** Logistic regression with splines matched LightGBM on validation (PR AUC 0.377 against 0.366), so the simpler model won.

## Responsible use

- Welfare status, alcoholism and neighbourhood are **not used**. Adding welfare and alcoholism to LightGBM changed validation ROC AUC by less than 0.005.
- Results by sex, age and welfare status are in [`reports/metrics.json`](reports/metrics.json). The model ranks children and people over 60 less well (ROC AUC 0.57 for both).
- The score should only be used to offer help. It should never be used to refuse or overbook a patient.

## Limits

- The data covers six weeks in one city in 2016. It needs new data before any real use.
- Predictions are slightly high in the test week (28% predicted, 26% observed), because no-shows were falling.
- Patient history starts at the beginning of the file, so early visits look like first visits.

## Data pipeline

```
CSV  ->  raw_appointments  ->  appointments  ->  features  ->  model  ->  dashboard
         text, as received     typed, checked     SQL windows
```

- PostgreSQL runs in Docker. The whole load happens in one transaction, so a failure never leaves half-loaded tables.
- `appointments` has constraints that reject impossible rows, such as a negative age.
- Patient history uses a window function that stops at the previous day, so the outcome never leaks into the features.
- The same features also exist in pandas. A test checks that both versions agree on all 71,959 visits.

## Experiment tracking

Every run is recorded in MLflow: parameters, metrics and the model itself. The registry keeps one version marked as `champion`. A new model replaces it only if its validation PR AUC is at least 0.002 higher. The test week never takes part in that decision.

![MLflow](reports/figures/mlflow.png)

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

docker compose up -d --wait     # starts PostgreSQL
python -m noshow.db             # downloads the data, loads it and builds the features
python -m noshow.db sms_effect  # runs one of the queries in sql/analysis
python -m noshow.train --db --track     # trains and records the run (both options can be left out)
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db     # compare runs at localhost:5000
python -m noshow.plots          # creates the figures
pytest                          # runs the tests
streamlit run app.py            # opens the dashboard
```

## Structure

```
app.py               Streamlit dashboard
docker-compose.yml   local PostgreSQL
sql/                 tables, cleaning, features and analysis queries
src/noshow/data.py       download, check and clean
src/noshow/db.py         load PostgreSQL and run the SQL files
src/noshow/features.py   feature engineering in pandas
src/noshow/tracking.py   MLflow runs and model registry
src/noshow/train.py      split, compare, test and save
src/noshow/plots.py      figures
tests/               data leakage, split, metric, database and registry tests
```

**Tools:** Python, PostgreSQL, SQL, Docker, pandas, scikit-learn, LightGBM, MLflow, Streamlit, Plotly, Matplotlib, pytest.

## Data

[Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments), published on Kaggle by Joni Hoppen, listed as CC BY-NC-SA 4.0. `data/demo/test_week.csv` is derived from it, has no patient identifiers, and keeps the same licence.

## Author

Antonio Matheus, [github.com/matttptv](https://github.com/matttptv)
