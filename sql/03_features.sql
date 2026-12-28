-- One row per visit booked at least one day ahead, with what is known the evening before.
DROP TABLE IF EXISTS features;

CREATE TABLE features AS
WITH daily AS (
    -- A patient can have several visits on one day.
    SELECT patient_id, day, count(*) AS visits_same_day, sum(no_show) AS missed
    FROM appointments
    GROUP BY patient_id, day
),
history AS (
    -- "1 PRECEDING" leaves the current day out. Without it the model would see the answer.
    SELECT
        patient_id,
        day,
        visits_same_day,
        coalesce(sum(visits_same_day) OVER earlier, 0) AS past_visits,
        coalesce(sum(missed) OVER earlier, 0)          AS past_no_shows
    FROM daily
    WINDOW earlier AS (
        PARTITION BY patient_id ORDER BY day
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
)
SELECT
    a.appointment_id,
    a.day,
    a.sex,
    a.lead_days,
    a.age::int,
    (a.sex = 'F')::int                                       AS is_female,
    a.hypertension::int,
    a.diabetes::int,
    a.disability::int,
    a.sms::int,
    extract(isodow FROM a.day)::int - 1                      AS weekday, -- Monday = 0
    extract(hour FROM a.booked_at)::int                      AS booked_hour,
    h.visits_same_day::int,
    h.past_visits::int,
    h.past_no_shows::int,
    ((h.past_no_shows + 0.20 * 3) / (h.past_visits + 3))::float8 AS past_rate, -- shrinks short histories
    a.welfare::int,                                          -- only used to check fairness
    a.alcoholism::int,
    a.no_show::int
FROM appointments a
JOIN history h USING (patient_id, day)
WHERE a.lead_days >= 1;

ALTER TABLE features ADD PRIMARY KEY (appointment_id);
