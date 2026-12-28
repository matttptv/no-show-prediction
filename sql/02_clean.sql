-- Typed and validated visits. The constraints stop bad data from coming back.
DROP TABLE IF EXISTS appointments CASCADE;

CREATE TABLE appointments (
    appointment_id bigint    PRIMARY KEY,
    patient_id     text      NOT NULL,
    sex            char(1)   NOT NULL CHECK (sex IN ('F', 'M')),
    booked_at      timestamp NOT NULL,
    day            date      NOT NULL,
    age            smallint  NOT NULL CHECK (age >= 0),
    neighbourhood  text      NOT NULL,
    welfare        smallint  NOT NULL,
    hypertension   smallint  NOT NULL,
    diabetes       smallint  NOT NULL,
    alcoholism     smallint  NOT NULL,
    disability     smallint  NOT NULL,
    sms            smallint  NOT NULL,
    no_show        smallint  NOT NULL CHECK (no_show IN (0, 1)),
    lead_days      integer   GENERATED ALWAYS AS (day - booked_at::date) STORED CHECK (day >= booked_at::date)
);

INSERT INTO appointments
SELECT
    appointment_id::bigint,
    patient_id,
    sex,
    booked_at::timestamptz AT TIME ZONE 'UTC',
    (day::timestamptz AT TIME ZONE 'UTC')::date,
    age::smallint,
    neighbourhood,
    welfare::smallint,
    hypertension::smallint,
    diabetes::smallint,
    alcoholism::smallint,
    disability::smallint,
    sms::smallint,
    (no_show = 'Yes')::int
FROM raw_appointments
WHERE age::int >= 0                                   -- 1 patient with age -1
  AND left(day, 10)::date >= left(booked_at, 10)::date; -- 5 visits booked after they happened

CREATE INDEX appointments_patient_day ON appointments (patient_id, day);
