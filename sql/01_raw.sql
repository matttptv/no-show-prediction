-- The file exactly as it arrived. Everything is text, so nothing is lost or guessed.
DROP TABLE IF EXISTS raw_appointments CASCADE;

CREATE TABLE raw_appointments (
    patient_id     text,
    appointment_id text,
    sex            text,
    booked_at      text,
    day            text,
    age            text,
    neighbourhood  text,
    welfare        text,
    hypertension   text,
    diabetes       text,
    alcoholism     text,
    disability     text,
    sms            text,
    no_show        text
);
