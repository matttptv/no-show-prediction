-- Does a longer wait mean more no-shows?
SELECT
    CASE
        WHEN lead_days = 0   THEN '0. same day'
        WHEN lead_days <= 7  THEN '1. 1 to 7 days'
        WHEN lead_days <= 14 THEN '2. 8 to 14 days'
        WHEN lead_days <= 30 THEN '3. 15 to 30 days'
        ELSE                      '4. over 30 days'
    END                              AS waiting_time,
    count(*)                         AS visits,
    round(100 * avg(no_show), 1)     AS no_show_pct
FROM appointments
GROUP BY waiting_time
ORDER BY waiting_time;
