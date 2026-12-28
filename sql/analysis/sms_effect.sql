-- Simpson's paradox: SMS looks harmful overall, but not when waiting times are similar.
SELECT
    CASE
        WHEN lead_days <= 7  THEN '1. 3 to 7 days'
        WHEN lead_days <= 14 THEN '2. 8 to 14 days'
        WHEN lead_days <= 30 THEN '3. 15 to 30 days'
        ELSE                      '4. over 30 days'
    END                                                          AS waiting_time,
    round(100 * avg(no_show) FILTER (WHERE sms = 0), 1)          AS no_sms_pct,
    round(100 * avg(no_show) FILTER (WHERE sms = 1), 1)          AS sms_pct
FROM appointments
WHERE lead_days > 2
GROUP BY waiting_time
ORDER BY waiting_time;
