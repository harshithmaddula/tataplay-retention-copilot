
-- Q1: Successful recharge revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers who never successfully recharged

SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Ranking subscribers within each city

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS spending_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total DESC, subscriber_id
    ) AS row_number
FROM subscriber_totals
ORDER BY city, spending_rank, subscriber_id;


-- Q4: Running recharge total for TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date, recharge_id;
