-- 05. Repeat-purchase patterns
-- Part A: what share of customers ordered more than once?
WITH orders_per_customer AS (
    SELECT c.customer_unique_id, COUNT(DISTINCT o.order_id) AS n_orders
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    WHERE o.order_status = 'delivered'
    GROUP BY c.customer_unique_id
)
SELECT COUNT(*)                                                    AS customers,
       SUM(n_orders >= 2)                                          AS repeat_customers,
       ROUND(100.0 * SUM(n_orders >= 2) / COUNT(*), 2)             AS repeat_rate_pct
FROM orders_per_customer;

-- Part B: days between a customer's first and second order (run separately).
-- WITH ranked AS (
--     SELECT c.customer_unique_id, o.order_purchase_timestamp AS ts,
--            ROW_NUMBER() OVER (PARTITION BY c.customer_unique_id
--                               ORDER BY o.order_purchase_timestamp) AS rn
--     FROM orders o JOIN customers c ON c.customer_id = o.customer_id
--     WHERE o.order_status = 'delivered'
-- )
-- SELECT COUNT(*) AS repeat_customers,
--        ROUND(AVG(julianday(r2.ts) - julianday(r1.ts)), 1) AS avg_days_to_second_order
-- FROM ranked r1 JOIN ranked r2
--   ON r1.customer_unique_id = r2.customer_unique_id AND r1.rn = 1 AND r2.rn = 2;
