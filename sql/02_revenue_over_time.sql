-- 02. Revenue over time (monthly) and by payment type
-- Part A: monthly revenue = item prices of delivered orders.
SELECT strftime('%Y-%m', o.order_purchase_timestamp) AS month,
       COUNT(DISTINCT o.order_id)                    AS orders,
       ROUND(SUM(i.price), 2)                        AS revenue,
       ROUND(SUM(i.freight_value), 2)                AS freight
FROM orders o
JOIN order_items i ON i.order_id = o.order_id
WHERE o.order_status = 'delivered'
GROUP BY month
ORDER BY month;

-- Part B: payments by method (run this block separately).
-- SELECT payment_type,
--        COUNT(DISTINCT order_id)      AS orders,
--        ROUND(SUM(payment_value), 2)  AS total_paid,
--        ROUND(AVG(payment_installments), 1) AS avg_installments
-- FROM payments
-- GROUP BY payment_type
-- ORDER BY total_paid DESC;
