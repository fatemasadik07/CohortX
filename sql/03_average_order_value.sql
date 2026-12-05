-- 03. Average order value (AOV)
-- Part A: AOV per month = order revenue (items + freight) / number of orders.
WITH order_value AS (
    SELECT o.order_id,
           o.order_purchase_timestamp,
           c.customer_state,
           SUM(i.price + i.freight_value) AS value
    FROM orders o
    JOIN order_items i ON i.order_id = o.order_id
    JOIN customers  c ON c.customer_id = o.customer_id
    WHERE o.order_status = 'delivered'
    GROUP BY o.order_id
)
SELECT strftime('%Y-%m', order_purchase_timestamp) AS month,
       COUNT(*)                                    AS orders,
       ROUND(AVG(value), 2)                        AS avg_order_value
FROM order_value
GROUP BY month
ORDER BY month;

-- Part B: AOV by customer state (run separately, it is a complete query on its own).
-- WITH order_value AS (
--     SELECT o.order_id, c.customer_state,
--            SUM(i.price + i.freight_value) AS value
--     FROM orders o
--     JOIN order_items i ON i.order_id = o.order_id
--     JOIN customers  c ON c.customer_id = o.customer_id
--     WHERE o.order_status = 'delivered'
--     GROUP BY o.order_id
-- )
-- SELECT customer_state, COUNT(*) AS orders, ROUND(AVG(value), 2) AS avg_order_value
-- FROM order_value
-- GROUP BY customer_state
-- ORDER BY avg_order_value DESC;
