-- 01. Customer purchase frequency
-- How many orders does each real customer (customer_unique_id) place?
-- Only delivered orders are counted.
WITH orders_per_customer AS (
    SELECT c.customer_unique_id,
           COUNT(DISTINCT o.order_id) AS n_orders
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    WHERE o.order_status = 'delivered'
    GROUP BY c.customer_unique_id
)
SELECT n_orders                                              AS orders_placed,
       COUNT(*)                                              AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)    AS pct_of_customers
FROM orders_per_customer
GROUP BY n_orders
ORDER BY n_orders;
