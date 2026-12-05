-- 04. Product and category performance
-- Revenue, units sold and average review score per product category (English names).
SELECT COALESCE(cat.product_category_name_english, p.product_category_name, 'unknown') AS category,
       COUNT(DISTINCT i.order_id)        AS orders,
       COUNT(*)                          AS units_sold,
       ROUND(SUM(i.price), 2)            AS revenue,
       ROUND(AVG(i.price), 2)            AS avg_price,
       ROUND(AVG(r.review_score), 2)     AS avg_review_score
FROM order_items i
JOIN orders   o ON o.order_id   = i.order_id
JOIN products p ON p.product_id = i.product_id
LEFT JOIN categories cat ON cat.product_category_name = p.product_category_name
LEFT JOIN (
    SELECT order_id, AVG(review_score) AS review_score
    FROM order_reviews
    GROUP BY order_id
) r ON r.order_id = i.order_id
WHERE o.order_status = 'delivered'
GROUP BY category
ORDER BY revenue DESC
LIMIT 20;
