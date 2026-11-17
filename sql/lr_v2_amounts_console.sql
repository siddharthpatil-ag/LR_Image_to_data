-- ---------------------------------------------------------------------------
-- v2 EXPORT: one row per LR (manifest) with the system LR number and the two system
-- amounts the LR photo amount is compared with.  Paste as-is into the BigQuery console.
--   1. change the number in  "INTERVAL 1 DAY"  near the bottom if you need more days
--   2. Run  ->  "Save results"  ->  "CSV (local file)"
--   3. drop the file into  raw/incoming_v2/  (Drive LR_verify/raw/incoming_v2 for Colab)
--
-- system_lr_amount = delivery_shippingmanifest.lorry_amount: the "LR Amount" the team types
--                  when uploading the LR (Edit LR screen). THIS is what the photo is checked
--                  against. When one LR covers several manifests it is usually split over them.
-- freight_amount = SUM(delivery_shippingpackage.freight_charge) over the LR's packages - after
--                  the extra Rs 10/20/30 per box, so often above the LR; kept for information
--                  and used only when no LR amount was entered.
-- cn_amount      = SUM of the to-pay freight credit notes of the LR's orders
--                  (wallet_creditwallettransaction reason 27, credit, not cancelled;
--                   reference_id = order_management_order.sales_order_id)
-- Freight / CN are not expected to equal the amount written on the LR exactly (freight adds
-- the per-box extra, the LR total may add hamali / GC), so the report keeps them side by side.
-- A CN belongs to an ORDER; when one order went out on two LRs its CN shows on both
-- (orders_on_other_lrs > 0 flags that).
-- ---------------------------------------------------------------------------

WITH pkg AS (
  SELECT code, manifest_id, delivery_status, freight_charge
  FROM `agrostar-data.prod_db_views.delivery_shippingpackage`
  WHERE updated_on >= '2026-01-01'
),
manifest AS (
  SELECT code, selected_transport_type, lorry_receipt_no, lorry_amount, lr_image_url, created_on, updated_on
  FROM `agrostar-data.prod_db_views.delivery_shippingmanifest`
  WHERE created_on >= '2026-01-01'
),
tracking AS (
  SELECT package_id, MAX(transport_name) AS transport_name
  FROM `agrostar-data.prod_db_views.delivery_shippingpackagetracking`
  GROUP BY package_id
),
orders AS (
  SELECT unicommerce_id, sales_order_id, order_type
  FROM `agrostar-data.prod_db_views.order_management_order`
),
cn AS (   -- one row per order: several CNs on one order are summed (no fan-out)
  SELECT reference_id, SUM(amount) AS cn_amount, COUNT(*) AS cn_count,
         DATE(MAX(created_on)) AS cn_date
  FROM `agrostar-data.prod_db_views.wallet_creditwallettransaction`
  WHERE reason_id = 27 AND transaction_type = 1 AND cancelled = 0
    AND created_on >= '2026-01-01'
  GROUP BY reference_id
),
package_rows AS (   -- one row per package (sale order is one row per line item)
  SELECT
    aso.shipping_package_code                     AS package_code,
    ANY_VALUE(aso.display_order_code)             AS order_code,
    ANY_VALUE(pkg.manifest_id)                    AS manifest_id,
    ANY_VALUE(REGEXP_EXTRACT(aso.facility, r'^[^/]+')) AS fc,
    ANY_VALUE(aso.shipping_address_state)         AS state,
    ANY_VALUE(aso.shipping_address_name)          AS store_name,
    MIN(DATE(aso.dispatch_date))                  AS dispatch_on,
    ANY_VALUE(tracking.transport_name)            AS transport_name,
    ANY_VALUE(pkg.freight_charge)                 AS freight_charge,
    ANY_VALUE(orders.sales_order_id)              AS sales_order_id
  FROM `agrostar-data.prod_db_views.agrostar_sale_order` AS aso
  JOIN pkg              ON aso.shipping_package_code = pkg.code
  JOIN manifest         ON pkg.manifest_id = manifest.code
  LEFT JOIN tracking    ON aso.shipping_package_code = tracking.package_id
  LEFT JOIN orders      ON aso.display_order_code = orders.unicommerce_id
  WHERE aso.channel_name = 'B2B'
    AND DATE(manifest.updated_on) BETWEEN DATE_SUB(CURRENT_DATE(), INTERVAL 1 DAY   /* <- lookback days */)
                                       AND CURRENT_DATE()
    AND manifest.lr_image_url IS NOT NULL
    AND (orders.order_type IS NULL
         OR (orders.order_type NOT LIKE '%IPT%' AND orders.order_type NOT LIKE '%COCO%'))
    AND manifest.lorry_receipt_no NOT LIKE '%UNASSIGNED%'
    AND LOWER(manifest.lorry_receipt_no) NOT LIKE '%ipt%'
    AND LOWER(manifest.lorry_receipt_no) NOT LIKE '%itp%'
    AND IFNULL(manifest.selected_transport_type, '') != 'Private'
    AND pkg.delivery_status NOT LIKE '%archi%'
    AND pkg.delivery_status NOT IN ('return_manifest_created','process_for_return',
                                    'returned','return_in_transit','returned_in_returnfc')
  GROUP BY aso.shipping_package_code
),
lr_orders AS (      -- distinct orders per LR, so an order's CN is counted once per LR
  SELECT manifest_id, sales_order_id
  FROM package_rows
  WHERE sales_order_id IS NOT NULL
  GROUP BY manifest_id, sales_order_id
),
order_spread AS (   -- orders whose packages went out on more than one LR in this window
  SELECT sales_order_id, COUNT(*) AS lr_count FROM lr_orders GROUP BY sales_order_id
),
lr_cn AS (
  SELECT lo.manifest_id,
         SUM(cn.cn_amount)                         AS cn_amount,
         SUM(IFNULL(cn.cn_count, 0))               AS cn_count,
         COUNTIF(cn.reference_id IS NULL)          AS orders_without_cn,
         MAX(cn.cn_date)                           AS cn_date,
         COUNTIF(os.lr_count > 1)                  AS orders_on_other_lrs
  FROM lr_orders lo
  LEFT JOIN cn ON cn.reference_id = CAST(lo.sales_order_id AS STRING)
  LEFT JOIN order_spread os USING (sales_order_id)
  GROUP BY lo.manifest_id
)
SELECT
  p.manifest_id                                   AS manifest_id,
  ANY_VALUE(m.lorry_receipt_no)                   AS lr_number,
  ANY_VALUE(p.fc)                                 AS fc,
  ANY_VALUE(p.state)                              AS state,
  ANY_VALUE(p.transport_name)                     AS transport_name,
  ANY_VALUE(m.selected_transport_type)            AS transport_type,
  MIN(p.dispatch_on)                              AS dispatch_on,
  DATE(ANY_VALUE(m.created_on))                   AS lr_created_on,
  DATE(ANY_VALUE(m.updated_on))                   AS lr_update_date,
  COUNT(*)                                        AS package_count,
  COUNT(DISTINCT p.order_code)                    AS order_count,
  STRING_AGG(DISTINCT p.store_name, ' | ' LIMIT 5) AS store_names,
  STRING_AGG(p.package_code, ', ' ORDER BY p.package_code) AS package_codes,
  ANY_VALUE(m.lorry_amount)                       AS system_lr_amount,
  ROUND(SUM(IFNULL(p.freight_charge, 0)), 2)      AS freight_amount,
  ROUND(ANY_VALUE(c.cn_amount), 2)                AS cn_amount,
  ANY_VALUE(c.cn_count)                           AS cn_count,
  ANY_VALUE(c.orders_without_cn)                  AS orders_without_cn,
  ANY_VALUE(c.orders_on_other_lrs)                AS orders_on_other_lrs,
  ANY_VALUE(c.cn_date)                            AS cn_date,
  ANY_VALUE(m.lr_image_url)                       AS lr_image_path,
  CONCAT('https://agroex.agrostar.in/api/v3/lorryreceiptimage/?manifestId=',
         CAST(p.manifest_id AS STRING))           AS lr_image_link
FROM package_rows p
JOIN manifest m   ON p.manifest_id = m.code
LEFT JOIN lr_cn c ON p.manifest_id = c.manifest_id
GROUP BY p.manifest_id
ORDER BY fc, manifest_id
