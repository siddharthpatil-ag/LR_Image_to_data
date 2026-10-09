-- ---------------------------------------------------------------------------
-- CONSOLE VERSION of lr_transporter_merged.sql  (paste as-is into the BigQuery console)
--   1. change the number in  "INTERVAL 1 DAY"  near the bottom if you need more days
--      (1 = LRs updated today and yesterday)
--   2. Run  ->  "Save results"  ->  "CSV (local file)"
--   3. drop the file into  data\raw\incoming\   and run  scripts\run_pipeline.ps1
-- Keep the column names as they are; the pipeline reads them by name.
-- Private vehicles, IPT and COCO orders are already excluded here.
-- ---------------------------------------------------------------------------

WITH pkg AS (
  SELECT code, order_id, manifest_id, delivery_status, freight_charge
  FROM `agrostar-data.prod_db_views.delivery_shippingpackage`
  WHERE updated_on >= '2026-01-01'
),
manifest AS (
  SELECT code, selected_transport_type, lorry_receipt_no, lr_image_url, created_on, updated_on
  FROM `agrostar-data.prod_db_views.delivery_shippingmanifest`
  WHERE created_on >= '2026-01-01'
),
tracking AS (
  SELECT package_id, MAX(transport_name) AS transport_name
  FROM `agrostar-data.prod_db_views.delivery_shippingpackagetracking`
  GROUP BY package_id
),
in_transit AS (
  SELECT package_id, MIN(created_on) AS in_transit_on
  FROM `agrostar-data.prod_db_views.delivery_shippingpackagestatushistory`
  WHERE delivery_status = 'in_transit'
  GROUP BY package_id
),
orders AS (
  SELECT unicommerce_id, order_type
  FROM `agrostar-data.prod_db_views.order_management_order`
),
invoice AS (
  SELECT InvoiceNo, invoice_status
  FROM `agrostar-data.pristine_wms_views.invoice_header`
)
SELECT
  aso.shipping_package_code                       AS package_code,
  aso.display_order_code                          AS order_code,
  pkg.manifest_id                                 AS manifest_id,
  REGEXP_EXTRACT(aso.facility, r'^[^/]+')         AS fc,
  aso.shipping_address_state                      AS state,
  aso.shipping_address_name                       AS store_name,
  DATE(aso.dispatch_date)                         AS dispatch_on,
  DATE(manifest.updated_on)                       AS lr_update_date,
  TIMESTAMP_SECONDS(CAST(UNIX_SECONDS(in_transit.in_transit_on) AS INT64)) AS in_transit_on,
  tracking.transport_name                         AS transport_name,
  manifest.lorry_receipt_no                       AS lr_number,
  manifest.selected_transport_type                AS transport_type,
  CASE
    WHEN LOWER(manifest.lorry_receipt_no) LIKE '%ipt%'
      OR LOWER(manifest.lorry_receipt_no) LIKE '%itp%'            THEN 'IPT Order'
    WHEN manifest.selected_transport_type = 'Private'              THEN 'Private Vehicle'
    WHEN pkg.delivery_status LIKE '%archi%'                        THEN 'Cancelled Order'
    WHEN pkg.delivery_status IN ('return_manifest_created','process_for_return',
                                 'returned','return_in_transit','returned_in_returnfc')
                                                                   THEN 'Returned Order'
    ELSE 'Part Load' END                          AS mode,
  pkg.delivery_status                             AS delivery_status,
  invoice.invoice_status                          AS invoice_status,
  pkg.freight_charge                              AS freight_amount,
  manifest.lr_image_url                           AS lr_image_path,
  CONCAT('https://agroex.agrostar.in/api/v3/lorryreceiptimage/?manifestId=',
         CAST(pkg.manifest_id AS STRING))         AS lr_image_link
FROM `agrostar-data.prod_db_views.agrostar_sale_order` AS aso
JOIN pkg              ON aso.shipping_package_code = pkg.code
JOIN manifest         ON pkg.manifest_id = manifest.code
LEFT JOIN tracking    ON aso.shipping_package_code = tracking.package_id
LEFT JOIN in_transit  ON aso.shipping_package_code = in_transit.package_id
LEFT JOIN orders      ON aso.display_order_code = orders.unicommerce_id
LEFT JOIN invoice     ON aso.shipping_package_code = invoice.InvoiceNo
WHERE aso.channel_name = 'B2B'
  AND DATE(manifest.updated_on) BETWEEN DATE_SUB(CURRENT_DATE(), INTERVAL 1 DAY   /* <- lookback days */)
                                     AND CURRENT_DATE()
  AND manifest.lr_image_url IS NOT NULL
  AND (orders.order_type IS NULL
       OR (orders.order_type NOT LIKE '%IPT%' AND orders.order_type NOT LIKE '%COCO%'))
  AND manifest.lorry_receipt_no NOT LIKE '%UNASSIGNED%'
  AND IFNULL(manifest.selected_transport_type, '') != 'Private'   -- private vehicles are out of scope
GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18
ORDER BY lr_update_date DESC, package_code
