 SELECT 
        DISTINCT(ASO.shipping_package_code) AS Package_Code,
        ASO.display_order_code AS Order_Code,
        ASO.shipping_address_state AS State,
        REGEXP_EXTRACT(ASO.facility, r'^[^/]+') AS FC,
        ASO.shipping_address_name AS Store_Name,
        -- DF.user_info_id AS Partner_ID,
        ASO.channel_name,
        DATE(ASO.dispatch_date) AS Dispatch_on,
        TName.transport_name AS Transport_Name,
        DSM.lorry_receipt_no AS LR_Number,
        -- DSP.manifest_id AS Manifest_ID,
        -- OMO.order_type AS TBE,
        CASE 
        WHEN LOWER(DSM.lorry_receipt_no) LIKE ('%ipt%') THEN 'IPT Order'
        WHEN LOWER(DSM.lorry_receipt_no) LIKE ('%itp%') THEN 'IPT Order'
        WHEN DSM.selected_transport_type = 'Private' THEN 'Private Vehicle'
        WHEN DSP.delivery_status LIKE ('%archi%') THEN 'Canceller Order'
        WHEN DSP.delivery_status IN ('return_manifest_created','process_for_return','returned','return_in_transit','returned_in_returnfc') THEN 'Returned Order'
        ELSE 'Part Load' END AS Mode,
        -- DSM.created_on AS created_date,
        DSM.updated_on AS updated_date,
        DSP.delivery_status,
        DSP.freight_charge AS freight_Amount,

        CASE WHEN DSP.no_of_boxes_entered = 0 THEN BOX.Boxes 
        WHEN DSP.no_of_boxes_entered != 0 THEN DSP.no_of_boxes_entered
        ELSE 0
        END AS Boxes,



  FROM  prod_db_views.agrostar_sale_order AS ASO
  
  LEFT JOIN (SELECT
                *
              FROM
                prod_db_views.delivery_shippingpackage
              WHERE
                updated_on >= '2026-01-01'            
              ) AS DSP ON ASO.shipping_package_code = DSP.code

  LEFT JOIN (SELECT
                code,
                selected_transport_type,
                lorry_receipt_no,
                created_on,
                updated_on
              FROM
                prod_db_views.delivery_shippingmanifest
              WHERE
                created_on >= '2026-01-01'
              ) AS DSM ON DSP.manifest_id = DSM.code
  
  LEFT JOIN (SELECT
              sales_order_id,
              unicommerce_id,
              retail_store_code,
              order_type
             FROM
              prod_db_views.order_management_order
            ) AS OMO ON ASO.display_order_code = OMO.unicommerce_id     
  

  LEFT JOIN prod_db_views.delivery_franchise AS DF ON DSP.to_franchise_id = DF.id

  LEFT JOIN ( SELECT
                      package_id,
                      transport_name
                    FROM
                      `agrostar-data.prod_db_views.delivery_shippingpackagetracking`
               ) AS TName ON ASO.shipping_package_code=TName.package_id

  LEFT JOIN (SELECT
                Order_id,
                SUM(Boxes_On_Items) AS Boxes  
              FROM
                  (SELECT
                    display_order_code AS Order_id, 
                    OMO.sales_order_id AS CRM_Order_ID,
                    item_sku_code AS SKU,
                    IM.moq AS MOQ,
                    COUNT(shipping_package_code) AS Invoice_Items,
                    ROUND(SAFE_DIVIDE(COUNT(shipping_package_code),MAX(IM.moq))) AS Boxes_On_Items, 
                  FROM
                    dwh_views.agrostar_sale_order ASO
                    LEFT JOIN agrostar-data.pristine_wms_views.item_mst AS IM ON ASO.item_sku_code = IM.item_code 
                    LEFT JOIN prod_db_views.order_management_order AS OMO ON ASO.display_order_code = OMO.unicommerce_id
                  WHERE 
                    EXTRACT(DATE FROM invoice_created) >= '2024-01-01'
                    AND channel_name LIKE ('%B2B%') 
                  GROUP BY 1,2,3,4)
              GROUP BY 1
              ) AS BOX ON ASO.display_order_code = BOX.Order_id


  WHERE
    DATE(DSM.updated_on) BETWEEN CURRENT_DATE() - 3 AND CURRENT_DATE()
    AND ASO.channel_name = 'B2B'
    AND OMO.order_type NOT LIKE '%IPT%'
    AND OMO.order_type NOT LIKE '%COCO%'
    AND DSM.lorry_receipt_no NOT LIKE '%UNASSIGNED%'

  GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14
  ORDER BY 4