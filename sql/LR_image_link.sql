select * from
(SELECT dsp.code,dsp.order_id,ih.invoice_status,dsph.created_on,ih.channel,dsp.manifest_id,shp.lorry_receipt_no,
case when shp.lr_image_url is not NULL then
concat("https://agroex.agrostar.in/api/v3/lorryreceiptimage/?manifestId=",dsp.manifest_id) else NULL end lr_copy
FROM `prod_db_views.delivery_shippingpackage` as dsp
left join 
(select InvoiceNo,invoice_status,Channel from `pristine_wms_views.invoice_header`) as ih on
dsp.code = ih.InvoiceNo
left join
(select package_id,created_on from `prod_db_views.delivery_shippingpackagestatushistory` where delivery_status in ('in_transit')) as dsph on
dsp.code=dsph.package_id
left join
(select code,lorry_receipt_no,lr_image_url from `prod_db_views..delivery_shippingmanifest`) as shp on
dsp.manifest_id=shp.code
) as data
where date(data.created_on) > date_add(current_date(),interval -30 day)
and channel in ('B2B')
and data.lr_copy is not NULL
order by data.created_on desc