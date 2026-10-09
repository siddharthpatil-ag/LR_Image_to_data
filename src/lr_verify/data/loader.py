"""Load the merged LR dataset either from BigQuery or from a CSV/XLSX export."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import Settings

log = logging.getLogger(__name__)

IMAGE_API = "https://agroex.agrostar.in/api/v3/lorryreceiptimage/?manifestId="

REQUIRED_COLUMNS = ["package_code", "manifest_id", "transport_name"]
KEEP_COLUMNS = [
    "package_code", "order_code", "manifest_id", "fc", "state", "store_name",
    "dispatch_on", "lr_update_date", "in_transit_on", "transport_name", "lr_number",
    "transport_type", "mode", "delivery_status", "invoice_status", "freight_amount",
    "lr_image_path", "lr_image_link",
]


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    # tolerate the column names of the two original queries / manual exports
    aliases = {
        "code": "package_code", "package_id": "package_code",
        "transporter_name": "transport_name", "lr_copy": "lr_image_link",
        "lr_image_url": "lr_image_path", "updated_date": "lr_update_date",
        "lorry_receipt_no": "lr_number",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    df["manifest_id"] = pd.to_numeric(df["manifest_id"], errors="coerce").astype("Int64")
    if "lr_image_link" not in df.columns:
        df["lr_image_link"] = None
    df["lr_image_link"] = df["lr_image_link"].where(
        df["lr_image_link"].notna(), IMAGE_API + df["manifest_id"].astype(str)
    )
    df["transport_name"] = df["transport_name"].astype("string").str.strip()
    # Ops sometimes type the transporter into the LR-number field instead of the
    # tracking table ("Nitin Road Lines -43978"). Use it when nothing better exists.
    df["transport_name_source"] = "tracking"
    if "lr_number" in df.columns:
        lr = df["lr_number"].astype("string").str.strip()
        letters = lr.fillna("").str.count(r"[A-Za-z]")
        fallback = (df["transport_name"].isna() | (df["transport_name"] == "")) & (letters >= 4)
        df.loc[fallback, "transport_name"] = lr[fallback]
        df.loc[fallback, "transport_name_source"] = "lr_number"
    # private vehicles carry no transporter LR: out of scope (also filtered in the SQL)
    before = len(df)
    if "transport_type" in df.columns:
        df = df[df["transport_type"].astype("string").str.strip().str.lower() != "private"]
    if "mode" in df.columns:
        df = df[df["mode"].astype("string").str.strip().str.lower() != "private vehicle"]
    if len(df) != before:
        log.info("dropped %d private-vehicle rows", before - len(df))
    cols = [c for c in KEEP_COLUMNS if c in df.columns] + [c for c in df.columns if c not in KEEP_COLUMNS]
    return df[cols]


def sample_rows(df: pd.DataFrame, size: int | None, max_size: int = 500,
                stratify_by: str | None = "fc", seed: int | None = None) -> pd.DataFrame:
    """Daily verification sample: at most `size` rows (hard cap `max_size`), spread
    evenly across FCs, one row per image, deterministic for a given seed/date."""
    if size is None or size <= 0 or len(df) <= min(size, max_size):
        return df.head(max_size) if len(df) > max_size else df
    size = min(size, max_size)
    seed = int(datetime.now().strftime("%Y%m%d")) if seed is None else seed
    pool = df.drop_duplicates("lr_image_path") if "lr_image_path" in df.columns else df
    if stratify_by and stratify_by in pool.columns and pool[stratify_by].nunique() > 1:
        groups = [g for _, g in pool.groupby(stratify_by, sort=True)]
        per_group = max(size // len(groups), 1)
        picked = [g.sample(n=min(per_group, len(g)), random_state=seed) for g in groups]
        out = pd.concat(picked)
        if len(out) < size:                     # top up from what is left
            rest = pool.drop(out.index)
            out = pd.concat([out, rest.sample(n=min(size - len(out), len(rest)), random_state=seed)])
        elif len(out) > size:                   # more FCs than requested rows: trim
            out = out.sample(n=size, random_state=seed)
    else:
        out = pool.sample(n=min(size, len(pool)), random_state=seed)
    log.info("sampled %d of %d rows (stratified by %s, seed %s)", len(out), len(df), stratify_by, seed)
    return out.sort_values([c for c in (stratify_by, "package_code") if c in out.columns])


def load_from_file(path: str | Path) -> pd.DataFrame:
    """CSV/XLSX exported from the BigQuery console (sql/lr_transporter_merged_console.sql)
    or from Google Sheets. Column names are matched case-insensitively."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="cp1252")
    df = df.dropna(how="all")
    log.info("loaded %d rows from %s", len(df), path)
    return _standardise(df)


def load_from_bigquery(settings: Settings, lookback_days: int | None = None,
                       save_raw: bool = True) -> pd.DataFrame:
    from .bigquery_client import BigQueryClient

    days = int(lookback_days or settings.get("bigquery.lookback_days", 3))
    client = BigQueryClient(settings.bq_project, settings.get("bigquery.location"))
    df = client.run_sql_file(settings.path("bigquery.merged_query_sql"), {"lookback_days": days})
    df = _standardise(df)
    if save_raw:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = settings.path("paths.raw_dir") / f"lr_batch_{stamp}.csv"
        df.to_csv(out, index=False)
        log.info("raw extract saved -> %s", out)
    return df
