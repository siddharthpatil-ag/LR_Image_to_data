"""Thin BigQuery wrapper: runs the merged SQL with parameters and returns a DataFrame.

Authentication (either):
  * Application Default Credentials  -> `gcloud auth application-default login`
  * Service-account key              -> GOOGLE_APPLICATION_CREDENTIALS=/path/key.json
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


class BigQueryClient:
    def __init__(self, project_id: str, location: str | None = None):
        try:
            from google.cloud import bigquery  # lazy import so the rest works without it
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("google-cloud-bigquery is not installed") from exc
        self._bq = bigquery
        try:
            self.client = bigquery.Client(project=project_id, location=location)
        except Exception as exc:  # google.auth.exceptions.DefaultCredentialsError and friends
            raise RuntimeError(
                "BigQuery credentials not found. Either run "
                "`gcloud auth application-default login` (Google Cloud SDK) or set "
                "GOOGLE_APPLICATION_CREDENTIALS to a service-account key in .env. "
                "Alternatively export sql/lr_transporter_merged.sql from the BigQuery console "
                f"and use `lr-verify run --input <csv>`. ({exc})"
            ) from exc
        self.project_id = project_id

    def run_sql_file(self, sql_path: Path, params: dict[str, int | str] | None = None) -> pd.DataFrame:
        sql = Path(sql_path).read_text(encoding="utf-8")
        return self.run_sql(sql, params)

    def run_sql(self, sql: str, params: dict[str, int | str] | None = None) -> pd.DataFrame:
        bq = self._bq
        query_params = []
        for name, value in (params or {}).items():
            ptype = "INT64" if isinstance(value, int) else "STRING"
            query_params.append(bq.ScalarQueryParameter(name, ptype, value))
        job_config = bq.QueryJobConfig(query_parameters=query_params)
        log.info("BigQuery: running query (%d params)", len(query_params))
        job = self.client.query(sql, job_config=job_config)
        df = job.result().to_dataframe(create_bqstorage_client=False)
        log.info("BigQuery: %d rows, %.1f MB billed", len(df), (job.total_bytes_billed or 0) / 1e6)
        return df
