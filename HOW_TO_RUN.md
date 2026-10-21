# How to run (VS Code)

The folder `D:\LR_Image_to_data` is already set up: the virtual environment `.venv` exists,
the package is installed, OCR models are downloaded. You only need a CSV.

## Step 1 - get today's CSV from BigQuery

1. Open `sql/lr_transporter_merged_console.sql` in VS Code, select all, copy.
2. Paste into the BigQuery console and **Run**. (Change `INTERVAL 1 DAY` near the bottom
   if you want more than today + yesterday.)
3. **Save results -> CSV (local file)**.
4. Move the downloaded file into `data\raw\incoming\` (any file name is fine).

## Step 2 - run the model

Either way works:

**A. Task menu (easiest)**
`Terminal -> Run Task... -> "LR: 1. verify newest CSV (daily sample)"`
(or press `Ctrl+Shift+B`, it is the default build task).

**B. Terminal**
Open a terminal in VS Code (`Ctrl+` ` `) and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1
```

What happens: the newest CSV in `data\raw\incoming` is loaded, private vehicles are dropped,
a sample of 150 rows spread across FCs is taken (hard cap 500), the LR images are downloaded,
read, matched, and the report is written. The CSV is then moved to `data\raw\processed\`.

Options:
- every row instead of a sample: `scripts\run_pipeline.ps1 -Sample 0`  (max 500 rows; a bigger export is
  cut down to a stratified batch of 500)
- EVERY row of the CSV, no cap:  `scripts\run_pipeline.ps1 -All`  (same as `lr-verify run --all`,
  `sampling.all_rows: true` in config/settings.yaml, or `ALL_ROWS = True` in the Colab notebook)
- a specific sample size:        `scripts\run_pipeline.ps1 -Sample 300`

The report workbook has a **Summary** sheet (states in rows; Matched / Not Matched / Need Human
Review ... in columns, with Total and Matched %) and **one sheet per state**. Reviewers fill the
Human Verdict column on their state's sheet; `lr-verify learn` reads every state sheet.
- a specific file:               `scripts\run_pipeline.ps1 -Input data\raw\myfile.csv`

Speed: about 30-60 seconds per image on this laptop, so 150 rows take roughly 1-2 hours.
Downloads are slow too: the agroex image server serves ~5-8 images per minute, so 500 images take
1-1.5 hours to download before OCR starts. If the server stops answering, the run aborts with
`image server is not responding` and the CSV stays in `data\raw\incoming` - just run it again later.
Leave the terminal open; a progress bar shows images done. Images already read before are
cached and take no time.

## Step 3 - the output

`data\output\lr_verification_<date>_<time>.xlsx` (a CSV with the same name sits next to it).
Task `"LR: open output folder"` opens the folder.

- Sheet **Summary**: count of Matched / Not Matched / Need Human Review.
- Sheet **Packages**: one row per package, review rows first, Remarks colour coded.
  Columns to look at: `Transporter (System)`, `Transporter on LR Image`, `Match Score`,
  `Remarks`, `Learned From Reviews`, `Evidence (text found on LR)`, `LR Image Link`.

## Step 4 - review and teach the model

1. In the **Packages** sheet set `Human Verdict` (dropdown) on the rows you check:
   Match / Not Match / Not an LR / No name on LR / Private vehicle.
   If the model read the name wrongly, type the right one in `Correct Transporter Name`.
   Rows you leave as "Matched" / "Not Matched" count as agreement.
2. Save the workbook into `data\feedback\` (keep it as .xlsx).
3. `Terminal -> Run Task... -> "LR: 2. learn from reviewed workbooks"` or

```powershell
powershell -ExecutionPolicy Bypass -File scripts\learn_from_reviews.ps1
```

The model updates its transporter memory and labels; the next run uses them.

## Step 5 - disk space

Photos are deleted automatically right after they are read (their OCR text is kept in
`data\cache`, a few KB per image). If the images folder still grows (aborted runs), run
task `"LR: 3. clean up downloaded photos"` or

```powershell
powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1
```

## Using Google Drive as the data folder (shared with Colab)

Install Google Drive for desktop, create a folder `LR_verify` in My Drive, then run every
script with `-DataRoot "G:\My Drive\LR_verify"` (or set `paths.data_root` in
`config\settings.yaml` once). Incoming CSVs, reports, reviewed workbooks and the learned
memory then live in Drive; the Colab notebook `notebooks\LR_verify_colab.ipynb` uses the
same folder, so a batch read on the Colab GPU and a batch read on the laptop teach the same
model. See README "Running on Google Colab".

## If something goes wrong

| message | what to do |
|---|---|
| `no CSV in data\raw\incoming` | step 1 was skipped; put the CSV in that folder |
| `input is missing required columns` | the CSV was not made with `lr_transporter_merged_console.sql`; export again without renaming columns |
| `running scripts is disabled on this system` | run the command exactly as written with `powershell -ExecutionPolicy Bypass -File ...` |
| download errors in the `Download Error` column | the LR image link did not respond; re-run later, only those rows are retried |
| fresh machine / `.venv` missing | run `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` once |

Unit tests (optional sanity check): task `"LR: run unit tests"` or `.\.venv\Scripts\python.exe -m pytest -q`.
