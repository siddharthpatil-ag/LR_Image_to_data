# Session notes (2026-10-09, late) - state of the project at hand-off

## Where things stand
- Pipeline, matcher, learning loop and VS Code tasks are built and tested (39 unit tests pass).
- Learned so far: 2 reviewed workbooks -> `data/knowledge/transporter_memory.json`,
  `data/feedback/labels_master.csv` (169 scored labels), thresholds auto-tuned to
  match 84.5 / review 45.0 in `data/knowledge/learned.yaml` (moved there from config/).
- `data/raw/incoming/job_z5h0vBLyuzFVPPK8JOLhdL55_MK6.csv` (985 rows) is still waiting for
  task 1b (ALL rows, cap 500); 179 of its images are already downloaded.
- Repository prepared for GitHub (private): no secrets in the tree, `.gitignore` excludes
  `.env`, keys, photos, cache, models, raw exports, reports and the reviewed `.xlsx` files.

## Added this session
- `storage.keep_images: false` - photos are deleted right after OCR; `lr-verify clean`
  (`scripts/clean_images.ps1`, VS Code task 3) removes leftovers. 338 old photos removed.
- `LR_DATA_ROOT` / `paths.data_root` / `-DataRoot` - the whole data tree can live in a
  Google Drive folder; `LR_PATH_<KEY>` overrides one folder (images on local disk).
- `lr-verify learn` with no argument learns every new workbook in the feedback folder
  (ledger `learned_workbooks.txt`); `lr-verify run --archive` moves the CSV to processed.
- `output.split_by: fc|state` writes one workbook per FC / state (off by default; the user
  will decide later whether reports should be split by state or FC).
- `ocr.easyocr.gpu: auto` - uses CUDA when present (Colab), CPU otherwise.
- `notebooks/LR_verify_colab.ipynb` + `requirements-colab.txt` - same pipeline on a free
  Colab GPU with the data in `MyDrive/LR_verify/`.

## Decisions (do not revisit)
- Input is ONLY a CSV exported from the BigQuery console (`sql/lr_transporter_merged_console.sql`).
- No external AI API; OCR runs locally (laptop CPU) or on the user's own Colab GPU.
- Daily stratified sample, default 150 rows, hard cap 500 per batch (also for learning).
- Private vehicles excluded completely.
- Reviewers use the `Human Verdict` dropdown + `Correct Transporter Name` columns.
- "The model" = transporter memory + thresholds + labels (text files); EasyOCR weights are
  frozen. GPU speeds reading; reviews drive improvement.

## Daily routine
1. export CSV -> `raw/incoming/` (local `data/` or the Drive folder)
2. VS Code: Ctrl+Shift+B (task "LR: 1. verify newest CSV") or the Colab notebook
3. review -> save into `feedback/`
4. task "LR: 2. learn from reviewed workbooks" (or Colab cell 5)

## Engine comparison (2026-10-10) - stopped, EasyOCR stays
- Branch `engine-comparison` on GitHub holds Surya / PaddleOCR / Qwen2.5-VL engines, the
  172-row labelled eval set and `experiments/engine_comparison/run_comparison.py`.
- EasyOCR baseline on that set (memory off): name read 51%, verdict acceptable 90%, 0 false MATCH.
- Surya: only `surya-ocr==0.14.*` has the classic OCR API (0.15+ is a VLM via llama.cpp).
  Paddle 3.x: lang codes hi/te/ka/ta need `ocr_version="PP-OCRv3"` and `enable_mkldnn=False`.
  Qwen 7B 4-bit on a T4: 20-30 s/image; prompt shortened + truncated-JSON salvage added.
- Drive: `LR_verify/experiments/<stamp>/` has the partial result CSVs; `LR_verify/images`
  holds the 171 eval images; notebooks `Engine_comparison_colab*.ipynb` in `LR_verify/`.

## Open items
- Push to GitHub: `gh auth login` must be done by the user, then
  `gh repo create <owner>/LR_Image_to_data --private --source . --push`.
- Decide report split: `output.split_by: fc` or `state`.
- Watch `phones` learned per transporter; if a store number sneaks in, `fingerprint_text()` in
  `src/lr_verify/learn/memory.py` is where the exclusion rules live.
- Gujarati letterheads rely on learned GST numbers (no local OCR model for Gujarati).
- Real training (fine-tuning EasyOCR's recogniser on reviewed letterhead crops) once a
  few thousand reviewed rows exist.
