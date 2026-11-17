# Update 2026-11-17 - amount checked against the entered LR amount; adherence removed
- RCA (user, UIMPJ2-27-11287 / manifest 2504315): report showed system 1710 but the team
  entered 1110 (= photo). We compared with SUM(package.freight_charge), which includes the
  Rs 10/20/30 per-box extra. The entered amount is `delivery_shippingmanifest.lorry_amount`
  (not in the BQ view's column list, but queryable). 15-Oct..17-Nov: 14,367 LRs, freight
  above lorry_amount on 2,093 (never below), lorry_amount empty/0 on 994.
- Fix: SQL exports `system_lr_amount`; match.py compares the photo with it (group total when an
  LR covers several manifests - it is usually split per manifest); freight / CN only when empty.
  LR check sheet: "LR Amount (system)" + "Amount compared with"; freight / CN kept for info.
- 40/30/30 adherence removed everywhere (Adherence sheet, %/pts columns, settings weights).
  Summary "Amount mismatch" now comes from match.amount_mismatch.
- Needs a fresh CSV export (old CSVs have no system_lr_amount -> falls back to freight).

# Update 2026-10-28 - daily mode + model weights in Drive
- Final 168-LR test of 2026-10-27 never produced a workbook (run stopped); to be re-run.
- Daily mode (user decision): 8B reads every photo; 4B only when the 8B leaves LR no / amount
  empty or rates itself < 0.95 (fields.fallback_below_confidence; 22 of 168 bake-off photos).
  The 8B says 0.95 on nearly every photo, so handwriting / sum check are no use as triggers.
  New flag "disagree" and column "Final | Second reader used". CROSS_CHECK_ALL = audit only.
- Weights now live in Drive `LR_verify/models/` (`lr-verify models`, fields/store.py):
  Qwen3-VL-8B-Instruct-nf4 (saved already 4 bit, ~7 GB) + Qwen3-VL-4B-Instruct (as published,
  ~9 GB; base for our own fine-tuned model later). First Colab run builds them (~20-30 min),
  later runs copy Drive -> /content/hf_models. The laptop (16 GB RAM, no NVIDIA GPU) cannot run them.
- Goal stated by the user: an OWN model file is needed later (organisation-wide rollout) ->
  v2 review columns (Correct LR No / Correct Amount) -> labels -> LoRA fine-tune of the 4B.
- Next: user runs the updated notebook (168-LR CSV), then read output/lr_v2_fields_*.xlsx,
  then amount matching (group manifests sharing one LR).

# Update 2026-10-27 evening - final v2 reader built; last run of the day = final test
- Final setup: Qwen3-VL-8B main + Qwen3-VL-4B re-reads every photo (cross_check_all) ->
  `Final |` columns with source + confidence; prompt v3 (ignore tax invoice etc.).
  75 tests pass. Replay of the bake-off: agreed LR no 88% right vs 62% single read.
- Final test = the same 168-LR sample (Drive raw/incoming_v2/job_uT5x1HX3Cq5qExFf_CcNytqHmT0C.csv),
  notebook MODELS = "qwen3-vl-8b", CROSS_CHECK_ALL = True, SAMPLE = 0, LIMIT = 0.
  Result workbook: Drive output/lr_v2_fields_<stamp>.xlsx (written ~2 h after start).
- NEXT SESSION: read that workbook (Summary rows "qwen3-vl-8b" vs "Final (...)", and the
  per-confidence accuracy columns), compare with the bake-off (8B 81.2% / 51.2%), then
  start amount matching (group manifests sharing one LR number before comparing).

# Update 2026-10-27 - v2 started (branch `v2-extraction`): LR number + amount from the photo
- Model decision (user, 2026-10-27): Qwen3-VL-8B bake-off vs Qwen3-VL-4B and Qwen2.5-VL-3B,
  Colab T4 only. Amounts: keep system freight, system CN and the LR amount side by side
  (the LR total adds hamali etc., so no exact matching yet). Matching is deliberately parked.
- New: `src/lr_verify/fields/` (parse.py, reader.py, runner.py), `lr-verify fields`,
  `sql/lr_v2_amounts_console.sql`, `sql/lr_v2_bakeoff_sample_console.sql`,
  `notebooks/LR_v2_fields_colab.ipynb`, tests/test_fields.py (71 tests pass).
- CN join verified: reference_id = order_management_order.sales_order_id (200/200).
- NOT yet run on a GPU: reader.py (AutoModelForImageTextToText + apply_chat_template with a
  PIL image) is untested against real weights -> first Colab run with LIMIT = 3.
- Models download to the Colab disk (/content/hf_models), not Drive (8B ~17 GB).
- First Colab test (3 LRs, AGR02): all 3 models load and run on the T4 (8B nf4 15.6 s/photo,
  4B 11.1 s, 3B 14.4 s; no '!!!'). But both real LRs were photographed SIDEWAYS and no model
  could read them (8B: empty; 4B: '1111...' loop; 3B: invented numbers). Fix: fields/orient.py
  turns each photo upright first (EasyOCR en, best of 0/90/270; 270 won 475 vs 89). Cached
  answers carry rotation + PROMPT_VERSION and are re-read when either changes.
- Seen on the photos: LR 2436771 shows AWB No 1161 but the system LR number is 5426 (= end of
  the consignor phone number on the LR) - a real data-entry error v2 should catch.

## Bake-off result 2026-10-27 (168 LRs, 14 FCs; output/lr_v2_bakeoff_20261027_133715.xlsx)
| | 8B nf4 | 4B fp16 | 3B fp16 |
|---|---|---|---|
| LR no = system (exact/digits) | **81.2%** | 74.6% | 73.9% |
| one digit off | 6.5% | 5.8% | 2.9% |
| amount = system freight or CN | 51.2% | 48.2% | 48.8% |
| garbled '!!!' | 0 | 0 | 19 |
| median s/photo (T4) | 21.4 | 19.1 | 15.0 |
- 50 of 168 photos were sideways (46 x 270, 4 x 90): orientation step is essential.
- Of the 8B LR-number "misses" ~10 are system errors (all 3 models read the same other
  number, e.g. 2436771 LR 1161 vs system 5426, 2452975 BLY95168 vs system BLY95171-7);
  true 8B LR-number accuracy ~88-90%. 30 LRs have no number in the system (AKD02 etc.
  type the transporter name) - v2 can fill those.
- Amount mismatches are mostly REAL: 6 of 8 checked by eye the 8B read the LR right and the
  LR differs from system freight/CN (LR covers several manifests/invoices: GNT01 1080 vs 540
  with 2 package codes, AKD02 4080 vs 1000 for 51 boxes; or system higher: BAY01 260 vs 860,
  RJ02 490 vs 790). 8B errors: took the AgroStar tax invoice total (43,875) when the invoice
  is in the same photo; took a circled handwritten note (4134) on a Hindi slip.
- Decision pending with user: 8B as main reader; next fixes = prompt "ignore tax invoice /
  declared value", 4B re-read only when 8B leaves LR no / amount empty; matching must group
  manifests that share one LR before comparing amounts.

# Update 2026-10-12 - Qwen second reader + B2B name fix (branch `qwen-second-pass`)
- `clean_system_name` drops `Route N`, the `B2B` marker and the branch after it; memory keys
  migrate to version 2 on load and are saved once. 62 unit tests pass; replaying the 169
  labels from cache gives the same result (73 of 89 matches found, 0 false MATCH).
- In the 2026-10-11 Drive report, B2B rows like `B2B-Hindustan Roadlines Route 3` /
  `B2B-Mahadev Goods Carrier Route 7` were REVIEW while EasyOCR read the right name; they
  now score MATCH.
- `ocr.second_pass` = Qwen2.5-VL-3B (fp16) re-reads REVIEW / MISMATCH / NO_TEXT photos on
  the Colab GPU, without the expected name in the prompt. Weights are in Drive
  `LR_verify/models/Qwen2.5-VL-3B-Instruct` (downloaded 2026-10-12, 61 s, 7.1 GB).
  Tested on Colab T4 on 25 rows: model load 32 s, 7.4 s per photo.
- Merged to `main` with the user's approval; the user replaced the Drive notebook and ran the
  428-row CSV successfully (report `output/lr_verification_20261012_074114.xlsx`): 321 MATCH,
  38 REVIEW, 67 MISMATCH, 2 NOT_AN_LR. Qwen re-read 115 photos, changed 31 verdicts.
- Open: 23 Qwen answers were all '!' (fp16 overflow on T4) -> try bf16/fp32 vision tower or a
  smaller retry image. Fixed after the run: Qwen naming AgroStar/ULink can't overrule REVIEW.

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
