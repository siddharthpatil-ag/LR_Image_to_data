# LR Image → Transporter-name verification

Reads the transport company name printed on a Lorry Receipt (LR) photo and checks it
against the transporter name the logistics team entered in the system.

```
BigQuery (merged query)  ─►  download LR image  ─►  OCR / vision model  ─►  pick letterhead
        │                                                                        │
        └──── system transporter name ──────────────►  fuzzy match  ◄───────────┘
                                                            │
                                               report: MATCH / REVIEW / MISMATCH
```

## v2: LR number and amount from the photo (branch `v2-extraction`, started 2026-10-27)

v1 checks the transporter name. v2 reads the **numbers** written on the LR, most of them by
hand: LR number, LR date, boxes, freight, other charges, total, payment type. Later they
are matched to the system LR number and amounts; for now the report shows them side by side.

* **Model:** an open vision-language model on the Colab T4, never an API. The candidates
  (`fields.models` in `config/settings.yaml`) are **Qwen3-VL-8B** (4-bit nf4), Qwen3-VL-4B
  (fp16) and Qwen2.5-VL-3B (fp16, the v1 second reader as baseline). A bake-off picks
  the winner. The model is not told the system values.
* **Input:** `sql/lr_v2_amounts_console.sql`, one row per LR, with
  `system_lr_amount` (`delivery_shippingmanifest.lorry_amount`: the LR amount the team
  types when uploading the LR. **The photo amount is checked against this.** Freight / CN
  are used only when it is empty), `freight_amount` (sum of the packages'
  `freight_charge`, which includes the Rs 10/20/30 per-box extra, so it is above the LR on
  ~15% of LRs) and `cn_amount` (sum of the
  orders' freight credit notes: `wallet_creditwallettransaction`, reason 27, credit, not
  cancelled, `reference_id = order_management_order.sales_order_id`). The CSV goes into
  `raw/incoming_v2/`. On 1-10 Oct 2026: 5,515 LRs, 93% with a CN, and CN = freight on
  5,132 of the 5,138 LRs that have both.
* **Bake-off:** `sql/lr_v2_bakeoff_sample_console.sql` (12 LRs per FC, 1-10 Oct, 168 LRs)
  -> Drive `raw/incoming_v2/` -> `notebooks/LR_v2_fields_colab.ipynb`. The workbook
  `output/lr_v2_bakeoff_<stamp>.xlsx` has a Summary sheet per model: LR number equal to the
  system's, amount equal to freight / CN, sum check, garbled answers, seconds per photo.
* **CLI:** `lr-verify fields --models qwen3-vl-8b,qwen3-vl-4b,qwen2.5-vl-3b`
  (one model = the normal v2 report). Answers are cached in `cache/fields/<model>/`.
* **Clean-up in code** (`src/lr_verify/fields/parse.py`): the model copies numbers as
  written; Python turns `1,250/-`, `250=00`, `१२५०` into 1250 / 250 / 1250, reads dates,
  and checks `freight + other charges = total`.
* **T4 '!!!' answers** (fp16 overflow): the photo is read again at 1024 px with contrast
  enhancement; the Summary counts what is still garbled.
* **Sideways photos** (~30%) are turned upright first: EasyOCR (en) reads 0/90/270 degrees and
  the most readable angle wins (`fields/orient.py`, `fields.orientation`).

### Final v2 reader (decision 2026-10-27, after the 168-LR bake-off)

| 168 LRs, 14 FCs | Qwen3-VL-8B | Qwen3-VL-4B | Qwen2.5-VL-3B |
|---|---|---|---|
| LR number = system | **81.2%** | 74.6% | 73.9% |
| amount = system freight or CN | **51.2%** | 48.2% | 48.8% |
| garbled `!!!` answers | 0 | 0 | 19 |
| seconds per photo (T4) | 21.4 | 19.1 | 15.0 |

* **Qwen3-VL-8B** (`fields.default_models`) reads every photo; **Qwen3-VL-4B**
  (`fields.fallback_model`) reads it again (`fields.cross_check_all: true`), fills what the 8B
  left empty and gives each value a confidence: LR number *agreed* / *single read*, amount
  *sum checked* / *agreed* / *single read*. In the replay of the bake-off an *agreed* LR number
  was right 88% of the time vs 62% for a *single read*. Report columns `Final | ...`.
* Prompt v3: read only the transporter's receipt, ignore the tax invoice, declared value,
  weights, phone numbers and side notes (the 8B had taken an invoice grand total of 43,875).
* Most amount differences are real, not misreads: one LR often covers several manifests or
  invoices, and the system freight/CN is sometimes higher than the LR. Matching (next step)
  must add up the manifests that share one LR before comparing.

## Repository layout

```
LR_Image_to_data/
├── config/settings.yaml          thresholds, engines, OCR languages per state, paths
├── sql/
│   ├── LR_image_link.sql         original Query 1 (image link)
│   ├── Transporter_name.sql      original Query 2 (system transporter name)
│   └── lr_transporter_merged.sql merged query used by the pipeline (@lookback_days)
├── src/lr_verify/
│   ├── config.py                 settings + .env loading
│   ├── schemas.py                OCRLine / Extraction / MatchResult dataclasses
│   ├── data/                     BigQuery client, CSV/XLSX loader, column standardisation
│   ├── ingest/downloader.py      parallel image download, retries, de-dup by image path
│   ├── vision/                   OCR engines behind one interface
│   │   ├── easyocr_engine.py     local, free, CPU: English + one Indic script per state
│   │   ├── qwen_vl_engine.py     Qwen2.5-VL-3B second reader, open weights, Colab GPU
│   │   ├── claude_engine.py      Claude vision, structured JSON (needs ANTHROPIC_API_KEY)
│   │   └── preprocess.py         resize, CLAHE contrast, rotation helpers
│   ├── extract/transporter.py    letterhead heuristics (size, position, keywords, "For <name>")
│   ├── match/                    normalisation (transliteration, phonetic folding) + fuzzy scoring
│   ├── learn/                    feedback parsing, transporter memory, threshold tuning
│   ├── pipeline.py               orchestration, OCR cache, cascade, report writer
│   ├── maintenance.py            `lr-verify clean`: drop photos that are already read
│   └── cli.py                    `lr-verify` commands
├── scripts/setup.ps1, run_pipeline.ps1, learn_from_reviews.ps1, clean_images.ps1
├── notebooks/LR_verify_colab.ipynb   same pipeline on a free Colab GPU, data in Google Drive
├── tests/                        unit tests (pytest)
├── data/knowledge/               transporter_memory.json + learned.yaml  = the trained state (git tracked)
├── data/feedback/                labels_master.csv + learned_workbooks.txt (git tracked);
│                                 reviewed *.xlsx workbooks (NOT tracked, they live in Drive)
└── data/{raw,images,cache,output,models}   git-ignored artefacts
```

Nothing secret is in the repository: there is no `.env`, no API key and no service-account
file (see `.gitignore`); the pipeline never calls an external AI API.

## Where is "the model"?

There is no weight file being trained. The system is three parts:

| part | what it is | where | learns? |
|------|-----------|-------|---------|
| OCR | EasyOCR, pre-trained weights (~330 MB) | `data/models/` (downloaded on first run) | no, frozen |
| matcher | normalisation + fuzzy scoring rules | `src/lr_verify/match/` | no, code |
| **learned state** | transporter memory (aliases, GST numbers, phone numbers, confirmed wrong pairs) and the tuned MATCH / REVIEW thresholds | `data/knowledge/transporter_memory.json`, `data/knowledge/learned.yaml`, plus the label history in `data/feedback/labels_master.csv` | **yes, from every reviewed workbook** |

`lr-verify learn` reads reviewed workbooks and updates the learned state; the pipeline
consults it before the fuzzy score (`pipeline._apply_memory`). The learned state is small
text, so it is committed to git as a backup and, when a data root is configured (below),
shared through Google Drive between the laptop and Colab.

## Setup (Windows, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.\.venv\Scripts\lr-verify.exe --help
```

Everything runs on this machine: no cloud API and no BigQuery credentials are used.
The only input is a CSV exported from the BigQuery console:

1. paste `sql/lr_transporter_merged_console.sql` into the console (change `INTERVAL 1 DAY` for more days) and run it;
2. **Save results -> CSV (local file)**;
3. drop the file into `data
aw\incoming\`.

(`sql/lr_transporter_merged.sql` is the same query in parameterised form, kept for a future
service-account setup; `.env` is only needed if that day ever comes.)

## Usage

```powershell
$env:PYTHONUTF8 = "1"
# daily: verify a stratified sample of the newest CSV in data
aw\incoming (150 rows, cap 500)
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Sample 0        # every row
lr-verify run --input data
aw\sample_batch_2026-10-09.csv                          # a specific file

# after the team has filled "Human Verdict" and saved the workbook into dataeedback
powershell -ExecutionPolicy Bypass -File scripts\learn_from_reviews.ps1

# debug one image / score two strings
lr-verify ocr data\images\<file>.jpg --state MP --system "OM TRANSPORT JBL-101756"
lr-verify match --system "SHRI MAHAVEER ROAD LINES-5341" --ocr "Mahavir Roadlines"
```

Reports land in `data/output/lr_verification_<timestamp>.csv|.xlsx` with one row per
package: identifiers, dates, system name, name read from the LR, score, verdict, the OCR
line that matched best, and the candidate list. Set `output.split_by: fc` (or `state`) in
`config/settings.yaml` to additionally get one workbook per FC under `data/output/fc/<FC>/`.

## Disk space: photos are not kept

An LR photo is only needed until it has been read. Its OCR result is cached as a small
JSON file (`data/cache/easyocr/<id>.json`, ~10 KB) and that cache is what re-runs, the
matcher and the learning loop use. So, with `storage.keep_images: false` (the default),
every photo is **deleted right after OCR**; a batch of 500 images never occupies more than
its transient download. Leftovers from older or aborted runs are removed with

```powershell
powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1            # photos that have a cache entry
powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1 -All       # every photo
powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1 -OutputsOlderThan 30
```

(VS Code task "LR: 3. clean up downloaded photos"). If an image is ever needed again
(`--no-cache`, `lr-verify ocr`), the downloader fetches it again from the agroex server.

## Data root: local folder or Google Drive

Everything under `data/` can live somewhere else, for example in a Google Drive folder
that the laptop (via Google Drive for desktop) and Colab both see:

```
LR_verify/                 <- data root
├── raw/incoming/          drop BigQuery CSV exports here
├── raw/processed/         CSVs are moved here after a successful run
├── output/                review workbooks  (optionally output/fc/<FC>/ or output/state/<state>/)
├── feedback/              reviewed workbooks + labels_master.csv + learned_workbooks.txt
├── knowledge/             transporter_memory.json + learned.yaml   (the trained state)
├── cache/easyocr/         OCR results per image
└── models/                EasyOCR weights
```

Pick the root with any of: `paths.data_root` in `config/settings.yaml`, the environment
variable `LR_DATA_ROOT`, or the `-DataRoot` switch of the PowerShell scripts.
`LR_PATH_<KEY>` overrides a single entry (e.g. `LR_PATH_IMAGES_DIR` keeps the disposable
photos on fast local disk while the rest sits in Drive). Logs always stay next to the code.

## Running on Google Colab (free GPU)

`notebooks/LR_verify_colab.ipynb` runs the identical pipeline with EasyOCR on the Colab
GPU: 1-3 s per image instead of 30-60 s, so a 500-row batch is read in minutes (downloads
from the agroex server remain the slow part, ~5-8 images/min). Data goes to the Drive
layout above; the notebook seeds `knowledge/` and `feedback/` from the repository on the
first run, learns from new reviewed workbooks, verifies the newest CSV and writes the
workbook into Drive. Honest expectations:

* the GPU speeds up **reading**; the model **improves only from reviewed workbooks**.
  Faster reading just lets the team review more rows per day.
* Colab free sessions are not a scheduler: a run must be started by hand, the tab must
  stay open, and GPU time is capped per day. Scheduled runs need Colab Pro or another host.
* Colab needs a GitHub token (repository is private) stored in Colab **Secrets** as
  `GITHUB_TOKEN`, never in the notebook.

Open it with *File -> Open notebook -> GitHub* in Colab, pointing at this repository.

### Second reader: Qwen2.5-VL on the Colab GPU

EasyOCR reads every photo. The photos it cannot settle (`REVIEW`, `MISMATCH`, `NO_TEXT`)
are read a second time by **Qwen2.5-VL-3B-Instruct**, an open-weights vision-language model
running on the Colab T4, so no data leaves the Google account (`ocr.second_pass` in
`config/settings.yaml`, switch `USE_QWEN` in the notebook).

* Qwen is **not told which transporter the system expects**; it reports what is printed.
  A `MATCH` from Qwen is therefore independent evidence and wins. Qwen's `MISMATCH` only
  overrules an EasyOCR `REVIEW` when Qwen is at least 85% sure of the name it read; an
  EasyOCR `MISMATCH` that Qwen finds partly similar goes up to `REVIEW`. In every other
  case EasyOCR's verdict stays.
* Qwen's reading is in the report column **Second Reader (Qwen)**, e.g.
  `qwen_vl read 'MEENA ENTERPRISES' -> MATCH 100 (used; first read REVIEW 66)`.
* The model is downloaded **once** into `MyDrive/LR_verify/models/Qwen2.5-VL-3B-Instruct`
  (plain files: Drive cannot hold the symlinks of the Hugging Face cache) and later
  sessions load it from there (`LR_QWEN_MODEL`). The Python packages are reinstalled in
  every Colab session because Colab starts from a clean machine each time.
* On the laptop the second pass is skipped (`only_with_gpu: true`): without a GPU the
  model needs minutes per image.

Measured on Colab (T4), 2026-10-12:

| step | time |
|------|------|
| `pip install` of the Qwen packages (every session) | ~20 s |
| first download of the 3B model into Drive (once) | 61 s, 7.1 GB |
| loading the model from Drive onto the GPU (every session) | 32 s |
| Qwen read per unclear photo | ~7.4 s |

First production run with both readers (2026-10-12, 428 rows, `job_D-joS5uT0OdaXZq7vlI-_7Nku9qU.csv`):

| result | rows |
|--------|------|
| Matched | 321 (75%) |
| Need Human Review | 38 + 2 not an LR |
| Not Matched | 67 |
| B2B rows matched | 126 of 176 |

Qwen re-read 115 unclear photos. It turned 10 of them into a match (8 from review, 2 from
not matched), moved 20 from review to not matched and 1 from not matched to review, and
left 61 as EasyOCR read them. Three of the review-to-not-matched moves were wrong: Qwen had
named the consignor (AgroStar / ULink Agritech) as the transporter; such a reading can no
longer overrule a review. On 23 photos Qwen answered only `!!!!` (a known fp16 overflow of
Qwen2.5-VL on the T4); those keep the EasyOCR verdict. Fixing that (e.g. bfloat16 / float32
for the vision tower, or a smaller retry image) is the next step for the second reader.

## Engines

| engine    | cost | strengths | limits |
|-----------|------|-----------|--------|
| `easyocr` | free, CPU (~5–15 s/image) | printed English, Hindi/Marathi, Telugu, Kannada, Tamil letterheads | no Gujarati model, weak on handwriting and heavily skewed photos |
| `qwen_vl` | free, Colab GPU (~7 s/image) | second reader for unclear photos; reads Gujarati, Hindi letterheads and layout | needs a GPU; 7.5 GB of weights |
| `claude`  | API call per image | all scripts, handwriting, clutter | **not used**: no external API is allowed on this data; kept behind a flag only |
| `cascade` | — | `easyocr` first, Claude for the rest | not used, same reason |

The engine is chosen with `--engine` or `ocr.engine` in `config/settings.yaml`. OCR
results are cached per image in `data/cache/<engine>/` so re-runs are instant; `--no-cache`
forces a re-read.

## How the matching works

1. **Clean the system name** – drop prefixes like `B2B-` and trailing codes
   (`Nitin Road Lines -43978` → `Nitin Road Lines`), the `Route 3` / `Route No 1` suffix,
   and the `B2B` marker with the branch written after it
   (`B2B-Hindustan Roadlines Route 3` → `Hindustan Roadlines`,
   `Shree Krishna Road Lines B2B loha mandi` → `Shree Krishna Road Lines`,
   `Ganesh Transport Loha Mandi B2B` → `Ganesh Transport`). Before this, such rows went to
   human review even when the photo clearly read the right name. Learned memory keys are
   migrated automatically (memory file `version: 2`).
2. **Normalise both sides** – transliterate Devanagari / Gujarati / Telugu / Kannada to
   Latin, fold spellings phonetically (`Shubham`=`Subham`, `Mahaveer`=`Mahavir`,
   `w`=`v`), drop digits and punctuation.
3. **Three views are scored** with RapidFuzz and combined (weights in settings):
   * *core* – identity words only (`transport`, `roadlines`, `pvt ltd`, `shree` … removed);
     token-set ratio so `Grandhi Transport` = `Transport Grandhi`;
   * *skeleton* – consonant skeleton, tolerant to transliteration vowels;
   * *full* – the whole normalised strings.
   Short names (`OM`, `NSR`) must appear as a whole token; acronyms are matched against initials.
4. The system name is compared with the extracted letterhead **and** with every OCR line
   (plus pairs of adjacent lines), so a letterhead split across two boxes still matches.
   Lines that belong to the consignor/consignee or to AgroStar's own invoice (which prints
   the system transporter name) are excluded, and a fragment must cover most of the system
   name's characters before it can score as a match.
5. Verdict: `MATCH ≥ 85`, `REVIEW ≥ 60`, otherwise `MISMATCH`. `NOT_AN_LR` (a photo of
   the tax invoice instead of the LR), `NO_TEXT`, `ERROR` and `NO_SYSTEM_NAME` cover the
   failure modes. Everything except `MATCH` is meant for a human to look at.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -q                       # unit tests (normalisation, matching, extraction)
.\.venv\Scripts\python.exe -m lr_verify.evaluate data\output\<report>.csv tests\fixtures\labels.csv
```

`tests/fixtures/labels.csv` holds hand-labelled ground truth (transporter printed on the LR
and the expected verdict) for the 32-row sample batch in `data/raw/sample_batch_2026-10-09.csv`.
Add rows to it whenever a human reviews a report; it is the regression set for the model.

Result of the local `easyocr` engine on that set (2026-10-09):

| metric | value |
|--------|-------|
| rows | 32 (10 states, 5 scripts, 6 sideways photos, 2 non-LR photos) |
| transporter name read correctly | 21 / 32 |
| verdict exactly as labelled | 26 / 32 |
| verdict acceptable (non-MATCH rows all routed to review) | 28 / 32 |
| false MATCH | 0 |
| missed MATCH (true match sent to REVIEW/MISMATCH) | 4: stylised font, Gujarati letterhead, two rotated photos |

The four misses are handled by the learning loop below: once a reviewer confirms a transporter,
its letterhead aliases, GST and phone numbers are remembered and recognised on the next LR.

## Daily workflow with human feedback (the learning loop)

```
   BigQuery console export (CSV) ──► data/raw/incoming ──► lr-verify run --daily-sample ──► data/output/<workbook>.xlsx
                                                            │  ops team fills "Human Verdict"
                                                            ▼
   data/knowledge/transporter_memory.json ◄── lr-verify learn ◄── data/feedback/<workbook>.xlsx
   data/knowledge/learned.yaml (thresholds)  data/feedback/labels_master.csv
```

1. **Run** a stratified daily sample (default 150 rows, hard cap 500, spread across FCs,
   private vehicles excluded): `scripts\run_pipeline.ps1 -Input data\raw\today.csv`.
2. **Review**: in the workbook's `Packages` sheet the team sets `Human Verdict`
   (dropdown: Match / Not Match / Not an LR / No name on LR / Private vehicle) and, when the
   model read the name wrongly, `Correct Transporter Name`. Rows left untouched with the
   model's "Matched" / "Not Matched" remark count as agreement; untouched "Need Human Review"
   rows are ignored. Save the file into `data/feedback/`.
3. **Learn**: `scripts\learn_from_reviews.ps1` (= `lr-verify learn`, which picks up every
   workbook in the feedback folder not yet listed in `learned_workbooks.txt`). This
   * appends the verdicts to `data/feedback/labels_master.csv` (the regression set);
   * updates the **transporter memory**: for every confirmed match it stores the letterhead
     names (aliases), GST numbers and phone numbers found outside the consignor/consignee
     boxes; for every confirmed non-match it stores the wrong pair as a negative;
   * re-tunes the MATCH / REVIEW thresholds precision-first into `data/knowledge/learned.yaml`
     once at least 50 scored labels exist (below that it only prints a suggestion).
4. **Next run** uses the memory before the fuzzy score: a GST/phone number seen on two or
   more confirmed LRs of a transporter settles the verdict either way; a number seen only
   once can lift a REVIEW to MATCH but never force a MISMATCH; a confirmed alias gives MATCH;
   a confirmed wrong pair gives MISMATCH. The reason is written to the `Learned From Reviews`
   column so reviewers can see why.

The memory and labels are plain files under `data/knowledge` and `data/feedback` and are
meant to be committed: they *are* the trained part of the model. (The reviewed `.xlsx`
workbooks themselves are not committed; they stay in the feedback folder / Drive.)

## Engine choice (decision 2026-10-10)

EasyOCR stays the production engine. A comparison of alternatives was started on Colab
(branch `engine-comparison`: Surya, PaddleOCR and a local Qwen2.5-VL engine, a labelled
172-row evaluation set in `experiments/engine_comparison/`, and a scoring script) and was
stopped on cost/time grounds before the other engines produced full results. What was
measured, with the transporter memory switched off:

| engine | name read correctly | verdict acceptable | false MATCH | status |
|--------|--------------------|--------------------|-------------|--------|
| EasyOCR (GPU) | 51% (88 of 172 rows with a known name) | 90% | 0 | complete |
| Surya 0.14 | - | - | - | library API changed twice between releases; fixed, not re-run |
| PaddleOCR 3.x | - | - | - | needs PP-OCRv3 Indic packs and oneDNN off; fixed, not re-run |
| Qwen2.5-VL 7B (4-bit, T4) | - | - | - | reads letterheads well but 20-30 s per image; stopped |

With the memory on, the same EasyOCR pipeline reached 0 false MATCH on the 32-row labelled
sample (see above). The branch is kept as the starting point if the question comes back.

**Update 2026-10-12:** Qwen2.5-VL comes back, but only as the *second* reader of the photos
EasyOCR cannot settle, using the 3B model in fp16 (about 7 s per photo on the T4 instead of
20-30 s for the 7B model in 4-bit), and without the expected name in the prompt. EasyOCR
stays the first reader for every photo.

## Roadmap for real training

Once a few thousand reviewed rows exist, the `Correct Transporter Name` labels together
with the cached OCR boxes are enough to fine-tune EasyOCR's recogniser on AgroStar's
letterhead fonts and scripts (Gujarati included). That is the step where a GPU is needed
for training itself; it is not built yet.

## Known behaviours worth reviewing in the report

* The same LR photo is attached to every package in a manifest; it is downloaded and
  read once, and each package row gets its own verdict.
* When the tracking table has no transporter but the ops team typed one into the LR number
  field, that text is used and flagged in `transport_name_source = lr_number`.
* A `MISMATCH` is not always an entry error: a transporter may issue the LR of a partner
  company (e.g. *Siddhivinayak Transport* LR for a *Shree Samartha Logistics* booking).
  These rows are exactly what the report is meant to surface.
