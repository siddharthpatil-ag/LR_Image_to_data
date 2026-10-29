"""Vision-language model that reads the LR fields (number, date, boxes, amounts).

One class for every Qwen VL generation (Qwen2.5-VL, Qwen3-VL): transformers loads them
all through AutoModelForImageTextToText, so the bake-off only swaps a model name.
Runs on the Colab T4 (16 GB, no bfloat16):
    nf4  = 4-bit weights, fp16 compute  -> the 8B model fits in ~6 GB
    fp16 = plain half precision         -> 3B / 4B models
The weights are read from <models_dir>/<repo name> when the notebook has put them in
Drive (marker file .complete), otherwise downloaded from Hugging Face.

The model is NOT given the system LR number or amount: it must report what is written,
otherwise it would "find" the expected value.

pip install "transformers>=4.57" accelerate bitsandbytes
"""
from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path
from typing import Any

from ..config import Settings
from ..vision.preprocess import load_image, rotate
from .parse import is_degenerate, parse_json_answer

log = logging.getLogger(__name__)

# bump when PROMPT changes: cached answers of an older prompt are read again
PROMPT_VERSION = 4

PROMPT = """This photo should be an Indian Lorry Receipt (LR / bilty / GR / GC note / consignment note) issued by a road transporter. Most numbers on it are handwritten.
Read ONLY the transporter's receipt. The photo often also shows other papers - a ULink / AgroStar tax invoice, an e-way bill, a keyboard, other slips: ignore them completely. Never take the invoice grand total, the declared / goods / invoice value, the weight, a phone number or a circled side note as an amount.
Amounts come ONLY from the freight / किराया / भाड़ा / hamali / total column or boxes. A number written in the goods description (माल का विवरण / said to contain) or weight column is NOT an amount, even if it looks like one. If the freight and total boxes are empty, use null.
A code like "UIMHP2-27-7743" (UI + letters + digits) is an AgroStar order / invoice code, never the lr_number. A chat or screen screenshot is not a lorry receipt.
Return ONE JSON object with exactly these keys:
{
  "is_lorry_receipt": true|false,        // false for a tax invoice, e-way bill or any other document
  "lr_number": string|null,              // the receipt's own number: "LR No", "G.R. No", "C.N. No", "AWB No", "Docket No", "Bilty No", "बिल्टी नं", "क्रमांक"; often printed (red or black) at the top. NOT the invoice no, e-way bill, phone, GSTIN or vehicle number
  "lr_number_handwritten": true|false,
  "lr_date": string|null,                // the LR date as written, e.g. "12/10/26"
  "boxes": string|null,                  // number of packages / articles / nag / cartons
  "freight": string|null,                // the freight (भाड़ा / किराया) charge of this receipt as written
  "other_charges": string|null,          // hamali + GC/bilty charge + other charges added together, as written
  "total_amount": string|null,           // the final total / grand total as written (often the last, underlined figure of a small sum like 195 + 50 = 245/-)
  "amount_handwritten": true|false,
  "amount_in_words": string|null,
  "payment_type": "to_pay"|"paid"|"tbb"|null,
  "consignor": string|null,
  "consignee": string|null,
  "transporter_name": string|null,
  "confidence": number                   // 0..1, how sure you are of lr_number and total_amount
}
Copy numbers exactly as written (keep commas, "/-", "=00"). Use null when a field is missing or unreadable - never guess. JSON only, no markdown."""


class FieldReader:
    def __init__(self, settings: Settings, key: str):
        presets = settings.get("fields.models", {}) or {}
        preset = presets.get(key) or {"repo": key}
        self.key = key
        self.repo = preset["repo"]
        self.quant = preset.get("quant", "fp16")
        self.max_side = int(preset.get("max_image_side_px", settings.get("fields.max_image_side_px", 1600)))
        self.max_new_tokens = int(settings.get("fields.max_new_tokens", 400))
        self.retry_side = int(settings.get("fields.retry_image_side_px", 1024))
        self.attn = preset.get("attn_implementation") or settings.get("fields.attn_implementation")
        self.models_dir = settings.path("paths.models_dir")
        self._model = None
        self._processor = None
        self.load_seconds: float | None = None

    # ---- model ----------------------------------------------------------------
    def weights_path(self) -> tuple[str, bool]:
        """(where to load from, already quantised): the copy made by fields/store.py, else the
        published weights on disk, else the Hugging Face repo id (downloaded on the fly)."""
        from .store import stored_name

        root = Path(os.getenv("LR_MODELS_DIR") or self.models_dir)
        stored = root / stored_name(self.repo, self.quant)
        if self.quant == "nf4" and (stored / ".complete").exists():
            return str(stored), True
        local = root / self.repo.split("/")[-1]
        return (str(local) if (local / ".complete").exists() else self.repo), False

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path, prequantised = self.weights_path()
        kwargs: dict[str, Any] = {"device_map": "auto"}
        if torch.cuda.is_available():
            kwargs["dtype"] = torch.float16                      # T4: no bfloat16
            if self.quant == "nf4" and not prequantised:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16)
        else:
            if self.quant == "nf4":
                raise RuntimeError(f"{self.key} is stored 4 bit (nf4), which needs an NVIDIA GPU; "
                                   "on a CPU use --models qwen3-vl-4b --no-fallback")
            kwargs["dtype"] = torch.bfloat16                     # fp32 4B = 17 GB, too big for a 16 GB laptop
            kwargs["device_map"] = "cpu"                         # "auto" spills layers to disk: hours per photo
            log.warning("fields: no CUDA device - expect minutes per image")
        if self.attn:
            kwargs["attn_implementation"] = self.attn
        t0 = time.time()
        log.info("loading %s from %s (%s%s)", self.key, path, self.quant, ", saved 4 bit" if prequantised else "")
        self._model = AutoModelForImageTextToText.from_pretrained(path, **kwargs).eval()
        self._processor = AutoProcessor.from_pretrained(path)
        self.load_seconds = round(time.time() - t0, 1)
        log.info("%s ready in %.0f s", self.key, self.load_seconds)

    def close(self) -> None:
        """Free the GPU before the next model of the bake-off is loaded."""
        self._model = self._processor = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # ---- reading --------------------------------------------------------------
    def _ask(self, pil_image) -> str:
        import torch

        messages = [{"role": "user", "content": [{"type": "image", "image": pil_image},
                                                 {"type": "text", "text": PROMPT}]}]
        inputs = self._processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    def read(self, image_path: Path, rotation: int = 0) -> dict[str, Any]:
        """{'answer': model text, 'data': parsed dict | None, 'seconds', 'retried', 'error'}
        rotation: degrees that turn the photo upright (fields.orient)."""
        from PIL import Image

        self.load()
        t0 = time.time()
        result: dict[str, Any] = {"model": self.key, "repo": self.repo, "retried": False, "error": None,
                                  "rotation": rotation, "prompt_version": PROMPT_VERSION}
        try:
            img, _ = load_image(Path(image_path), self.max_side, enhance=False)
            img = rotate(img, rotation)
            answer = self._ask(Image.fromarray(img[:, :, ::-1]))
            if is_degenerate(answer):
                # fp16 overflow ('!!!!'): a smaller, contrast-enhanced image usually reads fine
                result["retried"] = True
                img, _ = load_image(Path(image_path), self.retry_side, enhance=True)
                img = rotate(img, rotation)
                answer = self._ask(Image.fromarray(img[:, :, ::-1]))
            result["answer"] = answer
            result["degenerate"] = is_degenerate(answer)
            result["data"] = None if result["degenerate"] else parse_json_answer(answer)
            if result["data"] is None and not result["degenerate"]:
                result["error"] = f"no JSON in answer: {answer[:120]!r}"
        except Exception as exc:  # noqa: BLE001
            result.update(answer=None, data=None, degenerate=False, error=f"{type(exc).__name__}: {exc}")
            if "out of memory" in str(exc).lower():
                self.close()                                     # reload on the next photo
        result["seconds"] = round(time.time() - t0, 1)
        return result
