"""v2 checks: what the LR photo says vs what the system says, one plain verdict per LR.

Reading the photo is the main job; this module is the cross-check that ops act on:

    LR No check  : match | match (last digits) | one digit off | different | missing in system | not read
    Amount check : match | match (LR covers N manifests) | freight matches, LR adds charges |
                   LR higher / LR lower (+ difference in Rs) | not read | no system amount
                   The photo amount is compared with the LR amount the team entered at upload
                   (delivery_shippingmanifest.lorry_amount = CSV system_lr_amount). Only when none
                   was entered: with the freight (which includes the Rs 10/20/30 per-box extra) / CN.
    Action       : Re-upload photo > Check LR number > Check amount > Fill LR number > Review > OK

One LR often covers several manifests (2026-10 data: 11% of manifests share a photo, 16% share
an LR number). Manifests are grouped when they share the photo, or have the same FC + transporter
+ LR number (system or read from the photo) within `fields.match.window_days`; the LR amount is
then compared with the group's LR amount (or freight / CN) total. Group totals come from the whole CSV, so a
sampled run still sees the manifests that were not read.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .parse import lr_digits

ACTIONS = ["Re-upload photo", "Check LR number", "Check amount", "Check transporter", "Fill LR number",
           "Review", "OK"]
REVIEW_COLUMNS = ["Verdict", "Correct LR No", "Correct Amount", "Correct Transporter", "Reviewer Note"]

SOURCE_LR = "LR amount (system)"
SOURCE_FREIGHT = "freight (no LR amount in system)"
SOURCE_CN = "CN (no LR amount in system)"


def amount_mismatch(verdict: str, diff: float | None, ref: float | None,
                    small_pct: float = 10.0, small_rs: float = 50.0) -> bool | None:
    """True = the system amount does not agree with the LR (beyond the Rs 50 / 10% band) or no amount
    is in the system; None = not checked (amount not readable on the photo)."""
    if verdict in ("not read", "doubtful reading"):
        return None                                            # the model's problem, not the ground team's
    if verdict == "no system amount":
        return True
    if verdict.startswith(("LR higher", "LR lower")):
        if diff is None:
            return True
        return not bool(abs(diff) <= small_rs or (ref and abs(diff) / ref * 100 <= small_pct))
    return False                                               # match / covers N / adds charges / other line


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


def _transport_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _digits_key(value: Any) -> str:
    d = lr_digits(value) if value is not None and not (isinstance(value, float) and pd.isna(value)) else ""
    return d if len(d) >= 3 else ""                            # '7' or '12' would group strangers


class _Union:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def assign_groups(full: pd.DataFrame, read_lr: dict | None = None, window_days: int = 3) -> pd.Series:
    """Group id (smallest manifest_id of the group) for every manifest of `full`.

    `read_lr` = {manifest_id: LR number read from the photo}, for the manifests that were read.
    """
    read_lr = read_lr or {}
    ids = list(full["manifest_id"])
    uf = _Union(ids)
    path = full["lr_image_path"] if "lr_image_path" in full.columns else pd.Series(None, index=full.index)
    first_with_path: dict[str, Any] = {}
    for mid, p in zip(ids, path):
        if isinstance(p, str) and p.strip():
            if p in first_with_path:
                uf.join(first_with_path[p], mid)
            else:
                first_with_path[p] = mid

    dates = pd.to_datetime(full.get("dispatch_on"), errors="coerce") if "dispatch_on" in full.columns \
        else pd.Series(pd.NaT, index=full.index)
    buckets: dict[tuple, list] = {}
    for (_, r), day in zip(full.iterrows(), dates):
        mid = r["manifest_id"]
        base = (str(r.get("fc") or ""), _transport_key(r.get("transport_name")))
        for d in {_digits_key(r.get("lr_number")), _digits_key(read_lr.get(mid))} - {""}:
            buckets.setdefault(base + (d,), []).append((day, mid))
    for rows in buckets.values():
        rows.sort(key=lambda t: (pd.isna(t[0]), t[0] if not pd.isna(t[0]) else pd.Timestamp(0)))
        for (d1, m1), (d2, m2) in zip(rows, rows[1:]):
            same_day_unknown = pd.isna(d1) and pd.isna(d2)
            if same_day_unknown or (not pd.isna(d1) and not pd.isna(d2) and (d2 - d1).days <= window_days):
                uf.join(m1, m2)
    return pd.Series([uf.find(m) for m in ids], index=full.index, name="lr_group")


def group_totals(full: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Per manifest: manifests in its LR group and the group's LR amount / freight / CN totals."""
    g = full.assign(lr_group=groups.values)
    for col in ("system_lr_amount", "freight_amount", "cn_amount"):     # older CSVs lack the LR amount
        g[col] = pd.to_numeric(g[col], errors="coerce") if col in g.columns else float("nan")
    agg = g.groupby("lr_group").agg(
        group_manifests=("manifest_id", "count"),
        group_lr_amount=("system_lr_amount", lambda s: s.where(s > 0).sum(min_count=1)),
        group_freight=("freight_amount", lambda s: s.sum(min_count=1)),
        group_cn=("cn_amount", lambda s: s.sum(min_count=1)),
        group_manifest_ids=("manifest_id", lambda s: ", ".join(str(x) for x in sorted(s))))
    return g[["manifest_id", "lr_group"]].merge(agg, left_on="lr_group", right_index=True, how="left")


def lr_check(score: Any) -> str:
    return {"exact": "match", "digits": "match", "short": "match (last digits)", "short_close": "one digit off",
            "close": "one digit off", "wrong": "different",
            "not_read": "not read", "no_system": "missing in system"}.get(score, "not read")


def _pos(value: Any) -> float | None:
    f = _num(value)
    return f if f and f > 0 else None


def system_amounts(freight: Any, cn: Any, n: int, group_freight: Any, group_cn: Any,
                   system_lr: Any = None, group_lr: Any = None) -> tuple[list, list, str]:
    """(single amounts, group amounts, source) the photo amount is compared with: the LR amount the
    team entered when there is one, else freight / CN."""
    if _pos(system_lr) or (n > 1 and _pos(group_lr)):
        return ([x for x in (_pos(system_lr),) if x],
                [x for x in (_pos(group_lr),) if x] if n > 1 else [], SOURCE_LR)
    single = [x for x in (_pos(freight), _pos(cn)) if x]
    group = [x for x in (_pos(group_freight), _pos(group_cn)) if x] if n > 1 else []
    return single, group, SOURCE_FREIGHT if (_pos(freight) or (n > 1 and _pos(group_freight))) else SOURCE_CN


def amount_check(lr_amount: Any, lr_freight: Any, freight: Any, cn: Any, n: int,
                 group_freight: Any, group_cn: Any, tolerance: float = 1.0,
                 lr_other: Any = None, lr_number: Any = None,
                 doubtful_ratio: float = 20.0, system_lr: Any = None,
                 group_lr: Any = None) -> tuple[str, float | None]:
    """(verdict, LR amount minus the system amount it is compared with).

    `system_lr` / `group_lr` = the LR amount the team entered (manifest / LR group). When entered, the
    photo is compared with that only; freight / CN only when no LR amount is in the system (freight
    carries the per-box extra, so it is above the entered LR amount on ~15% of LRs).

    'doubtful reading' = the photo amount is far too large/small to be this LR's freight: paise read
    as rupees (24570 for 245.70), the tax-invoice total, a phone/LR number. Those go to Review, not
    to ops as an amount difference (2026-10-28 run: 16 of 50 'Check amount' rows were such reads).
    """
    amt, fr_lr, oth_lr = _num(lr_amount), _num(lr_freight), _num(lr_other)
    single, group, _ = system_amounts(freight, cn, n, group_freight, group_cn, system_lr, group_lr)
    if not amt or (lr_digits(lr_number) and lr_digits(str(int(amt))) == lr_digits(lr_number)):
        return "not read", None                                # 0, or the LR number taken as the amount
    if not single and not group:
        return "no system amount", None
    near = lambda a, b: a is not None and abs(a - b) <= max(tolerance, b * 0.005)  # noqa: E731
    if any(near(amt, s) for s in single):
        return "match", 0.0
    if any(near(amt, s) for s in group):
        return f"match (LR covers {n} manifests)", 0.0
    for s in single + group:
        if near(fr_lr, s):
            return "freight matches, LR adds charges", round(amt - s, 2)
        if near(oth_lr, s):
            return "system amount is on the LR (another line)", round(amt - s, 2)
    ref = (group or single)[0]                                 # LR amount, else freight, else CN
    diff = round(amt - ref, 2)
    if any(near(amt / k, s) for k in (10, 100, 1000) for s in single + group) \
            or amt / ref >= doubtful_ratio or amt / ref <= 1 / doubtful_ratio:
        return "doubtful reading", diff
    times = round(amt / ref)
    if diff > 0 and 2 <= times <= 6 and near(amt, ref * times):
        return f"LR higher ({times}x system - other manifests on this LR?)", diff
    return ("LR higher" if diff > 0 else "LR lower"), diff


def action(photo: str, lr: str, amount: str, diff: float | None, ref: float | None,
           flags: list[str], small_pct: float = 10.0, small_rs: float = 50.0, name: str = "match") -> str:
    if photo != "ok":
        return "Re-upload photo"
    if lr == "different":
        return "Check LR number"
    differs = amount.startswith(("LR higher", "LR lower"))
    if differs and diff is not None:
        small = abs(diff) <= small_rs or (ref and abs(diff) / ref * 100 <= small_pct)
        if not small:
            return "Check amount"
    if name in ("different", "no system name"):
        return "Check transporter"
    if lr == "missing in system":
        return "Fill LR number"
    if lr in ("one digit off", "not read") or differs or "disagree" in flags or name == "close" \
            or amount in ("not read", "doubtful reading", "system amount is on the LR (another line)"):
        return "Review"
    return "OK"


def photo_check(row: pd.Series) -> str:
    if isinstance(row.get("download_error"), str) and row.get("download_error"):
        return "photo missing"
    if str(row.get("Final | Is LR")) == "False":               # bool or numpy bool, not None
        return "not an LR"
    if pd.isna(row.get("Final | LR No")) and pd.isna(row.get("Final | LR Amount")):
        return "unreadable"
    return "ok"


def accept_flag(accepted: str, lr: str, amount: str, diff: float | None, name: str) -> tuple:
    """A reviewer said 'Flag not needed' for this Action earlier: that part counts as fine."""
    if accepted in ("Check LR number", "Fill LR number", "Review") and lr in ("different", "one digit off",
                                                                             "missing in system"):
        lr = "match"
    if accepted in ("Check amount", "Review") and (amount.startswith(("LR higher", "LR lower")) or amount in (
            "doubtful reading", "system amount is on the LR (another line)")):
        amount, diff = "match (accepted by reviewer)", 0.0
    if accepted in ("Check transporter", "Review") and name in ("different", "close", "no system name"):
        name = "match"
    return lr, amount, diff, name


def build_checks(report: pd.DataFrame, full: pd.DataFrame, settings=None, names=None,
                 reviews=None) -> pd.DataFrame:
    """The ops sheet: one row per manifest read, photo values next to system values + Action.

    `names` = a NameChecker (built from settings when None); `reviews` = fields.review.ReviewKnowledge."""
    get = (lambda k, d: settings.get(k, d)) if settings is not None else (lambda k, d: d)  # noqa: E731
    if names is None:
        from .name_check import NameChecker
        names = NameChecker(settings, reviews=reviews)
    tol = float(get("fields.match.amount_tolerance_rs", 1.0))
    window = int(get("fields.match.window_days", 3))
    small_pct = float(get("fields.match.small_difference_pct", 10.0))
    small_rs = float(get("fields.match.small_difference_rs", 50.0))

    read_lr = dict(zip(report["manifest_id"], report["Final | LR No"]))
    full = full.copy()
    if "lr_image_path" not in full.columns:
        full["lr_image_path"] = None
    for col in ("system_lr_amount", "freight_amount", "cn_amount"):
        full[col] = pd.to_numeric(full[col], errors="coerce") if col in full.columns else float("nan")
    groups = group_totals(full, assign_groups(full, read_lr, window)).set_index("manifest_id")

    rows = []
    for _, r in report.iterrows():
        g = groups.loc[r["manifest_id"]] if r["manifest_id"] in groups.index else None
        n = int(g["group_manifests"]) if g is not None else 1
        photo = photo_check(r)
        lr = lr_check(r.get("Final | LR check"))
        gv = lambda k: g[k] if g is not None else None          # noqa: E731
        sys_lr = r.get("system_lr_amount")
        amt, diff = amount_check(r.get("Final | LR Amount"), r.get("Final | Freight"), r.get("freight_amount"),
                                 r.get("cn_amount"), n, gv("group_freight"), gv("group_cn"), tol,
                                 lr_other=r.get("Final | Other charges"), lr_number=r.get("Final | LR No"),
                                 doubtful_ratio=float(get("fields.match.doubtful_ratio", 20.0)),
                                 system_lr=sys_lr, group_lr=gv("group_lr_amount"))
        single, group, source = system_amounts(r.get("freight_amount"), r.get("cn_amount"), n, gv("group_freight"),
                                               gv("group_cn"), sys_lr, gv("group_lr_amount"))
        ref = (group or single or [None])[0]
        flags = [str(r.get("Final | LR No confidence")), str(r.get("Final | Amount confidence"))]
        name, name_score, photo_name = names.check(r.get("Final | Transporter"), r.get("transport_name"))
        accepted = reviews.accepted(r["manifest_id"]) if reviews is not None else None
        act = action(photo, lr, amt, diff, ref, flags, small_pct, small_rs, name)
        accepted = accepted if accepted == act else None       # only the same flag as reviewed
        if accepted:
            lr, amt, diff, name = accept_flag(accepted, lr, amt, diff, name)
            flags = []
            act = action(photo, lr, amt, diff, ref, flags, small_pct, small_rs, name)
        rows.append({
            "manifest_id": r["manifest_id"], "fc": r.get("fc"), "state": r.get("state"),
            "lr_group": g["lr_group"] if g is not None else r["manifest_id"],
            "transport_name": r.get("transport_name"), "dispatch_on": r.get("dispatch_on"),
            "Action": act, "Accepted by reviewer": bool(accepted),
            "Photo check": photo,
            "Photo Transporter": photo_name or r.get("Final | Transporter"),
            "Transporter check": name, "Name score": name_score,
            "Amount mismatch": amount_mismatch(amt, diff, ref, small_pct, small_rs) if photo == "ok" else None,
            "System LR No": r.get("lr_number"), "Photo LR No": r.get("Final | LR No"), "LR No check": lr,
            "Photo LR Date": r.get("Final | LR Date"), "Photo Boxes": r.get("Final | Boxes"),
            "System packages": r.get("package_count"),
            "Photo Freight": r.get("Final | Freight"), "Photo Other charges": r.get("Final | Other charges"),
            "Photo LR Amount": r.get("Final | LR Amount"),
            "System LR Amount": _pos(sys_lr), "System Freight": r.get("freight_amount"),
            "System CN": r.get("cn_amount"),
            "Amount compared with": source, "System amount used": ref,
            "Manifests on this LR": n,
            "Group LR Amount": g["group_lr_amount"] if g is not None and n > 1 else None,
            "Group Freight": g["group_freight"] if g is not None and n > 1 else None,
            "Group CN": g["group_cn"] if g is not None and n > 1 else None,
            "Group manifests": g["group_manifest_ids"] if g is not None and n > 1 else None,
            "Amount check": amt, "Difference (Rs)": diff,
            "LR No confidence": r.get("Final | LR No confidence"),
            "Amount confidence": r.get("Final | Amount confidence"),
            "lr_image_link": r.get("lr_image_link"),
            **{c: None for c in REVIEW_COLUMNS},
        })
    out = pd.DataFrame(rows)
    order = {a: i for i, a in enumerate(ACTIONS)}
    return out.sort_values(["Action", "fc"], key=lambda s: s.map(order) if s.name == "Action" else s,
                           kind="stable").reset_index(drop=True)


def action_summary(checks: pd.DataFrame) -> pd.DataFrame:
    """FC x Action counts (plus totals) for the first sheet."""
    if checks.empty:
        return pd.DataFrame()
    t = pd.crosstab(checks["fc"], checks["Action"]).reindex(columns=ACTIONS, fill_value=0)
    t["LRs"] = t.sum(axis=1)
    t["OK %"] = (t["OK"] / t["LRs"] * 100).round(1)
    total = t.sum(numeric_only=True)
    total["OK %"] = round(total["OK"] / total["LRs"] * 100, 1) if total["LRs"] else 0
    t.loc["All FCs"] = total
    return t.reset_index().rename(columns={"index": "fc"})
