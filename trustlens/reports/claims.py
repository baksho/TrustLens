"""Traceable numbers: every figure printed in a report is registered as a
claim (ledger key, field, format, rendered text). ``verify_claims`` re-reads
the ledger, re-renders each claim and checks it appears verbatim in the report.
"""

from __future__ import annotations

from pathlib import Path

from trustlens.utils.checkpointing import atomic_write_json, read_json


def _render(value, fmt: str) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return fmt.format(value)
    return str(value)


class Claims:
    def __init__(self, ledger):
        self.ledger = ledger
        self.items: list[dict] = []

    def _lookup(self, key: str, field: str | None):
        v = self.ledger.get(key)
        if field is not None:
            v = v.get(field) if isinstance(v, dict) else None
        return v

    def val(self, key: str, field: str | None = None, fmt: str = "{:.3f}") -> str:
        text = _render(self._lookup(key, field), fmt)
        self.items.append({"key": key, "field": field, "fmt": fmt, "text": text})
        return text

    def agg(self, rest: str, fmt: str = "{:.3f}") -> str:
        """'mean ± sd' for agg/<rest>."""
        m = self.val(f"agg/{rest}", "mean", fmt)
        sd = self.val(f"agg/{rest}", "sd", fmt)
        return m if sd == "n/a" else f"{m} ± {sd}"

    def raw(self, rest: str):
        return self._lookup(rest, None)

    def save(self, path: str | Path) -> None:
        atomic_write_json(self.items, path)


def verify_claims(report_path: str | Path, claims_path: str | Path, ledger) -> dict:
    text = Path(report_path).read_text(encoding="utf-8")
    items = read_json(claims_path, default=[])
    bad = []
    for c in items:
        v = ledger.get(c["key"])
        if c["field"] is not None:
            v = v.get(c["field"]) if isinstance(v, dict) else None
        rendered = _render(v, c["fmt"])
        if rendered != c["text"] or (rendered != "n/a" and rendered not in text):
            bad.append({**c, "ledger_now": rendered})
    return {"n_claims": len(items), "n_failed": len(bad), "failed": bad[:20], "pass": not bad}
