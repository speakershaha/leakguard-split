"""Offline audit rendering. No scripts, fonts, telemetry or external resources."""

import json
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

EXIT_CODES = {"PASS": 0, "WARN": 2, "FAIL": 1}


@dataclass(frozen=True)
class Check:
    name: str
    status: str = "SKIP"
    detail: str = "No metadata supplied"
    metrics: dict = field(default_factory=dict)

    @property
    def evidence(self):
        rows = self.metrics.get("examples", [])
        if not rows:
            return ""
        if self.name == "Duplicates":
            return "Train → validation: " + ", ".join(f"{i} → {j}" for i, j in rows)
        return "Row IDs: " + ", ".join(map(str, rows))


@dataclass(frozen=True)
class AuditReport:
    """Summary and per-check evidence. exit_code is suitable for SystemExit."""

    n_train: int
    n_val: int
    checks: tuple[Check, ...]

    @property
    def exit_code(self):
        return EXIT_CODES[self.status]

    @property
    def status(self):
        statuses = {c.status for c in self.checks}
        if "FAIL" in statuses:
            return "FAIL"
        return "WARN" if "WARN" in statuses else "PASS"

    def to_dict(self):
        return {
            "schema_version": 2,
            "status": self.status,
            "exit_code": self.exit_code,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "checks": [asdict(c) for c in self.checks],
        }

    @property
    def _caption(self):
        ran = sum(c.status != "SKIP" for c in self.checks)
        return (
            f"{self.n_train:,} train · {self.n_val:,} validation · "
            f"{ran} of {len(self.checks)} checks run · exit {self.exit_code}"
        )

    def markdown(self):
        lines = [
            f"# Split audit · {self.status}",
            "",
            self._caption,
            "",
            "| Check | Result | Findings |",
            "|:---|:---|:---|",
        ]
        for c in self.checks:
            detail = " · ".join(filter(None, (c.detail, c.evidence)))
            lines.append(f"| {c.name} | **{c.status}** | {detail} |")
        return "\n".join([*lines, "", _NOTE, ""])

    def html(self):
        rows = "".join(
            f'<tr><th scope="row">{escape(c.name)}</th>'
            f'<td><b class="{c.status}">{c.status}</b></td>'
            f"<td>{escape(c.detail)}<small>{escape(c.evidence)}</small></td></tr>"
            for c in self.checks
        )
        return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Split audit · {self.status}</title><style>{_CSS}</style>
<main><header>LEAKGUARD / SPLIT</header>
<h1>Split audit <b class="{self.status}">{self.status}</b></h1>
<p>{self._caption}</p>
<div><table><thead><tr><th>Check</th><th>Result</th><th>Findings</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<footer>{_NOTE}</footer></main></html>
"""

    def write(self, output_dir):
        """Write or replace the three UTF-8 reports in output_dir."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        for suffix, data in (
            ("json", payload + "\n"),
            ("md", self.markdown()),
            ("html", self.html()),
        ):
            (output / f"audit.{suffix}").write_text(data, encoding="utf-8", newline="\n")


_NOTE = (
    "PASS covers only checks run. SKIP means untested. "
    "Inspect approximate matches before excluding data. Row IDs are zero-based."
)
_CSS = """
body{background:#f4f7f9;color:#152e42;font:16px/1.55 system-ui,sans-serif;margin:0}
main{margin:5vh auto;max-width:860px;padding:4vw}header{letter-spacing:.18em;font-weight:700}
h1{font-size:2.3rem;margin:.5em 0 0}p,footer,small{color:#475e71}small{display:block}
div{overflow:auto}table{width:100%;border-collapse:collapse;background:white;text-align:left}
th,td{padding:1rem;border-bottom:1px solid #dfe7ef}thead{background:#15354a;color:white}
b{border-radius:4px;font:700 .85rem/1.6 system-ui;padding:.25em .6em;vertical-align:middle}
.FAIL{background:#ffe3dd;color:#9e291c}.PASS{background:#cff4e6;color:#115844}
.WARN{background:#fff0bf;color:#754000}.SKIP{background:#e5ebf0;color:#485c6f}
footer{font-size:.88rem;padding:1rem 0}
"""
