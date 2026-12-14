"""Charts of the inspection results as SVG.

The same pictures in the parts overview (Charts sheet) and in the ZIP archive of a finished batch.

SVG is text: no plotting library is needed on the Raspberry Pi, it scales sharply, opens in every
browser, and prints. Colours follow the web UI (green OK, red NOK, orange unsure); the SVG carries
its own light and dark colour scheme.

* ``results_chart``  – OK / NOK / unsure / no part per part type (stacked bars, with NOK rate)
* ``defects_chart``  – how many parts had which defect type (bars, most frequent first)
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import Any

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'DejaVu Sans', sans-serif"
STYLE = """
<style>
  .qcc-bg { fill: #ffffff; } .qcc-txt { fill: #1d2024; } .qcc-muted { fill: #5f646d; }
  .qcc-grid { stroke: #e3e2dc; }
  .qcc-ok { fill: #1d8348; } .qcc-nok { fill: #c42d26; } .qcc-unsure { fill: #e07a10; }
  .qcc-none { fill: #a3a6ad; } .qcc-bar { fill: #3d5a80; }
  @media (prefers-color-scheme: dark) {
    .qcc-bg { fill: #1c1f23; } .qcc-txt { fill: #e9e8e3; } .qcc-muted { fill: #9a9ea6; }
    .qcc-grid { stroke: #2e3237; }
    .qcc-ok { fill: #45b973; } .qcc-nok { fill: #f0625a; } .qcc-unsure { fill: #f0a040; }
    .qcc-bar { fill: #7ea6d8; }
  }
</style>"""
SEGMENTS = (
    ("ok", "OK", "qcc-ok"),
    ("nok", "NOK", "qcc-nok"),
    ("unsure", "unsure", "qcc-unsure"),
    ("no_part", "no part", "qcc-none"),
)


def _svg(width: int, height: int, title: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" font-family="{FONT}" role="img" '
        f'aria-label="{escape(title)}">{STYLE}<rect class="qcc-bg" width="100%" height="100%" '
        'rx="6"/><text class="qcc-txt" x="16" y="26" font-size="15" '
        f'font-weight="650">{escape(title)}</text>' + "".join(body) + "</svg>"
    )


def _empty(width: int, title: str, text: str) -> str:
    return _svg(
        width,
        90,
        title,
        [f'<text class="qcc-muted" x="16" y="62" font-size="13">{escape(text)}</text>'],
    )


def _legend(x: float, y: float, items: list[tuple[str, str]]) -> list[str]:
    out = []
    for label, cls in items:
        out.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2"/>'
        )
        out.append(
            f'<text class="qcc-muted" x="{x + 14:.1f}" y="{y:.1f}" '
            f'font-size="11.5">{escape(label)}</text>'
        )
        x += 22 + 6.6 * len(label)
    return out


def results_chart(by_model: list[dict[str, Any]], width: int = 720) -> str:
    """OK / NOK / unsure / no part per part type as stacked horizontal bars."""
    title = "Results per part type"
    rows = [r for r in by_model if r.get("total")]
    if not rows:
        return _empty(width, title, "No inspected parts yet.")
    label_w, right_w, bar_h, gap, top = 170, 120, 22, 12, 62
    height = top + len(rows) * (bar_h + gap) + 12
    scale = (width - label_w - right_w - 16) / max(r["total"] for r in rows)
    body = _legend(16, 48, [(lbl, cls) for _, lbl, cls in SEGMENTS])
    for i, r in enumerate(rows):
        y = top + i * (bar_h + gap)
        name = str(r["model"])
        body.append(
            f'<text class="qcc-txt" x="16" y="{y + 16}" font-size="13">{escape(name[:24])}</text>'
        )
        x = float(label_w)
        for key, label, cls in SEGMENTS:
            n = int(r.get(key) or 0)
            if not n:
                continue
            w = n * scale
            body.append(
                f'<rect class="{cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}">'
                f"<title>{n} {label}</title></rect>"
            )
            if w > 22:
                body.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + 15.5}" font-size="12" fill="#fff" '
                    f'text-anchor="middle">{n}</text>'
                )
            x += w
        judged = int(r.get("ok") or 0) + int(r.get("nok") or 0) + int(r.get("unsure") or 0)
        rate = 100.0 * int(r.get("nok") or 0) / judged if judged else 0.0
        body.append(
            f'<text class="qcc-muted" x="{x + 8:.1f}" y="{y + 16}" font-size="12">'
            f"{r['total']} parts · {rate:.1f} % NOK</text>"
        )
    return _svg(width, height, title, body)


def defects_chart(defects: list[dict[str, Any]], width: int = 720, top_n: int = 12) -> str:
    """How many parts had which defect type (most frequent first)."""
    title = "Defect types"
    rows = defects[:top_n]
    if not rows:
        return _empty(width, title, "No defects found.")
    label_w, bar_h, gap, top = 230, 20, 10, 44
    height = top + len(rows) * (bar_h + gap) + 12 + (16 if len(defects) > top_n else 0)
    scale = (width - label_w - 70) / max(d["parts"] for d in rows)
    total = sum(d["parts"] for d in defects)
    body = []
    for i, d in enumerate(rows):
        y = top + i * (bar_h + gap)
        w = max(2.0, d["parts"] * scale)
        share = 100.0 * d["parts"] / total
        body.append(
            f'<text class="qcc-txt" x="16" y="{y + 15}" '
            f'font-size="13">{escape(str(d["label"])[:32])}</text>'
        )
        body.append(
            f'<rect class="qcc-nok" x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" '
            'rx="2"/>'
        )
        body.append(
            f'<text class="qcc-muted" x="{label_w + w + 8:.1f}" y="{y + 15}" font-size="12">'
            f"{d['parts']} ({share:.0f} %)</text>"
        )
    if len(defects) > top_n:
        y = top + len(rows) * (bar_h + gap) + 8
        body.append(
            f'<text class="qcc-muted" x="16" y="{y}" font-size="11.5">+ {len(defects) - top_n} '
            "more defect types</text>"
        )
    return _svg(width, height, title, body)


CHARTS: dict[str, Callable[[list[dict[str, Any]]], str]] = {
    "results": results_chart,
    "defects": defects_chart,
}


def render(name: str, stats: dict[str, Any]) -> str:
    """One chart by name from ``Database.stats``."""
    data = {"results": stats["by_model"], "defects": stats["defects"]}[name]
    return str(CHARTS[name](data))
