#!/usr/bin/env python3
"""End-to-end check of insert/delete page maintenance against a running server.

Drives the real HTTP routes (the same ones the handout page uses) and checks
the updated fixed pagination in both the HTML page and ``layout.json``.

Run after ``docker compose up --build`` and ``scripts/seed_demo.py``::

    python scripts/e2e_check.py                 # against http://127.0.0.1:8000
    BASE_URL=http://localhost:8000 python scripts/e2e_check.py

Exit code 0 means every check passed.  Uses only the Python standard library.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import sys
import urllib.parse
from urllib.parse import urlparse

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000")
INSERT_TEXT = "【插句】新句随锚点句进入原页"
PASS = 0
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAILURES.append(f"{name} {detail}")
        print(f"  FAIL  {name}  {detail}")


def request(method: str, path: str, data: dict | None = None):
    parsed = urlparse(BASE_URL)
    conn = http.client.HTTPConnection(
        parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=15
    )
    body = urllib.parse.urlencode(data) if data is not None else None
    headers = {"Content-Type": "application/x-www-form-urlencoded"} if body else {}
    conn.request(method, path, body=body, headers=headers)
    response = conn.getresponse()
    raw = response.read().decode("utf-8", errors="replace")
    location = response.getheader("Location")
    status = response.status
    conn.close()
    return status, location, raw


def layout() -> dict:
    status, _, raw = request("GET", "/doc/1/layout.json")
    assert status == 200, status
    return json.loads(raw)


def break_coords(lay: dict) -> list[tuple[int, int]]:
    return [
        (page["break"]["k"], page["break"]["t"])
        for page in lay["pages"]
        if page["break"] is not None
    ]


def unions(lay: dict, column: str) -> list[list[int]]:
    key = "sources" if column == "source" else "targets"
    return [
        sorted(i for row in page["rows"] for i in row[key])
        for page in lay["pages"]
    ]


def option_positions(html: str, select_name: str) -> dict[int, int]:
    """Return {sentence_id: position} for a sentence <select>."""
    match = re.search(
        r'<select name="' + re.escape(select_name) + r'"[^>]*>(.*?)</select>',
        html,
        re.S,
    )
    assert match, f"select {select_name} not found"
    return {
        int(sid): int(pos)
        for sid, pos in re.findall(
            r'<option value="(\d+)">第\s*(\d+)\s*句', match.group(1)
        )
    }


def main() -> int:
    print(f"== e2e check against {BASE_URL} ==")

    status, _, html = request("GET", "/doc/1")
    check("handout page opens", status == 200 and "双语对照" in html, f"status={status}")

    lay = layout()
    check("seed has 3 pages and breaks (3,3),(6,6)",
          len(lay["pages"]) == 3 and break_coords(lay) == [(3, 3), (6, 6)],
          f"pages={len(lay['pages'])} breaks={break_coords(lay)}")

    # --- Insert before sentence 4 (original S4, first sentence of page 2).
    status, location, _ = request("POST", "/doc/1/sentence", {
        "kind": "source", "text": INSERT_TEXT, "position": "4",
    })
    check("insert before #4 redirects", status == 302 and "/doc/1" in (location or ""),
          f"status={status} loc={location}")

    lay = layout()
    check("break (3,3) stays (insert at its downstream side)",
          break_coords(lay) == [(3, 3), (7, 6)], f"breaks={break_coords(lay)}")
    check("source pages keep original sentences and host the new one on page 2",
          unions(lay, "source") == [[0, 1, 2], [3, 4, 5, 6], [7, 8]],
          f"source unions={unions(lay, 'source')}")
    new_page = next(
        idx for idx, page in enumerate(lay["pages"])
        if any(3 in row["sources"] for row in page["rows"])
    )
    check("new source index 3 is on page 2 (anchor S4's original page)",
          new_page == 1, f"new index found on page {new_page + 1}")

    status, _, html = request("GET", "/doc/1")
    check("HTML shows inserted text and updated break label",
          INSERT_TEXT in html and "原文第 7 句后 / 译文第 6 句后" in html,
          "missing text or label")
    src_opts = option_positions(html, "source_id")
    tgt_opts = option_positions(html, "target_id")
    new_src_id = next(sid for sid, pos in src_opts.items() if pos == 4)
    s4_id = next(sid for sid, pos in src_opts.items() if pos == 5)
    t1_id = next(sid for sid, pos in tgt_opts.items() if pos == 1)
    t4_id = next(sid for sid, pos in tgt_opts.items() if pos == 4)

    # --- The inserted sentence gets a non-crossing correspondence.
    status, _, _ = request("POST", "/doc/1/pair", {
        "source_id": new_src_id, "target_id": t4_id,
    })
    check("pair for inserted sentence accepted inside its page", status == 302,
          f"status={status}")

    # --- A cross-page pair is rejected against the UPDATED breaks.
    status, _, body = request("POST", "/doc/1/pair", {
        "source_id": s4_id, "target_id": t1_id,
    })
    check("cross-page pair rejected with 400", status == 400, f"status={status}")
    check("rejection names updated break (3,3) and keeps data",
          "跨过固定分页点" in body and "原文第 3 句后 / 译文第 3 句后" in body,
          body[:200])
    lay = layout()
    check("layout API still honours all breaks after rejected pair",
          len(lay["pages"]) == 3 and break_coords(lay) == [(3, 3), (7, 6)],
          f"breaks={break_coords(lay)}")

    # --- Append a target: must land on the last page and move no break.
    status, _, _ = request("POST", "/doc/1/sentence", {
        "kind": "target", "text": "Appended translation on the last page.",
    })
    check("append target redirects", status == 302, f"status={status}")
    lay = layout()
    check("append leaves breaks unchanged and reaches last page",
          break_coords(lay) == [(3, 3), (7, 6)]
          and unions(lay, "target") == [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
          f"breaks={break_coords(lay)} targets={unions(lay, 'target')}")

    # --- Delete original S3 (position 3): old code dropped/misplaced the
    #     (3,3) break; the repair shifts it to (2,3) and preserves pages.
    status, _, html_before = request("GET", "/doc/1")
    src_opts = option_positions(html_before, "source_id")
    s3_id = next(sid for sid, pos in src_opts.items() if pos == 3)
    status, location, _ = request("POST", "/doc/1/sentence/delete", {
        "kind": "source", "sentence_id": s3_id,
    })
    check("delete S3 redirects", status == 302 and "/doc/1" in (location or ""),
          f"status={status} loc={location}")

    lay = layout()
    check("breaks preserved with shifted coordinates [(2,3),(6,6)]",
          break_coords(lay) == [(2, 3), (6, 6)], f"breaks={break_coords(lay)}")
    check("remaining sources keep their pages",
          unions(lay, "source") == [[0, 1], [2, 3, 4, 5], [6, 7]],
          f"source unions={unions(lay, 'source')}")
    status, _, html = request("GET", "/doc/1")
    check("HTML shows shifted break labels and no deleted sentence",
          "原文第 2 句后 / 译文第 3 句后" in html
          and "原文第 6 句后 / 译文第 6 句后" in html
          and "旧版排版只重排句序" not in html,
          "labels or deleted text missing")

    print(f"\n== {PASS} checks passed, {len(FAILURES)} failed ==")
    if FAILURES:
        for item in FAILURES:
            print("  -", item)
        return 1
    print("E2E OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
