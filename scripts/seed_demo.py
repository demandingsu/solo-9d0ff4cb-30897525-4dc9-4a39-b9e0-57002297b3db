#!/usr/bin/env python3
"""Seed the demo bilingual handout used by the Docker Compose walkthrough.

The script drives the real Flask routes through the test client, so the
seeded handout already contains valid sentences, correspondences and fixed
page breaks.

Usage (inside the Compose web container)::

    docker compose up --build
    docker compose exec web python scripts/seed_demo.py

Or locally with the same database layout::

    BILINGUAL_DB=/tmp/demo/handout.db python scripts/seed_demo.py --reset

The default database is ``$BILINGUAL_DB`` or ``/data/handout.db``, matching
``docker-compose.yml`` and the Docker image.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402

DEMO_SOURCE = [
    "纸本讲义的页码一旦定稿，就成了课堂上共同的坐标。",
    "老师备课时常会临时插入一句补充，或删去一句冗余的话。",
    "旧版排版只重排句序，却不会移动固定分页点。",
    "于是原有句子被挤到别的页，有时连固定分页都被删掉。",
    "修复后的规则把分页点锚定在原来的句子间隙上。",
    "在某句前插入新句时，新句就放在那句原来所在的页。",
    "追加的句子放在末页；删句则把分页计数逐点回移。",
    "只有删句会让某个固定分页划出的整页两栏全空时，改动才整体退回。",
]

DEMO_TARGET = [
    "Once the page numbers of a printed handout are fixed, they become a shared coordinate in the classroom.",
    "While preparing a lesson, a teacher often inserts a clarifying sentence or removes a redundant one.",
    "The old layout only renumbered the sentences and never moved the fixed page breaks.",
    "Original sentences then drifted onto other pages, and sometimes the fixed breaks were dropped altogether.",
    "The repaired rules anchor every break to the same gap between the original sentences.",
    "When a sentence is inserted before another, the new sentence joins the page that anchor sentence was on.",
    "Appended sentences go to the last page; deleting a sentence shifts the break counts back.",
    "A deletion is rolled back only when it would leave an entire fixed page empty in both columns.",
]

# Fixed paper pagination after sentences 3 and 6 in each column.
DEMO_BREAKS = [(3, 3), (6, 6)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed the demo handout.")
    parser.add_argument("--reset", action="store_true",
                        help="wipe all handout data before seeding")
    parser.add_argument(
        "--db",
        default=os.environ.get("BILINGUAL_DB", "/data/handout.db"),
        help="SQLite database path (default: $BILINGUAL_DB or /data/handout.db)",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.db)), exist_ok=True)

    # create_app() creates the schema if the database is brand new.
    application = app_module.create_app({"TESTING": True, "DATABASE": args.db})

    with sqlite3.connect(args.db) as db:
        existing = db.execute("SELECT COUNT(*) FROM source_sentence").fetchone()[0]

    if existing and not args.reset:
        print(
            f"Demo handout already present ({existing} source sentences) in "
            f"{args.db}; pass --reset to rebuild it."
        )
        return 0

    if args.reset:
        with sqlite3.connect(args.db) as db:
            for table in ("pair", "page_break", "source_sentence",
                          "target_sentence", "document"):
                db.execute(f"DELETE FROM {table}")
            # Reset AUTOINCREMENT counters so the demo document is id 1 again.
            db.execute("DELETE FROM sqlite_sequence")
            db.commit()
        print(f"Cleared existing data in {args.db}")

    client = application.test_client()
    assert client.get("/").status_code in (302, 200)

    def post(path, data):
        response = client.post(path, data=data)
        if response.status_code not in (302, 200):
            raise RuntimeError(
                f"POST {path} with {data} failed: {response.status_code}\n"
                f"{response.get_data(as_text=True)[:800]}"
            )
        return response

    for text in DEMO_SOURCE:
        post("/doc/1/sentence", {"kind": "source", "text": text})
    for text in DEMO_TARGET:
        post("/doc/1/sentence", {"kind": "target", "text": text})

    with sqlite3.connect(args.db) as db:
        src_ids = [r[0] for r in db.execute(
            "SELECT id FROM source_sentence WHERE document_id=1 ORDER BY position")]
        tgt_ids = [r[0] for r in db.execute(
            "SELECT id FROM target_sentence WHERE document_id=1 ORDER BY position")]

    for s_id, t_id in zip(src_ids, tgt_ids):
        post("/doc/1/pair", {"source_id": s_id, "target_id": t_id})

    for k, t in DEMO_BREAKS:
        post("/doc/1/break", {"k": str(k), "t": str(t)})

    print(
        "Demo handout seeded: 8 source / 8 target sentences, 8 correspondences, "
        "fixed breaks at (3,3) and (6,6) -> 3 pages."
    )
    print("Open the handout page at http://localhost:8000/doc/1 (or http://localhost:8000/).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
