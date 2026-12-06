"""Bilingual lecture handout builder.

Data model (SQLite):

* ``document``      - one handout; columns ``source_lang``, ``target_lang``.
* ``source_sentence`` - ``id``, ``document_id``, ``position``, ``text``.
* ``target_sentence`` - ``id``, ``document_id``, ``position``, ``text``.
* ``pair``            - ``source_id``, ``target_id``; the two sentences are
  shown on the same layout row.
* ``page_break``      - ``document_id``, ``k``, ``t``: a fixed printed page
  boundary after ``k`` source and ``t`` target sentences.

Positions are 1-based in the database and rewritten to a contiguous
1..N sequence whenever a sentence is inserted or deleted, so that the
order of the NT/teacher's book is preserved exactly.

Fixed page breaks store counts ``(k, t)`` in the *current* sentence order.
Inserting or deleting a sentence shifts the affected column's break
coordinates (see ``layout.shift_breaks_for_insert/delete``) so the fixed
paper pagination stays anchored to the same sentences: inserting before a
sentence puts the new sentence on that sentence's original page, appending
puts it on the last page, and deleting never silently drops a break.  If a
deletion would leave a fixed-delimited page empty in both columns, the whole
delete is rolled back and the UI is told to cancel the corresponding break
first (``layout.find_emptied_page_on_delete``).
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing

from flask import (
    Flask,
    abort,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

import layout as layout_engine

SCHEMA = """
CREATE TABLE IF NOT EXISTS document (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '',
    source_lang TEXT NOT NULL DEFAULT '原文',
    target_lang TEXT NOT NULL DEFAULT '译文'
);

CREATE TABLE IF NOT EXISTS source_sentence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    UNIQUE (document_id, position)
);

CREATE TABLE IF NOT EXISTS target_sentence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    UNIQUE (document_id, position)
);

CREATE TABLE IF NOT EXISTS pair (
    source_id INTEGER NOT NULL REFERENCES source_sentence(id) ON DELETE CASCADE,
    target_id INTEGER NOT NULL REFERENCES target_sentence(id) ON DELETE CASCADE,
    PRIMARY KEY (source_id, target_id)
);

CREATE TABLE IF NOT EXISTS page_break (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    k INTEGER NOT NULL,
    t INTEGER NOT NULL,
    UNIQUE (document_id, k, t)
);
"""


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        DATABASE=os.environ.get("BILINGUAL_DB", os.path.join(app.instance_path, "handout.db")),
        JSON_AS_ASCII=False,
    )
    if config:
        app.config.update(config)

    os.makedirs(os.path.dirname(os.path.abspath(app.config["DATABASE"])), exist_ok=True)

    def get_db():
        db = getattr(g, "_database", None)
        if db is None:
            db = g._database = sqlite3.connect(app.config["DATABASE"])
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
        return db

    app.get_db = get_db  # type: ignore[attr-defined]

    with closing(sqlite3.connect(app.config["DATABASE"])) as db:
        db.executescript(SCHEMA)
        db.commit()

    register_routes(app, get_db)
    return app


# --------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------


def _document_id(db):
    row = db.execute("SELECT id FROM document ORDER BY id LIMIT 1").fetchone()
    if row is None:
        cur = db.execute(
            "INSERT INTO document (title, source_lang, target_lang) VALUES (?, ?, ?)",
            ("双语讲义", "原文", "译文"),
        )
        db.commit()
        return cur.lastrowid
    return row["id"]


def _renumber(db, table, document_id):
    """Rewrite positions in ``table`` to 1..N in their current order."""
    rows = db.execute(
        f"SELECT id FROM {table} WHERE document_id = ? ORDER BY position, id",
        (document_id,),
    ).fetchall()
    # Move all positions above any existing value to avoid UNIQUE clashes.
    db.execute(
        f"UPDATE {table} SET position = position + 1000000 WHERE document_id = ?",
        (document_id,),
    )
    for new_position, row in enumerate(rows, start=1):
        db.execute(
            f"UPDATE {table} SET position = ? WHERE id = ?",
            (new_position, row["id"]),
        )


def _load_handout(db, document_id):
    doc = db.execute(
        "SELECT * FROM document WHERE id = ?", (document_id,)
    ).fetchone()
    sources = db.execute(
        "SELECT * FROM source_sentence WHERE document_id = ? ORDER BY position",
        (document_id,),
    ).fetchall()
    targets = db.execute(
        "SELECT * FROM target_sentence WHERE document_id = ? ORDER BY position",
        (document_id,),
    ).fetchall()
    pairs = db.execute(
        """SELECT p.source_id, p.target_id
           FROM pair p
           JOIN source_sentence s ON s.id = p.source_id
           JOIN target_sentence t ON t.id = p.target_id
           WHERE s.document_id = ? AND t.document_id = ?""",
        (document_id, document_id),
    ).fetchall()
    breaks = db.execute(
        "SELECT * FROM page_break WHERE document_id = ? ORDER BY k, t",
        (document_id,),
    ).fetchall()
    return doc, sources, targets, pairs, breaks


def _edge_list(sources, targets, pairs, need_reverse=False):
    s_pos = {row["id"]: row["position"] - 1 for row in sources}
    t_pos = {row["id"]: row["position"] - 1 for row in targets}
    edges = []
    for pair in pairs:
        s = s_pos.get(pair["source_id"])
        t = t_pos.get(pair["target_id"])
        if s is not None and t is not None:
            edges.append((s, t))
    return edges


def _pair_rows(sources, targets, pairs):
    """Group pairs into ``source_index -> [target_index, ...]``."""
    s_pos = {row["id"]: row["position"] - 1 for row in sources}
    t_pos = {row["id"]: row["position"] - 1 for row in targets}
    grouping = {}
    for pair in pairs:
        s = s_pos.get(pair["source_id"])
        t = t_pos.get(pair["target_id"])
        if s is None or t is None:
            continue
        grouping.setdefault(s, []).append(t)
    for value in grouping.values():
        value.sort()
    return grouping


def _breaks_as_dicts(breaks):
    return [{"id": b["id"], "k": b["k"], "t": b["t"]} for b in breaks]


def _render_state(db, document_id, message=None, error=None, status=200):
    doc, sources, targets, pairs, breaks = _load_handout(db, document_id)
    edges = _edge_list(sources, targets, pairs)
    break_dicts = _breaks_as_dicts(breaks)
    try:
        result = layout_engine.compute_layout(
            len(sources), len(targets), edges, break_dicts
        )
    except layout_engine.LayoutError as exc:
        # A stored break became invalid (should not happen through the UI,
        # but never fail to show the page).
        result = layout_engine.compute_layout(
            len(sources), len(targets), edges, []
        )
        error = error or str(exc)

    source_text = [row["text"] for row in sources]
    target_text = [row["text"] for row in targets]
    pair_map = _pair_rows(sources, targets, pairs)
    pages = []
    for page_index, page in enumerate(result["pages"], start=1):
        rows = []
        running_k, running_t = 0, 0
        # Recompute boundaries from row lengths; the chain starts at the
        # previous page break.
        if page_index > 1:
            previous = result["pages"][page_index - 2]["break"]
            running_k, running_t = previous["k"], previous["t"]
        for source_indices, target_indices in page["rows"]:
            running_k += len(source_indices)
            running_t += len(target_indices)
            rows.append(
                {
                    "sources": [
                        {"index": i, "text": source_text[i]}
                        for i in source_indices
                    ],
                    "targets": [
                        {"index": j, "text": target_text[j]}
                        for j in target_indices
                    ],
                    "source_numbers": "、".join(
                        str(i + 1) for i in source_indices
                    ),
                    "target_numbers": "、".join(
                        str(j + 1) for j in target_indices
                    ),
                    "end_k": running_k,
                    "end_t": running_t,
                }
            )
        pages.append(
            {
                "number": page_index,
                "rows": rows,
                "break": page["break"],
            }
        )

    annotated_breaks = []
    for page in pages:
        if page["break"] is not None:
            brk = page["break"]
            annotated_breaks.append(
                {
                    "id": brk["id"],
                    "k": brk["k"],
                    "t": brk["t"],
                    "page_before": page["number"],
                    "page_after": page["number"] + 1,
                    "source_text": _short(source_text[brk["k"] - 1], 40)
                    if brk["k"]
                    else "",
                    "target_text": _short(target_text[brk["t"] - 1], 40)
                    if brk["t"]
                    else "",
                }
            )

    return render_template(
        "handout.html",
        doc=doc,
        sources=sources,
        targets=targets,
        pair_map=pair_map,
        pages=pages,
        row_count=result["row_count"],
        page_breaks=annotated_breaks,
        message=message,
        error=error,
        n_sources=len(sources),
        n_targets=len(targets),
    ), status


# --------------------------------------------------------------------------
# routes
# ------------------------------------------------------------------


def register_routes(app, get_db):
    @app.route("/")
    def index():
        db = get_db()
        document_id = _document_id(db)
        return redirect(url_for("handout", document_id=document_id))

    @app.route("/doc/<int:document_id>")
    def handout(document_id):
        db = get_db()
        doc = db.execute(
            "SELECT * FROM document WHERE id = ?", (document_id,)
        ).fetchone()
        if doc is None:
            abort(404)
        message = request.args.get("message")
        error = request.args.get("error")
        body, status = _render_state(db, document_id, message=message, error=error)
        return body, status

    @app.route("/doc/<int:document_id>/sentence", methods=["POST"])
    def add_sentence(document_id):
        db = get_db()
        _require_document(db, document_id)
        kind = request.form.get("kind")
        if kind not in ("source", "target"):
            abort(400)
        text = request.form.get("text", "").strip()
        if not text:
            return _fail(db, document_id, "句子内容不能为空。")
        table = "source_sentence" if kind == "source" else "target_sentence"
        max_position = db.execute(
            f"SELECT COALESCE(MAX(position), 0) AS m FROM {table} WHERE document_id = ?",
            (document_id,),
        ).fetchone()["m"]
        insert_at = request.form.get("position")
        if insert_at:
            try:
                position = int(insert_at)
            except ValueError:
                return _fail(db, document_id, "插入位置必须是整数。")
            if position < 1 or position > max_position + 1:
                return _fail(db, document_id, "插入位置超出范围。")
        else:
            # No position: append to the end, which lands on the last page.
            position = max_position + 1

        _renumber(db, table, document_id)
        # Move existing sentences at/after the slot aside, highest first so
        # the UNIQUE(document_id, position) constraint never clashes.
        before = db.execute(
            f"SELECT id, position FROM {table} WHERE document_id = ? AND position >= ? ORDER BY position DESC",
            (document_id, position),
        ).fetchall()
        for row in before:
            db.execute(
                f"UPDATE {table} SET position = position + 1 WHERE id = ?",
                (row["id"],),
            )
        db.execute(
            f"INSERT INTO {table} (document_id, position, text) VALUES (?, ?, ?)",
            (document_id, position, text),
        )

        # Keep every fixed page break anchored to the same paper gap: a break
        # cut at or after the insertion slot moves one count in this column.
        breaks = db.execute(
            "SELECT id, k, t FROM page_break WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        adjusted = layout_engine.shift_breaks_for_insert(
            _breaks_as_dicts(breaks), kind, position
        )
        for brk in adjusted:
            db.execute(
                "UPDATE page_break SET k = ?, t = ? WHERE id = ? AND document_id = ?",
                (brk["k"], brk["t"], brk["id"], document_id),
            )
        db.commit()
        return redirect(url_for("handout", document_id=document_id, message="已添加句子。"))

    @app.route("/doc/<int:document_id>/sentence/delete", methods=["POST"])
    def delete_sentence(document_id):
        db = get_db()
        _require_document(db, document_id)
        kind = request.form.get("kind")
        if kind not in ("source", "target"):
            abort(400)
        try:
            sentence_id = int(request.form.get("sentence_id", ""))
        except ValueError:
            abort(400)
        table = "source_sentence" if kind == "source" else "target_sentence"
        row = db.execute(
            f"SELECT id, position FROM {table} WHERE id = ? AND document_id = ?",
            (sentence_id, document_id),
        ).fetchone()
        if row is None:
            return _fail(db, document_id, "找不到要删除的句子。")
        position = row["position"]

        n_sources = db.execute(
            "SELECT COUNT(*) AS c FROM source_sentence WHERE document_id = ?",
            (document_id,),
        ).fetchone()["c"]
        n_targets = db.execute(
            "SELECT COUNT(*) AS c FROM target_sentence WHERE document_id = ?",
            (document_id,),
        ).fetchone()["c"]
        breaks = db.execute(
            "SELECT id, k, t FROM page_break WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        break_dicts = _breaks_as_dicts(breaks)

        # Pre-flight: if this deletion would empty a whole fixed-delimited
        # page, reject the entire change before writing anything and ask the
        # teacher to cancel the corresponding break first.
        emptied = layout_engine.find_emptied_page_on_delete(
            n_sources, n_targets, break_dicts, kind, position
        )
        if emptied is not None:
            return _fail(
                db, document_id, _empty_page_error(emptied, kind)
            )

        # Delete the sentence; pair rows referencing it cascade via FK.
        try:
            db.execute(f"DELETE FROM {table} WHERE id = ?", (sentence_id,))
            _renumber(db, table, document_id)

            # Shift the surviving break coordinates so the remaining sentences
            # keep their original page assignments; breaks are never dropped here.
            adjusted = layout_engine.shift_breaks_for_delete(
                break_dicts, kind, position
            )
            for brk in adjusted:
                db.execute(
                    "UPDATE page_break SET k = ?, t = ? WHERE id = ? AND document_id = ?",
                    (brk["k"], brk["t"], brk["id"], document_id),
                )
            db.commit()
        except sqlite3.IntegrityError:
            # Degenerate/overlapping stored breaks can make the shifted
            # coordinates collide on the unique (document_id, k, t) key.
            # Roll back the whole delete and ask the teacher to tidy breaks.
            db.rollback()
            return _fail(
                db,
                document_id,
                "删除后固定分页点会发生重叠，无法保持纸本分页。"
                "已退回整次改动，请先在“固定分页点”中取消或调整冲突的分页，再删除该句。",
            )
        return redirect(url_for("handout", document_id=document_id, message="已删除句子。"))

    @app.route("/doc/<int:document_id>/pair", methods=["POST"])
    def add_pair(document_id):
        db = get_db()
        _require_document(db, document_id)
        try:
            source_id = int(request.form.get("source_id", ""))
            target_id = int(request.form.get("target_id", ""))
        except ValueError:
            return _fail(db, document_id, "对照关系参数无效。")
        ok_source = db.execute(
            "SELECT 1 FROM source_sentence WHERE id = ? AND document_id = ?",
            (source_id, document_id),
        ).fetchone()
        ok_target = db.execute(
            "SELECT 1 FROM target_sentence WHERE id = ? AND document_id = ?",
            (target_id, document_id),
        ).fetchone()
        if not ok_source or not ok_target:
            return _fail(db, document_id, "对照关系引用了不存在的句子。")
        exists = db.execute(
            "SELECT 1 FROM pair WHERE source_id = ? AND target_id = ?",
            (source_id, target_id),
        ).fetchone()
        if exists:
            return _fail(db, document_id, "这条对照关系已经存在。")

        # Validate against fixed page breaks before writing anything: if the
        # new pair crosses a fixed break, reject and keep both tables intact.
        sources = db.execute(
            "SELECT * FROM source_sentence WHERE document_id = ? ORDER BY position",
            (document_id,),
        ).fetchall()
        targets = db.execute(
            "SELECT * FROM target_sentence WHERE document_id = ? ORDER BY position",
            (document_id,),
        ).fetchall()
        pairs = db.execute(
            """SELECT p.source_id, p.target_id FROM pair p
               JOIN source_sentence s ON s.id = p.source_id
               JOIN target_sentence t ON t.id = p.target_id
               WHERE s.document_id = ? AND t.document_id = ?""",
            (document_id, document_id),
        ).fetchall()
        breaks = db.execute(
            "SELECT * FROM page_break WHERE document_id = ? ORDER BY k, t",
            (document_id,),
        ).fetchall()
        candidate_edges = _edge_list(sources, targets, pairs + [{"source_id": source_id, "target_id": target_id}])
        crossed = layout_engine.crossing_breaks(
            candidate_edges, _breaks_as_dicts(breaks)
        )
        if crossed:
            s_text = {row["id"]: row["text"] for row in sources}
            t_text = {row["id"]: row["text"] for row in targets}
            pages_text = "; ".join(
                "原文第 {sn} 句后 / 译文第 {tn} 句后".format(
                    sn=brk["k"], tn=brk["t"]
                )
                for brk in crossed
            )
            error = (
                "新对照关系跨过固定分页点（{pages}）：原文「{st}」与译文「{tt}」"
                "会分处两页。已退回本次改动，对照表与分页保持不变。"
            ).format(
                pages=pages_text,
                st=_short(s_text[source_id]),
                tt=_short(t_text[target_id]),
            )
            return _fail(db, document_id, error)

        db.execute(
            "INSERT INTO pair (source_id, target_id) VALUES (?, ?)",
            (source_id, target_id),
        )
        db.commit()
        return redirect(url_for("handout", document_id=document_id, message="已添加对照关系。"))

    @app.route("/doc/<int:document_id>/pair/delete", methods=["POST"])
    def delete_pair(document_id):
        db = get_db()
        _require_document(db, document_id)
        try:
            source_id = int(request.form.get("source_id", ""))
            target_id = int(request.form.get("target_id", ""))
        except ValueError:
            abort(400)
        db.execute(
            "DELETE FROM pair WHERE source_id = ? AND target_id = ?",
            (source_id, target_id),
        )
        db.commit()
        return redirect(url_for("handout", document_id=document_id, message="已删除对照关系。"))

    @app.route("/doc/<int:document_id>/break", methods=["POST"])
    def add_break(document_id):
        db = get_db()
        _require_document(db, document_id)
        # A break may be given as the boundary after row N, or by explicit
        # sentence counts k/t.
        try:
            k = int(request.form.get("k", ""))
            t = int(request.form.get("t", ""))
        except ValueError:
            return _fail(db, document_id, "分页点的句子序号必须是整数。")
        sources = db.execute(
            "SELECT COUNT(*) AS c FROM source_sentence WHERE document_id = ?",
            (document_id,),
        ).fetchone()["c"]
        targets = db.execute(
            "SELECT COUNT(*) AS c FROM target_sentence WHERE document_id = ?",
            (document_id,),
        ).fetchone()["c"]
        if not (0 <= k <= sources and 0 <= t <= targets):
            return _fail(db, document_id, "分页点超出句子范围。")
        if (k, t) in ((0, 0), (sources, targets)):
            return _fail(db, document_id, "分页点必须位于讲义内部，不能是开头或结尾。")
        existing_breaks = db.execute(
            "SELECT id, k, t FROM page_break WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        candidate_breaks = _breaks_as_dicts(existing_breaks) + [{"k": k, "t": t}]
        if not layout_engine.breaks_are_monotone(candidate_breaks):
            return _fail(
                db,
                document_id,
                "新分页点与已有分页的先后顺序冲突：纸本分页在原文、译文两栏都必须按句序"
                "单调排列；请换一个位置，或先取消冲突的分页点。",
            )
        pairs = db.execute(
            """SELECT p.source_id, p.target_id FROM pair p
               JOIN source_sentence s ON s.id = p.source_id
               JOIN target_sentence t ON t.id = p.target_id
               WHERE s.document_id = ? AND t.document_id = ?""",
            (document_id, document_id),
        ).fetchall()
        all_sources = db.execute(
            "SELECT * FROM source_sentence WHERE document_id = ? ORDER BY position",
            (document_id,),
        ).fetchall()
        all_targets = db.execute(
            "SELECT * FROM target_sentence WHERE document_id = ? ORDER BY position",
            (document_id,),
        ).fetchall()
        edges = _edge_list(all_sources, all_targets, pairs)
        if any(
            (i < k and j >= t) or (i >= k and j < t)
            for i, j in edges
        ):
            return _fail(
                db,
                document_id,
                "该分页点会切开已有的对照关系；请先调整对照表或换一个位置。",
            )
        exists = db.execute(
            "SELECT 1 FROM page_break WHERE document_id = ? AND k = ? AND t = ?",
            (document_id, k, t),
        ).fetchone()
        if exists:
            return _fail(db, document_id, "该分页点已经存在。")
        db.execute(
            "INSERT INTO page_break (document_id, k, t) VALUES (?, ?, ?)",
            (document_id, k, t),
        )
        db.commit()
        return redirect(url_for("handout", document_id=document_id, message="已固定分页点。"))

    @app.route("/doc/<int:document_id>/break/delete", methods=["POST"])
    def delete_break(document_id):
        db = get_db()
        _require_document(db, document_id)
        try:
            break_id = int(request.form.get("break_id", ""))
        except ValueError:
            abort(400)
        db.execute(
            "DELETE FROM page_break WHERE id = ? AND document_id = ?",
            (break_id, document_id),
        )
        db.commit()
        return redirect(url_for("handout", document_id=document_id, message="已删除分页点。"))

    @app.route("/doc/<int:document_id>/layout.json")
    def layout_json(document_id):
        db = get_db()
        doc, sources, targets, pairs, breaks = _load_handout(db, document_id)
        if doc is None:
            abort(404)
        edges = _edge_list(sources, targets, pairs)
        result = layout_engine.compute_layout(
            len(sources), len(targets), edges, _breaks_as_dicts(breaks)
        )
        return jsonify(
            {
                "n_sources": len(sources),
                "n_targets": len(targets),
                "row_count": result["row_count"],
                "boundaries": result["boundaries"],
                "pages": [
                    {
                        "rows": [
                            {"sources": s, "targets": t}
                            for s, t in page["rows"]
                        ],
                        "break": page["break"],
                    }
                    for page in result["pages"]
                ],
            }
        )


def _require_document(db, document_id):
    row = db.execute(
        "SELECT 1 FROM document WHERE id = ?", (document_id,)
    ).fetchone()
    if row is None:
        abort(404)


def _fail(db, document_id, error):
    body, status = _render_state(db, document_id, error=error, status=400)
    return body, status


def _empty_page_error(info, kind):
    """Build the rejection message for a delete that would empty a fixed page."""
    column_label = "原文" if kind == "source" else "译文"
    brk = info.get("responsible_break")
    if brk is not None:
        break_loc = "原文第 {k} 句后 / 译文第 {t} 句后".format(
            k=brk["k"], t=brk["t"]
        )
        break_hint = "相应分页点（{loc}）".format(loc=break_loc)
    else:
        break_hint = "相应分页点"
    return (
        "删除这句{col}会让固定分页划出的第 {page} 页整页变空："
        "该页的{col}栏只剩被删的这一句，另一栏没有句子（一栏留空可以，"
        "两栏全空则该页不应存在）。已退回整次改动，句子、对照与分页均未变动。"
        "请先在下方“固定分页点”中取消{hint}，再删除该句。"
    ).format(col=column_label, page=info["page_number"], hint=break_hint)


def _short(text, limit=24):
    if not text:
        return ""
    return text if len(text) <= limit else text[: limit - 1] + "…"


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
