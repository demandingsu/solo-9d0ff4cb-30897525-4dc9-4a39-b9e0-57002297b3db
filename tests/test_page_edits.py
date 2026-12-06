"""Regression tests for insert/delete sentence bookkeeping on fixed pages.

These cover the repair described in the task:

* inserting before a sentence puts the new sentence on that sentence's
  original page and shifts break counts so the other sentences keep pages;
* appending lands on the last page;
* deleting shifts break counts instead of dropping breaks and preserves the
  surviving correspondences;
* a delete that would empty a whole fixed-delimited page is rolled back and
  the caller is told to cancel the responsible break first;
* the HTML page and ``/doc/<id>/layout.json`` show the updated pagination,
  and new pairs are validated against the updated breaks.
"""

import sqlite3

import pytest

import app as app_module
import layout


@pytest.fixture()
def client(tmp_path):
    application = app_module.create_app(
        {"TESTING": True, "DATABASE": str(tmp_path / "handout_test.db")}
    )
    with application.test_client() as test_client:
        test_client.get("/")
        yield test_client, application


def db_path(application):
    return application.config["DATABASE"]


def db_of(client):
    return sqlite3.connect(client[1].config["DATABASE"])


def add_sentence(client, kind, text, position=None):
    data = {"kind": kind, "text": text}
    if position is not None:
        data["position"] = str(position)
    return client[0].post("/doc/1/sentence", data=data)


def sentence_ids(client, table):
    with db_of(client) as db:
        return [
            row[0]
            for row in db.execute(
                f"SELECT id FROM {table} WHERE document_id = 1 ORDER BY position"
            )
        ]


def break_rows(client):
    with db_of(client) as db:
        return db.execute(
            "SELECT id, k, t FROM page_break WHERE document_id = 1 ORDER BY k, t, id"
        ).fetchall()


def pair_count(client):
    with db_of(client) as db:
        return db.execute("SELECT COUNT(*) FROM pair").fetchone()[0]


def layout_json(client):
    return client[0].get("/doc/1/layout.json").get_json()


def page_source_unions(layout):
    return [
        sorted(i for row in page["rows"] for i in row["sources"])
        for page in layout["pages"]
    ]


def page_target_unions(layout):
    return [
        sorted(j for row in page["rows"] for j in row["targets"])
        for page in layout["pages"]
    ]


def seed_paired_handout(client, n=6, break_k=3, break_t=3, breaks=()):
    """Add n paired sentences per column and optional extra breaks.

    ``breaks`` is an explicit list of (k, t) added after the diagonal pairs.
    """
    for i in range(1, n + 1):
        add_sentence(client, "source", f"原文第{i}句")
        add_sentence(client, "target", f"译文第{i}句")
    src = sentence_ids(client, "source_sentence")
    tgt = sentence_ids(client, "target_sentence")
    for s_id, t_id in zip(src, tgt):
        response = client[0].post(
            "/doc/1/pair", data={"source_id": s_id, "target_id": t_id}
        )
        assert response.status_code == 302
    if break_k is not None:
        response = client[0].post(
            "/doc/1/break", data={"k": break_k, "t": break_t}
        )
        assert response.status_code == 302, response.get_data(as_text=True)[:300]
    for k, t in breaks:
        response = client[0].post("/doc/1/break", data={"k": k, "t": t})
        assert response.status_code == 302, response.get_data(as_text=True)[:300]
    return src, tgt


# --------------------------------------------------------------------------
# Pure helper unit tests
# --------------------------------------------------------------------------


def test_insert_shift_threshold_anchors_original_gaps():
    breaks = [{"id": 1, "k": 3, "t": 3}]
    # Insert before current position 2: cut k=3 is after the anchor's gap,
    # so it moves to 4.
    out = layout.shift_breaks_for_insert(breaks, "source", 2)
    assert out[0]["k"] == 4 and out[0]["t"] == 3
    # Insert before position 4 (the first sentence after the k=3 break):
    # the new sentence joins that downstream page, so the break stays at 3.
    out = layout.shift_breaks_for_insert(breaks, "source", 4)
    assert out[0]["k"] == 3
    # Appending at position n+1=7 never moves an internal break.
    out = layout.shift_breaks_for_insert(breaks, "source", 7)
    assert out[0]["k"] == 3
    # Target edits move only t.
    out = layout.shift_breaks_for_insert(breaks, "target", 2)
    assert out[0]["k"] == 3 and out[0]["t"] == 4
    # Input is not mutated.
    assert breaks[0]["k"] == 3


def test_delete_shift_is_inverse_of_insert():
    breaks = [{"id": 1, "k": 4, "t": 3}]
    # Delete the sentence now at position 2 (the inserted one): k=4 >= 2 -> 3.
    out = layout.shift_breaks_for_delete(breaks, "source", 2)
    assert out[0]["k"] == 3
    # Deleting position 4 with break k=3 (cut right after the deleted one):
    # the break moves to 2.
    out = layout.shift_breaks_for_delete([{"k": 3, "t": 3}], "source", 3)
    assert out[0]["k"] == 2
    # Deleting a sentence after the break leaves the coordinate unchanged.
    out = layout.shift_breaks_for_delete([{"k": 3, "t": 3}], "source", 5)
    assert out[0]["k"] == 3


def test_empty_page_detection_shapes():
    # Two breaks: page 2 is source-only with exactly S3 (segment [2,3)x[2,2)).
    info = layout.find_emptied_page_on_delete(
        4, 3, [{"id": 1, "k": 2, "t": 2}, {"id": 2, "k": 3, "t": 2}],
        "source", 3,
    )
    assert info is not None
    assert info["page_number"] == 2
    assert info["responsible_break"]["id"] == 2
    assert (info["responsible_break"]["k"], info["responsible_break"]["t"]) == (3, 2)

    # Minimal source-only first page bounded by (1,0).
    info = layout.find_emptied_page_on_delete(
        1, 1, [{"id": 7, "k": 1, "t": 0}], "source", 1
    )
    assert info is not None
    assert info["page_number"] == 1
    assert info["responsible_break"]["id"] == 7

    # Symmetric target-only first page bounded by (0,1).
    info = layout.find_emptied_page_on_delete(
        1, 1, [{"id": 8, "k": 0, "t": 1}], "target", 1
    )
    assert info is not None
    assert info["responsible_break"]["id"] == 8

    # Final page holds one source and zero targets behind break (1,2).
    info = layout.find_emptied_page_on_delete(
        2, 2, [{"id": 9, "k": 1, "t": 2}], "source", 2
    )
    assert info is not None
    assert info["page_number"] == 2
    assert info["responsible_break"]["id"] == 9  # opening break of last page

    # Normal deletion in a rich handout never empties a page.
    assert (
        layout.find_emptied_page_on_delete(
            6, 6, [{"id": 1, "k": 3, "t": 3}], "source", 3
        )
        is None
    )
    # No fixed breaks means no fixed page can be emptied by the rule.
    assert (
        layout.find_emptied_page_on_delete(1, 0, [], "source", 1) is None
    )


# --------------------------------------------------------------------------
# HTTP: insertion
# --------------------------------------------------------------------------


def test_insert_before_sentence_shifts_break_and_keeps_pages(client):
    src, tgt = seed_paired_handout(client, n=6)
    assert break_rows(client) == [(1, 3, 3)]

    response = add_sentence(client, "source", "新句插在S2前", position=2)
    assert response.status_code == 302

    # The break is anchored after the original third source sentence: k 3 -> 4.
    assert break_rows(client) == [(1, 4, 3)]

    layout = layout_json(client)
    assert len(layout["pages"]) == 2
    assert page_source_unions(layout) == [[0, 1, 2, 3], [4, 5, 6]]
    assert page_target_unions(layout) == [[0, 1, 2], [3, 4, 5]]

    # New sentence is at index 1 (position 2) and shares page 1 with the
    # anchor sentence (original S2, now index 2).
    page1_rows = layout["pages"][0]["rows"]
    new_row = next(row for row in page1_rows if 1 in row["sources"])
    assert new_row["sources"] == [1]  # no pair for the new sentence

    html = client[0].get("/doc/1").get_data(as_text=True)
    assert "新句插在S2前" in html
    assert "原文第 4 句后 / 译文第 3 句后" in html
    # Sentence order in the list is S1, NEW, S2, ...
    with db_of(client) as db:
        order = db.execute(
            "SELECT text FROM source_sentence ORDER BY position"
        ).fetchall()
    assert [r[0] for r in order] == [
        "原文第1句", "新句插在S2前", "原文第2句", "原文第3句",
        "原文第4句", "原文第5句", "原文第6句",
    ]


def test_insert_at_page_boundary_joins_anchor_page(client):
    seed_paired_handout(client, n=6)
    # Position 4 is the current number of original S4, the first sentence on
    # page 2 (break at 3/3, immediately before it).
    response = add_sentence(client, "source", "边界新句", position=4)
    assert response.status_code == 302
    # Break coordinate does not move: the new sentence is assigned downstream.
    assert break_rows(client) == [(1, 3, 3)]

    layout = layout_json(client)
    assert page_source_unions(layout) == [[0, 1, 2], [3, 4, 5, 6]]
    # New sentence index 3 is on page 2, the page of original S4 (index 4).
    new_page = next(
        idx
        for idx, page in enumerate(layout["pages"])
        if any(3 in row["sources"] for row in page["rows"])
    )
    assert new_page == 1
    html = client[0].get("/doc/1").get_data(as_text=True)
    assert "边界新句" in html


def test_append_goes_to_last_page_without_moving_breaks(client):
    seed_paired_handout(client, n=6)
    response = add_sentence(client, "target", "追加译文")  # no position
    assert response.status_code == 302
    assert break_rows(client) == [(1, 3, 3)]

    layout = layout_json(client)
    assert len(layout["pages"]) == 2
    target_unions = page_target_unions(layout)
    assert target_unions[0] == [0, 1, 2]
    assert target_unions[1] == [3, 4, 5, 6]  # appended target index 6


def test_insert_target_shifts_only_target_coordinate(client):
    seed_paired_handout(client, n=4, break_k=2, break_t=2)
    add_sentence(client, "target", "新译文", position=2)
    assert break_rows(client) == [(1, 2, 3)]
    layout = layout_json(client)
    assert page_target_unions(layout) == [[0, 1, 2], [3, 4]]
    assert page_source_unions(layout) == [[0, 1], [2, 3]]


# --------------------------------------------------------------------------
# HTTP: deletion
# --------------------------------------------------------------------------


def test_delete_shifts_break_and_keeps_surviving_pages_and_pairs(client):
    src, tgt = seed_paired_handout(client, n=6)
    # Delete original S3 (id src[2], position 3), right after the 3/3 break.
    response = client[0].post(
        "/doc/1/sentence/delete",
        data={"kind": "source", "sentence_id": src[2]},
    )
    assert response.status_code == 302
    # Break is preserved (same id) and shifted from (3,3) to (2,3).
    assert break_rows(client) == [(1, 2, 3)]

    layout = layout_json(client)
    assert len(layout["pages"]) == 2
    # S1,S2 stay on page 1; S4,S5,S6 (new indices 2,3,4) stay on page 2.
    assert page_source_unions(layout) == [[0, 1], [2, 3, 4]]
    # T3 survives but its pair (S3,T3) cascaded away; it remains on page 1.
    assert page_target_unions(layout) == [[0, 1, 2], [3, 4, 5]]

    # Only the deleted sentence's own pair is gone; all other pairs survive.
    assert pair_count(client) == 5
    with db_of(client) as db:
        surviving = {
            (r[0], r[1])
            for r in db.execute("SELECT source_id, target_id FROM pair")
        }
    assert (src[2], tgt[2]) not in surviving
    for i in (0, 1, 3, 4, 5):
        assert (src[i], tgt[i]) in surviving

    html = client[0].get("/doc/1").get_data(as_text=True)
    assert "原文第 2 句后 / 译文第 3 句后" in html
    assert "原文第3句" not in html  # deleted text gone


def test_delete_emptying_page_is_rolled_back_with_message(client):
    # Page 2 (between breaks (2,2) and (3,2)) contains only S3; its target
    # segment is empty. Deleting S3 would make that whole page empty.
    for text in ("S1", "S2", "S3", "S4"):
        add_sentence(client, "source", text)
    for text in ("T1", "T2", "T3"):
        add_sentence(client, "target", text)
    src = sentence_ids(client, "source_sentence")
    tgt = sentence_ids(client, "target_sentence")
    for s_id, t_id in ((src[0], tgt[0]), (src[1], tgt[1]), (src[3], tgt[2])):
        response = client[0].post(
            "/doc/1/pair", data={"source_id": s_id, "target_id": t_id}
        )
        assert response.status_code == 302
    assert client[0].post("/doc/1/break", data={"k": 2, "t": 2}).status_code == 302
    assert client[0].post("/doc/1/break", data={"k": 3, "t": 2}).status_code == 302

    response = client[0].post(
        "/doc/1/sentence/delete",
        data={"kind": "source", "sentence_id": src[2]},
    )
    assert response.status_code == 400
    body = response.get_data(as_text=True)
    assert "整页变空" in body
    assert "退回整次改动" in body
    assert "取消相应分页" in body
    # Names the responsible break's coordinates (the (3,2) break ending page 2).
    assert "原文第 3 句后 / 译文第 2 句后" in body

    # Nothing was changed: sentence, both breaks and all pairs remain.
    with db_of(client) as db:
        sources = db.execute(
            "SELECT position, text FROM source_sentence ORDER BY position"
        ).fetchall()
        breaks = db.execute(
            "SELECT k, t FROM page_break ORDER BY k, t"
        ).fetchall()
        pairs = db.execute("SELECT COUNT(*) FROM pair").fetchone()[0]
    assert [tuple(r) for r in sources] == [
        (1, "S1"), (2, "S2"), (3, "S3"), (4, "S4")
    ]
    assert [tuple(r) for r in breaks] == [(2, 2), (3, 2)]
    assert pairs == 3

    # The page still renders with its source-only middle page.
    layout = layout_json(client)
    assert len(layout["pages"]) == 3
    assert [len(page["rows"]) for page in layout["pages"]] == [2, 1, 1]
    html = client[0].get("/doc/1").get_data(as_text=True)
    assert "S3" in html


def test_delete_minimal_empty_source_page_rolls_back(client):
    add_sentence(client, "source", "唯一原文")
    add_sentence(client, "target", "唯一译文")
    src = sentence_ids(client, "source_sentence")

    # Break (1,0): page 1 is the source-only sentence; deleting it empties p1.
    assert client[0].post(
        "/doc/1/break", data={"k": 1, "t": 0}
    ).status_code == 302
    response = client[0].post(
        "/doc/1/sentence/delete",
        data={"kind": "source", "sentence_id": src[0]},
    )
    assert response.status_code == 400
    body = response.get_data(as_text=True)
    assert "取消相应分页" in body
    assert "原文第 1 句后 / 译文第 0 句后" in body
    with db_of(client) as db:
        assert db.execute("SELECT COUNT(*) FROM source_sentence").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM page_break").fetchone()[0] == 1


def test_delete_minimal_empty_target_page_rolls_back(client):
    add_sentence(client, "source", "唯一原文")
    add_sentence(client, "target", "唯一译文")
    tgt = sentence_ids(client, "target_sentence")

    # Break (0,1): page 1 is the target-only sentence; deleting it empties p1.
    assert client[0].post(
        "/doc/1/break", data={"k": 0, "t": 1}
    ).status_code == 302
    response = client[0].post(
        "/doc/1/sentence/delete",
        data={"kind": "target", "sentence_id": tgt[0]},
    )
    assert response.status_code == 400
    body = response.get_data(as_text=True)
    assert "取消相应分页" in body
    assert "原文第 0 句后 / 译文第 1 句后" in body
    with db_of(client) as db:
        assert db.execute("SELECT COUNT(*) FROM target_sentence").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM page_break").fetchone()[0] == 1


def test_delete_non_emptying_sentence_still_works_with_breaks(client):
    seed_paired_handout(client, n=4, break_k=2, break_t=2)
    src = sentence_ids(client, "source_sentence")
    # Delete S1 (position 1, before the 2/2 break): break shifts 2 -> 1.
    response = client[0].post(
        "/doc/1/sentence/delete",
        data={"kind": "source", "sentence_id": src[0]},
    )
    assert response.status_code == 302
    assert break_rows(client) == [(1, 1, 2)]
    layout = layout_json(client)
    assert page_source_unions(layout) == [[0], [1, 2]]  # S2 | S3,S4
    assert len(layout["pages"]) == 2


# --------------------------------------------------------------------------
# Updated-break validation of new correspondences + persistence
# --------------------------------------------------------------------------


def test_new_pair_validated_against_updated_breaks_after_insert(client):
    src, tgt = seed_paired_handout(client, n=4, break_k=2, break_t=2)
    # Insert a source at position 1 (before S1): break k shifts 2 -> 3.
    add_sentence(client, "source", "插入的首句", position=1)
    assert break_rows(client) == [(1, 3, 2)]

    # New source order indices: NEW=0, S1=1, S2=2, S3=3, S4=4.
    # Pair old S2 (id src[1], now index 2) with T3 (id tgt[2], index 2)
    # crosses the UPDATED break (3,2): (2 < 3 and 2 >= 2).  Under the old
    # stale coordinate (2,2) it would have looked safe.
    response = client[0].post(
        "/doc/1/pair",
        data={"source_id": src[1], "target_id": tgt[2]},
    )
    assert response.status_code == 400
    body = response.get_data(as_text=True)
    assert "跨过固定分页点" in body
    assert "原文第 3 句后 / 译文第 2 句后" in body
    assert pair_count(client) == 4  # rejected pair not written

    # The stored layout still honours the (3,2) break instead of falling back.
    layout = layout_json(client)
    assert len(layout["pages"]) == 2
    assert layout["pages"][0]["break"]["k"] == 3

    # A non-crossing new pair (NEW <-> T1) is accepted.
    new_src = sentence_ids(client, "source_sentence")[0]
    response = client[0].post(
        "/doc/1/pair",
        data={"source_id": new_src, "target_id": tgt[0]},
    )
    assert response.status_code == 302
    assert pair_count(client) == 5


def test_handout_persists_across_app_restart(client, tmp_path):
    application = client[1]
    seed_paired_handout(client, n=3, break_k=2, break_t=2)
    add_sentence(client, "source", "重启后仍在")
    db_file = application.config["DATABASE"]

    # Simulate a new process / gunicorn worker opening the same SQLite file.
    restarted = app_module.create_app(
        {"TESTING": True, "DATABASE": db_file}
    )
    with restarted.test_client() as new_client:
        response = new_client.get("/doc/1")
        assert response.status_code == 200
        body = response.get_data(as_text=True)
        assert "重启后仍在" in body
        layout = new_client.get("/doc/1/layout.json").get_json()
        assert layout["n_sources"] == 4
        assert layout["n_targets"] == 3
        assert len(layout["pages"]) == 2  # break (3,3) kept


def test_delete_with_overlapping_legacy_breaks_rolls_back_gracefully(client):
    """Non-monotone/overlapping stored breaks must not cause a 500.

    Directly insert a degenerate break set containing the (1,0)/(2,0) pair
    that would collide after shifting when source #2 is deleted, plus a
    crossing break (0,1) that makes the set non-monotone.  The route rolls
    the delete back and returns a 400 asking to tidy the breaks.
    """
    add_sentence(client, "source", "S1")
    add_sentence(client, "source", "S2")
    add_sentence(client, "target", "T1")
    src = sentence_ids(client, "source_sentence")
    with db_of(client) as db:
        db.execute(
            "INSERT INTO page_break (document_id, k, t) VALUES (1, 0, 1)"
        )
        db.execute(
            "INSERT INTO page_break (document_id, k, t) VALUES (1, 1, 0)"
        )
        db.execute(
            "INSERT INTO page_break (document_id, k, t) VALUES (1, 2, 0)"
        )
        db.commit()

    response = client[0].post(
        "/doc/1/sentence/delete",
        data={"kind": "source", "sentence_id": src[1]},
    )
    assert response.status_code == 400
    body = response.get_data(as_text=True)
    assert "重叠" in body or "冲突" in body
    # The delete was rolled back: S2 and all three breaks remain.
    with db_of(client) as db:
        assert db.execute(
            "SELECT COUNT(*) FROM source_sentence"
        ).fetchone()[0] == 2
        assert db.execute(
            "SELECT COUNT(*) FROM page_break"
        ).fetchone()[0] == 3


def test_non_monotone_new_break_is_rejected(client):
    for i in range(1, 4):
        add_sentence(client, "source", f"S{i}")
        add_sentence(client, "target", f"T{i}")
    # (1,3) is an internal break; no pairs means no crossing check fails.
    response = client[0].post("/doc/1/break", data={"k": 1, "t": 3})
    assert response.status_code == 302
    # (3,1) inverts the two coordinates relative to (1,3): impossible page order.
    response = client[0].post("/doc/1/break", data={"k": 3, "t": 1})
    assert response.status_code == 400
    assert "顺序冲突" in response.get_data(as_text=True)
    assert break_rows(client) == [(1, 1, 3)]
    # A later break sharing the same target cut is monotone and accepted.
    response = client[0].post("/doc/1/break", data={"k": 2, "t": 3})
    assert response.status_code == 302
    assert break_rows(client) == [(1, 1, 3), (2, 2, 3)]


def test_breaks_are_monotone_helper():
    assert layout.breaks_are_monotone(
        [{"k": 6, "t": 6}, {"k": 3, "t": 3}]
    ) is True  # sorting repairs entry order
    assert layout.breaks_are_monotone(
        [{"k": 1, "t": 3}, {"k": 3, "t": 1}]
    ) is False
