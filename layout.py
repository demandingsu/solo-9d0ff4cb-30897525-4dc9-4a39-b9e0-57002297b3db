"""Optimal two-column fitting for bilingual lecture notes.

A layout is a monotone "staircase" of boundary points
``(k, t)`` where ``k`` is the number of source sentences already placed
above the boundary and ``t`` is the number of translation sentences already
placed above it.  A boundary is *safe* exactly when no correspondence crosses
it:

    no pair (i, j) with i < k and j >= t, and
    no pair (i, j) with i >= k and j < t.

Rows are the rectangles between consecutive safe boundary points.  A row is a
contiguous range in each column and may have an empty side.  Every pair's two
sentences lie in the same row.  The number of rows is maximised, which is the
same as finding the longest chain of safe boundary points from ``(0, 0)`` to
``(n, m)``.

Fixed page breaks are safe boundary points that must occur in the chain.  They
split the problem into independent rectangles: each page is fitted as finely
as possible on its own.
"""

from __future__ import annotations

from bisect import bisect_right


class LayoutError(ValueError):
    """Raised when a stored page break is crossed by a correspondence."""


def crossing_breaks(edges, breaks):
    """Return the page breaks crossed by at least one edge.

    ``edges`` is an iterable of ``(source_index, target_index)`` and
    ``breaks`` is an iterable of dicts/objects with ``k`` and ``t``.
    """
    crossed = []
    for source_index, target_index in edges:
        for brk in breaks:
            k = brk["k"]
            t = brk["t"]
            if (source_index < k and target_index >= t) or (
                source_index >= k and target_index < t
            ):
                if brk not in crossed:
                    crossed.append(brk)
    return crossed


def _prepare_intervals(a, b, edges):
    """For every source cut k in [0, a] return the safe translation-cut range.

    A translation cut t is safe at source cut k iff

        t > max{ j : (i, j) edge, i < k }   (or no such edge)
        t <= min{ j : (i, j) edge, i >= k } (or no such edge)

    Both bounds are monotone non-decreasing in k, so the safe points form a
    drifting corridor.
    """
    prefix_max = [-1] * (a + 1)
    suffix_min = [b] * (a + 1)

    edges_by_source = [[] for _ in range(a)]
    for i, j in edges:
        edges_by_source[i].append(j)

    running = -1
    for k in range(a + 1):
        prefix_max[k] = running
        if k < a:
            for j in edges_by_source[k]:
                if j > running:
                    running = j

    running = b
    for k in range(a, -1, -1):
        suffix_min[k] = running
        if k > 0:
            for j in edges_by_source[k - 1]:
                if j < running:
                    running = j

    return prefix_max, suffix_min


def max_chain(a, b, edges):
    """Longest safe-boundary chain in rectangle [0,a] x [0,b].

    Returns a list of boundary points including (0, 0) and (a, b).  The
    number of fitting rows is ``len(chain) - 1``.
    """
    if a == 0 and b == 0:
        return [(0, 0)]

    prefix_max, suffix_min = _prepare_intervals(a, b, edges)
    safe_lo = [m + 1 if m >= 0 else 0 for m in prefix_max]
    safe_hi = suffix_min

    neg_inf = float("-inf")
    dp = [[neg_inf] * (b + 1) for _ in range(a + 1)]
    prev = [[None] * (b + 1) for _ in range(a + 1)]

    # Prefix maxima over previous source cuts, for every translation cut.
    pref_val = [neg_inf] * (b + 1)
    pref_coord = [None] * (b + 1)

    for k in range(a + 1):
        lo = safe_lo[k]
        hi = safe_hi[k]
        row_best_val = neg_inf
        row_best_coord = None
        next_val = [neg_inf] * (b + 1)
        next_coord = [None] * (b + 1)

        safe_end = min(hi, b)
        for t in range(b + 1):
            if lo <= t <= safe_end:
                if k == 0 and t == 0:
                    value = 1
                    parent = None
                else:
                    value = neg_inf
                    parent = None
                    if pref_val[t] > neg_inf:
                        value = pref_val[t]
                        parent = pref_coord[t]
                    if row_best_val > value:
                        value = row_best_val
                        parent = row_best_coord
                    if value > neg_inf:
                        value += 1
                if value > neg_inf:
                    dp[k][t] = value
                    prev[k][t] = parent
                    if value > row_best_val:
                        row_best_val = value
                        row_best_coord = (k, t)

            # Prefix best over source cuts <= k and translation cuts <= t.
            next_val[t] = pref_val[t]
            next_coord[t] = pref_coord[t]
            if row_best_val > next_val[t]:
                next_val[t] = row_best_val
                next_coord[t] = row_best_coord

        pref_val = next_val
        pref_coord = next_coord

    if dp[a][b] == neg_inf:  # Should be unreachable: (a,b) is always safe.
        raise LayoutError("no monotone boundary chain reaches the page end")

    chain = []
    k, t = a, b
    while True:
        chain.append((k, t))
        parent = prev[k][t]
        if parent is None:
            break
        k, t = parent
    chain.reverse()
    if chain[0] != (0, 0):
        raise LayoutError("internal error: chain does not start at (0, 0)")
    return chain


def _safe_break(edges, k, t):
    for i, j in edges:
        if (i < k and j >= t) or (i >= k and j < t):
            return False
    return True


def compute_layout(n_sources, n_targets, edges, breaks=()):
    """Compute the finest legal layout, honouring fixed page breaks.

    Parameters
    ----------
    n_sources, n_targets : int
        Number of sentences in each column.
    edges : iterable of (source_index, target_index)
        Correspondence pairs, indices zero-based in original order.
    breaks : iterable of {"id", "k", "t"}
        Fixed page breaks.  Each must be a safe boundary.

    Returns
    -------
    dict with keys:
        ``pages``: list of ``{"rows": [...], "break": break_or_None}``;
        each row is ``(source_indices, target_indices)``;
        ``break`` is the break ending that page (None for the last page);
        ``boundaries``: all boundary points of the global chain;
        ``row_count``: total number of rows.
    """
    if n_sources < 0 or n_targets < 0:
        raise ValueError("sentence counts must be non-negative")

    edge_list = list(edges)
    break_list = collapsed_breaks(n_sources, n_targets, breaks)

    for brk in break_list:
        if not _safe_break(edge_list, brk["k"], brk["t"]):
            raise LayoutError(
                "page break at source %d / target %d is crossed by a correspondence"
                % (brk["k"], brk["t"])
            )

    points = [(0, 0)]
    pages = []
    current_start_s, current_start_t = 0, 0

    ordered = sorted(break_list, key=lambda brk: (brk["k"], brk["t"]))
    previous_k = previous_t = -1
    for brk in ordered:
        if brk["k"] < previous_k or brk["t"] < previous_t:
            raise LayoutError(
                "page breaks are not in monotone order (breaks at source %d / target %d)"
                % (brk["k"], brk["t"])
            )
        previous_k, previous_t = brk["k"], brk["t"]

    for brk in ordered:
        k1, t1 = brk["k"], brk["t"]
        k0, t0 = current_start_s, current_start_t
        local_edges = [
            (i - k0, j - t0)
            for i, j in edge_list
            if k0 <= i < k1 and t0 <= j < t1
        ]
        # Any edge not fully inside would cross one of the two safe
        # boundaries; _safe_break above has already excluded that.
        local = max_chain(k1 - k0, t1 - t0, local_edges)
        rows = [
            (
                list(range(k0 + a, k0 + c)),
                list(range(t0 + b_, t0 + d)),
            )
            for (a, b_), (c, d) in zip(local, local[1:])
        ]
        pages.append({"rows": rows, "break": brk})
        points.extend((k0 + a, t0 + b_) for a, b_ in local[1:])
        current_start_s, current_start_t = k1, t1

    k0, t0 = current_start_s, current_start_t
    local_edges = [
        (i - k0, j - t0)
        for i, j in edge_list
        if k0 <= i < n_sources and t0 <= j < n_targets
    ]
    local = max_chain(n_sources - k0, n_targets - t0, local_edges)
    rows = [
        (
            list(range(k0 + a, k0 + c)),
            list(range(t0 + b_, t0 + d)),
        )
        for (a, b_), (c, d) in zip(local, local[1:])
    ]
    pages.append({"rows": rows, "break": None})
    points.extend((k0 + a, t0 + b_) for a, b_ in local[1:])

    row_count = sum(len(page["rows"]) for page in pages)
    return {
        "pages": pages,
        "boundaries": points,
        "row_count": row_count,
        "breaks": ordered,
    }


def breaks_are_monotone(breaks):
    """True when the break points form one non-decreasing page sequence.

    Fixed printed pages are ordered in both columns, so after sorting by
    ``(k, t)`` neither coordinate may decrease (the same invariant
    ``compute_layout`` enforces).
    """
    previous_k = previous_t = -1
    for brk in sorted(breaks, key=lambda b: (b["k"], b["t"])):
        k, t = brk["k"], brk["t"]
        if k < previous_k or t < previous_t:
            return False
        previous_k, previous_t = k, t
    return True


def collapsed_breaks(n_sources, n_targets, breaks):
    """Normalise breaks: drop ones at the outer corners, merge duplicates.

    A break at (0,0) or (n,m) would produce a page with no rows and is not a
    meaningful printed page boundary.
    """
    result = []
    seen = set()
    for brk in breaks:
        k, t = brk["k"], brk["t"]
        if not (0 <= k <= n_sources and 0 <= t <= n_targets):
            raise LayoutError("page break is outside the sentence range")
        if (k, t) in ((0, 0), (n_sources, n_targets)):
            continue
        if (k, t) in seen:
            continue
        seen.add((k, t))
        result.append(brk)
    return result


# --------------------------------------------------------------------------
# Keeping fixed page breaks aligned with sentences across insert/delete
# --------------------------------------------------------------------------
#
# A break ``(k, t)`` is a cut after ``k`` source and ``t`` target sentences.
# When one sentence is inserted or deleted in one column at 1-based position
# ``p`` (zero-based index ``p - 1``), a cut strictly after that index
# (``coord >= p``) moves by +/-1; cuts at or before the edit gap stay put.
# This keeps every surviving sentence on its original fixed page and, for an
# insertion right at a page boundary (``coord == p - 1``), places the new
# sentence on the page of the sentence it was inserted before.


def _coord(brk, column):
    return brk["k"] if column == "source" else brk["t"]


def _with_coord(brk, column, value):
    new_brk = dict(brk)
    if column == "source":
        new_brk["k"] = value
    else:
        new_brk["t"] = value
    return new_brk


def shift_breaks_for_insert(breaks, column, position):
    """Return copies of ``breaks`` with coordinates shifted for an insert.

    The new sentence takes 1-based slot ``position`` (it is inserted before the
    sentence currently at that position; ``position == n + 1`` is an append).
    A break cut in the edited column at ``coord >= position`` shifts one count
    later so the break remains anchored to the same original sentences; all
    other breaks are unchanged.  The input list/dicts are not modified.
    """
    if column not in ("source", "target"):
        raise ValueError("column must be 'source' or 'target'")
    return [
        _with_coord(
            brk,
            column,
            _coord(brk, column) + 1
            if _coord(brk, column) >= position
            else _coord(brk, column),
        )
        for brk in breaks
    ]


def shift_breaks_for_delete(breaks, column, position):
    """Return copies of ``breaks`` with coordinates shifted for a delete.

    ``position`` is the 1-based position of the sentence being removed.  A
    break cut in the edited column at ``coord >= position`` shifts one count
    earlier; the shift is the exact inverse of
    :func:`shift_breaks_for_insert` for the sentence that was inserted.  The
    input list/dicts are not modified.
    """
    if column not in ("source", "target"):
        raise ValueError("column must be 'source' or 'target'")
    return [
        _with_coord(
            brk,
            column,
            _coord(brk, column) - 1
            if _coord(brk, column) >= position
            else _coord(brk, column),
        )
        for brk in breaks
    ]


def find_emptied_page_on_delete(n_sources, n_targets, breaks, column, position):
    """Check whether deleting one sentence empties a fixed-delimited page.

    The deleted sentence belongs to exactly one segment of the fixed
    pagination (the rectangle between two consecutive break points, or between
    the start/end and the first/last break).  The coordinate shift performed
    by :func:`shift_breaks_for_delete` removes the deleted sentence from that
    segment only; every other segment keeps its sentence counts.  A page is
    empty only when it holds no sentence in *either* column -- a page with
    sentences in just one column is still valid (one side may be blank).

    Returns a description dict (including ``responsible_break``, the break the
    teacher should cancel first) when the deletion would empty a page, or
    ``None`` when the deletion is allowed.
    """
    if column not in ("source", "target"):
        raise ValueError("column must be 'source' or 'target'")
    n_edited = n_sources if column == "source" else n_targets
    if not (1 <= position <= n_edited):
        raise ValueError("deletion position is outside the sentence range")
    if not breaks:
        return None

    ordered = sorted(breaks, key=lambda brk: (brk["k"], brk["t"]))
    source_cuts = [0] + [brk["k"] for brk in ordered] + [n_sources]
    target_cuts = [0] + [brk["t"] for brk in ordered] + [n_targets]
    # Well-formed fixed pagination is monotone in both columns (the same
    # invariant compute_layout enforces).  A non-monotone stored set cannot
    # define pages; leave the delete decision to the normal render path.
    if any(source_cuts[i] > source_cuts[i + 1] for i in range(len(source_cuts) - 1)):
        return None
    if any(target_cuts[i] > target_cuts[i + 1] for i in range(len(target_cuts) - 1)):
        return None
    edited_cuts = source_cuts if column == "source" else target_cuts
    other_cuts = target_cuts if column == "source" else source_cuts

    index = position - 1
    # Non-decreasing cuts; bisect_right picks the segment containing ``index``
    # even when consecutive breaks share a coordinate in this column.
    page = bisect_right(edited_cuts, index) - 1
    if not (0 <= page < len(ordered) + 1):
        return None

    edited_count = edited_cuts[page + 1] - edited_cuts[page]
    other_count = other_cuts[page + 1] - other_cuts[page]
    if edited_count < 1:
        # The located segment does not actually contain the sentence; defensive.
        return None
    edited_after = edited_count - 1
    other_after = other_count
    if edited_after > 0 or other_after > 0:
        return None

    ending_break = ordered[page] if page < len(ordered) else None
    starting_break = ordered[page - 1] if page > 0 else None
    # The break rendered at the end of this page is the natural one to cancel;
    # for the final page there is no ending break, so name the last fixed
    # break that opens it.
    responsible_break = ending_break or starting_break
    return {
        "page_number": page + 1,
        "column": column,
        "position": position,
        "source_count": source_cuts[page + 1] - source_cuts[page],
        "target_count": target_cuts[page + 1] - target_cuts[page],
        "starting_break": starting_break,
        "ending_break": ending_break,
        "responsible_break": responsible_break,
    }
