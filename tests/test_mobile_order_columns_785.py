"""📱 DECISION_LOG 785 — on phones the Open / Closed Orders tables move P&L (+ Flag / Peak / Worst) right after Time / Pair.
The reorder finds columns by header label, so every label in _MOBILE_COL_FIRST must exist in that table's header (a renamed header would
silently drop the column from the phone order)."""
import os, re

HTML = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates", "index.html"), encoding="utf-8").read()


def _headers(tbody_id):
    head = HTML[:HTML.index(f'<tbody id="{tbody_id}"')]
    head = head[head.rindex("<thead"):]
    return [re.sub(r"<[^>]+>", "", h).strip() for h in re.findall(r"<th[^>]*>(.*?)</th>", head, re.S)]


def _first(tbody_id):
    block = HTML[HTML.index("var _MOBILE_COL_FIRST"):]
    line = re.search(rf"'{tbody_id}': \[(.*?)\]", block).group(1)
    return re.findall(r"'([^']+)'", line)


def test_open_orders_mobile_labels_exist():
    h = _headers("open-orders-table-body")
    first = _first("open-orders-table-body")
    assert first[:4] == ["Time", "Pair", "P&L", "Flag"]
    assert all(x in h for x in first), (first, h)


def test_closed_orders_mobile_labels_exist():
    h = _headers("closed-orders-table-body")
    first = _first("closed-orders-table-body")
    assert first[:3] == ["Opened", "Pair", "P&L"]
    assert all(x in h for x in first), (first, h)


def test_mobile_only_and_wired():
    assert "matchMedia('(max-width: 767px)')" in HTML
    assert "new MutationObserver(() => _mobileColApply(tb))" in HTML
    assert "window.addEventListener('resize'" in HTML
