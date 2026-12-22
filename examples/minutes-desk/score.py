# SPDX-License-Identifier: MIT
"""python score.py RUN_DIR [--json]: every output/actions.xlsx under RUN_DIR/ARM/ws/CASE-N against the key of cases.py.

An action is right when at least one row matches it and every row that matches it has the right owner, deadline
and status (a stale row beside the final one is wrong). An extra row matches no action of the key. A quote counts
when it is in the minutes word for word. Marks: how many wrong rows, and how many right ones, do not say OK (REVIEW or OPEN in the skill's
own Check column; rows of the other arm are put through the same check here). Unlisted: missing actions whose
paragraph the "To review" sheet does not name either, so nothing tells the user."""
import datetime
import json
import re
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).parent / "skill/minutes-desk/scripts"))
from minutes import MONTHS, NONE, check, clock_times, mark, plain  # noqa: E402
from cases import CASES as FIRST  # noqa: E402
from cases_heldout import CASES as HELDOUT  # noqa: E402
try:
    from cases_fresh import CASES as FRESH  # noqa: E402
except ImportError:
    FRESH = {}

CASES = {**FIRST, **HELDOUT, **FRESH}

COLUMNS = ("action", "owner", "deadline", "status", "quote", "paragraph")


def rows_of(file):
    """Rows of the first sheet whose header names an action, an owner and a deadline."""
    for ws in load_workbook(file, data_only=True):
        header = None
        rows = []
        for line in ws.iter_rows(values_only=True):
            cells = ["" if c is None else c for c in line]
            low = [str(c).strip().lower() for c in cells]
            if header is None:
                if "action" in low and "owner" in low and "deadline" in low:
                    header = {c: low.index(c) for c in COLUMNS if c in low}
                    if "check" in low:
                        header["check"] = low.index("check")
                continue
            if any(low):
                rows.append({c: cells[i] for c, i in header.items()})
        if header:
            return rows
    return None


def reviewed(file):
    """Paragraphs the workbook's "To review" sheet names."""
    book = load_workbook(file, data_only=True)
    if "To review" not in book.sheetnames:
        return set()
    return {str(c) for line in book["To review"].iter_rows(values_only=True) for c in line if re.fullmatch(r"body/\d+", str(c or ""))}


def due(value):
    """(day, month, "HH:MM" or None), None for not stated, "?" for what this cannot read."""
    if isinstance(value, datetime.datetime):
        return value.day, value.month, value.strftime("%H:%M") if (value.hour or value.minute) else None
    if isinstance(value, datetime.date):
        return value.day, value.month, None
    text = plain(str(value))
    if NONE.match(text):
        return None
    times, rest = clock_times(re.sub(r"(\d{1,2}:\d{2}):\d{2}\b", r"\1", text))
    time = min(times) if times else None
    if m := re.search(r"\b(20\d\d)-(\d\d)-(\d\d)", rest):
        return int(m[3]), int(m[2]), time
    if m := re.search(r"\b(\d{1,2})/(\d{1,2})/20\d\d\b", rest):
        return int(m[1]), int(m[2]), time
    if m := re.fullmatch(r"\s*(\d{1,2})/(\d{1,2})\s*", rest):
        return int(m[1]), int(m[2]), time
    month = next((i for i, n in enumerate(MONTHS, 1) if re.search(rf"\b({n}|{n[:3]}|{n[:4]})\b", rest)), None)
    day = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", rest)
    return (int(day[1]), month, time) if month and day else "?"


def row_right(row, key):
    owner = str(row.get("owner", ""))
    named = "" if NONE.match(owner) else owner
    owner_ok = any((not named) if want == "" else plain(want) in plain(named) for want in key["owner"])
    got = due(row.get("deadline", ""))
    due_ok = got == key["due"] or bool(key.get("due_also") and re.search(key["due_also"], plain(str(row.get("deadline", "")))))
    status_ok = key["status"] == "any" or key["status"] in plain(str(row.get("status", "")))
    return {"owner": owner_ok, "deadline": due_ok, "status": status_ok}


def score(file, case):
    text = {f"body/{i}": t for i, t in enumerate(case["text"], 1)}
    rows = rows_of(file)
    if rows is None:
        return {"error": "no sheet with Action, Owner and Deadline"}
    out = {"actions": len(case["key"]), "right": 0, "missing": [], "wrong": [], "extra": [], "rows": len(rows), "quotes": 0,
           "unlisted": [], "to_read": 0, "wrong_rows": 0, "wrong_flagged": 0, "right_rows": 0, "right_flagged": 0, "wrong_open": 0, "right_open": 0}
    verdict, listed = {}, reviewed(file)
    for key in case["key"]:
        hits = [i for i, r in enumerate(rows) if re.search(key["match"], plain(str(r.get("action", ""))))]
        tests = {i: row_right(rows[i], key) for i in hits}
        for i, t in tests.items():
            verdict[i] = verdict.get(i, True) and all(t.values())
        if not hits:
            out["missing"].append(key["match"])
            if f"body/{key['paragraph']}" not in listed:
                out["unlisted"].append(key["match"])
        elif all(all(t.values()) for t in tests.values()):
            out["right"] += 1
        else:
            out["wrong"].append({"action": key["match"], "fields": sorted({f for t in tests.values() for f, ok in t.items() if not ok})})
    out["to_read"] = len(listed)
    for i, r in enumerate(rows):
        quote = plain(str(r.get("quote", ""))).strip('"').rstrip(".")
        out["quotes"] += bool(quote) and any(quote in plain(t) for t in text.values())
        if i not in verdict:
            if case.get("neutral") and re.search(case["neutral"], plain(str(r.get("action", "")) + str(r.get("quote", "")))):
                continue
            out["extra"].append(str(r.get("action", "")))
            verdict[i] = False
        if "check" in r:  # the skill's own column, as the user sees it
            said = str(r["check"]).strip().upper()
        else:
            row = {k: str(r.get(k, "")) or "not stated" for k in COLUMNS}
            said = mark(row, check(row, text)[1])
        side = "right" if verdict[i] else "wrong"
        out[side + "_rows"] += 1
        out[side + "_flagged"] += said != "OK"
        out[side + "_open"] += said == "OPEN"
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    table = {}
    for arm in sorted(p for p in root.iterdir() if (p / "ws").is_dir()):
        for ws in sorted((arm / "ws").iterdir()):
            file = ws / "output/actions.xlsx"
            case = CASES[ws.name.rsplit("-", 1)[0]]
            table.setdefault(arm.name, {})[ws.name] = score(file, case) if file.is_file() else {"error": "no output/actions.xlsx", "actions": len(case["key"])}
    if "--json" in sys.argv:
        print(json.dumps(table, indent=1))
        sys.exit()
    for arm, runs in table.items():
        print(f"\n{arm}")
        for name, r in runs.items():
            print(f"  {name:18s}", r["error"] if "error" in r else f"{r['right']}/{r['actions']} right, missing {r['missing']} (unlisted {len(r['unlisted'])}), wrong {[(w['action'], w['fields']) for w in r['wrong']]}, extra {r['extra']}")
        good = [r for r in runs.values() if "error" not in r]
        total = lambda k: sum(r[k] if isinstance(r[k], int) else len(r[k]) for r in good)
        print(f"  TOTAL files {len(good)}/{len(runs)}; actions right {total('right')}/{sum(r['actions'] for r in runs.values())}; missing {total('missing')} ({total('unlisted')} not listed for review); wrong {total('wrong')}; "
              f"extra rows {total('extra')}; quotes word for word {total('quotes')}/{total('rows')}; "
              f"check marks {total('wrong_flagged')}/{total('wrong_rows')} wrong rows (OPEN {total('wrong_open')}) and {total('right_flagged')}/{total('right_rows')} right rows (OPEN {total('right_open')}); paragraphs to review {total('to_read')}")
