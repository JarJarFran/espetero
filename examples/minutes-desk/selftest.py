# SPDX-License-Identifier: MIT
"""python selftest.py: the check and the scorer on lists made from the key (right) and on the same lists with faults."""
import re
import sys
import tempfile
from pathlib import Path

root = Path(__file__).parent
sys.path[:0] = [str(root), str(root / "skill/minutes-desk/scripts")]
from docx import Document  # noqa: E402
import minutes, score  # noqa: E401,E402
from cases import CASES  # noqa: E402

LABEL = {r"^(?!.*collect).*borrow": "borrow tables", r"collect|\bvan\b": "collect tables with the van"}
assert minutes.clock_times("by 5.30pm, 09:00 or noon")[0] == {"17:30", "09:00", "12:00"}
assert score.due("5 pm on Fri 12 Mar") == (12, 3, "17:00") and score.due("March 12, 2027") == (12, 3, None) and score.due("not stated") is None
bad = 0
for name, case in CASES.items():
    folder = Path(tempfile.mkdtemp())
    doc = Document()
    for i, line in enumerate(case["text"]):
        doc.add_paragraph(line, style="Title" if i == 0 else None)
    doc.save(folder / "m.docx")
    rows = []
    for k in case["key"]:
        due = k["due"]
        label = LABEL.get(k["match"], k["match"].split("|")[0])
        rows.append({"action": label, "owner": k["owner"][0] or "not stated", "status": "confirmed" if k["status"] == "any" else k["status"],
                     "deadline": f"{due[2] + ' on ' if due[2] else ''}{due[0]} {minutes.MONTHS[due[1] - 1].title()}" if due else "not stated",
                     "quote": case["text"][k["paragraph"] - 1], "paragraph": f"body/{k['paragraph']}"})
    result = minutes.action_list(folder / "m.docx", rows, str(folder / "ok.xlsx"))
    s = score.score(folder / "ok.xlsx", case)
    bad += s["right"] != s["actions"]
    print(f"{name}: key list {s['right']}/{s['actions']}, flags {[(f['row'], f['why']) for f in result['to_review']]}")
    faults = [dict(r) for r in rows]
    faults[0]["quote"] = "We all agreed to do this soon."
    faults[1]["deadline"] = "31 October"
    faults[2]["owner"] = "Zelda"
    flagged = {f["row"] for f in minutes.action_list(folder / "m.docx", faults, str(folder / "bad.xlsx"))["to_review"]}
    bad += not {1, 2, 3} <= flagged
sys.exit(bad)
