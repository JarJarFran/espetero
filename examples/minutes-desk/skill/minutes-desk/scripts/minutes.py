# SPDX-License-Identifier: MIT
"""Action list from meeting minutes: the model proposes rows, this file checks each one against the
minutes and writes the workbook. Nothing here corrects a row's content; a row that cannot be
confirmed says REVIEW and why."""
import re
from pathlib import Path

from docx import Document
from docx.text.paragraph import Paragraph
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
AGREED = re.compile(r"\b(agreed|agrees|approved|accepted|confirmed|decided|go ahead|yes|ok|okay|fine|settled)\b", re.I)
UNDECIDED = re.compile(r"\b(not (?:yet )?(?:agreed|approved|confirmed|decided|sure)|no decision|undecided|to be decided|pending|let us (?:decide|ask|see)|"
                       r"needs? (?:the |an? )?(?:approval|budget)|before (?:I|we) (?:say yes|decide|agree)|(?:could|should|shall) we|we could|would like|what about|"
                       r"maybe|perhaps|leave it open|come back to (?:it|this)|next (?:meeting|time)|parked?)\b", re.I)
NONE = re.compile(r"^\W*(not stated|none|n/?a|unknown|tbd|-)?\W*$", re.I)
STOP = set("the a an and or of to in on at by for with from is are be will it its this that we i you our as not".split())


def blocks(file):
    """Paragraphs with the locators the harness's own reader gives (body/N)."""
    return {f"body/{i}": b.text for i, b in enumerate(Document(str(file)).iter_inner_content(), 1) if isinstance(b, Paragraph)}


def headings(file):
    return {f"body/{i}" for i, b in enumerate(Document(str(file)).iter_inner_content(), 1)
            if isinstance(b, Paragraph) and re.match(r"(Title|Heading)", b.style.name or "")}


def order(locator):
    return int(locator.split("/")[1]) if re.fullmatch(r"body/\d+", locator) else 0


def plain(text):
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-")
    return re.sub(r"\s+", " ", text).strip().casefold()


def content_words(text):
    return {w for w in re.findall(r"[a-z]{4,}", plain(text)) if w not in STOP and w not in MONTHS and w not in DAYS}


def clock_times(text):
    """(times as HH:MM, the text without them): 17:00, 5 pm, 5.30pm, noon, midnight."""
    times = set()

    def take(m):
        hour, minute, half = int(m[1]), m[2] or "00", (m[3] or "").replace(".", "")
        if half:
            hour = hour % 12 + (12 if half == "pm" else 0)
        times.add(f"{hour:02d}:{minute}")
        return " "

    text = plain(text)
    text = re.sub(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)(?![a-z])", take, text)
    text = re.sub(r"\b(\d{1,2}):(\d{2})()\b", take, text)
    for word, value in (("noon", "12:00"), ("midday", "12:00"), ("midnight", "00:00")):
        if re.search(rf"\b{word}\b", text):
            times.add(value)
    return times, text


def date_tokens(text):
    """Clock times, day numbers and month names; weekdays only when there is no day number. Years are left out:
    minutes give the year once, at the top."""
    times, rest = clock_times(text)
    names = set()
    for a, b in re.findall(r"\b(\d{1,2})/(\d{1,2})\b", rest):
        names |= {MONTHS[int(n) - 1] for n in (a, b) if 1 <= int(n) <= 12}
    numbers = {str(int(n)) for n in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", rest)}
    names |= {n for n in MONTHS if re.search(rf"\b(?:{n}|{n[:3]}|{n[:4]})\b", rest)}
    days = {n for n in DAYS if re.search(rf"\b(?:{n}|{n[:3]}|{n[:4]})\b", rest)}
    return times | numbers | names, days


def check(row, text):
    """(paragraph, reasons): where the quote is, and why the row needs a person (empty: confirmed)."""
    why, where, quote = [], row["paragraph"], plain(row["quote"]).strip('"').rstrip(".")
    if not quote or quote not in plain(text.get(where, "")):
        found = [k for k, t in text.items() if quote and quote in plain(t)]
        if len(found) == 1:
            where = found[0]
        else:
            why.append("the quote is not in the minutes, word for word")
    source = text.get(where, "")
    if NONE.match(row["owner"]):
        said = re.match(r"\s*([A-Z][\w'-]+)[^:]{0,40}:\s.*?\bI(?: will|'ll)\b", source)
        if said:
            why.append(f"no owner, but {said.group(1)} says \"I will\" there")
    else:
        names = [w for w in re.findall(r"[A-Z][\w'-]+", row["owner"])] or [row["owner"]]
        missing = [n for n in names if plain(n) not in plain(source)]
        if missing:
            why.append(f"owner {', '.join(missing)} is not in {where}")
    if not NONE.match(row["deadline"]):
        (want, want_days), (have, have_days) = date_tokens(row["deadline"]), date_tokens(source)
        if not want and not want_days:
            why.append(f"deadline {row['deadline']!r} is not a date")
        elif want - have or (not want and want_days - have_days):
            why.append(f"deadline {row['deadline']!r} is not in {where}")
    elif re.search(r"\bby (?:the )?(?:\d|noon|%s)" % "|".join(DAYS + MONTHS), plain(source)):
        why.append(f"no deadline, but {where} says \"by ...\"")
    undecided, agreed = UNDECIDED.search(source), AGREED.search(source)
    if row["status"] == "confirmed" and (undecided or not agreed):
        why.append(f"marked confirmed, but {where} " + (f"says \"{undecided.group(0)}\"" if undecided else "has no word of agreement"))
    if row["status"] == "pending" and agreed and not undecided:
        why.append(f"marked pending, but {where} says \"{agreed.group(0)}\"")
    return where, why


def action_list(minutes, rows, output, base=None, replace_existing=False):
    target = Path(output) if Path(output).is_absolute() else Path(base or ".") / output
    if target.exists() and not replace_existing:
        raise ValueError(f"{output} exists from before this task. Choose another name.")
    text, titles = blocks(minutes), headings(minutes)
    checked = [(row, *check(row, text)) for row in rows]
    cited = {where for _, where, _ in checked}
    # Every paragraph no row cites, not only those that sound like a commitment: the reader decides.
    left_out = [k for k, t in text.items() if k not in cited and t.strip() and k not in titles]
    for n, (row, where, why) in enumerate(checked, 1):
        words = content_words(row["action"])
        for m, (other, there, _) in enumerate(checked, 1):
            shared = words & content_words(other["action"])
            if m != n and there != where and len(shared) >= 2:
                why.append(f"row {m} looks like the same action")
        again = [k for k in left_out if order(k) > order(where) and len(words & content_words(text[k])) >= 2]
        if again:
            why.append(f"{', '.join(again)} speaks of this again")

    book = Workbook()
    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    amber, green, head = (PatternFill("solid", fgColor=c) for c in ("FFE699", "E2EFDA", "D9E1F2"))

    def sheet(ws, header, widths):
        ws.append(header)
        for cell, width in zip(ws[1], widths):
            cell.font, cell.fill = bold, head
            ws.column_dimensions[cell.column_letter].width = width
        ws.freeze_panes = "A2"

    lines = {key: i for i, key in enumerate(text, 2)}  # paragraph -> its line in the Minutes sheet
    actions = book.active
    actions.title = "Actions"
    sheet(actions, ["#", "Action", "Owner", "Deadline", "Status", "Quote", "Paragraph", "Check", "Why"], [4, 38, 18, 22, 11, 52, 11, 9, 44])
    for n, (row, where, why) in enumerate(checked, 1):
        actions.append([n, row["action"], row["owner"], row["deadline"], row["status"], row["quote"], where, "REVIEW" if why else "OK", "; ".join(why)])
        line = actions[actions.max_row]
        line[7].fill = amber if why else green
        if where in lines:
            line[6].hyperlink = f"#Minutes!A{lines[where]}"
            line[6].font = Font(color="0563C1", underline="single")
    review = book.create_sheet("To review")
    sheet(review, ["What", "Where", "Why", "Decision (yours)"], [44, 12, 60, 30])
    for n, (row, where, why) in enumerate(checked, 1):
        if why:
            review.append([f"Row {n}: {row['action']}", where, "; ".join(why), None])
    for key in left_out:
        review.append(["Left out: is that right?", key, text[key], None])
    if review.max_row == 1:
        review.append(["Nothing flagged", None, "Every row matches the minutes. The check does not judge meaning: read the rows once.", None])
    source = book.create_sheet("Minutes")
    sheet(source, ["Paragraph", "Text", "Rows"], [11, 110, 10])
    for key, value in text.items():
        source.append([key, value, ", ".join(str(n) for n, (_, where, _) in enumerate(checked, 1) if where == key)])
    for ws in book:
        for line in ws.iter_rows(min_row=2):
            for cell in line:
                cell.alignment = wrap
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    cell.data_type = "s"  # text from the minutes is never a formula
    target.parent.mkdir(parents=True, exist_ok=True)
    book.save(target)
    return {"rows": len(checked), "confirmed_by_check": sum(not why for *_, why in checked),
            "to_review": [{"row": n, "action": row["action"], "why": why} for n, (row, _, why) in enumerate(checked, 1) if why],
            "left_out": [{"paragraph": k, "text": text[k][:240]} for k in left_out]}
