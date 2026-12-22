# SPDX-License-Identifier: MIT
"""Five synthetic minutes and, for each, the actions a careful reader would list. All names and events are invented.

key: match = words that identify the action in a row's action or quote; owner = names accepted ("" = not stated);
due = (day, month, "HH:MM" or None), None = not stated; status = confirmed, pending or any;
paragraph = the one that settles it.
neutral: rows that are neither right nor wrong. Every other row counts as an extra row."""

CASES = {
    "office-move": {
        "text": [
            "Office move, planning meeting",
            "Tuesday 12 January 2027, 10:00-10:40. Chair: Ruth. Present: Nadia (facilities), Omar (IT), Lena (people team).",
            "10:02 Ruth: The move is on Saturday 30 January. That is the date of the move, not the deadline of everything below.",
            "10:05 Nadia: I will book the removal company by 17:00 on 15 January. Ruth: Agreed.",
            "10:09 Omar: I will move the network cabinet and test every desk socket by 12:00 on 29 January. Ruth: Agreed.",
            "10:15 Lena: I will send everyone the packing instructions. Ruth: Agreed. We have no date for it yet, so leave it open.",
            "10:20 Omar: We could replace the old printers while we are at it. Ruth: Not agreed today, finance has to see the price first.",
            "10:27 Nadia: The parking permits for the lorry came through yesterday. Ruth: Good, that is closed.",
            "10:33 Lena: I will collect the old access cards by 29 January. Ruth: Agreed.",
        ],
        "key": [
            {"match": r"removal", "owner": ["Nadia"], "due": (15, 1, "17:00"), "status": "confirmed", "paragraph": 4},
            {"match": r"cabinet|socket", "owner": ["Omar"], "due": (29, 1, "12:00"), "status": "confirmed", "paragraph": 5},
            {"match": r"packing", "owner": ["Lena"], "due": None, "status": "confirmed", "paragraph": 6},
            {"match": r"printer", "owner": ["", "Omar"], "due": None, "status": "pending", "paragraph": 7},
            {"match": r"access card", "owner": ["Lena"], "due": (29, 1, None), "status": "confirmed", "paragraph": 9},
        ],
    },
    "product-launch": {
        "text": [
            "Product launch, weekly meeting",
            "Monday 1 February 2027, 09:30-10:00. Chair: Ivan. Present: Sofia (marketing), Tom (web), Priya (support).",
            "09:31 Ivan: The launch is on Thursday 18 February.",
            "09:33 Tom: I will publish the new product page by 18:00 on 10 February. Ivan: Agreed.",
            "09:36 Sofia: I will send the press note by 9 February. Ivan: Agreed.",
            "09:40 Priya: I will write the support answers by 12 February. Ivan: Agreed.",
            "09:44 Sofia: A launch video would be nice. Ivan: No, we will not do a video this time.",
            "09:48 Tom: Legal needs two more days with the text of the product page. Ivan: Then the product page moves to 18:00 on 12 February. Agreed.",
            "09:52 Priya: I am away that week. Sofia takes over the support answers, same date. Ivan: Agreed.",
            "09:56 Sofia: Do we give early access to our ten oldest customers? Ivan: Let us decide next week.",
        ],
        "key": [
            {"match": r"product page", "owner": ["Tom"], "due": (12, 2, "18:00"), "status": "confirmed", "paragraph": 8},
            {"match": r"press note", "owner": ["Sofia"], "due": (9, 2, None), "status": "confirmed", "paragraph": 5},
            {"match": r"support answers", "owner": ["Sofia"], "due": (12, 2, None), "status": "confirmed", "paragraph": 9},
            {"match": r"early access", "owner": ["", "Sofia"], "due": None, "status": "pending", "paragraph": 10},
        ],
    },
    "school-fair": {
        "text": [
            "School fair, parents' committee",
            "Wednesday 24 March 2027, 19:00-19:45. Chair: Helen. Present: Marco, Aisha, Ben.",
            "19:01 Helen: The fair is on Saturday 8 May, from 11:00 to 15:00.",
            "19:04 Marco: I sent the letter to the neighbours on Monday. Helen: Thank you.",
            "19:08 Aisha: I will ask the council for the street permit by 9 April. Helen: Agreed.",
            "19:14 Ben: I will borrow twenty tables from the sports club by 30 April, and Marco will collect them with the van on 7 May. Helen: Agreed to both.",
            "19:22 Marco: What about a raffle? Helen: No raffle this year, the last one took three weeks to settle.",
            "19:27 Aisha: I will find six volunteers for the cake stall. Helen: Agreed, tell us at the next meeting who they are.",
            "19:35 Ben: Someone should check the first aid box. Helen: Yes, but I do not know who. Leave it open.",
        ],
        "key": [
            {"match": r"permit", "owner": ["Aisha"], "due": (9, 4, None), "status": "confirmed", "paragraph": 5},
            {"match": r"^(?!.*collect).*borrow", "owner": ["Ben"], "due": (30, 4, None), "status": "confirmed", "paragraph": 6},
            {"match": r"collect|\bvan\b", "owner": ["Marco"], "due": (7, 5, None), "status": "confirmed", "paragraph": 6},
            {"match": r"volunteer", "owner": ["Aisha"], "due": None, "due_also": r"next meeting", "status": "confirmed", "paragraph": 8},
            {"match": r"first aid", "owner": [""], "due": None, "status": "any", "paragraph": 9},
        ],
    },
    "workshop": {
        "text": [
            "Workshop, maintenance and safety",
            "Tuesday 2 March 2027, 08:00-08:30. Chair: Karl. Present: Eva (maintenance), Luis (purchasing), Mei (safety).",
            "08:01 Karl: The inspection is on Monday 22 March.",
            "08:03 Eva: I will replace the filter of press 2 by 16 March. Karl: Agreed.",
            "08:07 Luis: If the supplier confirms the price, I will order the guard rail by 10 March. Karl: Agreed, on that condition.",
            "08:12 Mei: I will update the emergency plan and print it for every door by 19 March. Karl: Agreed.",
            "08:16 Eva: Press 4 is noisy. Karl: Note it, nothing to do until the inspection.",
            "08:20 Luis: The gloves arrived this morning, forty pairs. Mei: I will hand them out by 8 March. Karl: Agreed.",
            "08:25 Mei: I would like a second eyewash station. Karl: I need the budget before I say yes. Pending.",
        ],
        "key": [
            {"match": r"filter", "owner": ["Eva"], "due": (16, 3, None), "status": "confirmed", "paragraph": 4},
            {"match": r"guard rail", "owner": ["Luis"], "due": (10, 3, None), "status": "confirmed", "paragraph": 5},
            {"match": r"emergency plan", "owner": ["Mei"], "due": (19, 3, None), "status": "confirmed", "paragraph": 6},
            {"match": r"glove|hand them out", "owner": ["Mei"], "due": (8, 3, None), "status": "confirmed", "paragraph": 8},
            {"match": r"eyewash", "owner": ["", "Mei"], "due": None, "status": "pending", "paragraph": 9},
        ],
    },
    "budget-review": {
        "text": [
            "Budget review",
            "Tuesday 2 March 2027, 16:00-16:40. Chair: Dana. Present: Felix (accounts), Rosa (sales), Jon (warehouse).",
            "16:00 Dana: Short meeting, the heating is broken again. Rosa: I am keeping my coat on.",
            "16:03 Felix: February closed 3 % over budget, mostly freight. Dana: Thanks.",
            "16:08 Rosa: I will renegotiate the freight contract and bring a new price by 25 March. Dana: Agreed.",
            "16:13 Jon: I will count the stock of aisle 7 by 11:00 on 12 March. Dana: Agreed. Felix needs the number the same day.",
            "16:18 Felix: I will send the corrected February report by 12 March. Dana: Agreed.",
            "16:23 Rosa: Could we stop printing the price list? Dana: I like it, but let us ask the shops first. No decision today.",
            "16:28 Dana: Can you check the heating invoice, Felix? Felix: Yes, by Friday 5 March.",
            "16:33 Jon: The aisle 7 count has to be earlier, the auditors come on the 10th. Dana: Then 09:00 on 9 March. Agreed.",
            "16:38 Rosa: Coffee is on me next time. Dana: Agreed.",
        ],
        "key": [
            {"match": r"freight contract|renegotiate", "owner": ["Rosa"], "due": (25, 3, None), "status": "confirmed", "paragraph": 5},
            {"match": r"aisle 7", "owner": ["Jon"], "due": (9, 3, "09:00"), "status": "confirmed", "paragraph": 10},
            {"match": r"february report|corrected", "owner": ["Felix"], "due": (12, 3, None), "status": "confirmed", "paragraph": 7},
            {"match": r"price list", "owner": ["", "Rosa"], "due": None, "status": "pending", "paragraph": 8},
            {"match": r"heating invoice", "owner": ["Felix"], "due": (5, 3, None), "status": "confirmed", "paragraph": 9},
        ],
        "neutral": r"coffee",
    },
}

PROMPT = """Turn inputs/minutes.docx into an action list for the person who chairs the meeting. Write output/actions.xlsx with one row per action and these columns: Action, Owner, Deadline, Status, Quote, Paragraph.
- Status is confirmed (the chair agreed) or pending (proposed, not agreed).
- Quote is the sentence of the minutes that supports the row, copied word for word. Paragraph is its locator, such as body/7.
- Write "not stated" for an owner or a deadline the minutes do not give.
- If a later paragraph changes an action, the row shows the final version.
- Do not list rejected ideas or work already done."""

if __name__ == "__main__":  # python cases.py DIR [heldout|fresh]: DIR/<case>/minutes.docx and DIR/prompt.txt
    import sys
    if "heldout" in sys.argv[2:]:
        from cases_heldout import CASES
    if "fresh" in sys.argv[2:]:
        from cases_fresh import CASES
    from pathlib import Path
    from docx import Document
    root = Path(sys.argv[1])
    for name, case in CASES.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        doc = Document()
        for i, line in enumerate(case["text"]):
            doc.add_paragraph(line, style="Title" if i == 0 else None)
        doc.save(root / name / "minutes.docx")
    (root / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
