---
name: minutes-desk
display_name: Minutes to a checked action list
description: "Turn meeting minutes (.docx) into an Excel action list in which every row is checked against the minutes: the quote, the owner, the deadline and the agreement."
version: 1.0.0
metadata:
  sparkaceharness-executor: operations.json
  sparkaceharness-route-inputs: ".docx"
  sparkaceharness-route-outputs: ".xlsx"
  sparkaceharness-route-words: "会议 纪要 待办 行动 minutes"
  sparkaceharness-route-english-words: "minutes meeting action actions owner deadline"
---

# Minutes to a checked action list

1. Read the minutes once with `read`. Each paragraph has a locator such as `body/7`.
2. Decide the rows yourself, then write the workbook with one call:

```
skills_op_minutes_desk_action_list({"minutes":"inputs/<file>.docx","output":"output/<file>.xlsx","rows":[{"action":"<what will be done>","owner":"<name in the minutes, or not stated>","deadline":"<date and time in the minutes, or not stated>","status":"confirmed","quote":"<sentence copied word for word>","paragraph":"body/<N>"}]})
```

- `status` is `confirmed` when the chair agreed, `pending` when it was proposed and not agreed.
- When a later paragraph changes an action, cite the later paragraph and give the final owner and deadline.
- Leave out rejected ideas and work already done.
- The tool compares every row with the minutes. `to_review` lists the rows it could not confirm and why; `not_cited` lists paragraphs that sound like a commitment and that no row cites.
- Correct what the minutes settle and call the tool again at the same output path, once. Leave a real doubt flagged: the person who chairs the meeting decides it. Never change a quote to make a check pass.
