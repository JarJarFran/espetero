---
name: minutes-desk
display_name: Minutes to a checked action list
description: "Turn meeting minutes (.docx) into an Excel action list in which every row is checked against the minutes: the quote, the owner, the deadline and later changes."
version: 3.0.0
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

- `status` is `confirmed` when the chair agreed, `pending` when it was proposed and not agreed. A proposal without a decision is a row: `pending`.
- A task the chair wants done is `confirmed` even when nobody took it: write the owner as `not stated`. A wish that nobody turns into a task is not a row.
- When a later paragraph changes an action, write one row: cite the later paragraph and give the final owner and deadline.
- Leave out rejected ideas and work already done.
- The tool compares every row with the minutes. `to_review` lists the rows whose quote, owner or deadline it could not find, or that a later paragraph speaks of again. It does not check whether something was agreed: that is your reading. `left_out` lists every paragraph no row cites: look for a proposal you missed.
- Correct what the minutes settle and call the tool again with all the rows and the same output path, once. Leave a real doubt flagged: the person who chairs the meeting decides it. Never change a quote to make a check pass.
- The workbook this tool writes is the deliverable. Do not change it with another tool: its checks would no longer be true.
