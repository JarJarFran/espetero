# minutes-desk: what is checked, written before any run

Written 2026-12-22 07:31 CET, before the model has seen any of these files.

- **User**: the person who chairs a meeting and sends the action list afterwards.
- **Input**: five synthetic minutes (.docx, 9-11 paragraphs, 24 actions in all, `cases.py`), each with traps a
  hurried reader falls for: a proposal that was not agreed, work already done, a rejected idea, a deadline or an
  owner changed later in the meeting, an action with no date, the event's date beside the deadlines.
- **Model**: Franjarjar/Spark-X2.6-4B-EQ-C4 at 9031598fe77e170741894cd24e000afaa85a408a (base XHToken/Spark-X2.6-4B).
- **Arms**: `builtin` (SparkACEHarness's own skills) and `skill` (the same plus `minutes-desk`). Same prompt, files,
  model, server and Mac; two runs of each case per arm, 20 runs, the arms taking turns at going first. Sampling is the
  model's own (temperature 1.0), so runs differ.
- **Measured by `score.py` against the key**: files delivered; actions right (owner, deadline and status, no stale row
  beside the final one) of 48 per arm; actions missing; extra rows; quotes found word for word in the minutes; and how
  many wrong rows and right rows the check marks REVIEW, in both arms.
- **Success for the user**: every wrong or extra row in the skill's workbooks is marked REVIEW, or the paragraph it
  missed is listed under "To review". Any wrong row that says OK is a failure and is reported.
- **Not a success criterion**: that the skill arm gets more actions right. If it gets fewer, that is reported too.
- Every run counts. A run is repeated only if the server or the Mac failed, and that is said.
- The skill, the cases, the key and the scorer are frozen at the commit that adds this file. The author wrote both the
  check's cue words and the minutes, so the check's hit rate here says little about minutes written by others.
