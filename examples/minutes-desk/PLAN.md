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

## Amendment 1: version 1 failed the rule above; version 2 and new minutes

Written 2026-12-22 08:38 CET, after the 20 runs of version 1 (commit b8032d9) and before anyone but their author has
opened the new minutes.

- **Version 1, 20 runs**: `builtin` 44 of 48 actions right, `skill` 42 of 48. In the skill's workbooks 3 rows were wrong:
  2 said REVIEW, 1 said OK (the old deadline of an action listed again beside the new one). 3 proposals without a decision
  were missing and "To review" did not list them. By the rule, a failure.
- **The scorer had a fault**, fixed for both arms: it looked for an action in the quote too, so two actions quoted from one
  paragraph were taken for each other (it had scored 40 and 38). It now also reads the workbook's own Check column.
- **Version 2 of the skill**: every paragraph no row cites is listed under "To review", instead of those with a commitment
  word; two rows that look like the same action are marked; a later paragraph on the same subject that no row cites marks
  the row; a pending row whose paragraph shows agreement is marked; am/pm, noon and short month names are read; the
  instructions say that an undecided proposal is a row and that no other tool may change the workbook.
- **Test**: five new minutes by another author (an AI agent that was told the format of a key and the kinds of traps, and
  not to look at this folder), as `cases_heldout.py`. Both arms, two runs each, 20 runs. The skill and the scorer are
  frozen at the commit that adds this amendment; only faults in the new key itself may be fixed, and are listed.
- **Success**: as before: no wrong or extra row says OK, and no missing action goes unlisted. Listing every paragraph left
  out makes the second half easy, so the number of paragraphs the user has to read, and the right rows marked REVIEW, are
  reported beside it.
