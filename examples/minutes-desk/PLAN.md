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

## Amendment 2: version 2 failed too; version 3, the last one

Written 2026-12-22 12:45 CET, after the 20 runs on the held-out minutes and before the minutes of the last test exist.

- **Version 2, 20 runs on another author's minutes** (58 actions per arm), scored as frozen at 89bbb20: `builtin` 28 right
  in 7 delivered files of 10, `skill` 48 right in 10 of 10. In the skill's workbooks 10 rows were wrong and **6 of them
  said OK**; 35 of 48 right rows said REVIEW. By the rule, a failure, and a worse one than the numbers of the rule show:
  the mark was no help in telling wrong rows from right ones. The 3 missing actions were listed, among 117 paragraphs.
- **Why**: the check looked for words of agreement ("agreed", "yes", "fine"). Its author's minutes used them; the new ones
  said "Go for it", "took him up on it", "please do", "non-negotiable". The 6 rows that said OK were all `pending`: 4 tasks
  the chair wanted done that nobody took, and a wish listed twice.
- **A second fault of the scorer**, fixed for both arms: it could not read "22/04" and called it wrong. With the fix the
  counts are 29 and 50 right, and 8 wrong rows with the same 6 saying OK. No fault was found in the new key.
- **Time limit**: runs were stopped at 900 s, on a Mac whose GPU other jobs were using. It stopped 3 runs of `builtin` (2
  before any file) and 3 of `skill` (all after the file). So part of the difference in files delivered comes from the load.
- **Version 3**: the check no longer judges agreement. Marks are REVIEW (quote, owner or deadline not where the row says,
  a later paragraph on the same action, or two rows for one action), OPEN (every `pending` row: the chair decides it) and OK. Words are compared
  without their endings. The instructions say that a task nobody took is `confirmed` with no owner, and that a wish is not
  a row. Its check, put over the workbooks of the first two tests, leaves none of the 11 wrong rows at OK and puts 11
  of the 93 right ones at REVIEW; it was chosen by looking at them, so this proves nothing.
- **Test**: five more minutes by another author, told the format and the traps and not to look here, as `cases_fresh.py`.
  The `skill` arm only, two runs each, 10 runs, 1800 s each. Skill and scorer are frozen at the commit that adds this
  amendment; only faults in the new key may be fixed, and are listed.
- **Success**: no wrong or extra row says OK, no missing action goes unlisted, and fewer than half of the right rows say
  REVIEW. There is no version 4: this result is published whatever it is.

## Result of the last test: version 3 failed too

Written 2026-12-22 after the 10 runs on `cases_fresh.py`, scored with skill and scorer as frozen at dba60a1.

- **By the rule, a failure.** 7 of the 15 wrong or extra rows say OK, and one missing action is not listed. The third
  condition held: 7 of 27 right rows say REVIEW.
- **26 of 62 actions right.** 3 of 10 runs delivered no file (19 actions): the harness cut three thoughts of the model at
  16,000 characters and the run ended before the skill was called. No run reached the 1800 s limit. In the 7 files, 26 of
  43 actions are right by the scorer.
- **The scorer again could not read some dates**, and stays as it is this time. "12 noon on Monday 10 May" and "12:00 on
  22/09" (3 rows) are right and count as wrong. "The 20th", "Sunday the 24th" and "Five o'clock on the 29th" (3 rows, 4
  actions) copy the minutes but do not name the month. Read by hand: 29 of 43 actions right, or 33 if a day without its
  month will do.
- **What the check missed on any reading**: a loan that Leila took over from Ruth is there twice, once with each name, and
  both rows say OK. The check looks for a later paragraph that no row cites, and here the second row cites it. The
  unlisted action, a quiz sheet nobody decided on, sits in a paragraph that another row cites, so it is not on the list
  of paragraphs to review.
- **Other errors of the model**: agreed tasks marked `pending` (4 rows, 2 of them tasks nobody took; none says OK), and
  rows for things that were cancelled or are not tasks (4, none says OK).
- **So**: OK means that the quote, the owner and the deadline are where the row says. It does not mean the row is right,
  and the list has to be read beside the minutes.

## Amendment 3: a fault of the server, not of the skill

Written 2026-12-22 15:28 CET, before any run with the fixed server.

- **What was seen**: four more runs of two of the minutes of the last test (amateur-theatre and flats-residents, two each),
  with a proxy that records what passes between the harness and the server. They are not scored. Three of the four
  delivered no file. When a thought reaches 16,000 characters the harness cuts it and asks for the same turn again, with
  the thought so far and thinking off. In 9 of 11 such requests the reply was another 16,000 characters of thought.
- **Why**: Espetero left the thought open in that request, so the model went on with it. That is a fault of the server for
  this use: the harness asks for thinking off. Fixed in Espetero at d76a503: with thinking off the thought is closed.
- **Test of the fix**: (a) the 11 recorded requests again, once on the server as it was and once on the fixed one; (b) the
  10 runs of the last test again on the fixed server. Skill v3, minutes, key and scorer as they were, all frozen.
- **What counts**: (a) how many requests end in a call or an answer; (b) how many of the 10 runs deliver a file, against 7
  of 10. The numbers of the check are reported too, but the verdict on it stands: version 3 failed, and it is not changed.

## Result of the test of the fix

Written 2026-12-22 after its runs, scored with skill and scorer as frozen at dba60a1.

- **(a) The 11 recorded requests again**: on the server as it was 5 end in a tool call and 6 are cut again at 16,000
  characters; on the fixed one all 11 end in a tool call, with no more thought.
- **(b) The 10 runs again**: 10 of 10 files, against 7 of 10. Both times the harness cut 35 thoughts. Before, 17 of the
  cuts were followed by no action; now none.
- **The check, again a failure by the rule.** 39 of 62 actions right; 18 wrong or extra rows, 11 of them OK; 7 actions
  missing in the files, 1 of them not listed; 12 of 39 right rows say REVIEW. Of the 11, 2 are right with a date the
  scorer cannot read ("12 noon on Monday 10 May"), 6 lack the month, and 3 are wrong on any reading: a cancelled
  projector, the freeholder letter given to Hester, who only noted it, and "leave the lane hedge alone" as a task.
- **So**: the fix is about finishing. About 60 % of the actions in delivered files are right, before and after.
