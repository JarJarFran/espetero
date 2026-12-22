# minutes-desk: meeting minutes to an Excel action list you can check

A user skill for [SparkACEHarness](https://github.com/XHToken/spark-ace-harness). A Spark-X2.6-4B running on the Mac
reads the minutes and proposes the actions; the harness runs a script that compares every row with the minutes and
writes the workbook. Entry for [HER Hack-Astron #10](https://github.com/XHToken/spark-ace-harness/issues/7).

**In short**

- Every quote in the workbooks can be found word for word in the minutes (210 of 210 rows).
- The `Check` column is **not** a guarantee: it failed the test we had written for it, three times. This is a draft with
  its sources beside it, for a person to read, and not a list to send unread.
- 3 of 10 runs of the last test delivered no file. The cause was in our own server, not in the harness. With that fixed,
  the same ten delivered 10 of 10 ([before and after](#a-failure-made-recoverable-before-and-after)).

## Project and track

- **Project name**: minutes-desk
- **Track**: Office files you can check

## User and task

**Who uses it**: the person who chairs a meeting and has to send the action list afterwards. Without it they reread the
minutes and type the list by hand. The usual mistakes are listing a proposal nobody agreed to, keeping a deadline or an
owner that changed ten minutes later, and forgetting a task that nobody took.

**What they get**: an `.xlsx` with three sheets.

| Sheet | What it is for |
|:--|:--|
| `Actions` | One row per action: owner, deadline, status, the sentence it comes from, a link to that paragraph, and a mark |
| `To review` | Every row with a mark, with the reason, and every paragraph no row cites, with an empty column for the chair's decision |
| `Minutes` | The minutes, one paragraph per line, with the rows that cite each one |

The marks:

- `REVIEW`: the quote, the owner or the deadline is not in the paragraph the row cites, a later paragraph speaks of the
  same thing, or two rows look like the same action.
- `OPEN`: proposed and not decided. The chair decides.
- `OK`: none of the above. It does not mean that the row is right.

**Checks defined before running**: [PLAN.md](PLAN.md) was committed before the first run, with the minutes, the right
answer for each and the scorer. The rule: no wrong or extra row may say `OK`, and no missing action may go unlisted.

## SparkACEHarness and Spark-X2.6 setup

- **SparkACEHarness** 0.1.0, commit `8bb36b4`. Used: a structured user skill (`SKILL.md` and `operations.json`), its
  schema check of the tool's arguments, the harness's own `.docx` reader with paragraph locators, its Python
  environment, its limit on runaway thoughts, and the delivery of the file.
- **Agent host**: none. The demo is the harness's own workbench; the tests drive its engine from [run.mjs](run.mjs).
- **Model**: [Franjarjar/Spark-X2.6-4B-EQ-C4](https://huggingface.co/Franjarjar/Spark-X2.6-4B-EQ-C4), revision
  `9031598fe77e170741894cd24e000afaa85a408a`, a 2.91 GB LaneQuant of
  [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B).
- **What local Spark does**: reads the minutes and decides which actions there are, who does each, by when, whether it was
  agreed, and which sentence says so.
- **What the harness does**: opens the `.docx`, checks the call against the skill's schema, runs the check and writes the
  workbook, and delivers it. The script never corrects a row.
- **Other tools**: [Espetero](https://github.com/JarJarFran/espetero) serves the model as the harness's custom endpoint, on
  the same Mac. No other model and no remote service takes part in a run.

## Demo

One run in the workbench, on [these minutes](demo/minutes.docx) of a launch meeting (10 paragraphs, invented). They have
three traps: a deadline that moves, a task that changes hands "same date", and a rejected idea.

**1. Input.** The workspace holds `inputs/minutes.docx`.

![The prompt in the workbench](demo/1-prompt.png)

**2. Local Spark output.** The harness reads the file and numbers its paragraphs. Spark sorts them: what was agreed, what
changed later, what was rejected, what is still open.

![The minutes as read, and Spark's list of what each paragraph is](demo/2-spark-reads.png)

**3. Harness execution.** Spark calls the skill with its rows. The script checks them, writes the workbook and answers with
the marks: 2 `OK`, 1 `REVIEW`, 1 `OPEN`, and the paragraphs that no row cites. (The home folder is covered in grey.)

![The skill operation, its input and its output](demo/3-harness-operation.png)

**4. Delivery.** The workbook existed 1 min 28 s after sending the prompt; the run ended at 5 min 52 s.

![The closing message and the delivered file](demo/4-delivered.png)

**5. The file**, [actions.xlsx](demo/actions.xlsx), as macOS Quick Look shows it:

![The Actions sheet](demo/5-sheet-actions.png)

**6. Verification.** Against the answer written beforehand, 4 of 4 actions are right: the page has its new deadline, the
support answers have their new owner, the video is not there. The two marks show what they are for:

- Row 3 says `REVIEW` because the cited paragraph says "same date" and not which. The date is right, and the chair sees it
  by looking at paragraph 6, in the list below.
- Row 4 says `OPEN`: early access was put off to the next week.

![The To review sheet](demo/6-sheet-to-review.png)

![The Minutes sheet](demo/7-sheet-minutes.png)

**This is one of four recordings** of the final version on the same minutes, and the shortest. In the first the workbook
was right, but the run ended after 15 minutes without a closing message. The second was right. The third left out the
early access row; its paragraph was listed under `To review`. The skill was developed with these minutes at hand: for how
it does on others, see the results below. All four were recorded before the server fix described there.

## Reproduction

Hardware and software of all runs: MacBook Pro, M1 Max, 64 GB, macOS 27.0.1, Node 26.7.0. Server and harness together
peaked at 10.7 GB of memory, with a context of 65,536 tokens; a Mac with less was not tried. Weights: from the local copy
they were uploaded from; its SHA-256 is that of the file on Hugging Face (`1dbdc760…f05c28`).

1. Build Espetero from this branch, which has the server fix, and serve the model (a 2.9 GB download the first time). The
   release 0.3.3 does not have `--harness spark-ace` yet.

   ```bash
   git clone -b demo/minutes-desk https://github.com/JarJarFran/espetero && make -C espetero
   espetero/build/espetero serve --model Franjarjar/Spark-X2.6-4B-EQ-C4 --harness spark-ace --min-p 0.05 --context 65536 --users 1
   ```

2. In another terminal, install the harness and add the skill:

   ```bash
   git clone https://github.com/XHToken/spark-ace-harness && cd spark-ace-harness
   git checkout 8bb36b4 && pnpm install --frozen-lockfile
   mkdir -p ~/.sparkaceharness/skills && cp -R ../espetero/examples/minutes-desk/skill/minutes-desk ~/.sparkaceharness/skills/
   pnpm web
   ```

3. In Settings → Models, choose a custom endpoint: base URL `http://127.0.0.1:8080/v1`, model ID
   `Franjarjar/Spark-X2.6-4B-EQ-C4`, context 65536, output limit 16384.
4. Open a folder that has your minutes as `inputs/minutes.docx` and an empty `output/`, and send the text of
   [demo/prompt.txt](demo/prompt.txt).

Sampling is the model's own (temperature 1.0, top-p 0.95, no top-k), with min-p 0.05: runs differ from one to the next.

To repeat the last test (with the server running, from `examples/minutes-desk`):

```bash
P=~/.sparkaceharness/runtime/python/bin/python      # the harness's Python, there after its first run
$P selftest.py                                      # the check and the scorer, without a model
$P cases.py /tmp/minutes-in fresh
node run.mjs --harness ../../../spark-ace-harness --inputs /tmp/minutes-in --out /tmp/minutes-out --arms skill --timeout 1800
$P score.py /tmp/minutes-out
```

## Results and limitations

Three tests on 15 invented minutes, two runs of each per arm (50 runs), and the third test again on the fixed server (10
more). `builtin` is the harness with its own skills only, same prompt and model. The minutes and answers of tests 2 and 3
were written by separate AI agents that had not seen the skill, and committed before any run on them. A right action has
the right owner, deadline and status. Every run is in [results.jsonl](results.jsonl).

| Test | Arm | Files delivered | Actions right | Wrong or extra rows | of them `OK` | Missing in the files | of them not listed |
|:--|:--|--:|--:|--:|--:|--:|--:|
| 1. The author's minutes | builtin | 10 of 10 | 44 of 48 | 1 | – | 4 | – |
| | skill v1 | 10 of 10 | 42 of 48 | 3 | **1** | 3 | **3** |
| 2. Another author's | builtin | 7 of 10 | 29 of 58 | 8 | – | 5 | – |
| | skill v2 | 10 of 10 | 50 of 58 | 8 | **6** | 3 | 0 |
| 3. Another author's again | skill v3 | 7 of 10 | 26 of 62 | 15 | **7** | 5 | **1** |
| 3, repeated on the fixed server | skill v3 | 10 of 10 | 39 of 62 | 18 | **11** | 7 | **1** |

**What worked**

- All 210 rows the skill wrote quote the minutes word for word (`builtin`: 79 of 84), so any row can be checked by
  following its link.
- With the server fixed, every run delivered its file.
- In test 2 the skill had 50 actions right and the harness alone 29. Part of that gap is the 900 s limit we set on a busy
  Mac, which stopped two `builtin` runs before they wrote a file.

**What failed**

- **The check, by our own rule, in all three tests.** Each version fixed what the last test showed and failed on new
  minutes. The third was announced as the last one before its test, and it is.
- **3 of 10 runs of test 3 delivered nothing**, which is 19 of the 36 actions not right. See the next section.
- **Long thoughts.** In 51 of the 60 runs the model thought for more than 16,000 characters at least once, and the harness
  cut it. The fix lets the run go on after a cut; it does not make the thoughts shorter, and the median run still takes
  about 9 minutes.
- **Rows that say `OK` and are wrong on any reading.** In test 3, a loan that went from Ruth to Leila is there twice, once
  with each name. In the repeat: a projector that a later paragraph cancels, a letter given to the person who only took
  the note, and "leave the hedge alone" as if it were a task.
- **The scorer.** It misread a match of words in test 1 and a date format in test 2, both fixed and rescored. In test 3 it
  was frozen: of the 7 wrong rows that say `OK`, 3 are right, with a date it cannot read ("12:00 on 22/09"), and 3 copy a
  day without its month ("the 20th"). Reading them by hand gives 29 actions right, or 33 if the month is let go. In the
  repeat, 2 of the 11 are right and 6 lack the month: 41 right, or 49. The test fails either way, both times.

### A failure made recoverable, before and after

**The failure.** When a thought reaches 16,000 characters the harness cuts it and asks for the same turn again, with the
thought so far, "Stop thinking. Act on the reasoning above now", and thinking off. Three steps in a row with no action end
the run. That is how the 3 runs without a file ended.

**The cause.** Our server, not the harness. Espetero left the thought open in that request, so the model went on with it:
the harness asked for thinking off and did not get it.

**The fix.** With thinking off, the server closes the thought where the harness cut it, as the model's own chat template
does ([`src/engine/chat.cpp`](../../src/engine/chat.cpp), commit `d76a503`). The skill, the minutes, the answers and the
scorer were not touched, and the plan of this test was committed before its runs
([PLAN.md, Amendment 3](PLAN.md#amendment-3-a-fault-of-the-server-not-of-the-skill)).

| Same input | Server before | Server fixed |
|:--|--:|--:|
| 11 requests recorded after a cut, sent again: end in a tool call | 5 | **11** |
| Test 3, 10 runs: thoughts cut | 35 | 35 |
| of them, followed by no action | 17 | **0** |
| Test 3, 10 runs: files delivered | 7 | **10** |
| Test 3: actions right, of 62 | 26 | 39 |

The 11 requests come from four extra runs of two of these minutes, made to look into this and not counted above; three of
them delivered nothing. Sampling is random and ten runs are few, so 7 against 10 files alone would prove little; 17 cuts
that led nowhere against 0 is the stronger evidence. The rows themselves are no better: about 60 % of the actions in
delivered files are right, before (26 of 43) and after (39 of 62). Request by request: [replay.jsonl](replay.jsonl).

### What is left

**What a person still has to do**: read the rows beside the minutes, with the `OK` ones too; decide the `OPEN` ones; and go
through the paragraphs left out, 11 per workbook on average in test 3 and in its repeat. The check does not know whether
something was agreed. That is Spark's reading, and it took 4 agreed tasks for proposals in test 3.

**Limits of the numbers**: few minutes, all invented and in English, all by AI agents; one model; one Mac whose GPU other
jobs were using, so the times are not a speed measurement.

**Next fixes**: compare rows with each other by the paragraph that hands a task over; list paragraphs that hold two
subjects when only one is cited; read days without a month.

## Contributors and disclosure

- **Human participant**: Fran García ([JarJarFran](https://github.com/JarJarFran) on GitHub,
  [Franjarjar](https://huggingface.co/Franjarjar) on Hugging Face), solo entry: author of Espetero and of the quantized
  model, decided to enter and what to publish.
- **AI assistance**: large. An AI coding agent (Claude Code) wrote the skill, the scorer, the plan, the first five minutes
  and this text, ran the tests, found and fixed the server's fault, and took the screenshots. Two other AI agents wrote
  the minutes and answers of tests 2 and 3.
- **Data**: every meeting, name and date is invented. No personal data.
- **Dependencies**: SparkACEHarness and its Python packages (python-docx, openpyxl). This folder is MIT, as Espetero is;
  the model is Apache 2.0, as its base is.
