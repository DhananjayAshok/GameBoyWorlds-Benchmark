You are at the DEEP DIVE step for one issue from the stretch of play `[[PID]]` ([[GAME]]). The rules in
/work/AGENTS.md always apply: the fix must be vision-only, and it will first run on the real game, from where the
player now stands, with no test before it. Work on this issue only.

```json
[[ISSUE]]
```

[[EARLIER]]
**1. Confirm the failure in the records, before anything else.** The issue was written by a check or the
conclusion, from a 5-minute window, and it can be wrong: a check can file "the harness froze" while the server's
count shows it taking steps the whole time, and a fix for that hang would change working code. So go back to what
was recorded while the game was played, not the checks' account of it:

- The server's counts (steps, grid spots, new maps and story events), the harness's trajectory and its log, and
  the frames, for the part the issue names:
  `/opt/harness/bin/python /opt/train/digest.py --run [[PID]] --since <unix time> --until <unix time>` prints all
  of these for any part. Frames: `/opt/harness/bin/python /opt/train/look.py --images <png ...> --question
  "..."`.
- The harness's own records of each episode: see /work/harness/HARNESS.md for where they are and how to load them.
- [[DIR]]/screen_review.md: each episode judged from its frames, with the frame sheets in [[DIR]]/review/.
- Look as hard for records that contradict the issue as for ones that support it. If the issue says the player
  did nothing, did the step count rise? If it says an action failed, does a frame show it working? If the harness
  logged a button press, did the step count rise with it? A press the server never counted never reached the game.

Write `## Confirmation` at the top of [[INVESTIGATION]]: the records you checked, what each shows, and whether the
failure happened as the issue describes. Then hand it in, before you change any code (it is only accepted while
the harness is exactly as it was at [[START]]): write /work/cycle/drafts/confirm.json and run
`/opt/harness/bin/python /opt/train/record.py confirm` (`--template` prints the shape).

If the records do not show the failure, `"confirmed": "no"`: change nothing, and hand in the fix record (step 4)
with `"status": "not_confirmed"` and a `note` saying what the records show happened instead. If they show a
different failure from the one filed, that is also `no`: say so in the note, and the next conclusion can file it.

**2. Investigate.** With the failure confirmed, find its cause in the code: the code in /work/harness, and the
checks that show it ([[DIR]]/checks.md, and their digests in [[DIR]]/digests/).

Add to [[INVESTIGATION]], after the confirmation: `## Diagnosis` (the cause, precisely: which code, which
decision, why it produces what was seen), `## Evidence` (the episodes, times and frames that show it) and `## Fix`
(what you will change, why that removes the cause, what else the change could affect, and what the next stretch
of play should show if it works).

**3. Fix it in the code and commit.** One commit per fix, with a message that says what was wrong, how you fixed
it and the evidence. The harness was at commit [[START]] when this step began.

There is no test: the game cannot be rewound, so the next stretch of play is the first time this code runs on
it. So:

- Keep the change as small as removes the cause, and read every caller of what you change.
- Run what can be run without the game: import the changed modules, and call the changed functions on the frames
  and records of this stretch (a detector on a saved frame, a parser on a logged reply). Put what you ran and what
  it showed under `## Fix`.
- Make sure the harness still starts: `cd /work/harness && /opt/harness/bin/python -c "import run_playthrough"`.
  A round of fixes that crashes the harness at launch is reverted whole.

This step has [[BUDGET]] in all. With [[WARNING]] left, the controller interrupts you once with a time check.

**4. Hand in the result.** Write /work/cycle/drafts/fix.json and run
`/opt/harness/bin/python /opt/train/record.py fix`:

```json
{"issue": "[[ISSUE_ID]]", "status": "unverified", "diagnosis": "the cause, as you found it", "commits": ["<sha>"],
 "note": "what the next stretch of play should show if the fix works, and what it has not been shown to do"}
```

A fix you keep is always `"unverified"` here. Use `"status": "deferred"` with a `note` (why, and what you tried)
when you cannot fix it in this step, or when you are not confident enough in the change to run it on the real
game: a deferred issue leaves the harness exactly as it was at [[START]], so undo your commits with `git revert`.
Fix what record.py reports, and end your turn when it says ACCEPTED.
