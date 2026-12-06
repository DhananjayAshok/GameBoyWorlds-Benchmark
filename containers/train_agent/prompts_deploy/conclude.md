You are at the CONCLUSION step for the stretch of play `[[PID]]` ([[GAME]]), which has been stopped. The game is
paused where the player now stands, and the next stretch continues from there. The rules in /work/AGENTS.md always
apply. In this step you do not change the harness; you read the whole record and write two things. This step has
[[BUDGET]]. With [[WARNING]] left, the controller interrupts you once with a time check.

Read all of it first, starting with the screen review:

- [[DIR]]/screen_review.md: the whole stretch judged from the screen, episode by episode. The reviewer was
  given only the tasks and subgoals the harness set, not its outcomes or the checks, so it is the account least
  shaped by what the harness believed. It flags each episode where the harness's reported outcome and the screen
  disagree. Its frame sheets are in [[DIR]]/review/. The checks below saw 5 minutes at a time; where they and the
  screen review differ, look at the frames before believing either.
- [[DIR]]/playthrough.json: how it started (harness commit) and how it ended. A `reverted` entry means the last
  round's fixes crashed the harness at launch and were taken out again: this stretch ran without them.
- [[DIR]]/checks.md: every 5-minute check, with its summary, issues and verdict. The digests they were written
  from are in [[DIR]]/digests/.
- [[LOG]]: the stretch's own log (its end, if it crashed).
- The previous stretch's issues: [[PREVIOUS]]

More of any part: `/opt/harness/bin/python /opt/train/digest.py --run [[PID]] --since <unix time> --until
<unix time>`. To look at frames: `/opt/harness/bin/python /opt/train/look.py --images <png ...> --question "..."`.

**1. Issues** (/work/cycle/drafts/issues.json, then `record.py issues`).
What the player agent struggles with, across the whole stretch. Merge the same problem seen in several checks
into one issue. For each:

- `id`: I1, I2, ...
- `locus` and `code` from /opt/train/taxonomy.md.
- `description`: what it struggles with.
- `where`: which checks, times and episodes of this stretch show it.
- `probable_cause`: the likely cause in the harness.
- `present_in_previous`: `"no"`, or the earlier issue it matches, as `<playthrough>:<issue id>`. Check the
  previous stretch's issues file above, and earlier ones under /work/playthroughs/.
- `likely_gain` and `solvability`: high, medium or low. Gain is how much further the player would get in this
  game if this were fixed; solvability is how likely a fix is to work without a test. Whatever is holding the
  player where it stands right now has the highest gain: the next stretch starts from this exact spot.
- `screen_review`: starts with `agrees`, `disagrees` or `not visible` (for a problem inside the harness that the
  screen cannot show), then says what the screen review shows about this issue. An issue the screen review
  contradicts needs strong evidence from the frames to stay.
- `rank`: 1 for the issue to address first, by likely gain and solvability together. Only the top [[TOP]] are
  addressed in this cycle, so rank with care: the number follows from how much this stretch showed ([[MINUTES]]
  minutes of play; a crash is one issue, and every 20 minutes of play add one, up to 5).

**2. The summary** (/work/cycle/drafts/summary.json, then `record.py summary`).
`summary`: one account of everything about this stretch: where the player was when it started, how far it got,
what went well, what stopped it, and exactly where the player stands and what is on screen now, since that is
where the next stretch begins; take how far it got from the screen review. `screen_review`: how your account
stands with the screen review, taking up by number ("episode 4") each episode it flags where the harness and the
screen disagree, and saying whether you filed it as an issue or why not. `expectations`: one entry, in order, for
each of these expectations from the last iteration, saying whether it held (`yes`, `no`, `unclear`) and the
evidence. Nothing was tested before this stretch, so this is the only verdict the last round's fixes get:

[[EXPECTATIONS]]

`/opt/harness/bin/python /opt/train/record.py <kind> --template` prints each shape. Hand in both with
`/opt/harness/bin/python /opt/train/record.py issues|summary`, fix what each reports, and end your turn when
both say ACCEPTED.
