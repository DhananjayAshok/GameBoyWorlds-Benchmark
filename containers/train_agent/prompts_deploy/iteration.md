You are at the ITERATION SUMMARY step of cycle [[CYCLE]], after the stretch of play `[[PID]]` ([[GAME]]) and the
work on its issues. The rules in /work/AGENTS.md always apply. In this step you do not change the harness.
This step has [[BUDGET]]. With [[WARNING]] left, the controller interrupts you once with a time check.

Read:

- [[DIR]]/summary.md, [[DIR]]/issues.md and [[DIR]]/big_issues.md: the stretch, its issues, and what was done
  about each.
- The investigations in [[DIR]]/investigations/.
- `git log` in /work/harness for the commits themselves.

Fixes kept in this cycle, with their commits. None has been tested: the next stretch of play is the first time
each runs on the game:

[[FIXED]]

Issues deferred:

[[DEFERRED]]

Issues the records did not confirm, so nothing was changed for them (what the records showed instead):

[[UNCONFIRMED]]

What became of every fix kept so far (`held`: the next stretch did not file the issue again; `came_back`: it
did):

[[LEDGER]]

What each cycle gained and cost:

[[METRICS]]

Write /work/cycle/drafts/iteration.json (`/opt/harness/bin/python /opt/train/record.py iteration --template`
prints the shape):

- `summary`: what this iteration changed and why, and where the player stands as the next stretch begins.
- `changes`: every fix commit, with the `issue` it belongs to and `what` it changes.
- `deferred`: every deferred issue, with `why`.
- `expectations`: what the next stretch of play should show because of these changes. It starts from exactly
  where this one stopped, so say what should happen from that spot. Each is one concrete thing that the checks
  can judge from the record: not "plays better" but "leaves the screen it is on within the first episode". Give
  at least one for every fix kept, since this is the only test the fix gets. Set each one's `game` to
  `[[NEXT_GAME]]`. They are shown to every check of the next stretch, and its conclusion says whether each held.

Hand it in with `/opt/harness/bin/python /opt/train/record.py iteration`, fix what it reports, and end your turn
when it says ACCEPTED.
