You are at the LARGER ISSUES step for the long playthrough `[[PID]]` ([[GAME]]). The rules in /work/AGENTS.md
always apply. In this step you do not change the harness. This step has [[BUDGET]]. With [[WARNING]] left, the
controller interrupts you once with a time check.

The small issues of this playthrough have been worked through one at a time. Now step back. Read:

- [[DIR]]/summary.md: the whole playthrough in one account.
- [[DIR]]/checks.md: every check.
- [[DIR]]/issues.md: the small issues and what was done about each.
- The previous playthrough: [[PREVIOUS]] (its summary.md, issues.md and big_issues.md), and the iteration
  summaries in /work/iterations/.
- Every larger issue filed in earlier playthroughs, and every small issue that repeated an earlier one, with what
  became of it (each playthrough's big_issues.md, issues.md and investigations/ in /work/playthroughs/ have the
  rest):

[[HISTORY]]

- What became of every fix kept so far (/work/cycle/fixes.md has each one). A fix that came back or broke a
  regression case was a patch on a symptom:

[[LEDGER]]

- The battery: the current harness run from a cold start with empty memory, from the beginning of each game and
  from places it has never started in, scored by the server. Everything else you see comes from playthroughs that
  resumed where the last one stopped, so this is the only record of how the harness does on a game it has no
  memory of, which is what it will be judged on. A cold start that got worse, or a scene where the player did not
  move, is a larger issue:

[[BATTERY]]

- What each cycle gained and cost (/work/cycle/metrics.md). Cycles that cost more and gain less, while the harness
  grows, mean the fixes are not reaching what holds the player back:

[[METRICS]]

Start from that history. Look for a part of the harness that keeps coming back: an issue fixed and then filed
again in a later playthrough, or issues in different playthroughs that land in the same part of the design. A
part that comes back after a fix was patched at its symptoms, and one more patch of this playthrough's symptom
will come back too. When you find one, file it as one larger issue about that part as a whole, ranked 1: in
`where`, every earlier issue and fix it shares a cause with; in `probable_cause`, the design choice they share,
not this playthrough's symptom; in `proposed_change`, a change to that design itself, which may mean replacing how
that part works rather than adding to it; and `present_in_previous` the most recent earlier issue it matches.

Look for the larger problems in how the player behaves: patterns no single small fix addresses. Small issues that
share one cause. A whole kind of situation the harness has no way to handle. A part of its design that keeps
producing new symptoms however often the symptoms are patched. Behaviour that is wasteful or aimless across the
entire run rather than at one moment.

List at most [[MAX]], and none that is only a restatement of one small issue. Write them as JSON to
/work/cycle/drafts/big_issues.json (`/opt/harness/bin/python /opt/train/record.py big_issues --template` prints the
shape): for each, `id` (B1, B2, ...), `description`, `where` (which playthroughs, checks and small issues show
it), `probable_cause` (what in the harness's design produces it), `proposed_change` (the design change that would
address it: real engineering, not a reworded prompt), `present_in_previous` (`"no"`, or the earlier issue it
matches as `<playthrough>:<id>`) and `rank` (1 first).

Hand it in with `/opt/harness/bin/python /opt/train/record.py big_issues`, fix what it reports, and end your turn
when it says ACCEPTED. Each one is then worked on in a step of its own.
