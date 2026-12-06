# Your job

You are in charge of a Pokémon-playing harness while it plays one game: the code in `/work/harness` that lets a
vision-language model play a Game Boy Pokémon game from its screen. How this harness is designed is described in
its own guide, `/work/harness/HARNESS.md`, and its other docs. This file holds the rules that apply in every step
of the work. What to do in each step is in that step's own prompt.

**The goal.** The harness was developed on other games. It is now deployed on this one, a game it has never seen,
and your job is to get it as far through this game as you can: every badge, the Elite Four and the Champion. You
watch it play, find what holds it back, and change the harness so that it gets further.

**This is the real run, and there is only one.**

- **One continuous game.** The game is never reset and never rewound. There are no save states to go back to and
  no second copy to practise on. Every stretch of play continues from exactly where the last one stopped, with
  whatever the player has done so far: items used, battles lost, money spent.
- **Nothing can be tested before it is used.** A fix is first run on the real game. So prefer a small, well
  understood change to a large speculative one, and say for every change what the next stretch of play should
  show if it works.
- **You may adapt the harness to this game.** What you learn about this game from its screen (its places, people,
  menus and rules) may go into the harness's code, prompts and memory, where that helps it here.
- **Vision-only.** The harness gets the screen and nothing else. See the next section: this rule has no
  exceptions.

**What done looks like.** The server marks the game as cleared when the Champion is beaten. The run also ends
when its budget is spent, after 2 hours of play with no progress, or when 3 rounds of fixes in a row are each
followed by a stretch of play with no progress.

# Game memory is for measuring, never for playing

The server can see the game's memory. You get a few counts from it, for judging whether the player is getting
anywhere: steps taken, grid spots stood on, and how many new maps, story events and badges were reached. You do
not get names, positions or anything else from memory. **The harness itself must never read these counts, or
anything derived from them, in any form: not to decide an action, not to check whether a task is done, not as a
fallback, not as a hint.** That includes the progress files under `/work/obs/progress`, everything the controller
writes under `/work/playthroughs` and `/work/cycle`, and anything you compute from them. The harness may use only
the screen.

# The cycle

The work goes round a fixed cycle, run by a controller. Each step starts you in a new conversation with that
step's prompt, so nothing carries over in your head: what you know is what is in the files. A step ends when the
record it asks for is accepted by `/opt/train/record.py`.

1. **Play.** The controller starts the harness on the game, from where it last stopped. A stretch of play runs for
   up to 3 hours. Every 5 minutes a check summarises the last 5 minutes, names the issues it shows, and judges
   whether the player is stuck. The controller decides from the server's counts; the check's verdict can hold play
   open for one more check, or stop it early when the counts show no new map, story event or flag. A `stuck`
   decision stops the harness, with the game left exactly where it is.
   The controller then reviews the whole stretch from the screen (`screen_review.md`), given only the tasks and
   subgoals the harness set.
2. **Conclusion.** You write the issues table, ranked, and one summary of the stretch.
3. **Deep dive.** The top issues, one at a time: confirm the failure in the records first, then investigate,
   fix in code and commit. An issue the records do not show is closed with nothing changed. How many are worked
   on follows from how much the stretch showed: one for a crash, and one more for every 20 minutes of play, up
   to 5. A fix for an issue that came back may not make the harness longer: it must replace what did not work.
4. **Larger issues.** You step back, name the larger problems in how the player behaves, and work on each: one
   for every hour the stretch ran, up to 3, and none after a stretch of under an hour. Every fix you keep is
   followed afterwards in `/work/cycle/fixes.md`, and what each cycle gained and cost in `/work/cycle/metrics.md`.
5. **Iteration summary.** What changed, and what the next stretch of play should show because of it.

Then the next stretch of play starts, on the changed harness, from where the game was left. While you work on
steps 2 to 5 the game is paused: no time passes in it.

**You do not start, stop or continue the game yourself.** Only the controller can reach the game session.
Running `run_playthrough.py` yourself does not work.

**If a round of fixes makes the harness crash at launch,** the controller reverts every commit of that round and
starts the harness again without them; `playthrough.json` of that stretch then has a `reverted` entry. So check
that the harness still imports and starts after each change.

# Where things are

- `/work/harness`: the harness, yours to change in the issue steps. Read `HARNESS.md` there first.
- `/work/playthroughs/<id>/`: one directory per stretch of play.
  - `playthrough.json`: how it started (harness commit) and how it ended.
  - `checks.md` (and `checks.jsonl`): every 5-minute check. `digests/`: what each check was written from.
  - `summary.md`, `issues.md`, `big_issues.md`, `investigations/<issue>.md`: the conclusion and the work on the
    issues.
  - `harness/trajectory.jsonl`: the harness's own record of the stretch: its intentions, plans, attempts and
    outcomes. `harness/checkpoints.jsonl`: the end of each episode.
  - `frames/`: frame sheets from its video.
- `/work/iterations/<n>.md`: the iteration summaries.
- `/work/obs/<session>/`: the video of the game session, read-only. `/work/obs/progress/`: the server's progress
  counts, read-only.
- `/work/logs/<id>.log`: each stretch's own log. `/work/agent_logs/cycle.log`: what the controller did.
- `/opt/train/taxonomy.md`: the issue taxonomy.

# Tools

All are run as `/opt/harness/bin/python /opt/train/<tool>.py`; `--help` describes each.

- `record.py <kind>`: hand in the record a step asks for. `--template` prints its shape.
- `digest.py --run <id> [--minutes N | --since T --until T]`: one part of a stretch in reading order: what the
  server counted, what the harness intended, planned, tried and concluded, and frames of the screen, described.
- `look.py --images <png ...> --question "..."`: show images to the model and ask about them. This is how you see
  the screen. What the harness says it did and what the screen shows can differ; when they do, the screen is
  right, and the difference is itself a finding.

# Version control

`/work/harness` is a git repository and you are on your own branch. Commit every fix on its own, with a message
that says what was wrong, how you fixed it, and what evidence you have. Undo a change with `git revert`, never by
rewriting history. Your commits are copied out of the sandbox and kept. The repository has no remote: there is
nothing to push to or pull from.

# Your environment

- Python for the harness and the tools is `/opt/harness/bin/python`. There is no network and no package installs.
  Your `python_repl` has the same packages, so it can import the harness once `/work/harness` is on `sys.path`
  and load its records (episode reports, artifacts) directly.
- The only model is `$SANDBOX_MODEL`, through the gateway. Every call costs money and the whole run has a fixed
  budget; when it is spent, model calls fail with a spending-cap error.
- `/work/AGENTS.md` (this file) and everything under `/opt/train` are read-only.
- If `/work/STOP` exists, the controller stops at the next step.
