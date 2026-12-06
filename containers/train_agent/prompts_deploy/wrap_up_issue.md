TIME IS UP for this issue. Stop investigating. You have [[MINUTES]] minutes to settle the harness and hand in the
fix record, then end your turn.

Choose one, from what you know now:

- **Keep the fix.** Only when it is finished and you have good reason to think it works, since it runs next on the
  real game with no test. Commit any finished work, check the harness still starts
  (`cd /work/harness && /opt/harness/bin/python -c "import run_playthrough"`), then hand in
  `"status": "unverified"` with its `commits` and a `note` saying what the next stretch of play should show.
- **Discard it.** `git revert` every commit you made in this step (and discard uncommitted changes), so the
  harness is exactly as it was when the step began, then hand in `"status": "deferred"` with a `note` saying
  what you tried and what is left. A half-finished change is discarded, not kept.

Write /work/cycle/drafts/fix.json and run `/opt/harness/bin/python /opt/train/record.py fix` (and hand in any
other record this step still needs: [[KINDS]]). Fix what it reports and end your turn when it says ACCEPTED.

What is still missing:
[[ERRORS]]
