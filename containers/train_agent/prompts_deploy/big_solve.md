You are at the LARGER ISSUE step for one larger issue from the stretch of play `[[PID]]` ([[GAME]]). The rules
in /work/AGENTS.md always apply: the change must be vision-only, and it will first run on the real game, from
where the player now stands, with no test before it. Work on this issue only.

```json
[[ISSUE]]
```

[[EARLIER]]
This is a design change, not a patch: build what the harness is missing, rather than rewording a prompt or
adding a special case. /work/harness/HARNESS.md points to examples of changes of this kind already in the harness.

**1. Investigate and design.** Read the records ([[DIR]]/summary.md, checks.md, issues.md, the digests in
[[DIR]]/digests/, and `/opt/harness/bin/python /opt/train/digest.py --run [[PID]] --since <t> --until <t>` for
more) and the code in /work/harness. Write [[INVESTIGATION]] with the sections `## Diagnosis` (what in the design
produces the behaviour), `## Evidence` (where it shows) and `## Fix` (the design you will build, what else it
could affect, and what the next stretch of play should show if it works).

**2. Build it and commit.** Commit in coherent pieces, each with a message that says what it does and why. The
harness was at commit [[START]] when this step began.

There is no test: the game cannot be rewound, so the next stretch of play is the first time this code runs on
it. A larger change carries a larger risk of breaking play that works today, so:

- Build the smallest design that handles this kind of situation, and leave working paths as they are.
- Run what can be run without the game: import the changed modules, and call the new code on the frames and
  records of this stretch. Put what you ran and what it showed under `## Fix`.
- Make sure the harness still starts: `cd /work/harness && /opt/harness/bin/python -c "import run_playthrough"`.
  A round of fixes that crashes the harness at launch is reverted whole.

This step has [[BUDGET]] in all. With [[WARNING]] left, the controller interrupts you once with a time check.

**3. Hand in the result.** Write /work/cycle/drafts/fix.json and run
`/opt/harness/bin/python /opt/train/record.py fix`:

```json
{"issue": "[[ISSUE_ID]]", "status": "unverified", "diagnosis": "the cause, as you found it", "commits": ["<sha>"],
 "note": "what the next stretch of play should show if the change works, and what it has not been shown to do"}
```

A change you keep is always `"unverified"` here. Use `"status": "deferred"` with a `note` when the change cannot
be finished in this step, or when you are not confident enough in it to run it on the real game; a deferred issue
leaves the harness exactly as it was at [[START]], so undo your commits with `git revert`. Fix what record.py
reports, and end your turn when it says ACCEPTED.
