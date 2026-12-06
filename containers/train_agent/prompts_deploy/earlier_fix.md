**This issue was seen before, as `[[PREVIOUS]]`, and is still here.** Once you have confirmed it in the records
(step 1), and before you design a fix, work out why the earlier attempt did not solve it. Read its investigation
([[INVESTIGATION]]) and its entry in [[ISSUES]], which names the commits of that attempt; read those commits with
`git show <sha>` in /work/harness, and check in the records of this stretch whether that code ran at all and what
it did. Do not repeat that fix or a variation of it. Your investigation needs a section
`## Why the earlier fix did not work`, and your new fix must follow from it.

**A fix for an issue that came back may not make the harness longer.** The earlier fix added code and the issue
is still here, so that code did not do its job: replace it, or the part that keeps failing, rather than adding a
case beside it. The fix record is only accepted when your commits remove at least as many lines of Python as they
add.

