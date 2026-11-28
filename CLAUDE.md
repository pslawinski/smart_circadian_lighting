# Working rules for this repo

This is a rewrite of the Smart Circadian Lighting Home Assistant integration, done across many
short sessions. The owner wants to save tokens. Follow these rules exactly.

## Start of a session
1. Read this file and `docs/PLAN.md`. Nothing else yet.
2. Do only the step the session prompt names. Do not start the next step.
3. Read only the `docs/SPEC.md` sections the step lists (grep by rule ID, e.g. `grep -n "^- O1[0-9]" docs/SPEC.md`).
   Do not read the whole spec unless the step says so.

## While working
- The legacy code is on branch `legacy` (tag `legacy-final`). Read a legacy file only if the step
  says to, with `git show legacy:<path> | sed -n 'A,Bp'` for just the lines needed.
- Read files in ranges (`sed -n`, `grep -n`), not whole, unless they are small.
- Run tests quietly: `uv run pytest -q -x --no-header -p no:cacheprovider 2>&1 | tail -20`.
- Don't paste large diffs or logs into the conversation. Summarize.
- No subagents unless the owner asks.
- The spec wins. If code and spec disagree, or the spec is unclear, stop and ask; don't guess.
- Every test names the rule IDs it covers in its docstring.
- Commit at the end of the step (small, focused commits are fine during it).

## End of a session
1. Update `docs/PLAN.md`: mark the step done, collapse it to one line, and remove detail that is
   no longer needed (git history keeps it). Add anything the next step must know under its entry,
   in a sentence or two.
2. Commit and push (`git push`; if no GitHub login is set up, say so).
3. Finish with the next-session prompt, in this exact shape, as a fenced markdown block:

````markdown
Set this session's title to "SCL <NN> — <short step name>".
Repo: ~/Projects/smart_circadian_lighting. Follow CLAUDE.md. Do step <NN> in docs/PLAN.md.
````

Keep it that short. Everything else belongs in PLAN.md.

## Environment
- Python via `uv` (project venv, Python 3.14; HA 2026.11 needs >=3.14.2). `uv sync` installs dev deps.
- Live Home Assistant config share: `/Volumes/config` (HA 2026.11.3). Deploy by copying
  `custom_components/smart_circadian_lighting/` there; the owner restarts HA.
