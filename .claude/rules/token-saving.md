# Token saving (applies to every session)

Reading
- Search before reading: `grep -n` / `rg` for the symbol or section, then `Read` with `offset`/`limit`.
- Do not re-read a file you just wrote or edited; the tool already confirmed it.
- Never print data files: CSV/npz go through a short Python summary (keys, shape, a few values).

Command output
- Trim every command: `| tail -n 20`, `| head`, `| cut -c1-160`.
- Show the user only the few numbers that decide something, and point to the file with the full table.

Long runs
- Anything over ~2 minutes runs in the background; wait for the completion notice instead of polling. At most one
  status check when the user asks.
- One heavy job at a time: one GPU launch (`run_sims` is sequential), or one numerical driver with its own workers.
- Before a run, estimate its time once (`run_sims --dry`; `run_numerical.py` prints an estimate after its first batch).
  If it will exceed 30 minutes, say so and offer the smaller version first.

Replies
- Answer with the decision and the numbers behind it (a small table), not a recap of earlier turns. Point to the READMEs
  instead of repeating their content.
- No subagents unless the user asks; do the work inline.
