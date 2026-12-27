# Git: the user commits

- Never run `git commit`, `git push`, `git tag`, `git merge`, `git rebase` or `git reset` unless the user explicitly
  asks for that action in the current message ("commit this", "push", ...). Approval for one commit does not extend
  to later ones.
- Leave changes in the working tree and tell the user what changed and which files, so they can review and commit.
- Allowed without asking: read-only git (`status`, `diff`, `log`, `show`, `ls-files`, `check-ignore`) and, when the
  user asks to stop tracking files, `git rm --cached` (index only, files stay on disk); say that it is staged, not
  committed.
- `.claude/settings.json` enforces this: `git commit`, `git push` and `git tag` always prompt for confirmation.
- Stay out of git (see `.gitignore`): `paper/`, `simulation/build/`, `results/numerical/cache/`, and all data files
  (`*.npz`, `*.csv`), in `results/` and `simulation/plans/`: too many files, and the code creates them. Never force-add them.
  They exist only on the user's disk, so never delete or overwrite one.
