# Working Agreements

## AI Policy and GitHub (mandatory)

- Follow the LLM policy in `docs/source/contributing.rst` (section "LLM policy"): PRs fully
  written or submitted by an agent are not accepted.
- Never act autonomously on GitHub. Do not open, edit, comment on, review, or reply to issues
  or PRs unless the user has approved the exact content.
- Open a PR only when asked, and as a draft until the user has reviewed it.
- Mark AI-generated text in issues, PRs and comments as such (e.g. a quote block or an
  "AI-generated" heading). Never present it as human-written.
- Use the issue and PR templates. In the PR template, the LLM-usage box must reflect how the
  code was actually written; never tick it on the user's behalf without asking.
- Before opening an issue or PR, search for open duplicates
  (`gh search issues --repo deepinv/deepinv --state open "<keywords>"`, same with `gh search prs`)
  and show likely duplicates to the user.
- To review a PR, use the `ai-review` skill (`.claude/skills/ai-review/SKILL.md`).

## Scope

- Prefer the smallest clear change that fully satisfies the requested behavior.
- Do not refactor, rename, reformat, or clean unrelated code.
- Preserve backwards compatibility unless an API change is explicitly requested.
- Do not introduce dependencies unless explicitly required.
- Stop when the requested outcome and its focused validation are complete.

## Investigation

- Use targeted inspection rather than broad repository exploration.
- Before editing, identify the closest existing implementation and its corresponding
  tests. Treat these as the primary references for API design, naming, typing,
  docstrings, error handling, and test structure.
- Prefer repository source code and tests over external documentation.
- Consult external documentation only when behavior depends on an external API,
  version-specific semantics, or information unavailable in the repository.
- For small localized changes, do not produce a separate implementation plan.
- For cross-module changes or public API changes, establish the affected contract
  and validation strategy before editing.

## Implementation

- Avoid boilerplate and favor straightforward implementations.
- Prefer existing deepinv abstractions over introducing new ones.
- Introduce private helpers only when logic is reused or when they materially
  improve readability; keep simple one-off logic inline.
- Avoid speculative abstractions for possible future use.
- Preserve tensor device, dtype, shape semantics, and autograd behavior unless
  the requested behavior explicitly changes them.
- Avoid unnecessary tensor copies and CPU/NumPy round trips.
- Match the surrounding code's conventions rather than imposing a different style.

## deepinv Conventions

The contributing guidelines in `docs/source/contributing.rst` are authoritative; if this file
disagrees with them, they win. The rules below apply to almost every change.

- Keep Python code compliant with Black and Ruff; respect Ruff's banned imports and APIs.
- Use typing and reST docstrings consistent with neighboring public APIs.
- Validate user inputs with explicit exceptions (`ValueError`, `TypeError`), never `assert`;
  do not silence assert lint rules with `noqa`.
- No mutable default arguments. Every operation must be batched.
- `nn.Module`s (e.g. physics) must not store `device` or `dtype` attributes.
- Optional dependencies: import in try/except with
  `to use ..., x is required. Install it using...`.
- Never break a public API silently: deprecate first (see below).
- For public classes and functions, check whether exports, API docs, User Guide entries and a
  changelog entry are needed. Do not fabricate a PR number for the changelog.
- ASCII only in new code comments.

Read the matching section of `docs/source/contributing.rst` when the task involves:

| Task | Section |
|---|---|
| Docstrings or examples (`examples/`) | Docstring Guidelines |
| Deprecating or changing a public API | Backwards Compatibility |
| New physics operator | Contributing new physics |
| New dataset | Contributing new datasets |
| Changelog entry | 6. Log your changes |
| API reference, User Guide, docs build | 4. Write docs |
| Copying external code, new dependencies | General technical details |
| Reviewing a PR | How to review PRs (or use the `ai-review` skill) |

## Tests

- Behavioral changes should normally have a test; bug fixes a regression test when practical.
- Prefer adding cases to an existing generic or parametrized test (e.g. a registry such as
  `OPERATORS` in `deepinv/tests/test_physics.py`) over new test machinery.
- Tests must check that the code does what it claims, not only that it runs.
- Run the narrowest test that demonstrates the requested behavior first; run broader tests
  only when the affected surface justifies them.
- Run Black and Ruff only on touched Python files during iteration unless broader
  validation is explicitly requested.
- Docstring `:Example:` blocks run as doctests. Check docs by building only what changed
  (see "4. Write docs"); avoid a full `make html` unless asked.

## Environment

- Use the environment the user already has: a `.venv` in the repo root (run with
  `uv run --no-sync ...`) or pixi (`pixi run -e full ...` for features needing non-Python
  software, e.g. PET).
- If a tool or package is missing, stop and ask the user. Do not install alternatives or
  change the environment on your own.

## Exploratory Code

- Put scratch scripts and throwaway experiments in `tmp/` at the repo root (git-ignored).
  Never commit files from it.
- Use executable `.py` files with a shebang for notebook-style or exploratory code.
- Do not create `.ipynb` files unless explicitly requested.

## Commits and PR Descriptions

- Do not commit or push unless the user asks.
- Keep commit messages short; no bullet list restating the diff.
- PR descriptions: what changed and why; for bug fixes, the root cause and how the fix works;
  if there were alternative approaches, why this one. Include a test plan with the exact
  commands run.
- Disclose that an AI assistant was used.

## Completion

- Inspect the final diff for unrelated changes.
- Report:
  - the behavioral change,
  - the validation actually run,
  - any remaining uncertainty or intentionally untested surface.
