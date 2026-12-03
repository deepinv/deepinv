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

- Treat `pyproject.toml` and the contributing guidelines (`docs/source/contributing.rst`,
  section "Contributing style guides") as authoritative. Read them before public API changes.
- Keep Python code compliant with Black and Ruff.
- Respect Ruff's configured banned imports and APIs rather than bypassing them.
- Use typing consistently with neighboring public APIs.
- Use deepinv's existing reStructuredText docstring conventions.
- For public classes and functions, check whether exports, API documentation,
  User Guide entries, and changelog entries are required.
- Do not fabricate a PR number for the changelog.
- Validate user inputs with explicit exceptions (`ValueError`, `TypeError`), never `assert`.
  Do not silence lint rules about asserts with `noqa`.
- No mutable default arguments (e.g. dicts or lists).
- Every operation must be batched.
- `nn.Module`s (e.g. physics) must not store `device` or `dtype` attributes; only tensors,
  parameters and buffers carry them.
- Import optional dependencies in a try/except with the message
  `to use ..., x is required. Install it using...`.
- Write ASCII only in new code comments and docstrings, unless the math needs otherwise.

## Deprecations

- Never break a public API silently. Keep the old behaviour as default, add an opt-in to the
  new one, a deprecation notice in the docstring, and a warning using the helpers in
  `deepinv/utils/decorators.py` (`_deprecated_class`, `_deprecated_func`,
  `_deprecated_func_replaced_by`, `_deprecated_argument`, `_deprecated_alias`,
  `_deprecate_attribute`).
- Add a changelog entry when deprecating and when finally removing the feature.

## Tests

- Behavioral changes should normally have a test.
- Bug fixes should include a regression test when practical.
- Prefer adding cases to an existing generic or parametrized test over creating
  redundant test machinery (e.g. new linear physics: add to `OPERATORS` and `find_operator`
  in `deepinv/tests/test_physics.py`).
- Tests must check that the code does what it claims (values, convergence, limit cases),
  not only that it runs.
- Dataset tests must mock IO (e.g. `os.listdir`), since CI cannot download the data.
- `:Example:` blocks in docstrings run as doctests during the docs build; keep them small and
  correct.
- To check docs, build only what changed: from `docs/`, `PATTERN=<path> make html-pattern`,
  or `make html-fast` (no examples). Avoid a full `make html` unless asked.
- Run the narrowest test that demonstrates the requested behavior first.
- Run broader tests only when the affected surface justifies them.
- Run Black and Ruff only on touched Python files during iteration unless broader
  validation is explicitly requested.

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
  
## Code Review Rules

Reviews should primarily assess whether the change fits naturally into the
existing deepinv codebase.

### Scope and codebase fit

- Flag changes unrelated to the requested feature or bug fix, even when they are
  individually reasonable.
- Prefer the smallest change that satisfies the requested behavior.
- Flag abstractions, helpers, configuration mechanisms, or generalizations that
  are not justified by the current change.
- Flag duplicated functionality when deepinv already provides an appropriate
  abstraction.
- Flag implementations that noticeably diverge from nearby deepinv conventions
  for API design, naming, typing, docstrings, control flow, tests, or file placement.
- Flag public API additions or integration patterns that differ from comparable
  existing deepinv components.

When reporting a convention mismatch, point to a concrete nearby class, function,
test, or module establishing the relevant precedent. Do not turn generic coding
preferences into findings.

### Review scope

- Start from the diff and inspect only the surrounding code needed to understand it.
- For convention questions, inspect at most one or two representative existing
  implementations unless additional inspection is necessary for a concrete finding.
- Do not broadly audit the affected module or repository.
- Do not run tests, Ruff, Black, documentation builds, examples, or galleries
  during code review unless explicitly requested.
- Assume the implementation agent is responsible for routine validation.
- Report concrete correctness problems noticed during review, but do not perform
  an exhaustive correctness analysis.

### Review output

Prioritize:

1. scope creep
2. inconsistency with existing DeepInv patterns;
3. unnecessary complexity or abstraction;
4. missed reuse of existing functionality;
5. API or integration inconsistency;
6. concrete correctness regressions.

Do not manufacture findings when the change is appropriate.