# FLUX Iteration 1 baseline audit

This audit records the repository state observed before Iteration 1 edits. It is
not a release qualification and does not validate GPU behavior.

## Working tree and refs

- Working directory: `/home/grinding/dev/Flux`.
- Current branch: `main`, at `04703a2e33c16562a46289570001bfaccb2c8870`.
- `main` is five commits ahead of and five behind the locally cached
  `origin/main` (`a7f076bf77f6b253d45a3d6bec56801d385dee5a`). The histories
  diverge after the v0.4.11 implementation.
- Before this task, `README.md` was modified and these paths were untracked:
  `Investigations/`, `STATUS.md`, `audit.py`, `policies/capped_decode.py`,
  `practice.py`, `replay.py`, `tests/test_colab_runner.py`, `two_clocks/`, and
  `two_clocks_colab.py`. They are preserved as pre-existing user work.
- Local branches include `main`, `v0.1.0`, `v0.1.3`, `v0.2.0`, `v0.2.5`,
  `v0.3.0`, `v0.4.0`, and `v0.4.11`. Local tags are `v0.1.0` and
  `iicpc-submission`. The version branches point at release implementation
  commits, while cached remote version branches point at separate CI commits.
- The only available remote-tracking branch is `origin/main` plus the version
  branches listed above. A live `git ls-remote origin` check failed because
  this environment cannot resolve `github.com`; GitHub release pointers could
  not be independently checked.
- A pre-existing stash exists: `stash@{0}` (`wip-v0.2.5-before-v0.3.0`).

## Build, test, and benchmark baseline

- The tracked workflow `.github/workflows/ci.yml` installs pytest and then
  conditionally installs dependencies. `requirements.txt` only includes
  Transformers; `kit/benchmark/requirements.txt` includes that file. The test
  module imports Torch and Transformers during collection, so CI dependency
  setup is incomplete unless an unrelated environment happens to supply Torch.
- `tests/test_engine.py` contains CPU engine/exactness tests and a CUDA graph
  test guarded by `torch.cuda.is_available()`. No distinct GPU test job exists.
- The root notebook still points to
  `https://github.com/swayamn72/two-clocks`; it does not print a source SHA or
  report the requested Python/software/CUDA environment versions.
- `results/practice.json` is present. Its recorded environment includes a
  Tesla T4, Torch `2.12.0+cu126`, Transformers `5.15.1`, and a model
  `target_revision`. The inspected metadata does not include a FLUX source
  commit, dirty state, driver, OS, exact command, timestamp, workload hash, or
  seed. The result file is historical evidence and must remain unchanged.
- `.gitignore` excludes `kit/*.pdf`; the referenced `kit/problem-statement.pdf`
  and `kit/evaluation.pdf` are absent. No source or redistribution permission
  was found locally.
- `make_zip.py` writes `two-clocks.zip`. This naming is referenced by the root
  notebook and is retained to avoid breaking the existing workflow.
- The current Python is 3.14.8. Torch, Transformers, and pytest were not
  installed in the initial environment, so the existing test suite could not
  be collected there without dependency installation.

## Governance and provenance

- No root `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  `CHANGELOG.md`, `RELEASE_POLICY.md`, or `CITATION.cff` was present at audit
  time. Competition material and copied-code provenance have not been
  established, so a project license cannot safely be selected yet.
- The repository has one tracked test module and one existing CI workflow.
  There is no tracked `pyproject.toml` or contributor dependency file.
- Benchmark JSON, workload definitions, model settings, and inference code are
  out of scope for modification.

## Initial action boundaries

Safe work identified: repair the root notebook's repository and environment
checks; make CPU CI dependencies explicit; add lint and repository-integrity
checks; and add forward-looking contributor, release, architecture, and
benchmark documentation in new paths. Do not alter the pre-existing README
diff or any untracked user file. Do not reconcile local and remote branches,
move refs, or fetch/rewrite historical evidence.
