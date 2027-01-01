# Release policy

## Versioning and refs

Use Semantic Versioning for FLUX releases: `MAJOR.MINOR.PATCH`. A major version
signals an incompatible supported interface change, a minor version adds a
backward-compatible capability, and a patch version contains compatible fixes
or documentation. Research candidates that have not met qualification should
be labelled experimental in release notes.

Keep `main` as the integration branch and use short-lived `feature/*`, `fix/*`,
`perf/*`, and `experiment/*` branches for work. A branch is a moving line of
development, not a release. Publish a release from an annotated `vX.Y.Z` tag
pointing to the exact qualified commit. Do not move or reuse published tags.

## Qualification

Before tagging a release:

1. Run CPU correctness and static checks on the release candidate.
2. For changes to CUDA, KV state, forward execution, or scheduling, run the
   appropriate exactness and GPU checks on the declared hardware.
3. For performance claims, compare multiple trials on matching hardware,
   software, model revision, workload, and configuration. Preserve raw data.
4. Record source commit and dirty state separately from model revision using
   the [benchmark manifest](docs/benchmarking.md).
5. Update `CHANGELOG.md` with verified changes and prepare release notes that
   state tested scope, commands, limitations, and evidence.

Do not describe CPU tests as CUDA qualification. Do not carry forward a result
when workload or environment identity changed without disclosing the change.

## Release notes and rollback

Release notes should link the tag and changelog entry, identify the tested
configuration, summarize compatibility changes, provide validation evidence,
and state known limitations. If a release is incorrect, publish a new patch or
mark the release as withdrawn with an explanation; do not rewrite tag history.
Document a rollback recommendation to the prior known-good tag when practical.

## Release checklist

1. Run the full correctness suite and record exact commands and results.
2. Run GPU qualification on the declared target hardware.
3. Confirm token and KV exactness for affected execution paths.
4. Record benchmark provenance, multiple trials, and raw artifacts when making
   performance claims.
5. Compare against a matching baseline environment and workload.
6. Update the changelog with verified changes.
7. Review setup, architecture, limitations, and compatibility documentation.
8. Create an annotated semantic-version tag at the qualified commit.
9. Publish release notes with scope, evidence, and known limitations.
10. Preserve a reproducible source snapshot and state the rollback target.

## Existing history

The repository has historical version branches and only a small set of local
tags. Their exact GitHub release targets have not been reconciled in this
workspace. This policy does not retroactively redefine those refs.
