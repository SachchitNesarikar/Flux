# Local release reference reconciliation

This snapshot is based on local refs and the locally cached remote-tracking
refs as observed at the start of Iteration 1. A live remote query could not
resolve `github.com`, so current GitHub branches, tags, and Releases remain
unverified.

| Item | Local/cached pointer | Intended version | Status |
|---|---|---|---|
| Branch `v0.1.0` | local `1925a6f50f7aceaf48e3740101a5ef4cc8ca366a`; cached remote `205203cdbcafcac567efc8d3fc774f267b376786` | v0.1.0 | Local tag matches local branch; cached remote branch has a separate CI commit |
| Tag `v0.1.0` | `1925a6f50f7aceaf48e3740101a5ef4cc8ca366a` | v0.1.0 | Local tag; GitHub Release unverified |
| Branch `v0.1.3` | local `be28033cd8e369282722520e33253ec89828bf72`; cached remote `814d650d82ba525e905bcc6e89465634795f27df` | v0.1.3 | No local version tag; cached remote branch has a separate CI commit |
| Branch `v0.2.0` | local `96a0bfc9a9e77af295193683d2ed38ce4e878e4c`; cached remote `a4da250a619b1a6fa9168d60cd9f4db7e55b87eb` | v0.2.0 | No local version tag; cached remote branch has a separate CI commit |
| Branch `v0.2.5` | local `314ee95e539c081eae1db31dd09f180d46195525`; cached remote `d1f4635a121679dabc8f7cdad71e98b38f878595` | v0.2.5 | No local version tag; cached remote branch has a separate CI commit |
| Branch `v0.3.0` | local `0c8863549be52eb8b745eba6e4e9497b96d84c8c`; cached remote `a15264abaccc3aa3fc1fea59d60b40c8afe7d0d1` | v0.3.0 | No local version tag; cached remote branch has a separate CI commit |
| Branch `v0.4.0` | local `fcc99cb94704142efd8acb5dd29d44e5711a834a`; cached remote `8de3a8c12a49e1c24c922e89478e2015b8b79b1c` | v0.4.0 | No local version tag; cached remote branch has a separate CI commit |
| Branch `v0.4.11` | local `ab607ad2667664d86dff8816142cb79f9d3545e1`; cached remote `be6fa573e620ca2977dcaa19246f94f969d82a69` | v0.4.11 | No local version tag; cached remote branch has a separate CI commit |
| Tag `iicpc-submission` | `765cc9f83e992d899a6c6e6bfdce050fd0f3ee24` | Competition submission | Tag target is not a local version branch tip; remote release target unverified |
| GitHub Releases | Not inspected | — | Network lookup unavailable; maintainer verification required |

`main` is locally at `04703a2e33c16562a46289570001bfaccb2c8870`; its cached
remote counterpart is `a7f076bf77f6b253d45a3d6bec56801d385dee5a`. The histories
have five unique commits on each side. The version branches therefore should
not be treated as equivalent to semantic-version tags or assumed current
release pointers.

The local `v0.1.0` tag is annotated and targets the `v0.1.0` branch commit.
`iicpc-submission` is a lightweight tag targeting
`765cc9f83e992d899a6c6e6bfdce050fd0f3ee24`; its subject is a CI workflow
addition, so its release meaning needs maintainer verification.

Future releases should use the `main` integration branch, short-lived
`feature/*`, `fix/*`, `perf/*`, and `experiment/*` branches, and immutable
annotated `vX.Y.Z` tags only after qualification. This recommendation does not
change existing refs.
