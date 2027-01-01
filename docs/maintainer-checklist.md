# Maintainer follow-up

These items need a repository maintainer or information unavailable in the
local checkout:

- **License:** confirm ownership and provenance of repository code, the logo,
  and competition materials. Apache-2.0 is a reasonable candidate for this
  infrastructure project because it includes an explicit patent grant; MIT is
  simpler if that grant and its related terms are not needed. Neither should
  be published until the maintainer confirms rights over all included content.
- **Competition documents:** provide the problem statement and evaluation
  documents with redistribution permission, or verify official source links.
- **Citation metadata:** Git history supplies commit author strings, but no
  authoritative complete author list, paper, DOI, or publication date was
  found. Confirm author attribution and publication information before adding
  formal citation metadata.
- **Code owners:** replace the comment in `.github/CODEOWNERS` with verified
  GitHub usernames or teams.
- **Formatting policy:** the Python tree does not use a repository-wide
  formatter. Avoid broad formatting changes unrelated to a contribution.
- **Private security reports:** enable GitHub private vulnerability reporting
  or provide a verified private contact path. No response-time promise is set.
- **Release history:** verify GitHub Releases and their target commits against
  the local branch/tag reconciliation before publishing historical notes.
- **README review:** review this iteration's additive README documentation and
  the pre-existing local README edit together before release.
- **Shared Colab helper:** the local README and `tests/test_colab_runner.py`
  refer to `two_clocks_colab.py`, which is present locally as an untracked
  pre-existing file. Include or otherwise resolve that helper before publishing
  the README snippet in a clean checkout. The ZIP packer now excludes the
  contributor `.venv`; do not use it to bundle unrelated local research files.

## Suggested GitHub repository settings

In GitHub's repository settings, maintainers should consider:

- Protect `main` and require pull requests before merging.
- Require the `Static quality and repository integrity` and `CPU correctness`
  CI checks.
- Require conversation resolution and block force pushes and branch deletion
  on protected branches.
- Enable secret scanning and push protection when available for the plan.
- Review security alerts, dependency update PRs, and private vulnerability
  reporting settings.

This checklist documents settings for a maintainer to review; it does not
change any remote configuration.
