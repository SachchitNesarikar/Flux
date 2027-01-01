# Security policy

## Supported versions

FLUX is an experimental research repository. No maintained security-release
branch or guaranteed response window is currently declared. Report the affected
commit or tag and whether the issue also reproduces on the current `main`.

## Reporting a vulnerability

Do not include credentials, private model access tokens, or exploitable payloads
in a public issue. The repository does not currently document a private
security reporting channel. The maintainer must configure GitHub private
vulnerability reporting or publish another verified contact before private
reports can be sent. Until then, use a public GitHub issue only for a concise
notice that avoids sensitive details.

Include the affected revision, environment, impact, reproduction steps, and
any proposed mitigation. The maintainer should acknowledge receipt, assess
scope and severity, coordinate a fix and disclosure, and publish an advisory
when appropriate. No response-time commitment is made until a maintainer sets
one.

## Security limitations

The project is not represented as production-ready or hardened for untrusted
inputs, multi-tenant serving, hostile model artifacts, or secret isolation.
Benchmark and exactness checks are not security audits.
