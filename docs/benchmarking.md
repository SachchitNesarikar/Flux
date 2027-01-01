# Benchmark provenance and comparison

`results/practice.json` is historical evidence and must not be regenerated or
edited as part of documentation or CI work. Future runs should write a new
artifact and keep the raw per-trial records.

## Comparison requirements

Compare runs only when hardware, driver, software environment, model revision,
workload identity, configuration, and exactness criteria match. Use multiple
trials and report their distribution, not only a best run. Record exact
commands and UTC time. Keep model repository revision distinct from the FLUX
source commit. A clean commit SHA does not identify local modifications, so
record dirty state too.

Before interpreting performance, verify token exactness against the declared
reference. Preserve raw data, environment information, workload definitions,
and hashes. Treat differences in hardware or library versions as a new
experimental condition rather than a direct speedup comparison.

## Manifest

`benchmark-manifest.schema.json` defines metadata for future benchmark runs.
The model `revision` is the model repository commit; `git_commit` is the FLUX
source commit. Fill unavailable values as `null` rather than guessing. This
specification does not change benchmark execution or historical JSON.

The schema identifies workload names and hashes, trial count, seed, exact
command, timestamp, environment versions, model identity, and source-tree
state. Retain a manifest beside each new raw result artifact.
