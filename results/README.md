# Results

- `baselines/<name>/summary.json`: the reference runs the CI gate compares against.
- `latest/<name>/summary.json`: the newest real runs of the same configuration.
- `synthetic/`: dry-run output with fake stages. Git-ignored; never published.

Every `summary.json` carries a `meta` block with the command, git commit,
platform and timestamp that produced it. A number without that block does not
go in the README.
