# Security

## Reporting a vulnerability

Please do not open a public issue. Use "Report a vulnerability" under the
repository's Security tab, or email tmickleydoyle@gmail.com. You should hear
back within a week.

Only the current `main` branch is supported.

## What to know before running this code

- **Checkpoints are pickle files.** The scripts load them with
  `torch.load(..., weights_only=False)`, which runs whatever code the file
  contains. Load only checkpoints you trained yourself or got from someone you
  trust.
- **The autocomplete server has no authentication.** It binds to `127.0.0.1`
  by default and is meant for one person on their own machine. It refuses
  requests that a page on another site could make: those with a foreign
  `Origin`, and those addressed to a host name other than `localhost`, so open
  it by IP address or as `localhost`. With `--host 0.0.0.0` anyone who can
  reach the machine can read the prompts that were sent and make the model
  train on theirs, so do not do that on a shared network.
- **Sent prompts are stored in plain text** in `data/sent_prompts.jsonl`.
- **The data scripts download public datasets** from Hugging Face and train on
  them as they are.

## How the repository is protected

- `main` accepts changes only through pull requests. CI has to pass, for
  everyone. A code owner has to approve; admins may merge their own pull
  request without a second reviewer. Force-pushes and deletion are blocked.
- Workflows run with a read-only token and use only GitHub's own actions,
  pinned to a commit. They run on `pull_request` and on pushes to `main`,
  never on `pull_request_target`, so code from a fork does not see a secret.
- Dependabot alerts are on, and Dependabot keeps the pinned actions current.

The settings are in `.github/rulesets/` and are applied with
`.github/protect-repo.sh`.
