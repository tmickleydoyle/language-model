#!/usr/bin/env bash
# Apply this repository's GitHub protections. Safe to run again at any time.
#
#   .github/protect-repo.sh [owner/repo]
#
# Needs the GitHub CLI, signed in as a repository admin. Settings that GitHub
# only offers on public repositories are reported as skipped while the
# repository is private; run this again after making it public.
set -uo pipefail

REPO="${1:-$(gh repo view --json nameWithOwner --jq .nameWithOwner)}"
if [ -z "$REPO" ]; then
    echo "Could not tell which repository this is; pass owner/repo." >&2
    exit 1
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

apply() {
    local what="$1"
    shift
    local out
    if out=$(gh api "$@" 2>&1); then
        echo "applied  $what"
    else
        echo "skipped  $what: $(echo "$out" | sed -n 's/^.*gh: //p' | tail -1)"
    fi
}

echo "Protecting $REPO"

# Rulesets (.github/rulesets/):
#   main-checks:  CI must pass, no force-pushes, no deletion. Nobody can bypass it.
#   main-review:  changes arrive by pull request with a code owner's approval.
#                 Admins may merge their own pull request without a second person.
#   release-tags: only admins create, move or delete tags, and so releases.
for file in "$HERE"/rulesets/*.json; do
    name=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["name"])' "$file")
    ruleset_id=$(gh api "repos/$REPO/rulesets" --jq ".[] | select(.name == \"$name\") | .id")
    if [ -n "$ruleset_id" ]; then
        apply "ruleset \"$name\" (updated)" -X PUT "repos/$REPO/rulesets/$ruleset_id" --input "$file"
    else
        apply "ruleset \"$name\" (created)" -X POST "repos/$REPO/rulesets" --input "$file"
    fi
done

# Actions: only GitHub's own actions, pinned to a commit; a read-only token
# that cannot approve pull requests.
apply "only selected actions, pinned by commit" -X PUT "repos/$REPO/actions/permissions" \
    -F enabled=true -f allowed_actions=selected -F sha_pinning_required=true
apply "only actions published by GitHub" -X PUT "repos/$REPO/actions/permissions/selected-actions" \
    -F github_owned_allowed=true -F verified_allowed=false
apply "read-only workflow token" -X PUT "repos/$REPO/actions/permissions/workflow" \
    -f default_workflow_permissions=read -F can_approve_pull_request_reviews=false

# Releases cannot be edited once published: nobody can swap the weights
# attached to one.
apply "immutable releases" -X PUT "repos/$REPO/immutable-releases"

# Nothing uses the wiki; leave no unreviewed place to publish under this name.
apply "wiki off" -X PATCH "repos/$REPO" -F has_wiki=false

# Dependencies
apply "Dependabot alerts" -X PUT "repos/$REPO/vulnerability-alerts"
apply "Dependabot security updates" -X PUT "repos/$REPO/automated-security-fixes"

# Public repositories only
apply "approval before workflows run for outside contributors" \
    -X PUT "repos/$REPO/actions/permissions/fork-pr-contributor-approval" \
    -f approval_policy=all_external_contributors
apply "secret scanning with push protection" -X PATCH "repos/$REPO" \
    -f "security_and_analysis[secret_scanning][status]=enabled" \
    -f "security_and_analysis[secret_scanning_push_protection][status]=enabled"
apply "private vulnerability reporting" -X PUT "repos/$REPO/private-vulnerability-reporting"
