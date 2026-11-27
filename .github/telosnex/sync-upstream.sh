#!/usr/bin/env bash
# Telosnex fork only. Merges upstream's latest release into main, then
# starts a release of main if no release of ours has it yet.
#
# The merge stops (exit 1) when it conflicts, or when it changes
# .github/workflows: the Actions token cannot push workflow files. Then
# merge by hand (the error says how) and run Sync upstream again.
#
# Env: GH_TOKEN, GITHUB_REPOSITORY; UPSTREAM (default pithings/unkernel);
# RELEASE=true to start the release (otherwise it only says it would);
# TAG, an upstream release tag to merge instead of the latest (for tests).
set -euo pipefail

upstream="${UPSTREAM:-pithings/unkernel}"
tag="${TAG:-$(gh release view -R "$upstream" --json tagName --jq .tagName)}"
git fetch -q --no-tags "https://github.com/$upstream.git" "+refs/tags/$tag:refs/upstream/$tag"
up="$(git rev-parse "refs/upstream/$tag^{commit}")"
echo "upstream's latest release: $tag (${up::7})"

by_hand() {
	echo "To merge by hand:"
	echo "  git fetch https://github.com/$upstream.git tag $tag --no-tags"
	echo "  git checkout main && git merge $tag && git push"
	echo "then run Sync upstream again to start the release."
}

if git merge-base --is-ancestor "$up" HEAD; then
	echo "main has it already"
else
	git config user.name "github-actions[bot]"
	git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
	if ! git merge -q --no-ff --no-edit -m "Merge upstream $tag" "$up"; then
		echo "::error::merging upstream $tag conflicts in: $(git diff --name-only --diff-filter=U | tr '\n' ' ')"
		git merge --abort
		by_hand
		exit 1
	fi
	if [ -n "$(git diff --name-only HEAD^1 HEAD -- .github/workflows)" ]; then
		echo "::error::upstream $tag changes .github/workflows, which the Actions token cannot push"
		by_hand
		exit 1
	fi
	git push -q origin HEAD:main
	echo "merged upstream $tag into main: $(git rev-parse --short HEAD)"
fi

ours="$(gh release view -R "$GITHUB_REPOSITORY" --json tagName --jq .tagName 2>/dev/null || true)"
if [ -n "$ours" ] && git merge-base --is-ancestor "$up" "$(git rev-parse "$ours^{commit}")"; then
	echo "our release $ours has upstream $tag: nothing to release"
	exit 0
fi
running="$(gh run list -R "$GITHUB_REPOSITORY" --workflow release.yml --json status \
	--jq 'map(select(.status != "completed")) | length')"
if [ "$running" != 0 ]; then
	echo "a release is running already"
elif [ "${RELEASE:-}" = true ]; then
	gh workflow run release.yml -R "$GITHUB_REPOSITORY" --ref main -f release=true
	echo "started a release of main (our latest: ${ours:-none})"
else
	echo "would start a release of main (our latest: ${ours:-none})"
fi
