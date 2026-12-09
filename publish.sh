#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(git branch --show-current)" = astro-source
test -z "$(git status --porcelain)"
git fetch origin master astro-source
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/astro-source)"
npm run build
grep -qx jinjeon.me dist/CNAME
test -f dist/.nojekyll
test -s dist/index.html
tmp=$(mktemp -d)
git worktree add --detach "$tmp" origin/master
trap 'git worktree remove --force "$tmp"' EXIT
git -C "$tmp" rm -qr .
cp -R dist/. "$tmp/"
git -C "$tmp" add -f .
git -C "$tmp" diff --cached --quiet && exit 0
git -C "$tmp" commit -m "Publish portfolio from $(git rev-parse --short HEAD)"
git -C "$tmp" push origin HEAD:master
