#!/bin/sh
# Builds the site and publishes dist/ as the gh-pages branch, which GitHub
# Pages serves at https://moea.github.io/cromulator3d/.
#
# The branch is rewritten with a single commit each time: it holds build
# output only, so its history is not worth keeping.
set -e
cd "$(dirname "$0")/.."

npm run build

index=$(mktemp)
trap 'rm -f "$index"' EXIT
rm -f "$index"   # git wants to create the index file itself
GIT_INDEX_FILE="$index" git --work-tree=dist add -A
tree=$(GIT_INDEX_FILE="$index" git write-tree)
commit=$(git commit-tree "$tree" -m "Deploy $(git rev-parse --short HEAD)")
git push --force origin "$commit:refs/heads/gh-pages"
echo "Deployed $(git rev-parse --short HEAD) to gh-pages."
