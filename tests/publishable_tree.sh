#!/usr/bin/env bash
# Every file of the source tree could be published.
#
# Reader scripts once carried the data folders of one machine as absolute paths (a cluster filesystem, a user's
# home folder). This test reads every text file of the tree and refuses such site-specific text, and batch-account
# options, so the next one fails here instead of being published.
#
# Usage: publishable_tree.sh SOURCE_DIR
#   In a git checkout the tracked files are scanned (what a push publishes; untracked job scripts and logs are not).
#   In a tree without git metadata (a release archive) every file is scanned, apart from hidden folders other than
#   .github and build folders (any folder holding a CMakeCache.txt).
set -uo pipefail

src=${1:-}
[ -n "$src" ] && [ -d "$src" ] || { echo "usage: $0 SOURCE_DIR (an existing folder; got '$src')" >&2; exit 2; }
echo x | grep -qP 'x' 2>/dev/null || { echo "$0: needs grep with -P (GNU grep)" >&2; exit 2; }

# Absolute paths on shared cluster filesystems or in a user's home folder, and batch-account options.
SITE_TEXT='(?<![\w.$}])/(?:project|scratch|lustre\d*|cvmfs|nearline|home/[a-z][a-z0-9_]*|Users/[A-Za-z][\w.-]*)/|\b[A-Za-z]:\\Users\\|--account[= ]'

# 1. The pattern sees the kind it refuses and leaves ordinary text alone (the words are split so that this file
#    itself holds none of them).
bad=("  File \"/lus""tre07/proj""ect/1234/someone/x.py\", line 9"
     "#SBATCH --acc""ount=abc"
     "cd /scr""atch/someone/run"
     "base_dir = \"/ho""me/someone/data\""
     "# directory = \"/Us""ers/someone/Library/x\""
     'out = r"C:\Us''ers\someone\x"')
good=("--base_dir data" '$SLURM_TMPDIR/run' "#SBATCH --mem=128G" '${HOME}/x' "a/proj""ect/b" "/home" "./scr""atch/x")
nfail=0
for s in "${bad[@]}"; do
  printf '%s\n' "$s" | grep -qP -e "$SITE_TEXT" || { echo "SELF-CHECK FAIL: not refused: $s"; nfail=$((nfail+1)); }
done
for s in "${good[@]}"; do
  printf '%s\n' "$s" | grep -qP -e "$SITE_TEXT" && { echo "SELF-CHECK FAIL: refused: $s"; nfail=$((nfail+1)); }
done
[ $nfail -eq 0 ] || exit 1

# 2. The files of the tree (this file is left out: its own examples are split, but its pattern is not).
self=tests/publishable_tree.sh
list=$(mktemp) || exit 2
trap 'rm -f "$list"' EXIT
if [ -e "$src/.git" ]; then
  git -C "$src" ls-files -z > "$list" \
    || { echo "$0: $src has git metadata but 'git ls-files' failed; fix the checkout (e.g. safe.directory)" >&2; exit 2; }
  mode="tracked files"
else
  ( cd "$src" && find . -type d \( -name '.?*' ! -name .github -o -exec test -e '{}/CMakeCache.txt' ';' \) -prune \
         -o -type f -size -1024k -print0 | sed -z 's|^\./||' ) > "$list"
  mode="all files (no git metadata)"
fi
nfiles=0; hits=""
while IFS= read -r -d '' f; do
  p="$src/$f"
  [ -f "$p" ] && [ "$f" != "$self" ] || continue
  nfiles=$((nfiles+1))
  h=$(grep -I -n -o -P -e "$SITE_TEXT" -- "$p" 2>/dev/null | sed "s|^|$f:|")
  [ -n "$h" ] && hits+="$h"$'\n'
done < "$list"

echo "publishable_tree: scanned $nfiles $mode under $src"
[ $nfiles -gt 0 ] || { echo "publishable_tree: no files found; is $src the source folder?" >&2; exit 1; }
if [ -n "$hits" ]; then
  echo "site-specific text in the repository (absolute cluster or home paths, batch accounts)."
  echo "Use relative paths, a command-line argument or a placeholder such as <data_dir>, and keep the batch"
  echo "scripts and logs of one machine out of the repository:"
  printf '%s' "$hits" | sed 's/^/  /'
  exit 1
fi
echo "publishable_tree: PASS"
