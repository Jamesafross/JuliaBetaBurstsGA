#!/usr/bin/env bash
# Install the `bfit` command: links bin/bfit into ~/.local/bin so you can type
# `bfit main` from any folder. Run it once from the repository:
#
#   ./install.sh
#
# The link points at this clone, so `git pull` updates the command too.
# `ga`, the old name of the command, is linked too and does the same.
# To uninstall: rm ~/.local/bin/bfit ~/.local/bin/ga

set -euo pipefail

repo_dir="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
bin_dir="$HOME/.local/bin"

mkdir -p "$bin_dir"
chmod +x "$repo_dir/bin/bfit"
ln -sf "$repo_dir/bin/bfit" "$bin_dir/bfit"
ln -sf "$repo_dir/bin/ga" "$bin_dir/ga"
echo "Linked $bin_dir/bfit -> $repo_dir/bin/bfit"

if ! command -v julia > /dev/null; then
    echo "Note: julia is not on your PATH, so bfit can't start it yet."
fi

case ":$PATH:" in
    *":$bin_dir:"*)
        echo "Done: try 'bfit list'." ;;
    *)
        echo "$bin_dir is not on your PATH yet. Add this line to ~/.bashrc, then open a new terminal:"
        echo "    export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac
