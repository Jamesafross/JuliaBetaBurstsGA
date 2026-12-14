#!/usr/bin/env bash
# Install the `ga` command: links bin/ga into ~/.local/bin so you can type
# `ga run main` from any folder. Run it once from the repository:
#
#   ./install.sh
#
# The link points at this clone, so `git pull` updates the command too.
# To uninstall: rm ~/.local/bin/ga

set -euo pipefail

repo_dir="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
bin_dir="$HOME/.local/bin"

mkdir -p "$bin_dir"
chmod +x "$repo_dir/bin/ga"
ln -sf "$repo_dir/bin/ga" "$bin_dir/ga"
echo "Linked $bin_dir/ga -> $repo_dir/bin/ga"

if ! command -v julia > /dev/null; then
    echo "Note: julia is not on your PATH, so ga can't start it yet."
fi

case ":$PATH:" in
    *":$bin_dir:"*)
        echo "Done: try 'ga list'." ;;
    *)
        echo "$bin_dir is not on your PATH yet. Add this line to ~/.bashrc, then open a new terminal:"
        echo "    export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac
