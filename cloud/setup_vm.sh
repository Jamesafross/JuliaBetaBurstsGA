#!/usr/bin/env bash
# Set up a fresh Ubuntu VM to run the GA. cloud/gcp.sh setup copies this file
# to the VM and runs it there; it also works on any other Linux machine:
#
#   bash setup_vm.sh [REPO_URL] [BRANCH]
#
# Installs Julia (with juliaup), clones the repository into ~/juliabetaburstsga,
# installs and precompiles its packages, and adds the ga-runs service, which
# runs programs/per_recording.jl (through run_on_vm.sh) whenever the machine
# boots once it is enabled (cloud/gcp.sh run enables it). Safe to run again.

set -euo pipefail

repo_url="${1:-https://github.com/jamesafross/juliabetaburstsga.git}"
branch="${2:-main}"
repo_dir="$HOME/juliabetaburstsga"
julia_version="1.12"

echo "== System packages"
sudo apt-get update -q
sudo apt-get install -y -q git curl rsync

echo "== Julia $julia_version"
if [ ! -x "$HOME/.juliaup/bin/juliaup" ]; then
    curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel "$julia_version"
fi
export PATH="$HOME/.juliaup/bin:$PATH"
juliaup add "$julia_version" && juliaup default "$julia_version"
# The real Julia binary, not the juliaup launcher, so stopping the service stops Julia itself.
julia_bin="$(julia -e 'print(joinpath(Sys.BINDIR, "julia"))')"

echo "== Repository"
if [ -d "$repo_dir/.git" ]; then
    git -C "$repo_dir" fetch origin "$branch"
    git -C "$repo_dir" checkout "$branch"
    git -C "$repo_dir" pull --ff-only origin "$branch"
else
    git clone --branch "$branch" "$repo_url" "$repo_dir"
fi

echo "== Packages (the first time takes 15-20 minutes)"
cd "$repo_dir"
# A fresh Julia has no package registry yet, and Pkg.resolve does not add one
# by itself. HMMMAR comes straight from its public GitHub repository ([sources]
# in Project.toml), so it needs no registry entry.
"$julia_bin" --project=. -e '
    using Pkg
    isempty(Pkg.Registry.reachable_registries()) && Pkg.Registry.add("General")
    Pkg.resolve(); Pkg.instantiate(); Pkg.precompile()'

echo "== ga-runs service"
# cloud/gcp.sh setup copies run_on_vm.sh next to this file; otherwise take the repository's.
[ -f "$HOME/run_on_vm.sh" ] || cp "$repo_dir/cloud/run_on_vm.sh" "$HOME/run_on_vm.sh"
chmod +x "$HOME/run_on_vm.sh"
sudo tee /etc/systemd/system/ga-runs.service > /dev/null <<UNIT
[Unit]
Description=JuliaBetaBurstsGA per-recording runs (programs/per_recording.jl)
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$repo_dir
Environment=JULIA_BIN=$julia_bin
ExecStart=$HOME/run_on_vm.sh
Restart=no

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
# Let run_on_vm.sh switch the machine off when the runs finish, without a password.
echo "$USER ALL=(root) NOPASSWD: /usr/sbin/poweroff" | sudo tee /etc/sudoers.d/ga-poweroff > /dev/null

echo
echo "Set up. Copy the data up (cloud/gcp.sh push), then start: cloud/gcp.sh run"
