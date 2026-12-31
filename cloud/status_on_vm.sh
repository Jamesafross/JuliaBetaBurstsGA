# The VM's half of `cloud/gcp.sh status`: what is running on it and how far it
# has got. gcp.sh sends this file over ssh each time (so the VM always uses the
# version on your computer), with these set in front of it:
#
#   VERBOSE     1: also the settings of each program and the end of its output
#   VM_LINE     what gcp.sh knows about the VM (name, machine, zone)
#   BOLD GREEN RED DIM RESET   terminal colours, or empty

cd "$HOME/juliabetaburstsga" 2> /dev/null ||
    { echo "The repository is not on the VM yet: run cloud/gcp.sh setup"; exit 0; }

# Seconds as "45 s", "12 min", "3 h 5 min" or "2 days 4 h".
duration() {
    local s=${1%.*}
    if   [ "$s" -lt 60 ];    then echo "$s s"
    elif [ "$s" -lt 3600 ];  then echo "$((s / 60)) min"
    elif [ "$s" -lt 86400 ]; then echo "$((s / 3600)) h $((s % 3600 / 60)) min"
    elif [ "$s" -lt 172800 ]; then echo "1 day $((s % 86400 / 3600)) h"
    else echo "$((s / 86400)) days $((s % 86400 / 3600)) h"; fi
}

uptime_s="$(cut -d. -f1 /proc/uptime)"

# How long ago a service got into a state (Active or Inactive), in seconds;
# nothing if it has not been in it since the VM came on.
seconds_since() {
    local at
    at="$(systemctl show -p "$2EnterTimestampMonotonic" --value "$1")"
    [ "${at:-0}" -gt 0 ] && echo $((uptime_s - at / 1000000))
}

# The output of a program's latest start: everything from its last
# "== ... starting" line, which the run_*_on_vm.sh scripts write.
latest_output() {
    [ -f "$1" ] || return 0
    tr -d '\000' < "$1" | tr '\r' '\n' | awk '/^== .* starting /{text = ""} {text = text $0 "\n"} END {printf "%s", text}'
}

# program_state SERVICE: sets state to running, finished, FAILED or stopped, and
# since to how long ago that was. `output` holds its latest output. The
# run_*_on_vm.sh scripts note the exit status when the program ends by itself;
# without that note it was stopped from outside (halt, stop, a pre-emption).
program_state() {
    local seconds
    if systemctl is-active -q "$1"; then
        state=running
        seconds="$(seconds_since "$1" Active)"
        since="${seconds:+ for $(duration "$seconds")}"
        return
    fi
    seconds="$(seconds_since "$1" Inactive)"
    since="${seconds:+ $(duration "$seconds") ago}"
    if grep -q '^== .* ended (exit 0)' <<< "$output"; then
        state=finished
        # per_recording.jl ends normally also when one of its runs broke off
        grep -qE '^  (pooled|rec[0-9]+): stopped \(see' <<< "$output" && state=FAILED
    elif grep -q '^== .* ended (exit' <<< "$output" ||
         [[ "$(systemctl show -p Result --value "$1")" == @(oom-kill|exit-code|core-dump) ]]; then
        state=FAILED
    else
        state=stopped
    fi
}

# heading NAME: the program's name and state on one line.
heading() {
    local colour=""
    case "$state" in running) colour="$GREEN" ;; FAILED) colour="$RED" ;; esac
    printf '\n%s%-13s%s%s%s%s%s\n' "$BOLD" "$1" "$RESET" "$colour" "$state" "$RESET" "$since"
}

# The error of a failed program: its first ERROR lines, or else its last lines.
show_error() {
    local errors
    errors="$(grep -m 3 'ERROR' <<< "$1")"
    [ -n "$errors" ] || errors="$(grep . <<< "$1" | grep -v '^== ' | tail -n 5)"
    cut -c 1-160 <<< "$errors" | sed "s/^/  $RED| $RESET/"
}

# With -v: the settings a program was started with, one per line, and the end of its output.
show_details() {
    [ "$VERBOSE" = 1 ] || return 0
    local words=() word
    # the file holds shell-quoted words, as the run_*_on_vm.sh scripts read it
    [ -f "$HOME/$1" ] && eval "words=($(cat "$HOME/$1"))"
    echo "  started with:"
    for word in "${words[@]}"; do echo "    $word"; done
    echo "  end of its output:"
    grep . <<< "$output" | tail -n 10 | cut -c 1-160 | sed "s/^/    $DIM/; s/\$/$RESET/"
}

# The latest finished generation of a run folder: the last one in its
# progress.csv, as latest_generation in src/io/generation_folders.jl. (The
# highest Gen<g> folder is the one being worked on, or left from an older run.)
finished_generation() {
    local gen=""
    [ -f "$1/progress.csv" ] && gen="$(tail -n 1 "$1/progress.csv" | cut -d, -f1)"
    [[ "$gen" =~ ^[0-9]+$ ]] || gen="$(ls "$1"/generations/Gen*/gen_info.json 2> /dev/null |
        grep -o 'Gen[0-9]*' | tr -d 'Gen' | sort -n | tail -n 1)"
    echo "$gen"
}

# "best fitness 0.812" and the mean minutes of the last 5 generations, from progress.csv.
best_fitness() {
    awk -F, 'NR == 1 {for (i = 1; i <= NF; i++) if ($i ~ /^(best_mean_fitness|mean_fitness|best_distance)$/) {k = i; break}; next}
             k && $k != "" {best = $k} END {if (best != "") printf "best fitness %.4g", best}' "$1/progress.csv" 2> /dev/null
}
seconds_per_generation() {
    { head -n 1 "$1/progress.csv"; tail -n +2 "$1/progress.csv" | tail -n 5; } 2> /dev/null |
        awk -F, 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "minutes") k = i; next}
                 k && $k > 0 {sum += $k; n++} END {if (n) printf "%d", 60 * sum / n}'
}

# run_line FOLDER STATE (running, ..., or older): how far a GA run has got, on one line.
run_line() {
    local gen last each="" text
    gen="$(finished_generation "$1")"
    # "generations 1-150" in the header that the run prints when it starts
    last="$(grep -a '·  generations [0-9]*-[0-9]*' "$1/console.txt" 2> /dev/null | tail -n 1 |
            sed 's/.*generations [0-9]*-\([0-9]*\).*/\1/')"
    if [ -z "$gen" ]; then
        text="no generation finished yet"
    else
        text="Gen $gen${last:+ of $last}"
        # older runs may have been scored on other statistics: no fitness, so
        # that numbers which can't be compared don't stand next to each other
        local best=""
        [ "$2" = older ] || best="$(best_fitness "$1")"
        text+="${best:+, $best}"
        if [ "$2" = running ]; then
            each="$(seconds_per_generation "$1")"
            [ -n "$each" ] && text+=", $(duration "$each") each"
            [ -n "$each" ] && [ -n "$last" ] && [ "$last" -gt "$gen" ] &&
                text+=", about $(duration $((each * (last - gen)))) left"
        fi
    fi
    printf '  %-*s  %s\n' "$width" "$1" "$text"
}

# ---- The VM ------------------------------------------------------------------
read -r load _ < /proc/loadavg
going=""
for service in ga-runs ga-fc-fit ga-network-fit ga-network-sweep ga-param-sweep; do
    systemctl is-active -q $service.service && going=1
done
if [ -n "$going" ]; then
    printf '%s%-13s%s%son%s for %s\n' "$BOLD" VM "$RESET" "$GREEN" "$RESET" "$(duration "$uptime_s")"
else
    printf '%s%-13s%s%son, but nothing is running%s (still billed; switch it off with: cloud/gcp.sh stop)\n' \
        "$BOLD" VM "$RESET" "$RED" "$RESET"
fi
echo "  $VM_LINE, using $(printf '%.0f' "$load") of $(nproc) CPUs"

# ---- The GA runs -------------------------------------------------------------
folders=()
for folder in {runs/,}GA_data*_rec*/ {runs/,}GA_data*_pooled/; do [ -d "$folder" ] && folders+=("${folder%/}"); done
width=0
for folder in "${folders[@]}"; do [ ${#folder} -gt "$width" ] && width=${#folder}; done

output="$(latest_output per_recording.txt)"
# the folders of the latest start, from its "... -> runs/GA_data_pooled/  (watch: ...)" lines
current=" $(sed -n 's/^  .* -> \(\(runs\/\)\{0,1\}GA_data[^/]*\)\/ .*/\1/p' <<< "$output" | tr '\n' ' ')"
if [ -n "$output" ]; then
    program_state ga-runs.service
    heading "GA"
    for folder in $current; do run_line "$folder" "$state"; done
    if [ "$state" = FAILED ]; then
        broken="$(sed -n 's/^  [a-z0-9]*: stopped (see \(.*\)\/console.txt).*/\1/p' <<< "$output")"
        if [ -n "$broken" ]; then
            for folder in $broken; do
                echo "  $folder broke off. More: cloud/gcp.sh log $folder"
                show_error "$(tail -n 200 "$folder/console.txt" | tr -d '\000')"
            done
        else
            show_error "$output"
        fi
    fi
    show_details ga_run_args
else
    printf '\n%s%-13s%snot started yet (cloud/gcp.sh run)\n' "$BOLD" GA "$RESET"
fi

# ---- The FC fit, the network fit and the sweep -------------------------------
# Shown once started, until halted (halting disables the service).
other_program() {   # NAME SERVICE CONSOLE ARGS_FILE
    systemctl is-enabled -q "$2" 2> /dev/null || return 0
    output="$(latest_output "$3")"
    program_state "$2"
    heading "$1"
    local progress
    progress="$(grep '^Generation ' <<< "$output" | tail -n 1)"
    [ -n "$progress" ] || progress="$(grep . <<< "$output" | grep -v '^== ' | tail -n 1)"
    if [ "$state" = FAILED ]; then show_error "$output"
    elif [ -n "$progress" ]; then cut -c 1-160 <<< "  $progress"; fi
    show_details "$4"
}
other_program "FC fit"      ga-fc-fit.service        fc_fit_console.txt        fc_fit_args
other_program "Network fit" ga-network-fit.service   network_fit_console.txt   network_fit_args
other_program "Sweep"       ga-network-sweep.service network_sweep_console.txt network_sweep_args
other_program "Parameter sweep" ga-param-sweep.service param_sweep_console.txt param_sweep_args

# ---- Run folders that the latest start did not use ---------------------------
title="Older GA runs"
for folder in "${folders[@]}"; do
    [[ "$current" == *" $folder "* ]] && continue
    [ -n "$title" ] && printf '\n%s%s%s\n' "$BOLD" "$title" "$RESET"
    title=""
    run_line "$folder" older
done
[ "$VERBOSE" = 1 ] || printf '\n%sSettings and output: cloud/gcp.sh status -v%s\n' "$DIM" "$RESET"
