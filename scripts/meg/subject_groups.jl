# Groups of people with short to long beta bursts, as the target of a fit: one node, and a gate for each group.
#
#   bfit subject_groups [N_GROUPS] [SUBJECTS]
#
# Uses the burst statistics of bfit subject_bursts (SUBJECTS: the name of a folder in meg_data/subjects, needed only if there are
# several). Sorts the people by burst duration (mean over their regions), cuts them into N_GROUPS (default 3) groups of the same
# size, and saves meg_data/groups/: real_data_*.txt with one row per group, holding every region of its
# people, so a group takes the place that a recording has in a fit with a gate per recording. groups.csv says who is
# in which group. Then fit it with
#
#   bfit bg search --search.start=RUN --fitness.reference=groups --gate.mode=per_recording --search.out_dir=Search_groups
#
# (--gate.recordings=N_GROUPS too if it is not 3). The fit compares medians over all regions: many people have no regions with long bursts.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

args = script_args()
n_groups = parse(Int, get(args, 1, "3"))
source = subjects_dir(project_root, get(args, 2, ""))
out_dir = mkpath(joinpath(project_root, "meg_data", "groups"))

read_table(name) = Float64.(readdlm(joinpath(source, "real_data_$(stat_suffix(name)).txt")))
finite_mean(values) = (kept = filter(isfinite, values); isempty(kept) ? NaN : mean(kept))
names = [name for name in (keys(BURST_STAT_SUFFIXES)..., keys(EXCESS_STAT_SUFFIXES)..., keys(SHAPE_STAT_SUFFIXES)...)
         if isfile(joinpath(source, "real_data_$(stat_suffix(name)).txt"))]
people = first.(splitext.(filter(!isempty, strip.(readlines(joinpath(source, "real_data_files.txt"))))))
person_duration = finite_mean.(eachrow(read_table(:duration)))
groups = subject_groups(person_duration, n_groups)
labels = ["group$g" for g in 1:n_groups]

medians = Dict{Symbol,Vector{Float64}}()
for name in names
    table = read_table(name)
    # one row per group; a smaller group's row is filled up with NaN, which the fitness leaves out
    rows = fill(NaN, n_groups, maximum(length.(groups)) * size(table, 2))
    for (g, members) in enumerate(groups)
        values = vec(table[members, :])
        rows[g, eachindex(values)] = values
    end
    writedlm(joinpath(out_dir, "real_data_$(stat_suffix(name)).txt"), rows, ' ')
    medians[name] = [median(filter(isfinite, row)) for row in eachrow(rows)]
end
writedlm(joinpath(out_dir, "real_data_files.txt"), labels)
open(joinpath(out_dir, "groups.csv"), "w") do io
    println(io, "subject,group,duration_ms")
    for (g, members) in enumerate(groups), k in members
        println(io, "$(people[k]),$g,$(person_duration[k])")
    end
end
# the settings the bursts were found with, so that a fit with other ones stops
settings_file = joinpath(source, REFERENCE_SETTINGS_FILE)
if isfile(settings_file)
    cp(settings_file, joinpath(out_dir, REFERENCE_SETTINGS_FILE); force = true)
else
    save_reference_settings(out_dir, cfg)
    println("$(basename(source)) was measured before its burst settings were saved: today's are taken to be the same.")
end

println("$(length(people)) people of $(basename(source)) in $n_groups groups. Median region of each group:")
println(rpad("", 10), rpad("people", 8), rpad("their bursts (ms)", 20), join(rpad.(short_stat.(names), 11)))
for (g, members) in enumerate(groups)
    println(rpad(labels[g], 10), rpad(length(members), 8), rpad(join(round.(Int, extrema(person_duration[members])), "-"), 20),
            join(rpad(string(round(medians[name][g]; sigdigits = 3)), 11) for name in names))
end
println("\nSaved $out_dir. Fit one node to them with --fitness.reference=groups --gate.mode=per_recording",
        n_groups == 3 ? "" : " --gate.recordings=$n_groups")
