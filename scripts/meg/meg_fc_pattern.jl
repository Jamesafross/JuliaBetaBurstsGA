# How much of the MEG recordings' beta AEC is a repeatable pattern?
#
#   bfit meg_fc_pattern [--section.key=value ...]
#
# Some regions have strong FC with everything and others weak FC with
# everything. That alone can make two FC matrices correlate well. For every
# pair of recordings this prints the correlation of
#
#   all          the whole matrices (what the fits and sweeps report)
#   strengths    the regions' overall strengths
#   pattern      the matrices with those strengths removed
#
# and, for `all` and `pattern`, the highest r a model could be expected to
# reach with the recordings' average. scripts/network/plot_fc.py prints the same
# three numbers for a fitted model against the average, so `pattern` there
# can be held against the ceiling here.
#
# Reads the file scripts/meg/meg_functional_connectivity.jl saved
# ([analysis] meg_fc).

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init_network.jl"))

recording_fcs = load_meg_recording_fcs(project_path(network_config["analysis"]["meg_fc"]))
length(recording_fcs) < 2 && error("this needs at least two MEG recordings")
patterns = without_region_strengths.(recording_fcs)
strengths = region_strengths.(recording_fcs)

two_digits(value) = lpad(round(value; digits = 2), 9)

println("Beta AEC of the $(length(recording_fcs)) MEG recordings, correlation between")
println(rpad("recordings", 12), lpad("all", 9), lpad("strengths", 11), lpad("pattern", 9))
for a in eachindex(recording_fcs), b in eachindex(recording_fcs)
    a < b || continue
    println(rpad("$a and $b", 12), two_digits(connectivity_similarity(recording_fcs[a], recording_fcs[b])),
            "  ", two_digits(cor(strengths[a], strengths[b])),
            two_digits(connectivity_similarity(patterns[a], patterns[b])))
end
println("Highest r to expect of a model with the recordings' average (optimistic):")
println("  all      ", two_digits(meg_similarity_ceiling(recording_fcs).ceiling))
println("  pattern  ", two_digits(meg_similarity_ceiling(patterns).ceiling))
