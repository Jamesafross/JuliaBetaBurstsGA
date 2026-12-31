# Which parameters give a node more or less beta, for all its power from 1 to 48 Hz?
#
#   bfit beta_share RUN
#
# Burst amplitude is measured in SDs of the whole 1-48 Hz signal, so it follows the share of that power which is beta:
# about 0.85 × √share, a little more with a gate. When a fit's amplitude is off, this shows what to change. It takes the
# run's node and works out its spectrum from the equations (`linear_spectrum`), without simulating, so it takes seconds:
#
# - the node as it is;
# - each noise input, σ of E, I and S, made weaker and stronger;
# - the other parameters that change the share most, each moved by a tenth of its range (a gene step of 0.1).
#
# below, beta and above are the shares of the 1-48 Hz power below 13, from 13 to 30 and above 30 Hz; spread is over how many
# Hz beta's power is spread; decay how fast a push to its slowest rhythm dies away (per second); then the resting firing rates (Hz).
# Changes are made one at a time, so use this to choose a start (--search.change), not as a fit.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

const HZ = collect(1.0:0.5:48.0)
const GENE_STEP = 0.1
const N_SHOWN = 10

args = script_args()
isempty(args) && error("name a run, e.g. bfit beta_share Search_groups")
params, phenotype_file = load_phenotype_parameters(best_run_in(path_in_project(project_root, args[1])))

"""Shares, spread, decay and rates of a node at its fixed point; `nothing` if it has none, or several, or does not stay there."""
function spectrum_of(node)
    fixed_points = find_fixed_points(node)
    length(fixed_points) == 1 || return nothing
    powers = linear_spectrum(node, only(fixed_points), HZ)
    powers === nothing && return nothing
    in_beta = 13 .<= HZ .<= 30
    share(chosen) = sum(powers[chosen]) / sum(powers)
    mode = leading_mode(node, only(fixed_points))
    return (; below = share(HZ .< 13), beta = share(in_beta), above = share(HZ .> 30),
            spread = effective_bandwidth(HZ[in_beta], powers[in_beta]),
            decay = mode === nothing ? NaN : mode.decay_rate, rates = only(resting_rates(node)))
end

function show_row(name, s)
    print(rpad(name, 26))
    s === nothing && return println("does not stay at one fixed point")
    number(x, digits) = lpad(round(x; digits), 7)
    println(number(s.below, 2), number(s.beta, 2), number(s.above, 2), number(0.85 * sqrt(s.beta), 2), number(s.spread, 1),
            number(s.decay, 1), "   ", join(round.(s.rates; digits = 1), " / "))
end

now = spectrum_of(params)
now === nothing && error("the node does not stay at one fixed point, so its spectrum can't be worked out without simulating")
println("Node $phenotype_file\n")
println(rpad("", 26), join(lpad.(["below", "beta", "above", "amp", "spread", "decay"], 7)), "   rates E / I", has_third_population(params) ? " / S" : "")
show_row("as it is", now)

changed(name, value) = MassModelParameters(params; NamedTuple{(name,)}((value,))...)
described(name, value) = "$name $(round(getproperty(params, name); sigdigits = 3)) → $(round(value; sigdigits = 3))"
noise_inputs = has_third_population(params) ? (:σE, :σI, :σS) : (:σE, :σI)
println("\nNoise inputs")
for name in noise_inputs, factor in (0.25, 0.5, 2.0)
    value = factor * getproperty(params, name)
    show_row(described(name, value), spectrum_of(changed(name, value)))
end

moves = Any[]
for name in fitted_params()
    (name in noise_inputs || name in input_params()) && continue
    gene = encode_param(name, getproperty(params, name))
    for moved in (gene - GENE_STEP, gene + GENE_STEP)
        0 <= moved <= 1 || continue
        value = decode_param(name, moved)
        result = spectrum_of(changed(name, value))
        result === nothing || push!(moves, (described(name, value), result))
    end
end
sort!(moves; by = move -> -abs(move[2].beta - now.beta))
println("\nOther parameters, a tenth of their range")
foreach(move -> show_row(move...), first(moves, N_SHOWN))
