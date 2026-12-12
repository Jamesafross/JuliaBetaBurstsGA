# A map of the (η_0E, η_0I) drive plane around a fitted phenotype: at every
# grid point, all steady states with their eigenvalues, and the attractors
# found by simulation. All other parameters stay at the fitted values.

"""
What the skeleton does at one point of the drive plane.

- `drive_E`, `drive_I`: the drives η_0E, η_0I at this point
- `steady_states`: all of them (see `find_steady_states`)
- `tracked`: index in `steady_states` of the one that continues the fitted
  point's stable steady state (closest in log rates), or 0 if there are none
- `attractors`: found by simulation (empty unless asked for)
- `scan_agrees`: whether an independent grid scan of the (rE, rI) plane
  found the same steady states (inside the scanned range, 1e-6 to 100)
"""
struct DrivePoint
    drive_E::Float64
    drive_I::Float64
    steady_states::Vector{SteadyState}
    tracked::Int
    attractors::Vector{Attractor}
    scan_agrees::Bool
end

"""Number of stable steady states at a drive point."""
n_stable(point::DrivePoint) = count(ss -> ss.stable, point.steady_states)

"""Number of limit cycles found at a drive point."""
n_cycles(point::DrivePoint) = count(a -> a.kind === :cycle, point.attractors)

"""
    growth_rate(point) -> Float64

Real part of the leading eigenvalue of the tracked steady state, in 1/s.
Negative: perturbations die away at this rate. It crosses 0 at a Hopf (if
the eigenvalue is complex) or a fold (if real). NaN with no steady state.
"""
growth_rate(point::DrivePoint) =
    point.tracked == 0 ? NaN : point.steady_states[point.tracked].growth_rate

"""
    mode_damping(point) -> Float64

Damping rate (1/s) of the least-damped oscillatory mode of the tracked
steady state: how quickly a ring set off by noise dies away (0 at a Hopf;
negative beyond it).
"""
mode_damping(point::DrivePoint) =
    point.tracked == 0 ? NaN : point.steady_states[point.tracked].mode_damping

"""
    mode_frequency(point) -> Float64

Frequency (Hz) of the least-damped oscillatory mode of the tracked steady
state: the frequency at which noise makes it ring.
"""
mode_frequency(point::DrivePoint) =
    point.tracked == 0 ? NaN : point.steady_states[point.tracked].mode_frequency

"""
    regime(point) -> Symbol

A label for the point:

- `:steady` one stable steady state and no cycle found
- `:oscillating` a cycle and no stable steady state
- `:bistable_steady` two or more stable steady states
- `:bistable_cycle` a stable steady state and a cycle together
- `:none` neither (e.g. every simulation blew up)
"""
function regime(point::DrivePoint)
    stable, cycles = n_stable(point), n_cycles(point)
    stable >= 2 && return :bistable_steady
    stable == 1 && cycles >= 1 && return :bistable_cycle
    stable == 1 && return :steady
    cycles >= 1 && return :oscillating
    return :none
end

"""
    log_rate_distance(a, b) -> Float64

Distance between two steady states measured in log10 of the rates, used to
follow the same branch of steady states across the plane.
"""
log_rate_distance(a::SteadyState, b::SVector{12}) =
    hypot(log10(a.state[1]) - log10(b[1]), log10(a.state[2]) - log10(b[2]))

"""
    analyse_drive_point(params, drive_E, drive_I, reference_state; attractors = true)
        -> DrivePoint

All steady states at drives (drive_E, drive_I), which of them continues
`reference_state`, (optionally) the attractors found by simulation, and
whether a grid scan agrees with the steady states found.
"""
function analyse_drive_point(params, drive_E::Real, drive_I::Real, reference_state;
                             attractors::Bool = true)
    p = with_drives(params, drive_E, drive_I)
    steady = find_steady_states(p)
    tracked = isempty(steady) ? 0 : argmin([log_rate_distance(ss, reference_state) for ss in steady])
    found = attractors ? find_attractors(p, steady) : Attractor[]
    rates = [(ss.state[1], ss.state[2]) for ss in steady]
    in_range = filter(r -> all(1e-6 .< r .< 1e2), rates)
    scan_agrees = with_logger(NullLogger()) do
        compare_root_sets("grid scan", in_range, steady_state_rates_scan(p; n_grid = 200))
    end
    return DrivePoint(drive_E, drive_I, steady, tracked, found, scan_agrees)
end

"""
    drive_plane_map(params, drives_E, drives_I; attractors = true) -> Matrix{DrivePoint}

`analyse_drive_point` at every (drive_E, drive_I) on the grid (threaded).
Steady states are tracked from the fitted point's own stable steady state.
"""
function drive_plane_map(params, drives_E::AbstractVector, drives_I::AbstractVector;
                         attractors::Bool = true)
    fitted = find_steady_states(params)
    reference = fitted_steady_state(fitted).state
    grid = Matrix{DrivePoint}(undef, length(drives_E), length(drives_I))
    Threads.@threads for index in CartesianIndices(grid)
        i, j = Tuple(index)
        grid[i, j] = analyse_drive_point(params, drives_E[i], drives_I[j], reference; attractors)
    end
    return grid
end

"""
    fitted_steady_state(steady_states) -> SteadyState

The steady state the noisy model sits around: the stable one (the most
strongly damped if there are several), or if none is stable the one with
the smallest growth rate.
"""
function fitted_steady_state(steady_states::Vector{SteadyState})
    isempty(steady_states) && error("no steady states")
    stable = filter(ss -> ss.stable, steady_states)
    isempty(stable) && return steady_states[argmin([ss.growth_rate for ss in steady_states])]
    return stable[argmin([ss.growth_rate for ss in stable])]
end

"""
    drive_window(params; n_std = 4) -> (range_E, range_I)

The drive window centred on the fitted drives, `n_std` noise standard
deviations (see `drive_noise_std`) each way.
"""
function drive_window(params; n_std::Real = 4)
    spread = drive_noise_std(params)
    return ((params.η_0E - n_std * spread.E, params.η_0E + n_std * spread.E),
            (params.η_0I - n_std * spread.I, params.η_0I + n_std * spread.I))
end
