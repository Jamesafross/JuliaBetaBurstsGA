# Finding every steady state of the deterministic skeleton, and how stable
# each one is.
#
# How we know the list is complete. At a steady state every synaptic pair
# settles at g = p = κS × (presynaptic rate), and each rate equation gives
# the membrane potential from the rates:
#
#     vE = (gEE + gEI + κVEE + κVEI) / 2 - ΔE / (2π τE rE)
#     vI = (gII + gIE + κVEI + κVII) / 2 - ΔI / (2π τI rI)
#
# (rates cannot be 0: the ΔE and ΔI terms would be left over). Putting these
# into the vE and vI equations leaves two equations in two unknowns, rE and
# rI. Multiplying out the 1/r terms makes them two polynomials of degree 5.
# Polynomial homotopy continuation (HomotopyContinuation.jl) finds every
# isolated root of such a system, so it finds every steady state. We keep
# the real roots with both rates positive.
#
# Two independent cross-checks are run as well: a dense scan of the (rE, rI)
# plane for crossings of the two reduced equations, and Newton's method on
# the full 12-variable system from many random starts.

"""
    reduced_equations(rate_E, rate_I, params) -> (F_E, F_I)

The vE and vI steady-state equations once every other variable has been
written in terms of the two rates, multiplied by rE² rI and rI² rE so that
they are polynomials. Works on numbers and on HomotopyContinuation
variables. A steady state is a root with rate_E > 0 and rate_I > 0.
"""
function reduced_equations(rate_E, rate_I, params)
    @unpack κSEE, κSIE, κSEI, κSII, κVEE, κVEI, κVII,
            VsynEE, VsynIE, VsynEI, VsynII, ΔE, ΔI, η_0E, η_0I, τE, τI = params
    gEE, gIE = κSEE * rate_E, κSIE * rate_E
    gEI, gII = κSEI * rate_I, κSII * rate_I
    # vE × rE and vI × rI (polynomials in the rates)
    vE_times_rE = (gEE + gEI + κVEE + κVEI) / 2 * rate_E - ΔE / (2π * τE)
    vI_times_rI = (gII + gIE + κVEI + κVII) / 2 * rate_I - ΔI / (2π * τI)
    # (vE equation) × rE² rI
    F_E = rate_I * (gEE * (VsynEE * rate_E^2 - vE_times_rE * rate_E) +
                    gEI * (VsynEI * rate_E^2 - vE_times_rE * rate_E)) +
          κVEI * (vI_times_rI * rate_E^2 - vE_times_rE * rate_E * rate_I) +
          rate_I * (-τE^2 * π^2 * rate_E^4 + vE_times_rE^2 + η_0E * rate_E^2)
    # (vI equation) × rI² rE
    F_I = rate_E * (gIE * (VsynIE * rate_I^2 - vI_times_rI * rate_I) +
                    gII * (VsynII * rate_I^2 - vI_times_rI * rate_I)) +
          κVEI * (vE_times_rE * rate_I^2 - vI_times_rI * rate_I * rate_E) +
          rate_E * (-τI^2 * π^2 * rate_I^4 + vI_times_rI^2 + η_0I * rate_I^2)
    return F_E, F_I
end

"""
    state_from_rates(rate_E, rate_I, params) -> SVector{12}

The full 12-variable steady state that goes with a pair of rates.
"""
function state_from_rates(rate_E::Real, rate_I::Real, params)
    @unpack κSEE, κSIE, κSEI, κSII, κVEE, κVEI, κVII, ΔE, ΔI, τE, τI = params
    gEE, gIE = κSEE * rate_E, κSIE * rate_E
    gEI, gII = κSEI * rate_I, κSII * rate_I
    vE = (gEE + gEI + κVEE + κVEI) / 2 - ΔE / (2π * τE * rate_E)
    vI = (gII + gIE + κVEI + κVII) / 2 - ΔI / (2π * τI * rate_I)
    return SVector{12,Float64}(rate_E, rate_I, vE, vI, gEE, gEE, gIE, gIE, gEI, gEI, gII, gII)
end

"""
    steady_state_rates_homotopy(params; min_rate = 1e-9) -> Vector{Tuple}

Every pair (rE, rI) with both rates above `min_rate` that solves the reduced
equations, found with polynomial homotopy continuation. The rates can be
small (1e-4), so a root counts as real if its imaginary part is small
relative to its size; each such root is then polished with Newton's method
on the real numbers, which also merges duplicates. Homotopy paths can
occasionally jump, so two solves with different random seeds are pooled.
This is the complete list (up to numerical failure, which
`find_steady_states` and `drive_plane_map` cross-check).
"""
function steady_state_rates_homotopy(params; min_rate::Real = 1e-9)
    @var rate_E rate_I
    F_E, F_I = reduced_equations(rate_E, rate_I, params)
    system = System([F_E, F_I]; variables = [rate_E, rate_I])
    # Two independent solves (different random start systems),
    # pooled: a path that jumps in one solve is tracked in the other.
    roots = vcat([HomotopyContinuation.solutions(HomotopyContinuation.solve(system; start_system, seed,
                                                                             show_progress = false, threading = false);
                                                 only_nonsingular = false)
                  for (start_system, seed) in ((:polyhedral, UInt32(1)), (:polyhedral, UInt32(2)))]...)
    found = Tuple{Float64,Float64}[]
    for root in roots
        all(abs.(imag.(root)) .<= 1e-4 .* abs.(root)) || continue
        rE, rI = real.(root)
        (rE > min_rate && rI > min_rate) || continue
        polished = newton_on_rates(rE, rI, params)
        polished === nothing || push!(found, polished)
    end
    return unique_rates(found)
end

"""
    steady_state_rates_scan(params; rate_range = (1e-6, 1e2), n_grid = 600)
        -> Vector{Tuple}

Cross-check: scan a log-spaced (rE, rI) grid for cells where both reduced
equations change sign, then polish each candidate with 2-D Newton. Finds
every root inside `rate_range` whose curves cross at an angle wider than
the grid spacing.
"""
function steady_state_rates_scan(params; rate_range = (1e-6, 1e2), n_grid::Integer = 600)
    rates = exp10.(range(log10(rate_range[1]), log10(rate_range[2]); length = n_grid))
    # Divide by r² so the values stay of moderate size across decades.
    scaled(rE, rI) = reduced_equations(rE, rI, params) ./ (rE^2 * rI^2)
    values = [scaled(rE, rI) for rE in rates, rI in rates]
    F_E, F_I = first.(values), last.(values)
    changes_sign(F, i, j) = minimum(F[i:i+1, j:j+1]) <= 0 <= maximum(F[i:i+1, j:j+1])
    found = Tuple{Float64,Float64}[]
    for i in 1:n_grid-1, j in 1:n_grid-1
        (changes_sign(F_E, i, j) && changes_sign(F_I, i, j)) || continue
        root = newton_on_rates(rates[i], rates[j], params)
        root === nothing || push!(found, root)
    end
    return unique_rates(found)
end

"""
    newton_on_rates(rate_E, rate_I, params; iterations = 50) -> Tuple or nothing

Newton's method on the reduced equations from (rate_E, rate_I); `nothing`
if it does not converge to positive rates.
"""
function newton_on_rates(rate_E::Real, rate_I::Real, params; iterations::Integer = 50)
    x = SVector(float(rate_E), float(rate_I))
    equations(x) = SVector(reduced_equations(x[1], x[2], params) ./ (x[1]^2 * x[2]^2))
    for _ in 1:iterations
        step = ForwardDiff.jacobian(equations, x) \ equations(x)
        all(isfinite, step) || return nothing
        x = x - step
        all(>(0), x) || return nothing
        # converged once the step is tiny relative to each rate
        maximum(abs.(step ./ x)) < 1e-11 && return (x[1], x[2])
    end
    return nothing
end

"""
    steady_states_multistart(params; n_starts = 2000, seed = 1) -> Vector{SVector{12}}

Cross-check that does not use the reduction: Newton's method on the full
12-variable skeleton from `n_starts` random starting states (rates
log-uniform in 1e-4 to 10, potentials uniform in -10 to 10, synaptic
variables consistent with the rates).
"""
function steady_states_multistart(params; n_starts::Integer = 2000, seed::Integer = 1)
    rng = Xoshiro(seed)
    found = SVector{12,Float64}[]
    for _ in 1:n_starts
        rE, rI = exp10(-4 + 5 * rand(rng)), exp10(-4 + 5 * rand(rng))
        vE, vI = 20 * rand(rng) - 10, 20 * rand(rng) - 10
        start = SVector{12,Float64}(rE, rI, vE, vI,
                                    params.κSEE * rE, params.κSEE * rE, params.κSIE * rE, params.κSIE * rE,
                                    params.κSEI * rI, params.κSEI * rI, params.κSII * rI, params.κSII * rI)
        state = newton_on_skeleton(start, params)
        state === nothing || push!(found, state)
    end
    rates = unique_rates([(s[1], s[2]) for s in found])
    return [state_from_rates(rE, rI, params) for (rE, rI) in rates]
end

"""
    newton_on_skeleton(state, params; iterations = 100) -> SVector{12} or nothing

Damped Newton's method on the full skeleton drift from `state`.
"""
function newton_on_skeleton(state::SVector{12,Float64}, params; iterations::Integer = 100)
    for _ in 1:iterations
        F = skeleton_drift(state, params)
        step = skeleton_jacobian(state, params) \ F
        all(isfinite, step) || return nothing
        # Halve the step until the rates stay positive.
        damping = 1.0
        while (state[1] - damping * step[1] <= 0 || state[2] - damping * step[2] <= 0) && damping > 1e-6
            damping /= 2
        end
        state = state - damping * step
        if damping == 1.0 && norm(step) < 1e-11 * (1 + norm(state))
            return state
        end
    end
    return norm(skeleton_drift(state, params)) < 1e-9 ? state : nothing
end

"""
    unique_rates(rates; rtol = 1e-6) -> Vector{Tuple}

Drop duplicate (rE, rI) pairs (equal within `rtol`), sorted by rE.
"""
function unique_rates(rates; rtol::Real = 1e-6)
    kept = Tuple{Float64,Float64}[]
    for r in sort(collect(rates))
        any(k -> isapprox(collect(k), collect(r); rtol), kept) || push!(kept, r)
    end
    return kept
end

"""
A steady state and its linear stability.

- `state`: the 12 variables (see `SKELETON_VARIABLES`)
- `eigenvalues`: of the Jacobian, sorted by real part, largest first (1/ms)
- `stable`: all real parts negative
- `growth_rate`: real part of the leading eigenvalue, in 1/s (negative when
  stable; crosses 0 at a Hopf or a fold)
- `mode_damping`, `mode_frequency`: the least-damped oscillatory mode (the
  complex eigenvalue pair with the largest real part): how fast its ringing
  dies away (1/s; 0 at a Hopf) and its frequency (Hz). This is the
  resonance that noise excites. NaN if every eigenvalue is real.
- `kind`: "stable focus", "stable node", "unstable focus", "saddle", ...
"""
struct SteadyState
    state::SVector{12,Float64}
    eigenvalues::Vector{ComplexF64}
    stable::Bool
    growth_rate::Float64
    mode_damping::Float64
    mode_frequency::Float64
    kind::String
end

"""
    classify_steady_state(state, params) -> SteadyState

Eigenvalues of the Jacobian at `state` and what kind of steady state it is.
Time in the model is in ms, so rates are converted to 1/s and Hz.
"""
function classify_steady_state(state::SVector{12,Float64}, params)
    eigenvalues = eigvals(Matrix(skeleton_jacobian(state, params)))
    eigenvalues = sort(eigenvalues; by = λ -> (-real(λ), -abs(imag(λ))))
    leading = eigenvalues[1]
    n_unstable = count(λ -> real(λ) > 0, eigenvalues)
    oscillating = abs(imag(leading)) > 1e-10
    kind = n_unstable == 0 ? (oscillating ? "stable focus" : "stable node") :
           n_unstable == length(eigenvalues) ? "repeller" :
           (oscillating && n_unstable == 2 ? "unstable focus" : "saddle ($n_unstable unstable)")
    complex_pairs = filter(λ -> imag(λ) > 1e-10, eigenvalues)
    mode = isempty(complex_pairs) ? complex(NaN, NaN) : complex_pairs[argmax(real.(complex_pairs))]
    return SteadyState(state, eigenvalues, n_unstable == 0, real(leading) * 1000,
                       -real(mode) * 1000, imag(mode) * 1000 / (2π), kind)
end

"""
    find_steady_states(params; cross_check = false) -> Vector{SteadyState}

Every steady state of the skeleton at `params`, with its stability, sorted
by rE. With `cross_check = true` it also runs the grid scan and the
multi-start Newton and warns if either finds a steady state the homotopy
did not (or misses one inside the scanned range).
"""
function find_steady_states(params; cross_check::Bool = false)
    rates = unique_rates(steady_state_rates_homotopy(params))
    if cross_check
        compare_root_sets("grid scan", rates, steady_state_rates_scan(params))
        multistart = [(s[1], s[2]) for s in steady_states_multistart(params)]
        compare_root_sets("multi-start Newton", rates, multistart; may_miss = true)
    end
    return [classify_steady_state(state_from_rates(rE, rI, params), params) for (rE, rI) in rates]
end

"""
    compare_root_sets(name, reference, other; may_miss = false) -> Bool

Warn about steady states that `other` found and `reference` did not, and
(unless `may_miss`) the other way round. Returns true when they agree.
"""
function compare_root_sets(name, reference, other; may_miss::Bool = false)
    same(a, b) = isapprox(collect(a), collect(b); rtol = 1e-5)
    extra = [r for r in other if !any(s -> same(r, s), reference)]
    missed = [r for r in reference if !any(s -> same(r, s), other)]
    isempty(extra) || @warn "$name found steady states the homotopy did not" extra
    (!may_miss && !isempty(missed)) && @warn "$name missed steady states" missed
    return isempty(extra) && (may_miss || isempty(missed))
end
