# Numerical continuation in the drives with BifurcationKit.jl: follow a
# branch of steady states as η_0E (or η_0I) changes, detect Hopf and fold
# (saddle-node) points on it, then follow those points in the
# (η_0E, η_0I) plane to draw the Hopf and fold curves. (The limit cycles
# themselves are found by simulation, in attractors.jl.)

"""
    as_named_tuple(params) -> NamedTuple

The model parameters as a NamedTuple (what BifurcationKit's parameter
lenses work on).
"""
as_named_tuple(params::MassModelParameters) =
    NamedTuple{fieldnames(MassModelParameters)}(Tuple(getfield(params, f) for f in fieldnames(MassModelParameters)))

"""The two drive parameters as BifurcationKit lenses."""
const DRIVE_LENS = (E = (@optic _.η_0E), I = (@optic _.η_0I))

"""
    drive_problem(params, state, drive) -> BifurcationProblem

The steady-state problem of the skeleton with `drive` (:E or :I) as the
continuation parameter, starting from `state`. Records rE, rI and the
output signal along the branch.
"""
function drive_problem(params, state::AbstractVector, drive::Symbol)
    record(x, p; k...) = (rE = x[1], rI = x[2], output = skeleton_output(x, params))
    return BifurcationProblem((u, p) -> Vector(skeleton_drift(u, p)), Vector(state),
                              as_named_tuple(params), getproperty(DRIVE_LENS, drive);
                              record_from_solution = record)
end

"""
    continue_in_drive(params, state, drive, range; max_steps = 2000) -> branch

Follow the steady state `state` as one drive (:E or :I) moves over
`range = (low, high)`, in both directions, detecting Hopf ("hopf") and fold
("bp"/"fold") points. Returns the BifurcationKit branch.
"""
function continue_in_drive(params, state::AbstractVector, drive::Symbol, range;
                           max_steps::Integer = 2000)
    width = range[2] - range[1]
    options = ContinuationPar(p_min = range[1], p_max = range[2],
                              ds = width / 1000, dsmax = width / 100, dsmin = 1e-10,
                              max_steps = max_steps, detect_bifurcation = 3,
                              n_inversion = 8, nev = 12, tol_stability = 1e-10,
                              newton_options = NewtonPar(tol = 1e-10, max_iterations = 20))
    return continuation(drive_problem(params, state, drive), PALC(), options;
                        bothside = Val(true), normC = norminf, verbosity = 0)
end

"""
    special_points(branch, kind) -> Vector

The bifurcation points of `kind` (:hopf, :fold or :bp) found on a branch.
"""
special_points(branch, kind::Symbol) = [point for point in branch.specialpoint if point.type === kind]

"""
    two_parameter_curves(params, branch, range_E, range_I; max_steps = 2000)
        -> Vector{NamedTuple}

Follow every Hopf and fold point on `branch` (a continuation in one drive)
in both drives, over `range_E` × `range_I`. Each result has
`kind` (:hopf or :fold) and `drive_E`, `drive_I` (the curve's points).
"""
function two_parameter_curves(params, branch, range_E, range_I; max_steps::Integer = 2000)
    curves = NamedTuple[]
    other = BifurcationKit.getlens(branch) == DRIVE_LENS.E ? DRIVE_LENS.I : DRIVE_LENS.E
    range_other = other == DRIVE_LENS.I ? range_I : range_E
    width = range_other[2] - range_other[1]
    for (index, point) in enumerate(branch.specialpoint)
        point.type in (:hopf, :bp, :fold) || continue
        options = ContinuationPar(branch.contparams; p_min = range_other[1], p_max = range_other[2],
                                  ds = width / 1000, dsmax = width / 100, max_steps = max_steps,
                                  detect_bifurcation = 0)
        curve = try
            continuation(branch, index, other, options;
                         bothside = Val(true), normC = norminf, verbosity = 0,
                         detect_codim2_bifurcation = 0,
                         start_with_eigen = true, update_minaug_every_step = 1)
        catch e
            @warn "could not follow the $(point.type) point at drive $(point.param)" exception = e
            continue
        end
        drive_E = [getproperty(r, :η_0E) for r in curve.branch]
        drive_I = [getproperty(r, :η_0I) for r in curve.branch]
        push!(curves, (kind = point.type === :hopf ? :hopf : :fold, drive_E, drive_I))
    end
    return curves
end
