# The deterministic skeleton of the neural mass model: the model with the
# noise switched off (xE = xI = 0), written for any number type so that
# Jacobians can be taken with ForwardDiff.
#
# The noise inputs xE and xI enter the vE and vI equations exactly where the
# drives η_0E and η_0I do. So at any moment the noisy model is the
# deterministic one with its drives moved to (η_0E + xE, η_0I + xI). That is
# why the analysis here varies only the two drives.
#
# The skeleton has 12 variables, in the same order as the full model:
#   rE, rI, vE, vI, pEE, gEE, pIE, gIE, pEI, gEI, pII, gII

"""Names of the 12 variables of the deterministic skeleton, in order."""
const SKELETON_VARIABLES = (:rE, :rI, :vE, :vI, :pEE, :gEE, :pIE, :gIE,
                            :pEI, :gEI, :pII, :gII)

"""
    with_drives(params, drive_E, drive_I) -> MassModelParameters

A copy of `params` with the drives η_0E and η_0I replaced.
"""
with_drives(params, drive_E::Real, drive_I::Real) =
    MassModelParameters(params; η_0E = drive_E, η_0I = drive_I)

"""
    skeleton_drift(state, params) -> Vector

du/dt of the deterministic skeleton (12 variables) at `state`, as an SVector. Same
equations as `mass_model_drift` with xE = xI = 0, but for any number type.
"""
function skeleton_drift(state::AbstractVector, params)
    @unpack κSEE, κSIE, κSEI, κSII, αEE, αIE, αEI, αII, κVEE, κVEI, κVII,
            VsynEE, VsynIE, VsynEI, VsynII, ΔE, ΔI, η_0E, η_0I, τE, τI = params
    κVIE = κVEI
    rE, rI, vE, vI, pEE, gEE, pIE, gIE, pEI, gEI, pII, gII = state
    return SVector{12}(
        (1 / τE) * (-gEE * rE - gEI * rE - κVEE * rE - κVEI * rE + 2 * rE * vE + ΔE / (τE * π)),
        (1 / τI) * (-gII * rI - gIE * rI - κVIE * rI - κVII * rI + 2 * rI * vI + ΔI / (τI * π)),
        (1 / τE) * (gEE * (VsynEE - vE) + gEI * (VsynEI - vE) + κVEI * (vI - vE) - τE^2 * π^2 * rE^2 + vE^2 + η_0E),
        (1 / τI) * (gIE * (VsynIE - vI) + gII * (VsynII - vI) + κVIE * (vE - vI) - τI^2 * π^2 * rI^2 + vI^2 + η_0I),
        αEE * (-pEE + κSEE * rE), αEE * (-gEE + pEE),
        αIE * (-pIE + κSIE * rE), αIE * (-gIE + pIE),
        αEI * (-pEI + κSEI * rI), αEI * (-gEI + pEI),
        αII * (-pII + κSII * rI), αII * (-gII + pII),
    )
end

"""
    skeleton_jacobian(state, params) -> Matrix

The 12 × 12 Jacobian of `skeleton_drift` at `state` (ForwardDiff).
"""
skeleton_jacobian(state::AbstractVector, params) =
    ForwardDiff.jacobian(u -> skeleton_drift(u, params), state)

"""
    skeleton_output(state, params) -> Float64

The model's output signal (summed synaptic current) for a skeleton state,
the same quantity as `mass_model_current`.
"""
function skeleton_output(state::AbstractVector, params)
    vE, vI, gEE, gIE, gEI, gII = state[3], state[4], state[6], state[8], state[10], state[12]
    return gEE * (params.VsynEE - vE) + gEI * (params.VsynEI - vE) +
           gIE * (params.VsynIE - vI) + gII * (params.VsynII - vI)
end

"""
    drive_noise_std(params) -> (E = ..., I = ...)

Standard deviation of the noise added to each drive: the stationary spread
of the Ornstein-Uhlenbeck input, σ √(τx / 2).
"""
drive_noise_std(params) = (E = params.σE * sqrt(params.τxE / 2),
                           I = params.σI * sqrt(params.τxI / 2))

"""
    simulate_skeleton(state0, params, duration; dt = 0.01, save_every = 1.0)
        -> (times, states)

Integrate the deterministic skeleton with Euler steps of `dt` ms (the GA's
step) for `duration` ms, saving the state every `save_every` ms. `states` is
12 × number of saved times. Stops early, filling the rest with NaN, if the
state blows up.
"""
function simulate_skeleton(state0::AbstractVector, params, duration::Real;
                           dt::Real = 0.01, save_every::Real = 1.0)
    steps_per_save = round(Int, save_every / dt)
    n_saves = floor(Int, duration / save_every) + 1
    times = collect(0:n_saves-1) .* save_every
    states = fill(NaN, 12, n_saves)
    state = SVector{12,Float64}(state0)
    states[:, 1] .= state
    for k in 2:n_saves
        for _ in 1:steps_per_save
            state = state + dt * skeleton_drift(state, params)
        end
        all(isfinite, state) || break
        states[:, k] .= state
    end
    return times, states
end
