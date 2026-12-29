# The Wasserstein (earth mover's) distance between two samples of numbers,
# used to compare the model's burst statistics with the MEG ones.

"""
    wasserstein1d(a, b; p = 1) -> Float64

Wasserstein-p distance between the empirical distributions of samples `a`
and `b` (each value has equal weight; the samples may differ in size).
Both are sorted, then mass is moved from the smallest values of one to the
smallest of the other, paying |x - y|^p per unit of mass.
"""
function wasserstein1d(a::AbstractVector{<:Real}, b::AbstractVector{<:Real}; p::Real = 1)
    x = sort(Float64.(a))
    y = sort(Float64.(b))
    mass_left_x = fill(1.0 / length(x), length(x))
    mass_left_y = fill(1.0 / length(y), length(y))
    power = float(p)

    i, j = 1, 1
    cost = 0.0
    while i <= length(x) && j <= length(y)
        moved = min(mass_left_x[i], mass_left_y[j])
        cost += moved * abs(x[i] - y[j])^power
        mass_left_x[i] -= moved
        mass_left_y[j] -= moved
        mass_left_x[i] <= 0 && (i += 1)
        mass_left_y[j] <= 0 && (j += 1)
    end
    return power == 1.0 ? cost : cost^(1 / power)
end
