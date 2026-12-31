# Tests of the basal ganglia loop around a node and of the statistics it is fitted to patients with. Run by runtests.jl.

@testset "basal ganglia loop" begin
    node = params_from_json(JSON3.read(read(joinpath(@__DIR__, "..", "config", "nodes", "damped_beta.json"), String)))
    with_loop(cB, kD) = MassModelParameters(node; cB, kD)
    times = 1.0:1.0:400.0
    run(p; keywords...) = run_mass_model(noisy_rest_state(p, Xoshiro(1)), 0.02, times, p, (0.0, 400.0); rng = Xoshiro(2), keywords...)

    # no loop: the same to the last bit, whatever kD is. A weak one changes next to nothing
    @test isequal(run(with_loop(0.0, 0.5)), run(node))
    @test run(with_loop(1e-9, 0.2)) ≈ run(node) rtol = 1e-4
    @test run(with_loop(0.06, 0.2)) != run(node)
    @test_throws ArgumentError run(node; rate_STN = zeros(400))
    # kept states and output are the same simulation
    looped = with_loop(0.06, 0.2)
    _, states = run_mass_model_states(noisy_rest_state(looped, Xoshiro(1)), 0.02, 400.0, looped; rng = Xoshiro(2))
    @test [mass_model_current(SVector{25,Float64}(states[k, :]), looped) for k in 2:401] == run(looped)

    # the published model: with cortex constant it is at rest in health and oscillates at beta in parkinsonism
    function stn_alone(kD; step_ms = 0.1)
        loop = basal_ganglia_loop(with_loop(0.06, kD), step_ms; usual_rate_E = 0.02)
        rates = [(next_input!(loop, 0.02); loop.S) for _ in 1:round(Int, 6000 / step_ms)]
        return rates[(end ÷ 3 + 1):end]                       # the last 4 s
    end
    @test stn_gpe_strengths(0) == STN_GPE_HEALTHY && all(values(stn_gpe_strengths(1)) .≈ values(STN_GPE_PARKINSONIAN))
    @test all(≈(HEALTHY_STN_RATE; rtol = 1e-3), stn_alone(0.0))
    @test std(stn_alone(0.2)) < 0.01 && std(stn_alone(0.4)) > 1
    cycles(rates) = count(k -> rates[k] < mean(rates) <= rates[k + 1], 1:(length(rates) - 1)) / 4
    @test 24 < cycles(stn_alone(0.4)) < 29 && 18 < cycles(stn_alone(1.0)) < 23

    # the way back: 21.5 ms after STN changes, and lowering E's drive when STN is above its rate in health
    loop = basal_ganglia_loop(with_loop(0.1, 0.0), 0.02; usual_rate_E = 0.02)
    inputs = [next_input!(loop, step * 0.02 > 10 ? 0.04 : 0.02) for step in 1:3000]     # cortex doubles after 10 ms
    # 10 ms + 5.5 ms to STN + 21.5 ms back
    @test maximum(abs, inputs[1:round(Int, 36.5 / 0.02)]) < 1e-3 && inputs[round(Int, 45 / 0.02)] > 0.05
    u = SVector{25,Float64}(zeros(25))
    @test subtract_loop_input(u, 2.0, node, 0.02)[3] ≈ -0.04 / node.τE

    # saved and read back, and refused where it is not supported
    path = joinpath(mktempdir(), "phenotype1.json")
    write(path, JSON3.write(to_jsonable((; params = Dict(string(name) => getfield(looped, name) for name in fieldnames(typeof(looped)))))))
    @test params_from_json(JSON3.read(read(path, String))) == looped
end

@testset "bursts ON and OFF with one threshold" begin
    fs, t = 300, (1:(300 * 60)) ./ 300
    rng = Xoshiro(3)
    noise = randn(rng, length(t))
    # OFF is ON with 0.8 s of strong 20 Hz every 2 s
    strong = noise .+ 3 .* (mod.(t, 2) .< 0.8) .* sin.(2π * 20 .* t)
    on, off = beta_of_state([noise], fs), beta_of_state([strong[1:9000], strong[9001:end]], fs)
    same = on_off_stats(on, on)
    @test same[1:3] == same[4:6] && on_off_misfit(same, same) == 0
    stats = on_off_stats(on, off)
    @test 600 < stats[4] < 1100 && 0.4 < stats[5] < 0.6            # one of about 0.8 s every 2 s
    @test !(stats[2] > 0.1) && stats[6] < stats[3]                 # next to none ON; OFF is a sharper rhythm
    @test on_off_stats(off, on)[[4, 5, 6]] ≈ stats[1:3] nans = true
    @test on_off_misfit([2.0, 1.0], [1.0, 1.0]) ≈ log(2) / sqrt(2)
    @test on_off_misfit([2.0, 1.0], [NaN, 1.0]) == 0 && on_off_misfit([NaN, 1.0], [1.0, 1.0]) == Inf
end
