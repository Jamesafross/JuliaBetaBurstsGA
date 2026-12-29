# The HCP MEG pipeline is in Python (scripts/meg/hcp_meg.py), and so are its tests.
@testset "HCP MEG pipeline" begin
    python = Sys.which("python3")
    if python === nothing || !success(`$python -c "import numpy, scipy"`)
        @info "HCP MEG tests skipped: they need python3 with numpy and scipy"
        @test_skip false
    else
        @test success(pipeline(`$python $(joinpath(@__DIR__, "test_hcp_meg.py"))`; stdout, stderr))
    end
end
