# The MEG pipelines are in Python (scripts/meg/hcp_meg.py and dusseldorf_meg.py), and so are their tests.
@testset "MEG pipelines" begin
    python = Sys.which("python3")
    if python === nothing || !success(`$python -c "import numpy, scipy"`)
        @info "MEG pipeline tests skipped: they need python3 with numpy and scipy"
        @test_skip false
    else
        for file in ("test_hcp_meg.py", "test_dusseldorf_meg.py")
            @test success(pipeline(`$python $(joinpath(@__DIR__, file))`; stdout, stderr))
        end
    end
end
