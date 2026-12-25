# Print the phenotype file that a sweep or network fit would start from.
#
#   ./run scripts/best_phenotype.jl --model.phenotype=GA_data_pooled
#
# A run folder means the best phenotype (lowest mean fitness) of its latest
# finished generation, a Gen<g> folder the best of that generation. The file
# is the last line printed, relative to the project folder. cloud/gcp.sh uses this
# to start a fit on the VM from exactly the phenotype on this computer.

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

_, phenotype_file = load_phenotype_parameters(project_path(network_config["model"]["phenotype"]))
println(relpath(phenotype_file, project_root))
