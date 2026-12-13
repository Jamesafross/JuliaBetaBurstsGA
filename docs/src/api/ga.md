# Genetic algorithm

The GA loop, the multi-objective (NSGA-II) selection, the CMA-ES optimiser, evaluation of a generation, fitness, selection, duplicate checks, diversity, mutation, crossover, the genotype coding and the parameter sweep.

Files:

- `src/ga/adaptive_mutation.jl`
- `src/ga/cmaes.jl`
- `src/ga/diversity.jl`
- `src/ga/duplicates.jl`
- `src/ga/evaluate_generation.jl`
- `src/ga/fitness.jl`
- `src/ga/genetic_operators.jl`
- `src/ga/genotype_coding.jl`
- `src/ga/nsga2.jl`
- `src/ga/phenotype.jl`
- `src/ga/run_cmaes.jl`
- `src/ga/run_ga.jl`
- `src/ga/selection.jl`
- `src/ga/sweep.jl`
- `src/ga/wasserstein1d.jl`

```@autodocs
Modules = [JuliaBetaBurstsGA]
Pages = [
    "ga/adaptive_mutation.jl",
    "ga/cmaes.jl",
    "ga/diversity.jl",
    "ga/duplicates.jl",
    "ga/evaluate_generation.jl",
    "ga/fitness.jl",
    "ga/genetic_operators.jl",
    "ga/genotype_coding.jl",
    "ga/nsga2.jl",
    "ga/phenotype.jl",
    "ga/run_cmaes.jl",
    "ga/run_ga.jl",
    "ga/selection.jl",
    "ga/sweep.jl",
    "ga/wasserstein1d.jl",
]
```
