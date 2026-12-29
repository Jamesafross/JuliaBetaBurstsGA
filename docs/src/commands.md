# Command examples

Install the `ga` command once with `./install.sh` (or type `./run` instead of `ga` in the project
folder). It works from any folder; paths are those in the project folder. `ga list` shows every
name, `ga help NAME` how to use one. Put `ga bg` in front of a long one to run it in the
background (`ga bg search ...`, then `ga jobs`, `ga log`, `ga progress`, `ga stop search`).

Any setting in `config/` can be changed for one run by adding
`--section.key=value` (for the network scripts, settings in
`config/network`). The run saves the config it used next to its output.
A list of numbers can be given as a range, first...last:how many:
`--sweep.conduction_velocity=7.5...9:3` is 7.5, 8.25, 9 (the last number is how many
values, not a step). Or write it out, `"--sweep.conduction_velocity=[7.5,8.25,9.0]"`.
`7.5:9:3` and `"(7.5,9,3)"` also work. With brackets, keep the quotes, as the
shell trips over them otherwise.

## GA

```bash
# start from a random population
ga main

# a smaller, quicker run: 60 phenotypes, 20 trials of 80 s
ga main --ga.population_size=60 --ga.n_children=40 --ga.num_trials=20 --solver.trial_duration_ms=80000

# without early stopping
ga main --early_stop.enabled=false

# carry on from the last finished generation, or from generation 24
ga main latest
ga main 24

# carry on with stronger mutation and more diversity to escape a plateau (see running.md)
ga main 24 --mutation.rate=0.1 --mutation.strength=0.1 --mutation.rate_max=0.3 --mutation.strength_max=0.25 --mutation.stagnation_soft=3 --mutation.stagnation_hard=20 --mutation.improvement_tol=0.03 --mutation.min_genes_mutated=1 --mutation.tournament_size=2 --diversity.elite_min_distance=0.03 --diversity.n_local_random=10

# how spread out generation 24 is: gene spread of all and the top 10, distances to the best
ga population_diversity 24

# where the best 20 of generation 70 sit within each parameter's bounds (flags genes pressed against a bound)
ga gene_edges 70

# summary emails (see tracking.md): set the login once, test it, then run with emails every 5 generations
export GA_EMAIL_USER="you@gmail.com" GA_EMAIL_PASSWORD="app password" GA_EMAIL_TO="you@gmail.com"
ga test email
ga main --email.enabled=true --email.every_n_generations=5
```

## Fit the network's FC to the structural connectome

```bash
# CMA-ES on global coupling and conduction velocity: 1 - Pearson r of the model
# beta AEC with the connectome (settings in [fc_fit] in `config/network/fc_fit.toml`)
ga fc_fit --model.phenotype=GA_data/generations/Gen70
ga fc_fit

# rank correlation, or alignment with the structural eigenmodes (first 10 Laplacian modes)
ga fc_fit --fc_fit.measure="spearman"
ga fc_fit --fc_fit.measure="eigenmodes" --fc_fit.n_eigenmodes=10 --fc_fit.out_dir=FC_fit_modes

# fit to the MEG beta AEC instead
ga fc_fit --fc_fit.target="meg" --fc_fit.out_dir=FC_fit_meg

# plot the best candidate of generation 10 against its target
ga plot_fc 10 --fit-dir FC_fit
```

## Fit the network's FC to fMRI FC on the MICA-MICs connectome

```bash
# once: download MICA-MICs from OSF and make the group connectome + fMRI FC
ga download_mica_mics                 # Schaefer 100 (recommended)
ga download_mica_mics aparc           # or another parcellation
ga download_mica_mics --list          # the parcellation names
ga plot_connectome data/connectome_mica_mics_schaefer100
ga check_region_order data/connectome_mica_mics_schaefer100   # rows vs atlas positions: catches misordered regions

# fit coupling and velocity so the beta AEC matches the fMRI FC
ga fc_fit --model.phenotype=GA_data/generations/Gen70 \
    --connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved \
    --fc_fit.target=fmri --fc_fit.duration_ms=420000 --fc_fit.out_dir=FC_fit_mica_mics_bold
ga plot_connectome --fit FC_fit_mica_mics_bold --top 4   # the 4 best of the whole fit vs the fMRI FC
# (the fit also saves FC_fit_mica_mics_bold/generations/Gen<g>/fc_fit.png every generation)

# how the model FC changes with the coupling G (one run per G, the GA's best phenotype)
ga fc_coupling_sweep 0,1,2,5,10,20,40 --model.phenotype=GA_data_pooled \
    --connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved
# -> FC_sweep/<time>/fc_sweep.png (matrices, r with the fMRI FC and mean FC against G) and fc_sweep.csv

# on the cloud VM, next to the GA runs (low priority, 8 threads)
cloud/gcp.sh fc-fit            # MICA-MICs Schaefer 100 vs fMRI FC, from the pooled GA's best phenotype
cloud/gcp.sh fc-log
cloud/gcp.sh pull              # brings FC_fit_mica_mics_bold/ back with the GA runs

# the burst fit on the same connectome (MEG burst stats, regions pooled)
ga network_fit --connectome.dir=data/connectome_mica_mics_schaefer100 \
    --connectome.region_order=as_saved --fit.out_dir=Network_fit_mica_mics
```

## CMA-ES

```bash
# refine the GA's best phenotype (start = "ga_best", sigma0 = 0.04), or carry on from CMAES_from_ga/cmaes_state.json
ga cmaes

# 60 candidates per generation (the value in config/ga/cmaes.toml); 0 gives the textbook 13
ga cmaes --cmaes.population_size=60

# search the whole box from its centre instead, in its own folder
ga cmaes --cmaes.start= --cmaes.sigma0=0.3 --cmaes.out_dir=CMAES_centre

# start from a chosen phenotype instead
ga cmaes --cmaes.start=GA_data/generations/Gen40/Phenotype3/phenotype3.json --cmaes.sigma0=0.1

# from a run folder: its best phenotype, with that run's settings (trials, fitness, bursts, populations); any --flag still wins.
ga cmaes --cmaes.start=CMAES_three_slow --cmaes.out_dir=CMAES_three_rates

# find a node without a GA: screen random nodes, sweep the best, CMA-ES from the best few (settings: [search])
ga search --search.settings_from=GA_data_three_pooled --search.out_dir=Search_three
# or only the CMA-ES, from a given node (a run folder, a Gen<g> folder or a phenotype<i>.json)
ga search --search.start=CMAES_three_slow --search.out_dir=Search_from_slow

# a second, separate run (fresh start, another folder and seed)
ga cmaes --cmaes.out_dir=CMAES_run2 --cmaes.seed=2

# go back and rerun from generation 12 (uses the state saved after generation 11)
ga programs/cmaes.jl 12

# fewer trials per phenotype than the GA uses
ga cmaes --cmaes.num_trials=20
```

## Comparing runs

```bash
# GA vs CMA-ES progress against computing time
ga compare_optimisers
ga compare_optimisers --ga GA_data --cmaes CMAES_run2 --out compare_run2.png

# score each run's final pick again on the same fresh 80 trials
ga rescore_phenotypes \
    GA_data/generations/Gen40/Phenotype3/phenotype3.json \
    CMAES_from_ga/generations/Gen100/Phenotype1/phenotype1.json --ga.num_trials=80
```

## How many trials a score needs

```bash
# score the 6 best phenotypes of a run 6 times each on 10-80 trials of 120 and
# 240 s: noise CV, rank agreement and cost per score (saved as trial_noise.csv)
ga trial_noise GA_data_rec1 6 6 --fitness.recording=1
```

## Looking at a run

```bash
# print generation 12's report again and redraw its violins
ga generation_report 12
ga generation_report 12 8          # top 8

# fitness of phenotype 3 in generation 12
ga fitness_of_phenotype 12 3

# what the local node's populations do (rates, potentials, gEE gEI gIE gII, noise)
ga plot_local_node                                   # best of GA_data_pooled's latest generation, 5 s
ga plot_local_node GA_data_pooled/generations/Gen40 2  # best of Gen40, 2 s
ga plot_local_node GA_data_rec1/generations/Gen30/Phenotype3/phenotype3.json 10 7   # 10 s, noise seed 7

# violin plots in Python (seaborn look)
ga plot_violins 12
ga plot_violins 12 --top 8 --rank mean --out gen12.pdf
ga plot_violins --gens 1 5 10 20            # best of each generation
ga plot_violins --gens 10 20 --top 5        # top 5 of each generation
ga plot_violins --meg-only                  # MEG data only
ga plot_violins --meg-only --by-recording   # one violin per MEG recording

# each MEG recording scored against the others, next to the run's best phenotype (burst terms only)
ga score_meg_recordings GA_data_three_pooled

# which regions have bursts longer than 230 ms in each recording, and a map of them
ga burst_regions meg_data/threshold --longer-than 230

# is the model's beta peak as wide as the MEG's? (spectra of the node and of the regions)
ga power_spectra CMAES_three_slow/generations/Gen40/Phenotype10/phenotype10.json

# do burst duration and rate say the same thing in the MEG?
ga duration_vs_rate

# fitness by generation: best (bold), ranks 2-5 (thin), best so far, population
# median + IQR, and one small panel per fitness term
ga plot_fitness                 # GA run, every generation so far
ga plot_fitness GA 40           # GA run up to generation 40
ga plot_fitness GA 40 --elite-means --noise-floor
ga plot_fitness Search_three    # the CMA-ES runs of a search, running or finished
ga plot_fitness CMAES 25         # CMA-ES up to generation 25: its mean (bold) and best (thin)
ga plot_fitness GA CMAES --x evals --out fitness.pdf   # GA vs CMA-ES, same budget
```

## Parameter sweep

```bash
# sweep across the bounds (rerun to carry on)
ga sweep
ga sweep --sweep.n_samples=500 --sweep.num_trials=5

# a box around one phenotype, in its own folder
ga sweep --sweep.out_dir=Sweep_local \
    --sweep.center=GA_data/generations/Gen50/Phenotype3/phenotype3.json --sweep.width=0.2

# then the analysis
ga param_associations Sweep_data
# which parameters act together, and what two of them can reach
ga param_interactions Sweep_data
```

## MEG data

```bash
# recompute meg_data/real_data_*.txt from the .mat files in ./data
ga make_meg_reference data
ga make_meg_reference data --bursts.method=threshold   # reference for the threshold burst method
ga main --bursts.method=threshold --output.out_dir=GA_data_threshold
ga compare_burst_methods data                          # HMM and threshold side by side
ga threshold_levels data                               # the threshold at the 75th to 95th percentile, against noise

# convert the .mat files in meg_data/raw_data to faster .jld2
ga convert_meg_to_jld2
```

### One GA per individual

Fit each MEG recording on its own: `--fitness.recording=k` compares with
recording k only (row k of meg_data/real_data_*.txt, names in
meg_data/real_data_files.txt), and `--output.out_dir` gives each run its own
folder and log (`<out_dir>/ga_log.txt`).

```bash
# all recordings at once, from one Julia process (threads split between the runs);
# run it again after a stop and each run carries on from its latest generation
ga per_recording
ga per_recording 10 --ga.num_trials=20     # 10 threads per run, options for every run
# pick the runs: pooled = all recordings pooled (GA_data_pooled/), rec<k> = recording k
ga per_recording pooled --ga.num_trials=96 --early_stop.first_trials=32
ga per_recording 8 pooled rec2              # two runs, 8 threads each
tail -f GA_data_rec1/console.txt
# stop all: Ctrl-C, or kill the PID it prints (also in per_recording_pid.txt)
# keep it going after logging out: tmux/screen, or
ga bg per_recording        # then ga log, ga stop per_recording

# or one at a time
cat meg_data/real_data_files.txt            # which recording is 1, 2, 3

ga main --fitness.recording=1 --output.out_dir=GA_data_rec1
ga main --fitness.recording=2 --output.out_dir=GA_data_rec2
ga main --fitness.recording=3 --output.out_dir=GA_data_rec3

# carry on after a stop: the same two options
ga restart 41 --fitness.recording=1 --output.out_dir=GA_data_rec1

ga plot_fitness GA_data_rec1 --recording 1
```

Each run divides by its own recording's spread across regions, so its
fitness is not on the same scale as the pooled run's.

## Where a run's files go

Each run folder (GA_data, GA_data_rec1, CMAES_from_ga, Network_fit, ...) keeps
its generations in a `generations/` subfolder, so the run's own files
(progress.csv, ga_log.txt, configs, plots) are easy to see:

```text
GA_data/
  progress.csv  fitness.png  config_latest.toml  ...
  generations/Gen1/  generations/Gen2/  ...
```

Runs saved before this have `GA_data/Gen1` etc. directly: they are still read
(restart, plots, `--model.phenotype=GA_data/Gen70`), new generations go in
`generations/`. To tidy an old run: `mkdir GA_data/generations && mv GA_data/Gen* GA_data/generations/`.

## Cleaning up old runs

```bash
ga clean_runs                       # list every run folder with its size and date (deletes nothing)
ga clean_runs Network_fit_drives    # delete one, after asking
ga clean_runs 'sweep_20261222*' 3   # patterns, or numbers from the list
cloud/gcp.sh clean                                  # the same for the folders on the cloud VM
```

A folder that a run is using is refused. `cloud/gcp.sh pull` copies a folder
back from the VM if it is still there, so delete it there too.

## Network

```bash
ga download_connectome                 # once
ga network_single
ga network_single --coupling.global_coupling=2.5
ga network_sweep
# as much data per point as the MEG FC (3 recordings of about 240 s)
ga network_sweep --sweep.duration_ms=240000 --sweep.num_trials=3
# score finished sweeps against each MEG recording, redraw them and tidy older ones into subfolders
ga redraw_sweep all
# where the coupling starts to move the regions of a phenotype (silent_regions, rate_vs_input_weight)
ga network_sweep --model.phenotype=GA_data --sweep.bursts=true --sweep.conduction_velocity=[10.0] --sweep.global_coupling=[0.0,1.0,2.0,4.0,8.0,12.0,16.0,20.0]
# one coupling and velocity, with regions that differ slightly in η_0E (or another --node_differences.parameter)
ga node_differences --coupling.global_coupling=1.2 --coupling.conduction_velocity=7.5
ga meg_functional_connectivity data

# fit one MEG recording (person) at a time: [fitness] recording = k compares with row k of
# meg_data/real_data_*.txt (names in real_data_files.txt); refine the pooled GA best with CMA-ES
ga cmaes --fitness.recording=1 --cmaes.start=GA_data --cmaes.sigma0=0.05 --cmaes.out_dir=CMAES_rec1
ga plot_fitness CMAES_rec1 --recording 1
# (network_fit.jl reads [fitness] from config/ga/fitness.toml: put recording = k in config.local.toml for a network fit)

# the fitness also fits the spread of each statistic: [fitness] width_weight (1 by default) adds
# |IQR(model) - IQR(MEG)| / IQR(MEG) per statistic (columns dur_w, pow_w, rate_w); 0 gives the old fitness.
# restart.jl keeps the value the run started with (0 for runs from before width terms)
ga main --fitness.width_weight=0 --output.out_dir=GA_data_no_width
ga plot_fitness GA_data_no_width

# the fitness asks the E population to take part in the beta rhythm: [fitness] e_beta_weight (1 by
# default) adds weight × mean over trials of max(0, 1 - ratio), ratio = beta fraction of the E rate's
# power / beta fraction of the output's power (column Ebeta; each trial's ratio is saved in
# Phenotype<i>/pop_current_e_beta.txt). 0 turns it off. restart.jl keeps the run's value (0 for older runs).
# With [fitness] beta_share_target (0.5) the output's main rhythm must be beta too, before the 1-48 Hz filter:
# otherwise a node that runs at 70 Hz can score well. Raise e_beta_weight to make the whole term count more.
# [fitness] near_hopf_weight (1) asks for a node near the onset of a beta oscillation (a Hopf bifurcation): with the
# noise off, its beta should die away at no more than near_hopf_decay_rate (3) per second (src/model/near_hopf.jl).
# [fitness] rates_weight (1) asks for plausible firing rates (column fire): I at least as fast as E, E at most max_rate_E
# (10 Hz), S at most max_rate_S (20 Hz) and every population at least min_rate (1 Hz), each counted in doublings
# (src/model/firing_rates.jl). restart.jl keeps
# the run's value (0 for older runs), so start a new run folder to use it.
# ΔI now starts at 1 (was 0.02), so start a new run folder: old chromosomes decode to other ΔI values.
ga main --output.out_dir=GA_data_e_beta
ga main --fitness.e_beta_weight=0 --output.out_dir=GA_data_no_e_beta

# fit how much burstier the MEG is than noise with its own spectrum, not the raw statistics (columns
# durx, powx, ratx; threshold method only, see the threshold page). Make the MEG reference once first.
ga make_meg_reference --bursts.method=threshold
ga main --bursts.method=threshold --output.out_dir=GA_data_excess '--fitness.stats=["duration_excess", "power_excess", "num_bursts_excess"]'

# a third population of slow, somatostatin-like inhibition, each population with bounds around its measured
# time constants (docs/src/running.md, "Three populations")
ga main --genotype.populations=3 --genotype.gap_junctions=inhibitory --bursts.method=threshold --output.out_dir=GA_data_three

# fit one node to the typical region: medians only, no width terms (then fit the differences between regions, below)
ga main --fitness.match=typical --output.out_dir=GA_data_typical

# does the network lock into one rhythm? Synchrony at each coupling, and of the MEG recordings in data/
ga synchrony_check data --model.phenotype=config/nodes/igaps_fc.json --connectome.weight_normalisation=region_input --coupling.conduction_velocity=7 --sweep.global_coupling=[0.0,1.0,1.4,1.6,1.8] --sweep.duration_ms=240000 --sweep.num_trials=3 --bursts.method=threshold

# fit the network region by region, at a fixed coupling: first see which parameters leave the FC alone, then fit them
ga regional_parameter_check --model.phenotype=GA_data_typical --coupling.global_coupling=1 --coupling.conduction_velocity=8 --sweep.duration_ms=120000 --sweep.num_trials=2
ga network_fit --model.phenotype=GA_data_typical --fit.regional_parameters='["αII","ΔE"]' --fit.fixed_coupling=true --fit.start_global_coupling=1 --coupling.conduction_velocity=8 --fit.fc_weight=10 --fit.start_sigma=0.007 --fit.population_size=14 --fit.out_dir=Network_fit_regional

# the same without coupling: 78 separate nodes, each fitted to the bursts of its own MEG region
ga network_fit --model.phenotype=GA_data_three --bursts.method=threshold --fit.regional_parameters='["ΔE","σE","η_0S"]' --fit.regional_stats='["duration","power","num_bursts"]' --fit.regional_weights='[0.5,1.0,0.5]' --fit.fixed_coupling=true --fit.start_global_coupling=0 --fit.save_fc=false --fit.difference_weight=0.002 --fit.beta_weight=2 --fit.population_size=31 --fit.num_trials=2 --fit.num_generations=12 --fit.out_dir=Network_fit_regional_G0

# fit the network to the MEG burst statistics (CMA-ES), starting from GA generation 70
ga network_fit --model.phenotype=GA_data/generations/Gen70
ga network_fit --model.phenotype=GA_data/generations/Gen70 --fit.out_dir=Network_fit_G2 --fit.start_global_coupling=2
ga network_fit --fit.local_parameters=[] --fit.spread_parameters=[]   # only G and v
# fit the exponent of the connection weights (streamlines^γ) too
ga network_fit --connectome.weight_transform=power --connectome.weight_exponent=0.16 --fit.fit_weight_exponent=true --fit.fc_weight=10 --fit.out_dir=Network_fit_gamma
ga plot_violins 5 --ga-data Network_fit                              # violins of generation 5
ga plot_fitness Network_fit                               # fitness per generation of a network fit
ga plot_fc 5                                                          # beta FC of the best phenotype of generation 5
ga plot_fc 5 1 --edges 0.05                                            # phenotype 1 (CMA-ES mean), 5% of connections drawn
ga meg_fc_pattern                                                      # how alike the MEG recordings' FC is: overall, region strengths, and the pattern without them
ga fc_by_band                                                          # is the MEG's beta AEC specific to beta? AEC in theta, alpha, beta and broadband compared with each other, the connectome and between recordings (no simulation)
ga fc_by_band --model                                                  # the same, and also runs the network (igaps_fc node, G 1.6, 7 m/s) to see which of the MEG's bands its FC looks like
ga indirect_paths                                                      # do paths through other regions predict the MEG's beta AEC better than the direct connections? (no simulation)
ga amplitude_check Network_fit_pattern 12 1                             # why the burst amplitude is low: spectra alone and in the network, with and without the MEG's filter, and which parameters raise it
ga amplitude_check Network_fit_pattern 12 1 quick                       # the same without the parameters; with the MEG recordings here, also the match with the MEG under the HMM and the threshold
ga plot_fc_tradeoff Network_fit_drives                                  # burst fitness against FC match of every candidate (fits with fc_weight > 0)
ga plot_fc_tradeoff Network_fit_drives --pick 10                        # only the phenotype file that is best at fc_weight 10, to start another fit from
ga plot_fc_tradeoff Network_fit_drives --pick 10 --pick-pattern 10      # the same, counting the pattern r too (fc_pattern_weight 10)
ga plot_fc_tradeoff Network_fit_drives --pick 10 --pick-ssim 10         # the same, counting the SSIM too (fc_ssim_weight 10)
```

## Tests and docs

```bash
ga test                   # everything, about five minutes
ga test model settings    # only these topics

julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # docs, first time only
julia --project=docs docs/make.jl                        # then open docs/build/index.html
```
