# Running on a cloud spot VM

The per-recording GA (`programs/per_recording.jl`) can run on a rented
Google Cloud machine instead of your own computer. `cloud/gcp.sh`, run on
your computer, does every step after the account setup: make the VM, install
Julia and the packages, copy the MEG reference up, start the runs, check on
them, copy the results back and switch the VM off.

## Which machine and what it costs

A **spot VM** is a normal VM at 60-90% off, which Google may take back
("pre-empt") at any time with 30 seconds' notice. The GA saves every
generation, and `per_recording.jl` carries each run on from its latest
finished generation, so a pre-emption costs at most the generation that was
running.

The default is `c2d-highcpu-56`: 56 vCPUs (28 AMD EPYC cores) and 112 GB of
memory, plenty for three runs of about 18 threads each. In December 2026 its
spot price was about **$1.03 an hour in London** (`europe-west2`) and roughly
a quarter to half of that in some US regions; on demand it is about $2.70.
Spot prices change at most once a month: see
<https://cloud.google.com/spot-vms/pricing>. The MEG reference
(`meg_data/real_data_*.txt`) is only summary statistics, so a cheaper region
is fine if you want it; set `GCP_ZONE` in `cloud/gcp.env`.

If being pre-empted costs too much time, set `GCP_SPOT=false` in
`cloud/gcp.env` for an **on-demand** VM: about three times the price, but
Google never takes it back (see section 12).

While the VM is switched off only its 50 GB disk is billed (about $5 a month);
after `delete` nothing is.

Why Google Cloud rather than AWS: new accounts get **$300 of free credit**
(for 90 days, and it can be spent on spot VMs once the account is upgraded to
a paid one), a pre-empted spot VM is stopped with its disk kept rather than
deleted, and `gcloud compute ssh` handles the SSH keys. AWS (`c7a.16xlarge`,
64 cores, about $1/hour spot) works just as well, but needs a key pair, a
security group and a spot vCPU quota request first; these scripts are for
Google Cloud only.

## 1. Account (once, about 15 minutes)

1. Sign up at <https://cloud.google.com/free> with a Google account and a
   card. You get the $300 credit.
2. In the console (<https://console.cloud.google.com>) **upgrade to a paid
   account** (the "Activate full account" / "Upgrade" banner). Free-trial
   accounts can't ask for more CPUs, and the credit is kept.
3. Make a project (top bar, project menu, "New project"), e.g. `ga-bursts`.
4. Open **Compute Engine** once in that project and click **Enable** for the
   Compute Engine API.
5. **Budget alert** (Billing, Budgets & alerts, Create budget): e.g. $100 a
   month with emails at 50%, 90% and 100%. A budget made here only emails
   you; to have the VMs **stopped** at the limit, use the budget guard
   (section 10) once `gcloud` is installed.
6. **CPU quota**: IAM & Admin, Quotas & system limits. Filter on your region
   (e.g. `europe-west2`) and look at **CPUs** and **C2D CPUs**, and also
   at the global **CPUs (all regions)** (`CPUS_ALL_REGIONS`, 32 on a new
   account)
   (and **Preemptible CPUs** if it is listed: spot VMs use it when it is
   above 0). Each needs to be at least 56. If not, tick it, "Edit quotas",
   ask for 64 and say "batch scientific computing". This is usually granted
   within minutes, sometimes a day. While you wait, a 32-vCPU machine fits
   the default quota: set `GCP_MACHINE="c2d-highcpu-32"` in `cloud/gcp.env`
   (about 10 threads per recording).

## 2. The gcloud command on your computer (once)

Install the Google Cloud CLI: <https://cloud.google.com/sdk/docs/install>
(on Ubuntu/Debian there is an apt package; on a Mac `brew install
--cask google-cloud-sdk`). Then

    gcloud init                  # log in, pick the project, pick a default region
    cp cloud/gcp.env.example cloud/gcp.env     # then edit zone / machine if you want

`cloud/gcp.env` is gitignored. Check the machine type is offered in your
zone (it prints a line if it is):

    gcloud compute machine-types list --zones=europe-west2-b --filter="name=c2d-highcpu-56"

## 3. Make and set up the VM

    cloud/gcp.sh create          # the spot VM, Ubuntu 24.04; it starts at once and is billed from now
    cloud/gcp.sh setup           # Julia 1.12, the repository, the packages (15-20 min, once)

The first `gcloud compute ssh` asks to make an SSH key: press Enter.
`setup` clones the `main` branch from GitHub; set `GCP_BRANCH` in
`cloud/gcp.env` to try another branch. To update the code on the VM later,
run `cloud/gcp.sh setup` again (it pulls and reinstalls only what changed).

## 4. Copy the data up

    cloud/gcp.sh push

copies, from this repository folder on your computer:

- `meg_data/` (the MEG reference, `real_data_*.txt` and
  `real_data_files.txt`; the raw MEG `.mat` files are not needed),
- every `GA_data_rec*/` folder and `GA_data_pooled/`, so those runs carry on from their latest
  generation instead of starting again (leave them out of the folder, or
  delete them on the VM, for fresh runs),
- `config.local.toml` if you have one (e.g. the email settings: summary
  emails are the easiest way to notice a pre-emption; the email login is in
  environment variables, which the VM does not have; see below).

## 5. Start the runs

    cloud/gcp.sh run                               # as julia programs/per_recording.jl
    cloud/gcp.sh run 18 --ga.num_generations=200   # threads per run and overrides, as usual
    cloud/gcp.sh run pooled --ga.num_trials=96 --early_stop.first_trials=32
                                                   # one run on all recordings pooled, all threads

The words after `run` pick the runs: `pooled` fits all recordings pooled
(into `GA_data_pooled/`), `rec<k>` fits recording k; with none, every
recording gets its own run. `run` again with other arguments restarts the
service with them: runs that were going stop and carry on from their latest
finished generation the next time they are asked for.

For a fresh run that leaves the old ones alone, give it its own folder name:

    cloud/gcp.sh run pooled --output.out_dir=GA_data_threshold_igaps \
        --bursts.method=threshold --genotype.gap_junctions=inhibitory

writes to `GA_data_threshold_igaps_pooled/` (`cloud/gcp.sh log
GA_data_threshold_igaps_pooled` follows it, `status` and `pull` include it).
The threshold method needs its own MEG reference (see [Threshold burst
method](@ref)): make it on your computer and `push` it first.

The runs are a system service (`ga-runs`) on the VM, not tied to your SSH
session, so you can switch your computer off. They start again whenever the
VM boots, until you `halt` them. Output on the VM goes to
`~/juliabetaburstsga/per_recording.txt` and `GA_data_rec<k>/console.txt` as
on your own machine.

When `per_recording.jl` ends by itself (every run finished, after more than
half an hour), the VM **switches itself off** so it stops costing money.
To keep it on, `cloud/gcp.sh ssh` and `touch ~/ga_keep_on`.

## 6. Check on it

    cloud/gcp.sh status          # is the VM on, what is running, how far each run has got
    cloud/gcp.sh status -v       # also the settings of each run and the end of its output
    cloud/gcp.sh log             # follow per_recording.txt (Ctrl-C to stop watching)
    cloud/gcp.sh log 2           # follow GA_data_rec2/console.txt
    cloud/gcp.sh log pooled      # follow GA_data_pooled/console.txt

## 7. Get the results

    cloud/gcp.sh pull

copies `GA_data_rec*/` and `GA_data_pooled/` from the VM into this folder, only the files that
changed, so it is quick to run often. The plotting scripts then work as
usual (`python3 scripts/plot_fitness.py GA_data_rec1`, ...). Your local
`GA_data_rec*/` are overwritten with the VM's newer files, so don't run the
same recordings on both machines at once. It also brings back any MEG
reference file (`meg_data/real_data_*.txt`) that is missing here, which the
plots need; files you already have are left alone.

## 8. Pre-emption

When Google takes the VM back, it is **stopped** with its disk kept, and the
runs stop. `status` then says the VM is `off` and how long ago it was pre-empted.
Start it again with

    cloud/gcp.sh start

and the service carries every run on from its latest finished generation by
itself. Google can refuse to start it while it is short of that machine type
in the zone; try again later, or move to another zone (`pull`, `delete`,
change `GCP_ZONE`, then `create`, `setup`, `push`, `run`).

To have that done for you, turn on the auto-restart (section 11) once:
then a pre-empted VM is started again within about 10 minutes. Without it,
check `status` once or twice a day, or turn on the summary emails and start
it when they stop coming.
For emails, put the `[email]` settings in `config.local.toml` (pushed by
`push`) and the login on the VM:

    cloud/gcp.sh ssh
    sudo systemctl edit ga-runs      # add these three lines, save, exit:
    [Service]
    Environment=GA_EMAIL_USER=you@gmail.com GA_EMAIL_PASSWORD=app-password GA_EMAIL_TO=you@gmail.com

## 9. Stopping and deleting

    cloud/gcp.sh halt            # stop the runs, keep the VM on (still billed by the hour)
    cloud/gcp.sh stop            # switch the VM off: only the disk is billed (~$5/month)
    cloud/gcp.sh delete          # delete VM and disk: nothing is billed. Run pull first!

When you are done for a while: `pull`, check the results are here, then
`delete`. Making it again later is `create`, `setup`, `push`, `run`
(about 25 minutes, mostly the package install).

Check in the console (Compute Engine, VM instances, and Disks) that nothing
is left over if you are unsure; the billing page shows what you have spent.

## 10. Budget guard: stop the VMs at a spending limit

A budget on its own only sends emails. To have the VMs switched off when the
month's spend reaches a limit:

    cloud/gcp.sh budget-guard 100      # 100 in your billing currency (GBP or USD), per calendar month
    cloud/gcp.sh budget-guard test     # check it works

This makes a budget called `ga-budget-guard` for the project, which
publishes the spend to a Pub/Sub topic (`ga-budget`), and a small Cloud
Function (`cloud/budget_guard/main.py`, also `ga-budget-guard`) that
**stops every running VM in the project** once the spend reaches the amount.
Stopped, not deleted: the disk and the GA output stay, and only the disk is
billed. It runs as its own service account that can only manage VMs. Run it
again with another amount to change the limit.

- **It lags.** Google's billing data is a few hours behind, and the budget
  sends its update a few times a day, so the spend can go somewhat over the
  limit before the VMs stop (at about $1/hour, a few dollars). Set the limit
  a little under what you are prepared to pay.
- **It counts the free credit as spend**, so the limit is on what you use,
  not only on what reaches your card.
- **It resets each month.** A VM you start while the month is still over the
  limit is stopped again at the next update. To carry on, raise the limit
  first (`budget-guard 150`), then `cloud/gcp.sh start`.
- It also labels every VM `ga-budget-stopped`, so the auto-restart leaves
  them off; `cloud/gcp.sh start` removes the label.
- `test` sends a pretend over-budget message and shows the guard's log:
  every running VM is stopped, so run it before `create` or when you don't
  mind. The log should end with "Over budget, but no VM is running" (or
  "Stopped 1 VM(s)").
- The function itself costs nothing in practice (a few calls a day, well
  inside the free tier). To remove the guard: delete the function in Cloud
  Functions and the budget in Billing, Budgets & alerts.

## 11. Auto-restart after pre-emption

    cloud/gcp.sh auto-restart on       # once
    cloud/gcp.sh auto-restart log      # what it did lately
    cloud/gcp.sh auto-restart off      # pause it (on again resumes it)

A Cloud Scheduler job (`ga-auto-restart`) wakes a small Cloud Function
(`cloud/auto_restart/main.py`) every 10 minutes. It looks at every
switched-off VM in the project and starts it again **only if the last thing
that switched it off was a pre-emption**. Once the VM is up, the `ga-runs`
service carries the runs on from their latest generation, as with `start`.

It leaves a VM off when:

- you stopped it (`cloud/gcp.sh stop`, or in the console),
- its runs finished and it switched itself off,
- the budget guard stopped it or marked it over budget.

If Google has no spare machine of that type at that moment, the start fails
and is tried again 10 minutes later, so the VM comes back when capacity does.
It uses the same service account as the budget guard (it may only start and
stop VMs), and costs nothing in practice (the free tier covers 3 scheduler
jobs and the function's calls). Running it with the budget guard is the
safe combination: the guard has the last word.

## 12. An FC fit next to the GA

`programs/fc_fit.jl` (fitting the network's beta AEC to an FC, e.g. the
MICA-MICs fMRI FC; see the network docs) can run on the same VM as the GA:

    julia scripts/download_mica_mics.jl     # once, on your computer
    cloud/gcp.sh fc-fit                     # copies data/connectome_mica_mics_*/ up and starts it
    cloud/gcp.sh fc-log                     # follow it
    cloud/gcp.sh pull                       # FC_fit_mica_mics_local/ comes back with the GA runs
    cloud/gcp.sh fc-halt                    # stop it (the GA carries on)

Without arguments it fits the Schaefer 100 connectome to its fMRI FC
(`--fc_fit.target=fmri`, BOLD-like FC over 7 min runs; G, velocity and the drives and noise η_0E, η_0I, σE, σI fitted, 60 candidates per generation; out_dir `FC_fit_mica_mics_local`), starting from the best
phenotype of the pooled GA's latest finished generation. Any fc_fit.jl
arguments replace those, e.g.
`cloud/gcp.sh fc-fit --connectome.dir=data/connectome_mica_mics_aparc --connectome.region_order=as_saved --fc_fit.target=fmri --fc_fit.out_dir=FC_fit_aparc --model.phenotype=GA_data_pooled/generations/Gen40`.

It is a second service (`ga-fc-fit`) at low priority (nice 10) on
`FC_FIT_THREADS` threads (default 8; set it in `cloud/gcp.env`), so the GA
keeps priority and loses at most those cores while the fit runs. A fit needs
no HMM, so it is light: about one 120 s network simulation per candidate,
7 candidates per generation. It restarts at boot like the GA, carrying on
from its last generation; the VM switches off only once both have ended.
Each generation saves a figure, `FC_fit_mica_mics_local/generations/Gen<g>/fc_fit.png`.

## 13. No machines in the zone, and on-demand VMs

Sometimes a zone has no machines of a type left (the error says `stockout`
or `ZONE_RESOURCE_POOL_EXHAUSTED`). The script works round it by itself:

- `create` tries `GCP_MACHINE` in `GCP_ZONE`, then the machine types in
  `GCP_FALLBACK_MACHINES` (default `n2d-highcpu-32 c3d-highcpu-30
  n2-highcpu-32`), then the same in the other zones of the region (or the
  zones in `GCP_FALLBACK_ZONES`). Running out of quota for a machine family
  (for example "N2D CPUs") counts the same way: the next one is tried.
- `start` first tries the VM as it is, then the other machine types in its
  zone (the disk stays as it is), and then **moves** it: it copies the disk
  to a snapshot, makes the VM again from that snapshot in the first other
  zone with room, and only once the new one is running deletes the old VM
  and the snapshot. If no zone has room, nothing is deleted and the VM stays
  where it was. `cloud/gcp.sh move` does the move on purpose.
- Every command finds the VM in whichever zone it is in now.
- The auto-restart tries the other machine types in the VM's zone too, but
  does not move it between zones; if a zone stays full for hours, run
  `cloud/gcp.sh start` yourself.

`per_recording.jl` gives each run the machine's threads ÷ 3, so the runs use
whatever machine they get. A smaller fallback machine is slower, not wrong.

**On demand.** With `GCP_SPOT=false` in `cloud/gcp.env`, `create` makes an
on-demand VM, and `start` turns an existing switched-off spot VM into an
on-demand one (and back with `GCP_SPOT=true`). An on-demand VM is never
pre-empted, and during Google's maintenance it is moved to other hardware
while it runs. It costs about three times as much per hour, paid from the
free credit first. Everything else works the same: the budget guard stops
it at the limit, the VM switches itself off when the runs finish, and the
auto-restart, which only acts on pre-emptions, simply has nothing to do.
On-demand machines are also easier to get when spot ones are short, but a
stockout can still happen; the fallbacks above apply to them too.

## 13. The network fit on the VM

    cloud/gcp.sh network-fit                       # from the pooled GA's best phenotype, settings from config/network
    cloud/gcp.sh network-fit --model.phenotype=GA_data_rec1/generations/Gen80 --fit.out_dir=Network_fit_rec1
    cloud/gcp.sh network-log                       # follow its output
    cloud/gcp.sh network-halt                      # stop it
    cloud/gcp.sh pull                              # copies Network_fit*/ back too

This runs `programs/network_fit.jl`, the 78-region network fitted to the MEG
burst distributions, as its own service (`ga-network-fit`) next to the GA
runs. Any `--section.key=value` options go to `network_fit.jl` as on your own
machine (e.g. `--fit.population_size=31 --fit.num_trials=2`). Without
`--model.phenotype` it starts from the best phenotype of the latest finished
generation of `GA_data_pooled`; give a phenotype file or a `Gen` folder that
is on the VM, or on this computer: `--model.phenotype=GA_data_pooled` looks up the best
phenotype here and copies it up, so the VM's copy of the run doesn't matter (`push` copies `GA_data_rec*/` and `GA_data_pooled/`).
All regions get the same parameters (`--fit.spread_parameters=[]`, no fitted
regional spread) unless you pass `--fit.spread_parameters=[...]` yourself.

To refit only the drives and noise at the best G and velocity of a sweep, with
the functional connectivity in the fitness:

    cloud/gcp.sh network-fit --fit.out_dir=Network_fit_drives --fit.fixed_coupling=true \
        --fit.start_global_coupling=1.2 --coupling.conduction_velocity=7 --fit.fc_weight=3

- The connectome (`data/connectome/`, not in git) is copied up from here if
  you have it, otherwise downloaded on the VM with
  `scripts/download_connectome.jl`. `network.local.toml` is copied up too.
- It uses every core (`JOB_THREADS=auto`; run e.g.
  `JOB_THREADS=16 cloud/gcp.sh network-fit` for fewer),
  at low priority, so GA runs on the same VM keep the cores they need. For
  the fit alone, `cloud/gcp.sh halt` the GA runs first.
- After a pre-emption or a restart it carries on from its last finished
  generation (rerun with the same `--fit.out_dir`). When it ends and nothing
  else is going, the VM switches itself off.
- `status` shows whether it is going and its latest generation.

## 14. Network sweeps on the VM

    cloud/gcp.sh sweep --sweep.global_coupling=0...4:9 --sweep.conduction_velocity=2...20:7
    cloud/gcp.sh sweep-log                         # follow it
    cloud/gcp.sh sweep-halt                        # stop it
    cloud/gcp.sh pull                              # copies Network_data/sweep_*/ back

Add `--sweep.homotopic_boost=0...0.2:3` to repeat the grid at homotopic boosts
0, 0.1 and 0.2 (see the network page). After running
`scripts/meg_functional_connectivity.jl` again, `cloud/gcp.sh push` copies the new
MEG connectivity up.

This runs `scripts/network_sweep.jl` (a grid over global coupling ×
conduction velocity) as its own service (`ga-network-sweep`), with the burst
statistics on and 240 s runs, like the MEG, unless you pass
`--sweep.bursts=false` or another `--sweep.duration_ms`. Other options go to
the script as on your own machine (`--sweep.num_trials=2`,
`--model.phenotype=...`); without `--model.phenotype` it uses the pooled GA's
best phenotype, with the same parameters in every region.

At every grid point it records the FC measures as before, plus the burst
statistics of all regions **scored against the MEG with the GA's fitness**
(regions of all trials pooled, silent regions as a rate of 0, as the network
fit scores a candidate). In the sweep folder:

- `summary.txt`: the best points against the average MEG FC, each recording
  and the MEG bursts;
- `maps/burst_fitness.png`: the fitness and each of its terms over the grid;
  `maps/bursts.png` (burst rate, silent regions, ...) shows where the regions still burst;
- `bursts/violins_best.png`: the burst statistics of the 6 best points vs the MEG;
- `sweep_results.csv`: one row per point (`point` = its number);
- `bursts/generations/Gen1/Phenotype<point>/`: each point's pooled burst statistics,
  so any points can be plotted like GA phenotypes:
  `python3 scripts/plot_violins.py 1 --ga-data Network_data/sweep_<time>/bursts --top 8`
  or `--phenotypes 3 17 41`.

The network page describes the rest of the folder. `pull` also copies the FC
matrices (`data/`, about 0.5 MB per point), which `scripts/redraw_sweep.jl` needs.
A sweep that this script has moved to the current layout is not pulled again.
A sweep that is stopped (or
pre-empted) starts again from the beginning when the VM restarts, in a new
folder.
