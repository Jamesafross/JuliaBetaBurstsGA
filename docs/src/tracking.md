# Tracking a run and plotting

- While a generation runs, one line per phenotype is printed (and logged to
  `ga_log.txt`): its fitness split into terms, its mean over earlier
  evaluations if it is a survivor, the best so far, time taken and an ETA.
- When a generation ends, a report is printed and saved as
  `GA_data/generations/Gen<g>/summary.txt`: the fitness spread, the top `n_top`
  phenotypes by mean fitness with their fitness terms, their median burst
  statistics next to the MEG medians, and the best phenotype's parameters.
  `scripts/runs/generation_report.jl GEN [N]` prints it again for any generation.
- `GA_data/generations/Gen<g>/violins.png`: violin plots of burst duration, amplitude,
  rate and time between bursts for the top `n_top` phenotypes (their
  simulated trials) next to the MEG regions, with the MEG median dashed.
  Turn off with `[output] plots = false`.
- For nicer plots by hand, `scripts/runs/plot_violins.py` (needs numpy and
  matplotlib) reads the same files:
  `bfit plot_violins 12` (top 5 of Gen12),
  `--top 8 --rank mean`, `--phenotypes 3 17 41`, `--style new` (light violins + points), `--no-tails`, `--gens 1 5 10 20` (best
  phenotype per generation), `--out fig.pdf`. `--meg-only` plots just the
  MEG data (no generation needed), and `--by-recording` splits the MEG
  violins into one per recording. See `--help`.
- `scripts/runs/plot_fitness.py [RUN ...] [UP_TO_GEN]` draws fitness against
  generation: the best phenotype bold, ranks 2-5 thinner, the best so far
  as a step line, the population median and interquartile range, and one
  small panel per fitness term (duration, amplitude, rate, interval, E-beta) for the
  best phenotype and the population median
  (`bfit plot_fitness GA 40`). For CMA-ES the bold line is the distribution
  mean, and a search folder (`Search_three`) draws all its CMA-ES runs. That line and those of the panels are
  rolling averages over the last 5 generations (`--average N`), with each generation's own value as a dot. Options: `--elite-means` (best
  long-run mean of phenotypes scored more than once), `--noise-floor`
  (fitness expected from trial noise alone, from the MEG values),
  `GA CMAES --x evals` (both runs against phenotype evaluations), `--top 3`,
  `--rank mean`, `--linear`, `--mean-only` (CMA-ES: only the distribution mean), `--from-gen 10`, `--no-terms`, `--out fig.pdf`.
- `GA_data/progress.csv` gets one row per generation (best and median
  fitness, failures, stagnation, mutation, minutes, gene spread of the
  population and of its top 10) for plotting.

## Summary emails

With `[email] enabled = true` the GA emails a short summary every
`every_n_generations` generations, and after the last one: the best and
median fitness of the generation, the best mean fitness, the elites' mean
fitness and the generation report, with the fitness plot
(`GA_data/fitness.png`, drawn from `progress.csv`) and `Gen<g>/violins.png`
attached. It is sent with the `curl` command over SMTP, using your own email
account. The login is read from environment variables, so no password is
stored in `config/`:

```bash
export GA_EMAIL_USER="you@gmail.com"
export GA_EMAIL_PASSWORD="app password"   # Gmail: an app password, not the account password
export GA_EMAIL_TO="you@gmail.com"        # or [email] to = "..."
bfit send_test_email          # check the login first
bfit main --email.enabled=true --email.every_n_generations=5
```

`smtp_url` defaults to Gmail (`smtps://smtp.gmail.com:465`), which needs
2-step verification and an app password. Outlook.com and Hotmail accounts no
longer accept a password over SMTP (Microsoft requires OAuth), so send from
a Gmail account or another provider that gives SMTP app passwords; the
summaries can still go *to* any address. Use `smtp://host:587` for servers
that use STARTTLS. A failed email is
logged in `ga_log.txt` and never stops the GA. Put the `export` lines in
`~/.bashrc` on the machine running the GA so a run started later finds them.

Each generation writes `GA_data/generations/Gen<g>/Phenotype<i>/` with
`pop_current_burst_{duration,power,num_bursts,interval}.txt` (one value per
simulated trial) and `phenotype<i>.json`.
