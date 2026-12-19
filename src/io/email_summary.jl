# Email summaries of a GA run: every few generations, a short email with the
# best and median fitness, the elites' mean fitness, the generation report
# and the fitness and violin plots attached. Off by default ([email] in
# config/ga).
#
# The email is sent with the `curl` command line tool over SMTP, so nothing
# extra needs installing in Julia. The SMTP user name and password are read
# from environment variables, never from config/ga. Sending an email can
# fail (no network, wrong password), but it never stops the GA: a failure is
# only written to the log.

using Base64, CairoMakie

"""
Email settings when `[email]` is missing: off. See config/ga for each key.
"""
const DEFAULT_EMAIL_SETTINGS = (
    enabled = false,
    every_n_generations = 1,
    smtp_url = "smtps://smtp.gmail.com:465",
    from = "",
    to = "",
    username_env = "GA_EMAIL_USER",
    password_env = "GA_EMAIL_PASSWORD",
    to_env = "GA_EMAIL_TO",
    attach_plots = true,
    subject_prefix = "[GA]",
)

"""
    email_settings_from_config(cfg) -> NamedTuple

The `[email]` settings, with `DEFAULT_EMAIL_SETTINGS` for anything missing.
"""
function email_settings_from_config(cfg::AbstractDict)
    section = get(cfg, "email", Dict{String,Any}())
    return NamedTuple{keys(DEFAULT_EMAIL_SETTINGS)}(
        Tuple(get(section, String(name), default) for (name, default) in pairs(DEFAULT_EMAIL_SETTINGS)))
end

"""
    email_recipients(email) -> Vector{String}

The addresses to send to: `email.to` (comma separated), or if that is empty,
the environment variable named by `email.to_env`.
"""
function email_recipients(email)
    addresses = isempty(email.to) ? get(ENV, email.to_env, "") : email.to
    return filter(!isempty, strip.(split(addresses, ",")))
end

"""
    email_sender(email) -> String

The From address: `email.from`, or the SMTP user name if that is empty.
"""
email_sender(email) = isempty(email.from) ? get(ENV, email.username_env, "") : email.from

"""
    email_setup_problems(email) -> Vector{String}

What stops emails from being sent with these settings (no curl, no user
name or password in the environment, no recipient). Empty if all is set.
"""
function email_setup_problems(email)
    problems = String[]
    Sys.which("curl") === nothing && push!(problems, "the curl command is not installed")
    haskey(ENV, email.username_env) || push!(problems, "environment variable $(email.username_env) (SMTP user name) is not set")
    haskey(ENV, email.password_env) || push!(problems, "environment variable $(email.password_env) (SMTP password) is not set")
    isempty(email_recipients(email)) && push!(problems, "no recipient: set [email] to or environment variable $(email.to_env)")
    isempty(email_sender(email)) && push!(problems, "no sender: set [email] from")
    return problems
end

"""
    email_due(email, gen, last_gen) -> Bool

Whether generation `gen` gets an email: every `every_n_generations`
generations, and always the last generation of the run.
"""
function email_due(email, gen::Integer, last_gen::Integer)
    email.enabled || return false
    return gen % email.every_n_generations == 0 || gen == last_gen
end

"""
    email_message(; from, to, subject, body, attachments = String[]) -> String

A plain-text email in MIME format, with each file in `attachments` (e.g. PNG
plots) attached, ready to hand to an SMTP server.
"""
function email_message(; from::AbstractString, to::AbstractVector{<:AbstractString},
                       subject::AbstractString, body::AbstractString,
                       attachments::AbstractVector{<:AbstractString} = String[])
    boundary = "GA-summary-" * string(rand(UInt64); base = 16)
    io = IOBuffer()
    print(io, "From: $from\r\n")
    print(io, "To: $(join(to, ", "))\r\n")
    print(io, "Subject: $subject\r\n")
    print(io, "Date: $(Dates.format(now(UTC), "e, d u yyyy HH:MM:SS")) +0000\r\n")
    print(io, "MIME-Version: 1.0\r\n")
    print(io, "Content-Type: multipart/mixed; boundary=\"$boundary\"\r\n\r\n")

    print(io, "--$boundary\r\n")
    print(io, "Content-Type: text/plain; charset=utf-8\r\n")
    print(io, "Content-Transfer-Encoding: base64\r\n\r\n")
    print(io, wrap_base64(base64encode(body)), "\r\n")

    for path in attachments
        name = basename(path)
        mime = endswith(lowercase(name), ".png") ? "image/png" : "application/octet-stream"
        print(io, "--$boundary\r\n")
        print(io, "Content-Type: $mime; name=\"$name\"\r\n")
        print(io, "Content-Disposition: attachment; filename=\"$name\"\r\n")
        print(io, "Content-Transfer-Encoding: base64\r\n\r\n")
        print(io, wrap_base64(base64encode(read(path))), "\r\n")
    end
    print(io, "--$boundary--\r\n")
    return String(take!(io))
end

"""Split base64 text into lines of 76 characters, as email requires."""
wrap_base64(text::AbstractString) =
    join((text[i:min(i + 75, end)] for i in 1:76:length(text)), "\r\n")

"""
    send_email(email, subject, body; attachments = String[])

Send one email with `curl` using the `[email]` settings. The password is
passed to curl on its standard input, so it never shows in the process list.
Throws if curl fails; `send_generation_email` catches that.
"""
function send_email(email, subject::AbstractString, body::AbstractString;
                    attachments::AbstractVector{<:AbstractString} = String[])
    problems = email_setup_problems(email)
    isempty(problems) || error("email not set up: " * join(problems, "; "))

    to = email_recipients(email)
    message = email_message(; from = email_sender(email), to, subject, body, attachments)
    message_file, io = mktemp()
    write(io, message); close(io)

    # curl reads "user = name:password" from its config on stdin (-K -)
    login = ENV[email.username_env] * ":" * ENV[email.password_env]
    curl_config = "user = \"" * escape_string(login) * "\"\n"
    recipients = reduce(vcat, (["--mail-rcpt", address] for address in to))
    cmd = `curl --silent --show-error --ssl-reqd --max-time 60
           --url $(email.smtp_url) --mail-from $(email_sender(email)) $recipients
           --upload-file $message_file -K -`
    try
        run(pipeline(cmd; stdin = IOBuffer(curl_config)))
    finally
        rm(message_file; force = true)
    end
    return nothing
end

"""
    generation_email_body(gen, population, fitnesses, report) -> String

The email text: best and median fitness this generation, the best mean
fitness, the elites' mean fitness, then the generation report.
"""
function generation_email_body(gen::Integer, population, fitnesses::AbstractVector{<:Real},
                               report::AbstractString)
    io = IOBuffer()
    scored = filter(<(PENALTY_FITNESS), fitnesses)
    long_run_means = mean_fitness.(population)
    elite_means = mean_fitness.(filter(phenotype -> phenotype.elite, population))
    rounded(x) = round(x; digits = 4)
    println(io, "Generation $gen")
    if !isempty(scored)
        println(io, "Best fitness this generation:   ", rounded(minimum(scored)))
        println(io, "Median fitness this generation: ", rounded(median(scored)))
    end
    println(io, "Best mean fitness (all evaluations): ", rounded(minimum(long_run_means)))
    if !isempty(elite_means)
        println(io, "Elites' mean fitness: best ", rounded(minimum(elite_means)),
                ", median ", rounded(median(elite_means)), " over $(length(elite_means)) elites")
    end
    println(io)
    print(io, report)
    return String(take!(io))
end

"""
    send_generation_email(email, gen, last_gen, population, fitnesses, report, gen_dir, ga_data_dir)

At the end of generation `gen`, email a summary if one is due (see
`email_due`), with the fitness plot (`GA_data/fitness.png`, redrawn from
`progress.csv`) and `Gen<g>/violins.png` attached. Never throws: a failure is
logged and the GA carries on.
"""
function send_generation_email(email, gen::Integer, last_gen::Integer, population,
                               fitnesses, report::AbstractString,
                               gen_dir::AbstractString, ga_data_dir::AbstractString)
    email_due(email, gen, last_gen) || return nothing
    try
        attachments = String[]
        if email.attach_plots
            fitness_png = joinpath(ga_data_dir, "fitness.png")
            try
                plot_fitness_progress(joinpath(ga_data_dir, "progress.csv"), fitness_png)
                push!(attachments, fitness_png)
            catch e
                log_info("Fitness plot for the email FAILED: $(sprint(showerror, e))")
            end
            violins_png = joinpath(gen_dir, "violins.png")
            isfile(violins_png) && push!(attachments, violins_png)
        end
        scored = filter(<(PENALTY_FITNESS), fitnesses)
        best = isempty(scored) ? "none scored" : "best $(round(minimum(scored); digits = 3))"
        subject = "$(email.subject_prefix) Generation $gen of $last_gen: $best"
        body = generation_email_body(gen, population, fitnesses, report)
        send_email(email, subject, body; attachments)
        log_info("Summary email for generation $gen sent to $(join(email_recipients(email), ", "))")
    catch e
        log_info("Summary email for generation $gen FAILED (the GA carries on): $(sprint(showerror, e))")
    end
    return nothing
end

"""
    plot_fitness_progress(progress_csv, path) -> path

Plot fitness against generation from `progress.csv`: the best this
generation, the median this generation and the best mean fitness over all
evaluations, on a log scale. Saved as a PNG at `path`.
"""
function plot_fitness_progress(progress_csv::AbstractString, path::AbstractString)
    table, header = readdlm(progress_csv, ','; header = true)
    # rows written before a column existed have it empty: NaN
    column(name) = [x isa Real ? Float64(x) : NaN for x in table[:, findfirst(==(name), vec(header))]]
    generation = column("generation")
    fig = Figure(size = (800, 450))
    ax = Axis(fig[1, 1]; xlabel = "Generation", ylabel = "Fitness (lower is better)", yscale = log10,
              title = "GA fitness")
    for (name, label, color) in (("median_this_gen", "median this generation", :gray60),
                                 ("best_this_gen", "best this generation", :steelblue),
                                 ("best_mean_fitness", "best mean fitness", :black))
        values = column(name)
        keep = isfinite.(values) .& (values .> 0)
        any(keep) || continue
        scatterlines!(ax, generation[keep], values[keep]; label, color, markersize = 5)
    end
    axislegend(ax; position = :rt)
    save(path, fig)
    return path
end
