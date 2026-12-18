# Send one test email with the [email] settings in config/ga/output.toml, to check the
# SMTP login before a long GA run. It is sent even if [email] enabled = false.
#
#   export GA_EMAIL_USER="you@example.com"
#   export GA_EMAIL_PASSWORD="app password"
#   export GA_EMAIL_TO="you@example.com"
#   ./run scripts/send_test_email.jl [--email.smtp_url=smtp://smtp.example.com:587]
#
# If GA_data/progress.csv exists, the fitness plot of that run is attached.

LOG_NAME = "email_test_log.txt"   # keep ga_log.txt of a running GA untouched
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

email = ga_settings.email
problems = email_setup_problems(email)
if !isempty(problems)
    println("Email is not set up:")
    foreach(problem -> println("  - ", problem), problems)
    exit(1)
end

attachments = String[]
progress_csv = joinpath(ga_data_dir, "progress.csv")
if isfile(progress_csv)
    push!(attachments, plot_fitness_progress(progress_csv, joinpath(mktempdir(), "fitness.png")))
end

body = "Test email from JuliaBetaBurstsGA on $(gethostname()) at $(now()).\n" *
       "SMTP server: $(email.smtp_url)\n" *
       (isempty(attachments) ? "No GA_data/progress.csv yet, so no plot attached.\n" :
                               "Attached: fitness plot from GA_data/progress.csv.\n")
println("Sending a test email to $(join(email_recipients(email), ", ")) via $(email.smtp_url) ...")
send_email(email, "$(email.subject_prefix) Test email", body; attachments)
println("Sent.")
