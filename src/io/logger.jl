# The GA's log file (ga_log.txt): timestamped messages from the GA, and
# Julia's own @info/@warn messages, which would otherwise clutter the
# terminal.

using Logging

const LOGFILE = Ref{Union{Nothing,String}}(nothing)
const LOGLOCK = ReentrantLock()   # threads may log at the same time

"""
    logger_init(project_root; filename = "ga_log.txt") -> path

Start logging to `project_root/filename`, moving an old log to
`<filename>.old`, and send Julia's logging (from packages too) there.
"""
function logger_init(project_root::AbstractString; filename = "ga_log.txt")
    logfile = normpath(joinpath(project_root, filename))
    isfile(logfile) && mv(logfile, logfile * ".old"; force = true)
    LOGFILE[] = logfile
    global_logger(SimpleLogger(open(logfile, "a"), Logging.Info))
    return logfile
end

"""Append one timestamped line, `<time> [<level>] <message>`, to the log."""
function write_log_line(level, message)
    logfile = LOGFILE[]
    logfile === nothing && error("Logger not initialised. Call logger_init first.")
    timestamp = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    lock(LOGLOCK) do
        open(io -> println(io, "$timestamp [$level] $message"), logfile, "a")
    end
end

"""Write an `INFO` line to the log file."""
log_info(message)  = write_log_line("INFO",  message)

"""Write a `WARN` line to the log file."""
log_warn(message)  = write_log_line("WARN",  message)

"""Write an `ERROR` line to the log file."""
log_error(message) = write_log_line("ERROR", message)
