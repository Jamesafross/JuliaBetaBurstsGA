using Logging

const LOGFILE = Ref{Union{Nothing,String}}(nothing)
const LOGLOCK = ReentrantLock()

"""Start logging to `project_root/filename`, moving an old log to `<filename>.old`."""
function logger_init(project_root::AbstractString; filename = "ga_log.txt")
    logfile = normpath(joinpath(project_root, filename))
    isfile(logfile) && mv(logfile, logfile * ".old"; force = true)
    LOGFILE[] = logfile
    # Send Julia's own @info/@warn messages (from packages too) to the log
    # file rather than the terminal, so the terminal shows only the GA output.
    global_logger(SimpleLogger(open(logfile, "a"), Logging.Info))
    return logfile
end

function _logwrite(level, msg)
    logfile = LOGFILE[]
    logfile === nothing && error("Logger not initialised. Call logger_init first.")
    t = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    lock(LOGLOCK) do
        open(io -> println(io, "$t [$level] $msg"), logfile, "a")
    end
end

log_info(msg)  = _logwrite("INFO",  msg)
log_warn(msg)  = _logwrite("WARN",  msg)
log_error(msg) = _logwrite("ERROR", msg)
