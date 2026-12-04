# Shared by the reconstruction scripts when no output path is supplied.
create_run_directory() (
    parent=$1
    mkdir -p -- "$parent" || exit 1
    while :; do
        timestamp=$(date '+%Y%m%d-%H%M%S') || exit 1
        directory="$parent/$timestamp"
        if (umask 077; mkdir -- "$directory") 2>/dev/null; then
            printf '%s\n' "$directory"
            exit 0
        fi
        if [ ! -d "$directory" ]; then
            printf 'Cannot create output directory: %s\n' "$directory" >&2
            exit 1
        fi
        sleep 1
    done
)
