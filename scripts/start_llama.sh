#!/bin/bash
# Caretaker-owned llama-server launcher (systemd ExecStart for llama-server.service).
#
# Replaces the legacy guardian-v1 launcher (/home/flip/llama_cpp_guardian/scripts/
# start_llama.sh) so the backend launch path no longer depends on the frozen
# legacy directory (F7 rule). The caretaker writes the deployment files into its
# OWN config dir (caretaker/paths.py: CURRENT_MODEL_ARGS_FILE / ENV_FILE /
# SIG_FILE); this script reads exactly those files, so the model the caretaker
# (re)launches is always the model it was asked to serve.
#
# Mirrors caretaker/paths.py env handling:
#   ROOT_DIR    <- CARETAKER_ROOT            (default: this script's repo)
#   CONFIG_DIR  <- CARETAKER_CONFIG_DIR      (default: <ROOT_DIR>/config)
#   SLOTS_DIR   <- CARETAKER_LLAMA_SLOTS_DIR -> GUARDIAN_LLMPROVIDER_GATEWAY_SLOTS_DIR
#                  -> ~/llama_slots
#   BINARY      <- LLAMA_SERVER_BINARY       (set by the unit drop-ins)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${CARETAKER_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
CONFIG_DIR="${CARETAKER_CONFIG_DIR:-$ROOT_DIR/config}"
OFFICIAL_ROOT="${LLAMA_CPP_OFFICIAL_ROOT:-$ROOT_DIR/../llama_cpp_official}"
MODELS_DIR="${MODELS_DIR:-$ROOT_DIR/../models}"
SLOTS_DIR="${CARETAKER_LLAMA_SLOTS_DIR:-${GUARDIAN_LLMPROVIDER_GATEWAY_SLOTS_DIR:-$HOME/llama_slots}}"
# NOTE: the slots directory is NOT created here yet. The directory that must
# exist is the one llama-server actually receives, and that can come from the
# caretaker-written args file (see the pre-flight guard below).

CONFIG_FILE="$CONFIG_DIR/current_model.args"
ENV_FILE="$CONFIG_DIR/current_model.env"

# Source only CUDA_VISIBLE_DEVICES from the optional per-model env file.
# SECURITY: never `source` the file wholesale — it could set/export arbitrary
# env (PATH hijack, LD_PRELOAD, etc.). Extract just the one known-safe key.
if [ -f "$ENV_FILE" ]; then
    echo "Reading CUDA_VISIBLE_DEVICES from: $ENV_FILE"
    CUDA_VISIBLE_DEVICES=$(grep -E '^export CUDA_VISIBLE_DEVICES=' "$ENV_FILE" | cut -d= -f2- | tr -d '"')
    if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
        export CUDA_VISIBLE_DEVICES
        echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    fi
fi

# Keep llama CUDA ordinals stable across reboots; v2 telemetry maps nvidia-smi
# readings into this same PCI-bus order.
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
echo "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"

# Default binary: official llama.cpp build next to the models/ checkout.
DEFAULT_BINARY="$OFFICIAL_ROOT/build/bin/llama-server"
BINARY="${LLAMA_SERVER_BINARY:-$DEFAULT_BINARY}"

# Default fallback if config missing. SECURITY: must point at a model that EXISTS
# in $MODELS_DIR so a missing current_model.args degrades gracefully instead of
# crashing llama-server on a nonexistent file. Maps to alias qwen3.6-35b-uncensored.
DEFAULT_MODEL="$MODELS_DIR/Qwen3.6-35B-A3B-Uncensored-Aggressive.i1-Q4_K_M.gguf"
ARGS="-m $DEFAULT_MODEL -c 262144 -ngl 99 -ctk q4_0 -ctv q4_0 --host 127.0.0.1 --port 11440 --slot-save-path $SLOTS_DIR --no-mmap --tensor-split 0.57,0.43 -nkvo --parallel 4"

if [ -f "$CONFIG_FILE" ]; then
    # Read the WHOLE file, not just its first line: ``read`` stops at the first
    # newline, so every argument after it was silently dropped before it could
    # reach llama-server — including --slot-save-path, which then left the
    # pre-flight guard below creating the fallback directory instead. Trailing
    # newlines are stripped by the substitution; the unquoted ``$BINARY $ARGS``
    # expansion splits the remaining newlines and tabs exactly like spaces.
    ARGS="$(<"$CONFIG_FILE")"
    echo "Starting Llama Server with dynamic args: $ARGS"
else
    echo "Config file not found, using default: $ARGS"
fi

# ---------------------------------------------------------------------------
# Pre-flight 1/2: the --slot-save-path directory.
#
# OWNER: this launcher, and nothing else. It is the one process that must
# guarantee the path exists before llama-server parses its arguments, and it
# covers every start (systemd ExecStart, a manual run, any future caller) —
# a Python-side mkdir in caretaker/manager.py would duplicate the same env
# precedence and cover only the /ensure path. caretaker/paths.py resolves the
# identical value and deliberately does not create it: one owner, one creation
# path.
#
# Without this, llama-server dies during argument parsing and Caretaker can
# only report a dead unit (reproduced 2026-12-06 09:54:04 UTC on aikvm3):
#   llama-server: error while handling argument "--slot-save-path":
#                 not a directory: /home/flip/llama_slots
# A failure below is fatal and typed — the path plus the reason — so those
# lines reach Caretaker's crash extraction instead of "Unknown error".
#
# The effective directory is the one named in the args file when present:
# caretaker.service and llama-server.service have separate environments, so
# "this script's resolution" and "what llama-server is told" can diverge. The
# command line wins here because that is the path llama-server validates.
#
# That rule cuts both ways: when the effective args name NO --slot-save-path,
# slot saving is simply off and there is nothing to preflight. The env/default
# directory is then never touched by llama-server either, so creating or
# validating it here would abort a start over a path the backend never sees.
# ---------------------------------------------------------------------------
_slots_dir_from_args() {
    # Split the args string into the SAME tokens the unquoted ``$BINARY $ARGS``
    # expansion below produces (default IFS: space, tab, newline, plus pathname
    # expansion) and look for the flag. A helper that only recognised literal
    # spaces would create a different directory than the one llama-server is
    # actually told about.
    local -a tokens
    local i
    # Unquoted on purpose: this assignment is the only form whose word
    # splitting and glob expansion match ``$BINARY $ARGS`` exactly. ``read -a``
    # stops at the first newline, so a flag on a later line of the args file
    # would be missed and the fallback directory created instead.
    # shellcheck disable=SC2206
    tokens=($1)
    for ((i = 0; i < ${#tokens[@]}; i++)); do
        case "${tokens[$i]}" in
            --slot-save-path)
                [ $((i + 1)) -lt ${#tokens[@]} ] || return 0
                printf '%s' "${tokens[$((i + 1))]}"
                return 0
                ;;
            --slot-save-path=*)
                printf '%s' "${tokens[$i]#--slot-save-path=}"
                return 0
                ;;
        esac
    done
}

_describe_mkdir_failure() {
    # Typed reason for the operator: the mode/mount problem, not just errno.
    case "$1" in
        *"Permission denied"*)     printf '%s' "permission denied - the launcher user cannot write the parent directory (check ownership and mode)" ;;
        *"Read-only file system"*) printf '%s' "read-only filesystem - the path must live on a writable mount" ;;
        *"File exists"*)           printf '%s' "the path exists but is not a directory" ;;
        *"Not a directory"*)       printf '%s' "a parent path component is not a directory" ;;
        *"No space left"*)         printf '%s' "no space left on the device" ;;
        *)                         printf '%s' "$1" ;;
    esac
}

_ensure_slots_dir() {
    local dir="$1" mkdir_err
    if [ -d "$dir" ]; then
        # mkdir -p is a no-op on an existing directory, so it cannot tell a
        # writable slots dir from a read-only one. Surface that instead of
        # letting it turn into a silent auto-save failure after a successful
        # load (llama-server only validates that the path IS a directory).
        if [ ! -w "$dir" ]; then
            echo "WARNING: slots directory is not writable: $dir" >&2
            echo "WARNING: llama-server will load, but context slot saves will fail" >&2
        fi
        return 0
    fi
    if [ -e "$dir" ]; then
        # Exists but is not a directory (regular file, device, ...). Checked
        # here rather than inferred from mkdir's message: that wording differs
        # between coreutils versions and locales.
        echo "ERROR: cannot use the llama-server slots directory: $dir" >&2
        echo "ERROR: the path exists but is not a directory" >&2
        echo "ERROR: refusing to start llama-server without a usable --slot-save-path" >&2
        return 1
    fi
    mkdir_err=$(mkdir -p -- "$dir" 2>&1) && return 0
    echo "ERROR: cannot create the llama-server slots directory: $dir" >&2
    echo "ERROR: $(_describe_mkdir_failure "$mkdir_err")" >&2
    echo "ERROR: refusing to start llama-server without a usable --slot-save-path" >&2
    return 1
}

ARG_SLOTS_DIR="$(_slots_dir_from_args "$ARGS")"
if [ -n "$ARG_SLOTS_DIR" ]; then
    if [ "$ARG_SLOTS_DIR" != "$SLOTS_DIR" ]; then
        echo "Slots directory from $CONFIG_FILE: $ARG_SLOTS_DIR"
    fi
    if ! _ensure_slots_dir "$ARG_SLOTS_DIR"; then
        exit 1
    fi
    echo "Slots directory ready: $ARG_SLOTS_DIR"
else
    # No flag on the command line: llama-server keeps context slot saving
    # disabled and never reads $SLOTS_DIR, so preflighting it could only break
    # a start that is otherwise fine.
    echo "No --slot-save-path in the effective args: context slot saving is disabled"
fi

# ---------------------------------------------------------------------------
# Pre-flight 2/2: a runnable llama-server binary.
#
# LLAMA_SERVER_BINARY normally IS $DEFAULT_BINARY (the unit drop-in pins the
# official build). The old "fallback" re-assigned exactly that value and then
# exec'd the path that had just failed its check — a message that claimed a
# recovery which did not exist, which is worse than no check at all.
#
# A fallback is only a fallback when it names a DIFFERENT, executable path.
# When it does not, the launcher fails loudly and non-zero, naming the path
# and the problem, so Caretaker reports the cause instead of an exec failure.
# ---------------------------------------------------------------------------
echo "Using official llama.cpp binary: $BINARY"
if [ ! -x "$BINARY" ]; then
    if [ -e "$BINARY" ]; then
        BINARY_PROBLEM="exists but is not executable"
    else
        BINARY_PROBLEM="does not exist"
    fi
    if [ "$BINARY" = "$DEFAULT_BINARY" ]; then
        echo "ERROR: llama-server binary $BINARY_PROBLEM: $BINARY" >&2
        echo "ERROR: no fallback: the effective binary and the default binary are the same path" >&2
        echo "ERROR: install llama-server there, or point LLAMA_SERVER_BINARY (or LLAMA_CPP_OFFICIAL_ROOT) at a different, working binary" >&2
        exit 127
    elif [ -x "$DEFAULT_BINARY" ]; then
        echo "WARNING: llama-server binary $BINARY_PROBLEM: $BINARY" >&2
        echo "WARNING: falling back to a different binary: $DEFAULT_BINARY" >&2
        BINARY="$DEFAULT_BINARY"
    else
        echo "ERROR: llama-server binary $BINARY_PROBLEM: $BINARY" >&2
        echo "ERROR: the fallback binary is unusable too: $DEFAULT_BINARY" >&2
        exit 127
    fi
fi

# Need to run llama-server explicitly
$BINARY $ARGS
