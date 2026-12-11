#!/usr/bin/env bash
# Install the build tools and a private CUDA 13.4 toolkit, build qwengine, then download the model.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/install.sh [--download-only | --update-from COMMIT | --detect-gpu]

Without options: check the system, detect or let you choose your GPU target (Ampere sm_86 /
RTX 3090, Ada sm_89 / RTX 4090, Blackwell sm_120a / RTX 5090, or portable multi-GPU), install uv
(into .tools/ when missing), the installer's Python environment in .tools/venv/ (CMake, Ninja and
huggingface_hub), the CUDA 13.4 toolkit with cuBLAS in .cuda-toolkit/, build qwengine
(qwengine-serve, qwengine, qwengine-bench) into build-install/, then download and verify the
pinned model (satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated, about 46.1 GB) into
models/Qwen4-35B-A3B-NVFP4-Abliterated. The server runs without Python or PyTorch.

--download-only    only what downloading needs (uv, .tools/venv with huggingface_hub), then
                   download or resume the model; menu option 2.
--update-from REV  used by bash setup.sh --update: reinstall the software steps, rebuild what
                   changed in the engine, and offer to upgrade the model when an older version
                   is installed (or finish downloading if files are incomplete).
--detect-gpu       detect NVIDIA GPU(s), print the selected CUDA architecture and VRAM serving
                   profile, and exit without making changes.

QWENGINE_CUDA_ARCH selects the CUDA target without prompting: auto (default), 86 (RTX 3090 /
3090 Ti / A6000), 89 (RTX 4090), 120a (RTX 5090 / PRO 6000), 90a (H100), 80 (A100), or a
semicolon-separated list such as "86;89;120a".
QWENGINE_VRAM_TIER=auto|24g|32g overrides the serving memory profile (24g: 64K ctx, chunk 2048,
k8v8; 32g: 256K ctx, chunk 4096, k8v8).
QWENGINE_MODEL_DIR (environment or ~/.config/qwengine/env) selects an existing download; a
complete one is reused as is on fresh install. When given in the environment it is saved to
~/.config/qwengine/env so the qwengine command serves from it.
QWENGINE_UPGRADE_MODEL=1|0 sets the answer to the model upgrade prompt during --update-from
without prompting (1 upgrades to the pinned revision, 0 keeps the current local model).
QWENGINE_GPU_PROFILE=0 skips (and removes) the NVIDIA application profile written to
~/.nv/nvidia-application-profiles-rc.d/50-qwengine (enables P0 memory clocks on driver >= 595).
CUDAHOSTCXX selects the host compiler nvcc uses; by default CXX when set, else the first of
c++, g++, g++-16, g++-15, g++-14, g++-13, g++-12 that the pinned nvcc accepts.
Requires Linux x86_64, an NVIDIA GPU with >= 24 GB VRAM (Ampere sm_80/86, Ada sm_89, Hopper sm_90,
or Blackwell sm_100/120a), an NVIDIA driver for CUDA 13 (580 or newer), git, curl, and a C++20
compiler. The installer does not install or change GPU drivers.
HELP
  exit 0
fi

MODE=full
UPDATE_FROM=""
if [[ $# == 1 && "$1" == --download-only ]]; then
  MODE=download
elif [[ $# == 1 && "$1" == --detect-gpu ]]; then
  MODE=detect
elif [[ $# == 2 && "$1" == --update-from ]]; then
  MODE=update
  UPDATE_FROM="$2"
elif [[ $# != 0 ]]; then
  fail 'Unexpected arguments; use --help for usage.'
fi

TOOLS="$ROOT/.tools/venv"
CUDA_HOME="$ROOT/.cuda-toolkit/nvidia/cu13"
BUILD="$ROOT/build-install"
SERVER="$BUILD/apps/qwengine-serve"
PROFILE="$BUILD/profile.env"
MIN_DRIVER=580
MIN_GPU_MIB=22528
HIGH_VRAM_MIB=30720
CONFIG="$HOME/.config/qwengine/env"

confirm() {
  local answer
  printf 'Warning: %s\n' "$1" >&2
  [[ -t 0 ]] || fail 'Run the installer in a terminal to confirm this warning (bash setup.sh).'
  read -r -p 'Continue anyway? [y/N] ' answer || answer=""
  case "$answer" in
    y|Y|yes|YES) ;;
    *) fail 'Stopped at your request.' ;;
  esac
}

existing_parent() {
  local path="$1"
  while [[ ! -e "$path" ]]; do
    path="$(dirname -- "$path")"
  done
  printf '%s\n' "$path"
}

# ---- checks before any change ----------------------------------------------------------------------

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail 'qwengine requires Linux x86_64 with an NVIDIA GPU (>= 24 GB VRAM, Ampere sm_80/86, Ada sm_89, Hopper sm_90, or Blackwell sm_100/120a).'
if [[ "$MODE" != detect ]]; then
  for command in git curl; do
    command -v "$command" >/dev/null || fail "Missing $command. Install it, or run bash setup.sh and choose 1."
  done
  [[ -r "$ROOT/runtime-manifest.json" ]] || fail "Missing $ROOT/runtime-manifest.json; this folder is not a complete qwengine checkout."
fi

map_cc_to_arch() {
  case "$1" in
    12.0) printf '120a' ;;
    10.0) printf '100a' ;;
    9.0)  printf '90a' ;;
    8.9)  printf '89' ;;
    8.6)  printf '86' ;;
    8.0)  printf '80' ;;
    *)    printf '' ;;
  esac
}

arch_label() {
  case "$1" in
    120a|120)      printf 'Blackwell sm_%s (RTX 5090 / RTX PRO 6000)' "$1" ;;
    100a|100)      printf 'Blackwell sm_%s (B200 / GB200)' "$1" ;;
    90a|90)        printf 'Hopper sm_%s (H100 / H200)' "$1" ;;
    89)            printf 'Ada sm_89 (RTX 4090 / L40S)' ;;
    86)            printf 'Ampere sm_86 (RTX 3090 / 3090 Ti / RTX A6000)' ;;
    80)            printf 'Ampere sm_80 (A100)' ;;
    "86;89;120a")  printf 'Multi-GPU fatbin (sm_86 + sm_89 + sm_120a)' ;;
    *)             printf 'CUDA arch %s' "$1" ;;
  esac
}

validate_cuda_arch_list() {
  local list="$1" entry
  local IFS=';'
  read -r -a _entries <<< "$list"
  (( ${#_entries[@]} > 0 )) || return 1
  for entry in "${_entries[@]}"; do
    [[ "$entry" =~ ^(80|86|89|90|90a|100|100a|120|120a)(-(real|virtual))?$ ]] || return 1
  done
  return 0
}

CUDA_ARCH=""
VRAM_TIER="32g"
DETECTED_GPU_NAME=""
DETECTED_GPU_CC=""
DETECTED_GPU_MIB=0
DETECTED_ARCH=""
driver_major=0

if [[ "$MODE" != download ]]; then
  if [[ "$MODE" != detect ]]; then
    CXX_COMMAND="${CXX:-c++}"
    command -v "$CXX_COMMAND" >/dev/null || fail "Missing a C++20 compiler ($CXX_COMMAND). Run bash setup.sh and choose 1."
    CC_PATH="$(command -v "${CC:-cc}")" || fail "Missing a C compiler (${CC:-cc}). Run bash setup.sh and choose 1."
  fi
  command -v nvidia-smi >/dev/null || fail 'Install your NVIDIA driver first. This installer does not install or change drivers.'
  gpus="$(nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits)" \
    || fail 'The NVIDIA driver is not working (nvidia-smi failed). Fix it before continuing.'
  printf 'Detected GPU(s):\n%s\n' "$gpus"
  driver="$(head -n 1 <<< "$gpus" | awk -F', ' '{print $5}')"
  driver_major="${driver%%.*}"
  [[ "$driver_major" =~ ^[0-9]+$ ]] || fail "Cannot read the NVIDIA driver version from nvidia-smi ($driver)."
  if (( driver_major < MIN_DRIVER )); then
    fail "NVIDIA driver $driver is too old: qwengine is built with CUDA 13, which needs driver $MIN_DRIVER or newer. Update the driver, then rerun."
  fi

  # Pick the best matching GPU (respecting a single numeric CUDA_VISIBLE_DEVICES if set, else
  # highest supported compute capability, breaking ties by highest VRAM).
  preferred_idx=""
  if [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then
    preferred_idx="$CUDA_VISIBLE_DEVICES"
  fi
  best_score=-1
  best_vram=-1
  while IFS=',' read -r idx name cc mem drv; do
    idx="${idx#"${idx%%[![:space:]]*}"}"; idx="${idx%"${idx##*[![:space:]]}"}"
    name="${name#"${name%%[![:space:]]*}"}"; name="${name%"${name##*[![:space:]]}"}"
    cc="${cc#"${cc%%[![:space:]]*}"}"; cc="${cc%"${cc##*[![:space:]]}"}"
    mem="${mem#"${mem%%[![:space:]]*}"}"; mem="${mem%"${mem##*[![:space:]]}"}"
    [[ -n "$preferred_idx" && "$idx" != "$preferred_idx" ]] && continue
    mem_int="${mem%%.*}"
    [[ "$mem_int" =~ ^[0-9]+$ ]] || mem_int=0
    mapped="$(map_cc_to_arch "$cc")"
    score=0
    if [[ -n "$mapped" ]]; then
      cc_num="${cc//./}"
      score=$(( 1000 + cc_num ))
      (( mem_int >= MIN_GPU_MIB )) && score=$(( score + 10000 ))
    fi
    if (( score > best_score || (score == best_score && mem_int > best_vram) )); then
      best_score=$score
      best_vram=$mem_int
      DETECTED_GPU_NAME="$name"
      DETECTED_GPU_CC="$cc"
      DETECTED_GPU_MIB=$mem_int
      DETECTED_ARCH="$mapped"
    fi
  done <<< "$gpus"

  detected_tier="24g"
  if (( DETECTED_GPU_MIB >= HIGH_VRAM_MIB )); then
    detected_tier="32g"
  fi

  # Determine CUDA_ARCH and VRAM_TIER: explicit env -> saved profile on update -> interactive choice -> auto.
  requested_arch="${QWENGINE_CUDA_ARCH:-}"
  saved_arch=""
  saved_tier=""
  if [[ "$MODE" == update && -r "$PROFILE" ]]; then
    saved_arch="$(set +eu; source "$PROFILE" >/dev/null 2>&1; printf '%s' "${profile_cuda_arch:-}")" || saved_arch=""
    saved_tier="$(set +eu; source "$PROFILE" >/dev/null 2>&1; printf '%s' "${profile_vram_tier:-}")" || saved_tier=""
  fi

  if [[ -n "$requested_arch" && "$requested_arch" != auto ]]; then
    validate_cuda_arch_list "$requested_arch" \
      || fail "Invalid QWENGINE_CUDA_ARCH='$requested_arch' (expected auto, 86, 89, 120a, 90a, 80, or a semicolon-separated list like '86;89;120a')."
    CUDA_ARCH="$requested_arch"
    case "$CUDA_ARCH" in
      120a|120|100a|100|90a|90|80) VRAM_TIER="32g" ;;
      86|89)
        if [[ "$DETECTED_ARCH" == "$CUDA_ARCH" && "$detected_tier" == 32g ]]; then
          VRAM_TIER="32g"
        else
          VRAM_TIER="24g"
        fi
        ;;
      *) VRAM_TIER="$detected_tier" ;;
    esac
  elif [[ "$MODE" == update && -n "$saved_arch" ]] && validate_cuda_arch_list "$saved_arch"; then
    CUDA_ARCH="$saved_arch"
    VRAM_TIER="${saved_tier:-$detected_tier}"
  elif [[ "$MODE" == full && -t 0 && "$requested_arch" != auto ]]; then
    default_arch="${DETECTED_ARCH:-120a}"
    default_tier="$detected_tier"
    [[ -n "$DETECTED_ARCH" ]] || default_tier="32g"
    printf '\nSelected GPU: %s (compute %s, %d MiB VRAM)\n' \
      "${DETECTED_GPU_NAME:-unknown}" "${DETECTED_GPU_CC:-?}" "$DETECTED_GPU_MIB"
    printf 'Choose GPU build target [Enter = 1]:\n'
    if [[ -n "$DETECTED_ARCH" ]]; then
      if [[ "$default_tier" == 32g ]]; then
        printf '  1) Auto-detected: %s (Recommended; >= 32 GB profile: 256K ctx, chunk 4096, k8v8)\n' "$(arch_label "$default_arch")"
      else
        printf '  1) Auto-detected: %s (Recommended; 24 GB profile: 64K ctx, chunk 2048, k8v8)\n' "$(arch_label "$default_arch")"
      fi
    else
      printf '  1) Default: %s\n' "$(arch_label "$default_arch")"
    fi
    printf '  2) Blackwell sm_120a — RTX 5090 / RTX PRO 6000 (>= 32 GB profile: 256K ctx, chunk 4096, k8v8)\n'
    printf '  3) Ada sm_89 — RTX 4090 (24 GB profile: 64K ctx, chunk 2048, k8v8)\n'
    printf '  4) Ampere sm_86 — RTX 3090 / 3090 Ti / RTX A6000 (24 GB profile: 64K ctx, chunk 2048, k8v8)\n'
    printf '  5) Portable multi-GPU fatbin (sm_86 + sm_89 + sm_120a; uses %s profile)\n' "$detected_tier"
    while true; do
      read -r -p 'Choice [1]: ' arch_choice || arch_choice="1"
      case "${arch_choice:-1}" in
        1)
          CUDA_ARCH="$default_arch"
          VRAM_TIER="$default_tier"
          break
          ;;
        2)
          CUDA_ARCH="120a"
          VRAM_TIER="32g"
          break
          ;;
        3)
          CUDA_ARCH="89"
          VRAM_TIER="$([[ "$DETECTED_ARCH" == 89 && "$detected_tier" == 32g ]] && echo 32g || echo 24g)"
          break
          ;;
        4)
          CUDA_ARCH="86"
          VRAM_TIER="$([[ "$DETECTED_ARCH" == 86 && "$detected_tier" == 32g ]] && echo 32g || echo 24g)"
          break
          ;;
        5)
          CUDA_ARCH="86;89;120a"
          VRAM_TIER="$detected_tier"
          break
          ;;
        *)
          echo 'Please choose 1, 2, 3, 4, or 5.'
          ;;
      esac
    done
  else
    if [[ -n "$DETECTED_ARCH" ]]; then
      CUDA_ARCH="$DETECTED_ARCH"
      VRAM_TIER="$detected_tier"
    else
      CUDA_ARCH="120a"
      VRAM_TIER="32g"
    fi
  fi

  if [[ -n "${QWENGINE_VRAM_TIER:-}" && "${QWENGINE_VRAM_TIER}" != auto ]]; then
    case "$QWENGINE_VRAM_TIER" in
      24g|32g) VRAM_TIER="$QWENGINE_VRAM_TIER" ;;
      *) fail "Invalid QWENGINE_VRAM_TIER='$QWENGINE_VRAM_TIER' (expected auto, 24g, or 32g)." ;;
    esac
  fi

  if [[ -z "$DETECTED_ARCH" || "$DETECTED_GPU_MIB" -lt "$MIN_GPU_MIB" ]]; then
    warn_msg="$(printf 'Detected GPU %s (compute %s, %d MiB VRAM) is below the recommended minimum (Ampere sm_80/86, Ada sm_89, Hopper sm_90, or Blackwell sm_100/120a with >= 24 GB VRAM; weights + runtime need ~21.7 GiB on 24 GB cards).' \
      "${DETECTED_GPU_NAME:-unknown}" "${DETECTED_GPU_CC:-?}" "$DETECTED_GPU_MIB")"
    if [[ "$MODE" == detect ]]; then
      printf 'Warning: %s\n' "$warn_msg" >&2
    elif [[ -z "$requested_arch" ]]; then
      confirm "$warn_msg"
    else
      printf 'Note: %s (continuing because QWENGINE_CUDA_ARCH=%s was explicitly set).\n' "$warn_msg" "$CUDA_ARCH" >&2
    fi
  fi

  if [[ "$VRAM_TIER" == 24g ]]; then
    PROFILE_CTX=65536
    PROFILE_PREFILL_CHUNK=2048
    PROFILE_DESC="24 GB profile (ctx 65536, chunk 2048, kv k8v8; ~21.7 GiB peak VRAM; use --ctx 131072 --kv k8v4 for 128K)"
  else
    PROFILE_CTX=262144
    PROFILE_PREFILL_CHUNK=4096
    PROFILE_DESC=">= 32 GB profile (ctx 262144, chunk 4096, kv k8v8)"
  fi
  printf 'Build target: %s | %s\n' "$(arch_label "$CUDA_ARCH")" "$PROFILE_DESC"
  if [[ "$MODE" == detect ]]; then
    printf 'CUDA_ARCH=%s\nVRAM_TIER=%s\nPROFILE_CTX=%s\nPROFILE_PREFILL_CHUNK=%s\n' \
      "$CUDA_ARCH" "$VRAM_TIER" "$PROFILE_CTX" "$PROFILE_PREFILL_CHUNK"
    exit 0
  fi
fi

# QWENGINE_MODEL_DIR and QWENGINE_DFLASH_DIR: environment, then ~/.config/qwengine/env, then defaults.
env_model_dir="${QWENGINE_MODEL_DIR:-}"
env_dflash_dir="${QWENGINE_DFLASH_DIR:-}"
config_model_dir=""
config_dflash_dir=""
if [[ -r "$CONFIG" ]]; then
  # shellcheck source=/dev/null
  config_model_dir="$(unset QWENGINE_MODEL_DIR; set +eu; source "$CONFIG" >/dev/null 2>&1; printf '%s' "${QWENGINE_MODEL_DIR:-}")" || config_model_dir=""
  # shellcheck source=/dev/null
  config_dflash_dir="$(unset QWENGINE_DFLASH_DIR; set +eu; source "$CONFIG" >/dev/null 2>&1; printf '%s' "${QWENGINE_DFLASH_DIR:-}")" || config_dflash_dir=""
fi
model_setting="${env_model_dir:-$config_model_dir}"
dflash_setting="${env_dflash_dir:-$config_dflash_dir}"

# ---- uv and the installer's Python environment -----------------------------------------------------

if [[ -x "$ROOT/.tools/bin/uv" ]]; then
  UV="$ROOT/.tools/bin/uv"
elif command -v uv >/dev/null; then
  UV="$(command -v uv)"
else
  echo "Installing uv from https://astral.sh/uv/install.sh into .tools/bin (no shell profile changes)."
  installer="$(mktemp)"
  if ! curl --fail --show-error --location --proto '=https' --tlsv1.2 https://astral.sh/uv/install.sh --output "$installer"; then
    rm -f -- "$installer"
    fail 'Could not download the uv installer. Check your connection and rerun.'
  fi
  status=0
  UV_UNMANAGED_INSTALL="$ROOT/.tools/bin" sh "$installer" || status=$?
  rm -f -- "$installer"
  [[ $status == 0 && -x "$ROOT/.tools/bin/uv" ]] || fail 'Installing uv failed; see the error above.'
  UV="$ROOT/.tools/bin/uv"
fi

[[ ! -L "$TOOLS" ]] || fail "Refusing to modify a symlinked installation directory: $TOOLS. Use a repository-local installation."
if [[ ! -x "$TOOLS/bin/python" ]]; then
  [[ ! -e "$TOOLS" ]] || fail 'An incomplete .tools/venv already exists. Move it aside before installing; no files were removed.'
  "$UV" venv --quiet --python 3.12 "$TOOLS"
fi
PYTHON="$TOOLS/bin/python"

mapfile -t pin < <("$PYTHON" - "$ROOT/runtime-manifest.json" <<'PY'
import json
import re
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    manifest = json.load(stream)
model, serving, runtime = manifest["model"], manifest["serving"], manifest["runtime"]
if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
    sys.exit("The model revision must be a full commit in runtime-manifest.json")
if not re.fullmatch(r"[A-Za-z0-9_.-]+", model["directory"]):
    sys.exit("Invalid model directory in runtime-manifest.json")
for spec in runtime["cuda_packages"] + runtime["build_tools"]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+", spec):
        sys.exit(f"Invalid pin in runtime-manifest.json: {spec}")
size_gb = sum(meta["size"] for meta in model["files"].values()) / 1e9
for value in (
    model["revision"],
    model["directory"],
    f"{size_gb:.1f}",
    serving["host"],
    serving["port"],
    serving["model_id"],
    runtime["cuda"],
    " ".join(runtime["cuda_packages"]),
    " ".join(runtime["build_tools"]),
    model.get("version", ""),
    model.get("release_notes", ""),
):
    print(value)
PY
)
[[ ${#pin[@]} == 11 ]] || fail 'Cannot read runtime-manifest.json.'
REVISION="${pin[0]}"
MODEL_DIR="${model_setting:-models/${pin[1]}}"
[[ "$MODEL_DIR" == /* ]] || MODEL_DIR="$ROOT/$MODEL_DIR"
CUDA_VERSION="${pin[6]}"
read -r -a CUDA_PACKAGES <<< "${pin[7]}"
read -r -a BUILD_TOOLS <<< "${pin[8]}"
MODEL_VERSION="${pin[9]}"
MODEL_NOTES="${pin[10]}"
HASH_CACHE="$ROOT/.tools/model-hashes.json"

model_missing_bytes() {
  "$PYTHON" - "$ROOT/runtime-manifest.json" "$MODEL_DIR" <<'PY'
import json
import os
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    files = json.load(stream)["model"]["files"]
missing = 0
for name, meta in files.items():
    try:
        size = os.path.getsize(os.path.join(sys.argv[2], name))
    except OSError:
        size = 0
    if size != meta["size"]:
        missing += meta["size"] - size if size < meta["size"] else meta["size"]
print(missing)
PY
}

# Check whether an existing complete MODEL_DIR matches the pinned manifest hashes.
# Uses a (size, mtime_ns) -> sha256 cache under build-install/ so repeat updates are instant.
# When a previous manifest JSON is passed via stdin and has a different revision, only files
# whose manifest pin changed are hashed first (e.g. ~14.8 GB instead of all 46.1 GB).
inspect_model_upgrade() {
  "$PYTHON" - "$ROOT/runtime-manifest.json" "$MODEL_DIR" "$HASH_CACHE" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys

manifest_path, model_dir, cache_path = sys.argv[1:4]
with open(manifest_path, encoding="utf-8") as stream:
    model = json.load(stream)["model"]
files = model["files"]

prev_raw = sys.stdin.read().strip()
prev_files = None
if prev_raw:
    try:
        prev_model = json.loads(prev_raw)["model"]
        if prev_model.get("revision") != model["revision"]:
            prev_files = prev_model.get("files", {})
    except Exception:
        prev_files = None

real_dir = os.path.realpath(model_dir)
cache_all = {}
try:
    with open(cache_path, encoding="utf-8") as stream:
        loaded = json.load(stream)
        if isinstance(loaded, dict):
            cache_all = loaded
except Exception:
    pass
dir_cache = cache_all.get(real_dir, {})
if not isinstance(dir_cache, dict):
    dir_cache = {}

# Decide which files to inspect: changed pins when upgrading across manifest revisions, else all.
if prev_files is not None:
    targets = [name for name, pin in files.items() if prev_files.get(name) != pin]
    if not targets:
        targets = list(files)
else:
    targets = list(files)

stats = {}
to_hash = []
for name in targets:
    path = os.path.join(model_dir, name)
    st = os.stat(path)
    stats[name] = (st.st_size, st.st_mtime_ns)
    entry = dir_cache.get(name)
    if (
        isinstance(entry, dict)
        and entry.get("size") == st.st_size
        and entry.get("mtime_ns") == st.st_mtime_ns
        and isinstance(entry.get("sha256"), str)
    ):
        continue
    to_hash.append(name)

if to_hash:
    total_gb = sum(files[n]["size"] for n in to_hash) / 1e9
    print(
        f"Checking {len(to_hash)} existing model file{'s' if len(to_hash) != 1 else ''} "
        f"({total_gb:.1f} GB) against revision {model['revision'][:12]}...",
        file=sys.stderr,
        flush=True,
    )

    def digest_one(name):
        with open(os.path.join(model_dir, name), "rb") as stream:
            return name, hashlib.file_digest(stream, "sha256").hexdigest()

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for name, digest in pool.map(digest_one, to_hash):
            size, mtime_ns = stats[name]
            dir_cache[name] = {"size": size, "mtime_ns": mtime_ns, "sha256": digest}

    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache_all[real_dir] = dir_cache
        tmp = f"{cache_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(cache_all, stream, indent=2)
        os.replace(tmp, cache_path)
    except OSError:
        pass

changed = []
for name in targets:
    if dir_cache.get(name, {}).get("sha256") != files[name]["sha256"]:
        changed.append(name)

changed_bytes = sum(files[name]["size"] for name in changed)
kept_bytes = sum(pin["size"] for name, pin in files.items() if name not in changed)
print(len(changed))
print(len(files))
print(changed_bytes)
print(kept_bytes)
PY
}

record_verified_model_hashes() {
  "$PYTHON" - "$ROOT/runtime-manifest.json" "$MODEL_DIR" "$HASH_CACHE" <<'PY'
import json
import os
import sys

manifest_path, model_dir, cache_path = sys.argv[1:4]
with open(manifest_path, encoding="utf-8") as stream:
    files = json.load(stream)["model"]["files"]
real_dir = os.path.realpath(model_dir)
cache_all = {}
try:
    with open(cache_path, encoding="utf-8") as stream:
        loaded = json.load(stream)
        if isinstance(loaded, dict):
            cache_all = loaded
except Exception:
    pass
dir_cache = {}
for name, pin in files.items():
    st = os.stat(os.path.join(model_dir, name))
    if st.st_size != pin["size"]:
        sys.exit(0)
    dir_cache[name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": pin["sha256"]}
try:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cache_all[real_dir] = dir_cache
    tmp = f"{cache_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(cache_all, stream, indent=2)
    os.replace(tmp, cache_path)
except OSError:
    pass
PY
}

dflash_missing_bytes() {
  "$PYTHON" - "$ROOT/runtime-manifest.json" "$MODEL_DIR" <<'PY'
import json
import os
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    df = json.load(stream).get("dflash2")
if not df:
    print(0)
    sys.exit(0)
base = os.path.join(sys.argv[2], df["subdirectory"])
missing = 0
for name, meta in df["files"].items():
    try:
        size = os.path.getsize(os.path.join(base, name))
    except OSError:
        size = 0
    if size != meta["size"]:
        missing += meta["size"] - size if size < meta["size"] else meta["size"]
print(missing)
PY
}

missing_bytes="$(model_missing_bytes)"
dflash_download=1
if [[ "${QWENGINE_NO_DFLASH:-0}" == 1 || "$dflash_setting" == none || "$dflash_setting" == off ]]; then
  dflash_download=0
elif [[ -n "$dflash_setting" ]]; then
  ext_dflash="$dflash_setting"
  [[ "$ext_dflash" == /* ]] || ext_dflash="$ROOT/$ext_dflash"
  if [[ -f "$ext_dflash/config.json" && -f "$ext_dflash/model.safetensors" ]]; then
    dflash_download=0
  fi
fi
dflash_missing=0
if [[ "$dflash_download" == 1 ]]; then
  dflash_missing="$(dflash_missing_bytes)"
  if [[ "$MODE" != download && "$dflash_missing" == 0 ]]; then
    dflash_download=0
  fi
fi
download=1
upgrade_bytes="$missing_bytes"
model_upgrade_offered=0
model_upgrade_declined=0
model_upgrade_files=0
model_total_files=0
model_kept_bytes=0
if [[ "$MODE" != download && "$missing_bytes" == 0 ]]; then
  if [[ "$MODE" == update ]]; then
    prev_manifest=""
    if [[ -n "$UPDATE_FROM" ]]; then
      prev_manifest="$(git -C "$ROOT" show "$UPDATE_FROM:runtime-manifest.json" 2>/dev/null)" || prev_manifest=""
    fi
    mapfile -t upgrade_info < <(printf '%s' "$prev_manifest" | inspect_model_upgrade)
    [[ ${#upgrade_info[@]} == 4 ]] || fail 'Cannot inspect existing model files.'
    model_upgrade_files="${upgrade_info[0]:-0}"
    model_total_files="${upgrade_info[1]:-0}"
    upgrade_bytes="${upgrade_info[2]:-0}"
    model_kept_bytes="${upgrade_info[3]:-0}"
    if (( model_upgrade_files == 0 )); then
      download=0
    else
      model_upgrade_offered=1
      upgrade_gb="$("$PYTHON" -c "import sys; print(f'{int(sys.argv[1]) / 1e9:.1f}')" "$upgrade_bytes")"
      kept_gb="$("$PYTHON" -c "import sys; print(f'{int(sys.argv[1]) / 1e9:.1f}')" "$model_kept_bytes")"
      printf '\nA newer abliterated model version is available%s (revision %s):\n' \
        "${MODEL_VERSION:+ ($MODEL_VERSION)}" "${REVISION:0:12}"
      if [[ -n "$MODEL_NOTES" ]]; then
        printf '  %s\n' "$MODEL_NOTES"
      fi
      printf '  Folder: %s\n' "$MODEL_DIR"
      printf '  Delta download: %d of %d files (%s GB); %s GB of unchanged shards are kept.\n' \
        "$model_upgrade_files" "$model_total_files" "$upgrade_gb" "$kept_gb"
      printf '  Your current replaced shard(s) will be moved to %s.previous-<time>/ (not deleted).\n' "$MODEL_DIR"
      upgrade_choice="${QWENGINE_UPGRADE_MODEL:-}"
      if [[ -n "$upgrade_choice" ]]; then
        case "$upgrade_choice" in
          1|y|Y|yes|YES|true|TRUE)
            echo 'QWENGINE_UPGRADE_MODEL is enabled: upgrading the model.'
            download=1
            ;;
          0|n|N|no|NO|false|FALSE)
            echo 'QWENGINE_UPGRADE_MODEL=0: keeping your existing local model.'
            download=0
            model_upgrade_declined=1
            ;;
          *)
            fail "Invalid QWENGINE_UPGRADE_MODEL value: $upgrade_choice (expected 1 or 0)."
            ;;
        esac
      elif [[ -t 0 ]]; then
        while true; do
          read -r -p 'Upgrade to the newer, lower-KLD abliterated model now? [Y/n] ' answer || answer="n"
          case "$answer" in
            ""|y|Y|yes|YES)
              download=1
              break
              ;;
            n|N|no|NO)
              download=0
              model_upgrade_declined=1
              break
              ;;
            *)
              echo 'Please answer y or n.'
              ;;
          esac
        done
      else
        echo 'Non-interactive shell: keeping your existing local model (set QWENGINE_UPGRADE_MODEL=1 or run bash setup.sh option 2 to upgrade).'
        download=0
        model_upgrade_declined=1
      fi
    fi
  elif [[ -n "$model_setting" ]]; then
    download=0
  fi
fi

# ---- free space --------------------------------------------------------------------------------------

declare -A need_kib=() where=()
add_need() {
  local parent device
  parent="$(existing_parent "$1")"
  device="$(stat -c %d -- "$parent")"
  need_kib[$device]=$(( ${need_kib[$device]:-0} + $2 ))
  where[$device]="$parent"
}
if [[ "$MODE" != download ]]; then
  [[ -f "$CUDA_HOME/lib/libcublasLt.so.13" && -x "$TOOLS/bin/cmake" ]] || add_need "$ROOT" $(( 3 * 1048576 ))
  [[ -x "$SERVER" ]] || add_need "$ROOT" 1048576
fi
if [[ "$download" == 1 && "$upgrade_bytes" != 0 ]]; then
  add_need "$MODEL_DIR" $(( upgrade_bytes / 1024 + 1048576 ))
fi
if [[ "$dflash_download" == 1 && "$dflash_missing" != 0 ]]; then
  add_need "$MODEL_DIR" $(( dflash_missing / 1024 + 262144 ))
fi
for device in "${!need_kib[@]}"; do
  free_kib="$(df -Pk -- "${where[$device]}" | awk 'NR == 2 {print $4}')"
  if (( free_kib < need_kib[$device] )); then
    confirm "$(printf '%s has %d GiB free; this step needs about %d GiB there.' \
      "${where[$device]}" $(( free_kib / 1048576 )) $(( (need_kib[$device] + 1048575) / 1048576 )))"
  fi
done

# ---- software ----------------------------------------------------------------------------------------

if [[ "$MODE" == download ]]; then
  if ! "$PYTHON" -c 'import huggingface_hub' 2>/dev/null; then
    "$UV" pip install --python "$PYTHON" 'huggingface_hub[hf_xet]'
  fi
else
  printf '\nInstalling the build tools (%s) and huggingface_hub into .tools/venv/...\n' "${BUILD_TOOLS[*]}"
  "$UV" pip install --python "$PYTHON" 'huggingface_hub[hf_xet]' "${BUILD_TOOLS[@]}"

  printf '\nInstalling the CUDA %s toolkit and cuBLAS into .cuda-toolkit/ (about 2 GB on first install)...\n' "$CUDA_VERSION"
  [[ ! -L "$ROOT/.cuda-toolkit" ]] || fail 'Refusing to modify a symlinked .cuda-toolkit directory.'
  "$UV" pip install --python "$PYTHON" --target "$ROOT/.cuda-toolkit" --no-deps "${CUDA_PACKAGES[@]}"

  ensure_link() {
    local target="$1" link="$2"
    if [[ -e "$link" || -L "$link" ]]; then
      [[ "$link" -ef "$(dirname -- "$link")/$target" ]] || fail "Unexpected CUDA layout at $link. Move it aside and rerun; it was not overwritten."
    else
      ln -s "$target" "$link"
    fi
  }
  ensure_link lib "$CUDA_HOME/lib64"
  ensure_link libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
  ensure_link libcublas.so.13 "$CUDA_HOME/lib/libcublas.so"
  ensure_link libcublasLt.so.13 "$CUDA_HOME/lib/libcublasLt.so"
  for file in bin/nvcc include/cuda_runtime.h include/cuda_fp8.h include/cublasLt.h include/nvtx3/nvToolsExt.h \
    include/crt/host_config.h include/cccl/cuda/std/version nvvm/libdevice/libdevice.10.bc lib/libcudart.so.13 \
    lib/libcublas.so.13 lib/libcublasLt.so.13; do
    [[ -f "$CUDA_HOME/$file" ]] || fail "Incomplete CUDA toolkit: $file is missing. Rerun the installation."
  done
  [[ "$("$CUDA_HOME/bin/nvcc" --version)" == *"V$CUDA_VERSION"* ]] || fail "The private nvcc is not CUDA $CUDA_VERSION."

  probe_arch="${CUDA_ARCH##*;}"
  probe_arch="${probe_arch%-real}"
  probe_arch="${probe_arch%-virtual}"
  probe="$(mktemp -d)"
  printf '#include <concepts>\n#include <span>\n__global__ void k() {}\nint main() { k<<<1, 1>>>(); return 0; }\n' > "$probe/probe.cu"
  if [[ -n "${CUDAHOSTCXX:-}" ]]; then
    candidates=("$CUDAHOSTCXX")
  elif [[ -n "${CXX:-}" ]]; then
    candidates=("$CXX")
  else
    candidates=(c++ g++ g++-16 g++-15 g++-14 g++-13 g++-12)
  fi
  NVCC_HOST=""
  for candidate in "${candidates[@]}"; do
    path="$(command -v "$candidate")" || continue
    if "$CUDA_HOME/bin/nvcc" -ccbin "$path" -std=c++20 "-gencode=arch=compute_${probe_arch},code=sm_${probe_arch}" \
      -c "$probe/probe.cu" -o "$probe/probe.o" >/dev/null 2>&1; then
      NVCC_HOST="$path"
      break
    fi
  done
  rm -rf -- "$probe"
  if [[ -z "$NVCC_HOST" ]]; then
    [[ -z "${CUDAHOSTCXX:-}" ]] || fail "CUDA $CUDA_VERSION cannot compile C++20 with CUDAHOSTCXX=$CUDAHOSTCXX."
    [[ -z "${CXX:-}" ]] || fail "CUDA $CUDA_VERSION cannot compile C++20 with CXX=$CXX. Set CUDAHOSTCXX to a GCC up to 16, or unset CXX, then rerun."
    fail "No C++20 host compiler that CUDA $CUDA_VERSION accepts (GCC up to 16). Install one (for example g++-14 on Debian/Ubuntu) or set CUDAHOSTCXX, then rerun."
  fi
  CXX_PATH="$(command -v "${CXX:-$NVCC_HOST}")"
  printf 'CUDA host compiler: %s\n' "$NVCC_HOST"

  available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
  jobs=$(( available_kib / (2 * 1048576) ))
  (( jobs <= $(nproc) )) || jobs=$(nproc)
  (( jobs >= 1 )) || jobs=1

  [[ ! -L "$BUILD" ]] || fail "Refusing to modify a symlinked build directory: $BUILD."
  printf '\nBuilding qwengine for CUDA arch %s (%d parallel jobs) into build-install/; the first build takes a few minutes...\n' "$CUDA_ARCH" "$jobs"
  if ! (cd "$ROOT" && "$TOOLS/bin/cmake" --preset install --log-level=WARNING \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_MAKE_PROGRAM="$TOOLS/bin/ninja" -DCMAKE_C_COMPILER="$CC_PATH" -DCMAKE_CXX_COMPILER="$CXX_PATH" \
    -DCMAKE_CUDA_HOST_COMPILER="$NVCC_HOST" >/dev/null); then
    fail 'Configuring the C++ build failed; see the error above. If build-install was configured in another folder or with other compilers, move it aside and rerun; it was not deleted.'
  fi
  (cd "$ROOT" && "$TOOLS/bin/cmake" --build --preset install --parallel "$jobs") \
    || fail 'Building qwengine failed; see the error above. Rerun to retry; finished parts are kept.'
  "$SERVER" --help >/dev/null || fail "The built server does not run ($SERVER); see the error above."

  # scripts/qwengine reads the serving profile from here, so serving needs no JSON parser.
  "$PYTHON" - "$ROOT/runtime-manifest.json" "$CUDA_ARCH" "$VRAM_TIER" "$PROFILE_CTX" "$PROFILE_PREFILL_CHUNK" > "$PROFILE.tmp" <<'PY'
import json
import shlex
import sys

manifest_path, cuda_arch, vram_tier, ctx_override, chunk_override = sys.argv[1:6]
with open(manifest_path, encoding="utf-8") as stream:
    manifest = json.load(stream)
serving, model = manifest["serving"], manifest["model"]
ctx = int(ctx_override) if vram_tier == "24g" else int(serving["ctx"])
prefill_chunk = int(chunk_override) if vram_tier == "24g" else int(serving["prefill_chunk"])
flags = [
    "--kv", str(serving["kv"]),
    "--spec", str(serving["spec"]),
    "--default-max-tokens", str(serving["default_max_tokens"]),
    "--model-id", str(serving["model_id"]),
]
required = list(model["files"].keys())
print("# Written by scripts/install.sh from runtime-manifest.json; sourced by scripts/qwengine.")
for name, value in (
    ("host", serving["host"]),
    ("port", serving["port"]),
    ("ctx", ctx),
    ("prefill_chunk", prefill_chunk),
    ("model_id", serving["model_id"]),
    ("directory", model["directory"]),
    ("cuda_arch", cuda_arch),
    ("vram_tier", vram_tier),
):
    print(f"profile_{name}={shlex.quote(str(value))}")
print("profile_flags=(" + " ".join(map(shlex.quote, flags)) + ")")
print("profile_required=(" + " ".join(map(shlex.quote, required)) + ")")
PY
  mv -f -- "$PROFILE.tmp" "$PROFILE"
  echo 'qwengine is built.'

  # Enable P0 GPU clocks for qwengine processes on NVIDIA driver >= 595.
  NV_PROFILE="$HOME/.nv/nvidia-application-profiles-rc.d/50-qwengine"
  if [[ "${QWENGINE_GPU_PROFILE:-1}" == 0 ]]; then
    rm -f -- "$NV_PROFILE"
  elif (( driver_major >= 595 )); then
    mkdir -p -- "$(dirname -- "$NV_PROFILE")"
    cp -f -- "$ROOT/tools/50-qwengine" "$NV_PROFILE"
    printf 'GPU performance state P0 for qwengine: %s (QWENGINE_GPU_PROFILE=0 removes it).\n' "$NV_PROFILE"
  fi
fi

# ---- model -------------------------------------------------------------------------------------------

if [[ "$download" == 1 ]]; then
  if [[ "$model_upgrade_offered" == 1 ]]; then
    upgrade_gb="$("$PYTHON" -c "import sys; print(f'{int(sys.argv[1]) / 1e9:.1f}')" "$upgrade_bytes")"
    printf '\nUpgrading %d of %d model files (~%s GB) to revision %s in %s...\n' \
      "$model_upgrade_files" "$model_total_files" "$upgrade_gb" "${REVISION:0:12}" "$MODEL_DIR"
  else
    printf '\nDownloading and verifying the model at revision %s (about %s GB) into %s...\n' "${REVISION:0:12}" "${pin[2]}" "$MODEL_DIR"
  fi
  dl_args=(--model-dir "$MODEL_DIR")
  if [[ "$dflash_download" != 1 ]]; then
    dl_args+=(--skip-dflash)
  fi
  "$PYTHON" "$ROOT/scripts/download_model.py" "${dl_args[@]}" \
    || fail 'The model download did not finish. Run it again to resume (bash setup.sh, option 2).'
  record_verified_model_hashes
  dflash_download=0
elif [[ "$model_upgrade_declined" == 1 ]]; then
  printf '\nKept your existing model in %s.\n' "$MODEL_DIR"
  printf 'You can upgrade to the lower-KLD%s model later via qwengine update or bash setup.sh (option 2).\n' \
    "${MODEL_VERSION:+ $MODEL_VERSION}"
elif [[ "$MODE" == update ]]; then
  printf '\nThe model is up to date (revision %s) in %s.\n' "${REVISION:0:12}" "$MODEL_DIR"
else
  printf '\nUsing the complete existing download in %s (file sizes match revision %s).\n' "$MODEL_DIR" "${REVISION:0:12}"
  printf 'Check its hashes with: %q %q --model-dir %q --verify-only\n' "$PYTHON" "$ROOT/scripts/download_model.py" "$MODEL_DIR"
fi

if [[ "$dflash_download" == 1 ]]; then
  printf '\nDownloading DFlash2 speculative drafter (~0.8 GB) into %s/dflash2...\n' "$MODEL_DIR"
  "$PYTHON" "$ROOT/scripts/download_model.py" --model-dir "$MODEL_DIR" --dflash-only \
    || fail 'The DFlash2 drafter download did not finish. Run bash setup.sh (option 2) to retry.'
fi

if [[ -n "$env_model_dir" && "$env_model_dir" != "$config_model_dir" ]]; then
  if [[ -n "$config_model_dir" ]]; then
    printf 'Note: %s sets QWENGINE_MODEL_DIR=%s; the qwengine command serves from that folder unless QWENGINE_MODEL_DIR is set.\n' "$CONFIG" "$config_model_dir"
  elif [[ ! -e "$CONFIG" ]] || ! grep -q 'QWENGINE_MODEL_DIR' "$CONFIG"; then
    mkdir -p -- "$(dirname -- "$CONFIG")"
    printf 'QWENGINE_MODEL_DIR=%q\n' "$MODEL_DIR" >> "$CONFIG"
    printf 'Saved QWENGINE_MODEL_DIR=%s to %s for the qwengine command.\n' "$MODEL_DIR" "$CONFIG"
  fi
fi

if [[ "$MODE" == download ]]; then
  printf '\nThe model is ready. Choose 1 in bash setup.sh to install the engine if you have not yet.\n'
else
  printf '\nReady. Start the server with bash setup.sh, option 3 (foreground), or with qwengine start\n'
  printf '(background; option 5 installs the qwengine command). API: http://%s:%s/v1, model %s\n' "${pin[3]}" "${pin[4]}" "${pin[5]}"
fi
