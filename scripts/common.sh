# Sourced by every script. Reads cluster.env and the chosen profile; defines the ssh helpers.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/cluster.env" ] || { echo "missing $ROOT/cluster.env (copy cluster.env.example and edit it)" >&2; exit 2; }
# shellcheck disable=SC1091
source "$ROOT/cluster.env"
NNODES=${#NODES[@]}
[ "$NNODES" -eq 4 ] || { echo "this recipe is tensor-parallel over exactly 4 nodes; cluster.env lists $NNODES" >&2; exit 2; }
PROFILE=${PROFILE:-$ROOT/profiles/recommended.env}
on() { local n=$1; shift; ssh "${SSH_OPTS[@]}" "$n" "$@"; }
