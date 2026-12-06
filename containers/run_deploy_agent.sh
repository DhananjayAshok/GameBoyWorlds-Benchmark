#!/usr/bin/env bash
# Run prime-agent as a deployment agent on one held-out game: it develops a harness while that harness plays the
# game, in the cycle that containers/train_agent/deploy.py drives. The game is one continuous playthrough session:
# it is never reset, has no save states, and every stretch of play continues from where the last one stopped.
# The sandbox can reach this one game only, and sees the screen plus progress counts (no names from game memory).
#
#     bash containers/run_deploy_agent.sh --name <run> --game pokemon_brown --from_run <train run> \
#         --model google/gemini-3.6-flash --max_cost 1000 [--harness strategist] [--provider openrouter|google]
#
# A run is named once and kept in <runs_root>/<run> (default: $storage_dir/env_server/runs). A new name starts
# from the harness branch of --from_run (a containers/run_train_agent.sh run), or without it from the current
# main of harnesses/<harness>, on a branch of its own, deploy/<run>; an existing name continues where it stopped.
# The starting harness itself is never changed by a run.
#
# The run ends when the game is cleared, the spending cap is reached, --time_limit passes, 2 hours of play show
# no new map, story event or flag, or 3 rounds of fixes in a row are each followed by no such progress. To stop
# it: touch <run_dir>/work/STOP. The agent's rules are containers/train_agent/AGENTS_deploy.md and its step
# prompts containers/train_agent/prompts_deploy/. The full progress records, from game memory, are kept outside
# the sandbox in <run_dir>/progress.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/config.env
source containers/common.sh

NAME=""
GAME=""
HARNESS=strategist
RUNS_ROOT="$storage_dir/env_server/runs"
MODEL=""
MAX_COST=1000
TIME_LIMIT=""
PUSH_URL="${harness_remote:-}"
FROM_RUN=""
PROVIDER=openrouter
PYTHON=setup/.venv/bin/python

usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) NAME="$2"; shift 2 ;;
        --game) GAME="$2"; shift 2 ;;
        --harness) HARNESS="$2"; shift 2 ;;
        --runs_root) RUNS_ROOT="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --max_cost) MAX_COST="$2"; shift 2 ;;
        --time_limit) TIME_LIMIT="$2"; shift 2 ;;
        --push_url) PUSH_URL="$2"; shift 2 ;;
        --no_push) PUSH_URL=""; shift ;;
        --from_run) FROM_RUN="$2"; shift 2 ;;
        --provider) PROVIDER="$2"; shift 2 ;;
        *) usage ;;
    esac
done
[[ -n "$NAME" ]] || die "--name is required"
[[ "$NAME" =~ ^[A-Za-z0-9_]+$ ]] || die "--name is letters, digits and underscores"
[[ -n "$GAME" ]] || die "--game is required"
[[ -n "$MODEL" ]] || die "--model is required"
HARNESS_REPO="harnesses/$HARNESS"
RUN_DIR="$RUNS_ROOT/$NAME"
[[ -n "$FROM_RUN" || -d "$RUN_DIR/work/harness/.git" || -d "$HARNESS_REPO/.git" ]] \
    || die "no harness $HARNESS at $HARNESS_REPO; make it with containers/harness_repo.sh sync $HARNESS, or give --from_run"
mkdir -p "$RUN_DIR"
if [[ -n "$FROM_RUN" && ! -d "$RUN_DIR/work/harness/.git" ]]; then
    SOURCE="$RUNS_ROOT/$FROM_RUN/work/harness"
    [[ -d "$SOURCE/.git" ]] || die "no harness of an earlier run at $SOURCE"
    [[ -z "$(git -C "$SOURCE" status --porcelain)" ]] || die "$SOURCE has uncommitted changes; commit them first"
    mkdir -p "$RUN_DIR/work"
    git clone -q --no-tags "$SOURCE" "$RUN_DIR/work/harness"
    git -C "$RUN_DIR/work/harness" remote remove origin
    git -C "$RUN_DIR/work/harness" branch -q -m "deploy/$NAME"
    git -C "$RUN_DIR/work/harness" config user.name "deploy agent"
    git -C "$RUN_DIR/work/harness" config user.email "agent@deploy-sandbox"
    echo "run $NAME: harness copied from run $FROM_RUN at $(git -C "$RUN_DIR/work/harness" rev-parse --short HEAD)"
fi

"$PYTHON" - "$RUN_DIR" "$NAME" "$HARNESS" "$HARNESS_REPO" "$MODEL" "$MAX_COST" "$PUSH_URL" "$GAME" "$FROM_RUN" <<'PY'
import datetime, json, os, subprocess, sys
run_dir, name, harness, repo, model, max_cost, push_url, game, from_run = sys.argv[1:]
path = os.path.join(run_dir, "run.json")
worktree = os.path.join(run_dir, "work", "harness")
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def git(*args, cwd):
    return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, check=True).stdout.strip()

if os.path.exists(path):
    record = json.load(open(path))
    if record.get("kind") != "deploy":
        sys.exit(f"error: run {name} is not a deployment run")
    if record["harness"] != harness or record["game"] != game:
        sys.exit(f"error: run {name} started as harness {record['harness']!r} on {record['game']!r}, "
                 f"not {harness!r} on {game!r}")
else:
    if os.path.exists(os.path.join(run_dir, "checkpoint")) or os.path.exists(os.path.join(run_dir, "work", "cycle")):
        sys.exit(f"error: {run_dir} already holds another kind of run")
    base = git("rev-parse", "HEAD", cwd=worktree) if os.path.isdir(os.path.join(worktree, ".git")) \
        else git("rev-parse", "main", cwd=repo)
    record = {"kind": "deploy", "name": name, "game": game, "harness": harness, "from_run": from_run or None,
              "base_commit": base, "branch": f"deploy/{name}", "created": now, "launches": []}
record["launches"].append({"t": now, "model": model, "max_cost": float(max_cost), "push_url": push_url or None})
with open(path + ".tmp", "w") as f:
    json.dump(record, f, indent=1)
os.replace(path + ".tmp", path)
print(f"run {name}: {game} on harness {harness} from {record['base_commit'][:7]}, launch {len(record['launches'])}")
PY

args=(--kind playthrough --task_id "gb.$GAME.playthrough" --run_dir "$RUN_DIR" --model "$MODEL"
      --max_cost "$MAX_COST" --harness_repo "$HARNESS_REPO" --provider "$PROVIDER" --deploy_agent)
[[ -z "$PUSH_URL" ]] || args+=(--push_url "$PUSH_URL" --push_prefix "runs/$NAME")
[[ -z "$TIME_LIMIT" ]] || args+=(--time_limit "$TIME_LIMIT")
exec bash containers/run_sandbox.sh "${args[@]}" -- /opt/harness/bin/python /opt/train/deploy.py
