set -euo pipefail
TAG="${1:?usage: test_playthrough.sh <tag> <game> <max_cost> <harness git dir>}"
GAME="${2:?usage: test_playthrough.sh <tag> <game> <max_cost> <harness git dir>}"
MAX_COST="${3:?usage: test_playthrough.sh <tag> <game> <max_cost> <harness git dir>}"
HARNESS="${4:?usage: test_playthrough.sh <tag> <game> <max_cost> <harness git dir>}"
RUNS=/project2/jessetho_1732/ashokd/GameBoyRL/env_server/runs
MAIN=/home1/ashokd/projects/GameBoyRL_main
MODEL=google/gemini-4-argon
NAME="${TAG}_${GAME#pokemon_}"
DIR="$RUNS/$NAME/work/harness"
cd "$MAIN"
if [[ ! -d "$DIR" ]]; then
    [[ -z "$(git -C "$HARNESS" status --porcelain)" ]] || { echo "$HARNESS has uncommitted changes"; exit 1; }
    mkdir -p "$DIR/agent_workspace"
    git -C "$HARNESS" archive HEAD | tar -x -C "$DIR"
    cp agent_workspace/envclient.py "$DIR/agent_workspace/"
    setup/.venv/bin/python - "$DIR/configs" <<'PY'
import sys, yaml
out = sys.argv[1]
project = yaml.safe_load(open("configs/project_vars.yaml"))
project["results_dir"] = "/work/results"
yaml.safe_dump(project, open(f"{out}/project_vars.yaml", "w"))
yaml.safe_dump({"storage_dir": "/work/storage"}, open(f"{out}/private_vars.yaml", "w"))
PY
    git -C "$HARNESS" rev-parse HEAD > "$RUNS/$NAME/harness_commit.txt"
fi
export SANDBOX_SIF=/project2/jessetho_1732/ashokd/GameBoyRL/containers/sandbox_lint.sif
export PYTHONPATH="$MAIN/GameBoyWorlds/src"
export TMPDIR=/scratch1/ashokd/tmp
module load apptainer
bash containers/run_sandbox.sh --kind playthrough --task_id "gb.$GAME.playthrough" --run_dir "$RUNS/$NAME" \
    --model "$MODEL" --max_cost "$MAX_COST" --provider google \
    --stop_after_no_progress "${STOP_STEPS:-3000}" --time_limit "${TIME_LIMIT:-10800}" -- \
    /opt/harness/bin/python /work/harness/run_playthrough.py --remote --game "$GAME" --name "$NAME" \
    --model "$MODEL" --vlm_kind gateway --max_episodes 100000 --record_dir /work/record \
    >> "$RUNS/$NAME/launch.log" 2>&1
