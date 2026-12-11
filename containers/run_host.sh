set -euo pipefail
TAG="${1:?usage: VLM_KIND=claude_code|codex|antigravity run_host.sh <tag> <game> <harness git dir> <model> <seconds>}"
GAME="${2:?}"
HARNESS="${3:?}"
MODEL="${4:?}"
TIME_LIMIT="${5:?}"
RUNS=/project2/jessetho_1732/ashokd/GameBoyRL/env_server/runs
MAIN=/home1/ashokd/projects/GameBoyRL_main
PYTHON="$MAIN/setup/.venv/bin/python"
NAME="${TAG}_${GAME#pokemon_}"
R="$RUNS/$NAME"
DIR="$R/work/harness"
LOG_DIR="$R/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$R/obs/progress" "$R/work/record" "$R/work/storage" "$R/work/results"
exec 9> "$R/lock"
flock -n 9 || { echo "$R is in use by another run"; exit 1; }
if [[ ! -d "$DIR" ]]; then
    [[ -z "$(git -C "$HARNESS" status --porcelain)" ]] || { echo "$HARNESS has uncommitted changes"; exit 1; }
    mkdir -p "$DIR/agent_workspace"
    git -C "$HARNESS" archive HEAD | tar -x -C "$DIR"
    cp "$MAIN/agent_workspace/envclient.py" "$DIR/agent_workspace/"
    cp "$MAIN/utils/coding_agent.py" "$DIR/utils/"
    "$PYTHON" - "$DIR" "$MAIN" "$R" <<'PY'
import sys, yaml
harness, main, run = sys.argv[1:]
path = f"{harness}/utils/vlm.py"
source = open(path).read()
anchor = '        else:\n            raise ValueError(f"Invalid VLM kind'
assert source.count(anchor) == 1
for kind, name in (("claude_code", "ClaudeCodeModel"), ("codex", "CodexModel"), ("antigravity", "AntigravityModel")):
    source = source.replace(anchor, f'        elif self._vlm_kind == "{kind}":\n'
                                    f'            from utils.coding_agent import {name}\n\n'
                                    f'            self._vlm = {name}(model=self._model_name)\n' + anchor)
open(path, "w").write(source)
project = yaml.safe_load(open(f"{main}/configs/project_vars.yaml"))
project["results_dir"] = f"{run}/work/results"
yaml.safe_dump(project, open(f"{harness}/configs/project_vars.yaml", "w"))
yaml.safe_dump({"storage_dir": f"{run}/work/storage"}, open(f"{harness}/configs/private_vars.yaml", "w"))
PY
    git -C "$HARNESS" rev-parse HEAD > "$R/harness_commit.txt"
fi
umask 077
TOKEN_FILE="$R/server.token"
"$PYTHON" -c 'import secrets; print(secrets.token_urlsafe(24))' > "$TOKEN_FILE"
PORT="$("$PYTHON" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
SERVER_PID=""
cleanup() {
    [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null
    wait 2>/dev/null
}
trap cleanup EXIT
cd "$MAIN"
PYTHONPATH="$MAIN/GameBoyWorlds/src" "$PYTHON" run_env_server.py serve --kind playthrough --port "$PORT" \
    --token_file "$TOKEN_FILE" --obs_dir "$R/obs" --checkpoint_dir "$R/checkpoint" --checkpoint_every 500 \
    --progress_dir "$R/obs/progress" --stop_after_no_progress "${STOP_STEPS:-3000}" > "$LOG_DIR/server.log" 2>&1 &
SERVER_PID=$!
export ENV_SERVER_URL="http://127.0.0.1:$PORT"
opened=""
for _ in $(seq 120); do
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 30 "$LOG_DIR/server.log"; exit 1; }
    opened="$("$PYTHON" - "$ENV_SERVER_URL" "$TOKEN_FILE" "gb.$GAME.playthrough" 2>/dev/null <<'PY' || true
import json, sys
sys.path.insert(0, "agent_workspace")
from envclient import Server
url, token_file, task = sys.argv[1:]
out = Server(url, open(token_file).read().strip()).request("POST", "/sessions", {"task_id": task}, raw=True)
print(json.dumps({"session": out["session"], "token": out["token"]}))
PY
)"
    [[ -n "$opened" ]] && break
    sleep 1
done
[[ -n "$opened" ]] || { echo "could not open a session"; tail -n 30 "$LOG_DIR/server.log"; exit 1; }
export ENVCTL_SESSION="$("$PYTHON" -c 'import json, sys; print(json.load(sys.stdin)["session"])' <<< "$opened")"
export ENV_SERVER_TOKEN="$("$PYTHON" -c 'import json, sys; print(json.load(sys.stdin)["token"])' <<< "$opened")"
export ENVCTL_DEADLINE="$(( $(date +%s) + TIME_LIMIT ))"
export FRAME_GAMMA=0.6
export CLAUDE_CODE_MAX_PARALLEL="${CLAUDE_CODE_MAX_PARALLEL:-1}"
export CODING_AGENT_MAX_PARALLEL="${CODING_AGENT_MAX_PARALLEL:-1}"
export PYTHONDONTWRITEBYTECODE=1
export CODING_AGENT_CALL_LOG="$R/calls.jsonl"
cd "$DIR"
status=0
timeout --signal=TERM --kill-after=30 "$TIME_LIMIT" "$PYTHON" run_playthrough.py --remote --game "$GAME" \
    --name "$NAME" --model "$MODEL" --vlm_kind "${VLM_KIND:-claude_code}" --max_episodes 100000 --record_dir "$R/work/record" \
    >> "$R/launch.log" 2>&1 || status=$?
echo "exit $status" >> "$R/launch.log"
echo "logs: $LOG_DIR" >> "$R/launch.log"
exit "$status"
