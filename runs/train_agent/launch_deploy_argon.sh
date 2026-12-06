GAME="${1:?usage: launch_deploy_argon.sh <game> <max_cost> [<run name>]}"
MAX_COST="${2:?usage: launch_deploy_argon.sh <game> <max_cost> [<run name>]}"
NAME="${3:-deploy_argon_${GAME#pokemon_}}"
RUNS=/project2/jessetho_1732/ashokd/GameBoyRL/env_server/runs
cd /home1/ashokd/projects/GameBoyRL_main
export SANDBOX_SIF=/project2/jessetho_1732/ashokd/GameBoyRL/containers/sandbox_lint.sif
export PYTHONPATH=/home1/ashokd/projects/GameBoyRL_main/GameBoyWorlds/src
export TMPDIR=/scratch1/ashokd/tmp
module load apptainer
mkdir -p "$RUNS/$NAME"
bash containers/run_deploy_agent.sh --name "$NAME" --game "$GAME" --from_run train_agent_argon \
    --model google/gemini-4-argon --max_cost "$MAX_COST" --provider google --no_push \
    >> "$RUNS/$NAME/launch.log" 2>&1
