set -euo pipefail
TAG=${1:?usage: prep_eval_argon.sh <tag>}
H=/project2/jessetho_1732/ashokd/GameBoyRL/env_server/runs/train_agent_argon/work/harness
B=/project2/jessetho_1732/ashokd/GameBoyRL/env_server/runs
M=/home1/ashokd/projects/GameBoyRL_main
C=$(git -C $H rev-parse --short=7 HEAD)
for g in brown prism; do
  D=$B/eval_${TAG}_$g/work/harness
  [[ ! -e $B/eval_${TAG}_$g ]] || { echo "$B/eval_${TAG}_$g exists"; exit 1; }
  mkdir -p $D
  git -C $H archive $C | tar -x -C $D
  mkdir -p $D/agent_workspace
  cp $M/agent_workspace/envclient.py $D/agent_workspace/
  cd $M
  setup/.venv/bin/python - $D/configs <<'PY'
import sys, yaml
out = sys.argv[1]
project = yaml.safe_load(open("configs/project_vars.yaml"))
project["results_dir"] = "/work/results"
yaml.safe_dump(project, open(f"{out}/project_vars.yaml", "w"))
yaml.safe_dump({"storage_dir": "/work/storage"}, open(f"{out}/private_vars.yaml", "w"))
PY
  echo "$C" > $B/eval_${TAG}_$g/harness_commit.txt
  cat $B/eval_${TAG}_$g/harness_commit.txt
  ls $D
done
