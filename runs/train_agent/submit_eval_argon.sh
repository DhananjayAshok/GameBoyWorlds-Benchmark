TAG=${1:?usage: submit_eval_argon.sh <tag>, after prep_eval_argon.sh <tag>}
source ~/.bashrc > /dev/null 2>&1
cd /home1/ashokd/projects/GameBoyRL_main
if [ -z "${GEMINI_API_KEY:-}" ]; then echo "no GEMINI_API_KEY"; exit 1; fi
for g in brown prism; do
  sbatch --job-name=eval_${TAG}_$g runs/train_agent/eval_argon.sbatch pokemon_$g eval_${TAG}_$g
done
