cd /home1/ashokd/projects/GameBoyRL
export SANDBOX_SIF=/project2/jessetho_1732/ashokd/GameBoyRL/containers/sandbox_lint.sif
module load apptainer
bash containers/run_train_agent.sh --name train_agent_argon --harness strategist --model google/gemini-4-argon --max_cost 3000 --provider google > /project2/jessetho_1732/ashokd/GameBoyRL/env_server/runs/train_agent_argon/launch.log 2>&1
