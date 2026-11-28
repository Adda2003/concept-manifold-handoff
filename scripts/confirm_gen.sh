#!/bin/bash
# confirm_gen.sh <name> <2b|llama|9b> <concept> <layers> <queue> <walltime> <maxmin> [extra]; writes + submits a PBS job
# (like the kill-test job generator but with the 9B option and out dir results/confirm/<m>/<concept>)
name=$1; m=$2; con=$3; layers=$4; q=$5; wt=$6; mm=$7; shift 7; extra="$*"
case $m in 2b) MD=gemma-2-2b;; llama) MD=llama-3.1-8b;; 9b) MD=gemma-2-9b;; esac
H=${P4_HOME:-$HOME/p4}
mkdir -p $H/logs/confirm $H/jobs/confirm
f=$H/jobs/confirm/$name.pbs
cat > $f <<PBS
#!/bin/bash
#PBS -N $name
#PBS -P <PBS_PROJECT>
#PBS -q $q
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -l walltime=$wt
#PBS -j oe
#PBS -o $H/logs/confirm/$name.log
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source $H/env.sh
cd $H
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
t0=\$(date +%s)
python scripts/killtest.py --model $H/models/$MD --concept $con --out results/confirm/$m/$con --layers $layers --tf32 --max-minutes $mm $extra 2>&1 | tee -a $H/logs/confirm/$name.run.log
rc=\${PIPESTATUS[0]}
echo "\$(date +%F_%T) job \$PBS_JOBID $name exit=\$rc wall=\$(( \$(date +%s) - t0 ))s on \$(hostname)" >> $H/SETUP_STATUS.txt
exit \$rc
PBS
${PBS_BIN:-/opt/pbs/bin}/qsub $f
