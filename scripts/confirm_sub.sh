#!/bin/bash
# bash-only submitter (qsub/qstat/sleep): keeps <= 6 cf-* jobs and <= 10 of my jobs queued+running; lines of queue.txt = confirm_gen.sh args
P4_HOME=${P4_HOME:-$HOME/p4}; export P4_HOME
cd $P4_HOME/jobs/confirm
Q=${PBS_BIN:-/opt/pbs/bin}
while [ -s queue.txt ]; do
  all=$($Q/qstat -u $USER 2>/dev/null | tail -n +6 | grep -c " [QRH] ")
  cf=$($Q/qstat -u $USER 2>/dev/null | tail -n +6 | grep " [QRH] " | grep -c " cf-")
  if [ "$cf" -lt 6 ] && [ "$all" -lt 10 ]; then
    line=$(head -1 queue.txt); sed -i 1d queue.txt
    echo "$(date +%T) submit $line -> $($P4_HOME/scripts/confirm_gen.sh $line)" >> submit.log
  else
    sleep 60
  fi
done
echo "$(date +%T) queue empty" >> submit.log
