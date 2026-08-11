#!/bin/bash
# Print everything you need to size a submission on S3DF. Run on an
# interactive node (sdfiana*/sdflogin*), not in a batch job.
#
#   ./check_resources.sh [partition]

PART="${1:-milano}"

hr() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

hr "Accounts (repos) you can charge, and their QOS"
# The 'account' column is what goes in --account. Anything other than the bare
# facility name (lcls:default) is a real repo with an allocation behind it.
sacctmgr -n show associations user="$USER" \
    format=Cluster,Account,Partition,QOS%40,GrpTRES%30,MaxJobs,MaxSubmit -p \
    2>/dev/null | sed 's/|/  /g'

hr "QOS definitions (priority, per-user caps, preemption behaviour)"
sacctmgr -n show qos \
    format=Name%16,Priority,Preempt%20,PreemptMode%12,Flags%20,MaxTRESPU%28,MaxJobsPU \
    2>/dev/null | grep -Ei 'name|normal|preempt|scaveng' || \
sacctmgr show qos format=Name%16,Priority,Preempt%20,Flags%20,MaxTRESPU%28

hr "Partition $PART: size and what is free right now"
# %C is allocated/idle/other/total CPUs -- the 'idle' number is roughly what
# a preemptable job can absorb immediately.
sinfo -p "$PART" -o "%20P %6a %10l %6D %6t %20C %10m"
echo
echo -n "total nodes/cores in $PART: "
sinfo -h -p "$PART" -o "%D %c" | awk '{n+=$1; c+=$1*$2} END {print n" nodes, "c" cores"}'

hr "How much of $PART is idle vs. running preemptable work"
squeue -h -p "$PART" -t R -o "%C %q" | \
    awk '{tot+=$1; if ($2 ~ /preempt|scaveng/) pre+=$1}
         END {printf "running: %d cores total, %d of them preemptable\n", tot, pre}'

hr "What YOU are currently using"
squeue -h -u "$USER" -t R -o "%C" | \
    awk '{n++; c+=$1} END {printf "%d running jobs, %d cores\n", n+0, c+0}'
squeue -h -u "$USER" -t PD -o "%i" | wc -l | xargs echo "pending jobs:"

hr "Scheduler limits that cap array size"
scontrol show config | grep -E "MaxArraySize|MaxJobCount|MaxSubmitJobs|DefMemPerCPU|SchedulerParameters" \
    | sed 's/^/  /'

hr "OS_VER constraint cost, if you are using it"
sinfo -h -p "$PART" -o "%D %f" | tr ',' '\n' | grep -c "OS_VER:8.6" \
    | xargs echo "  node groups advertising OS_VER:8.6:"
echo "  (compare against the node count above; a constraint that matches few"
echo "   nodes will throttle a large array badly)"

hr "Fair-share standing (low usage -> higher priority)"
sshare -U -u "$USER" 2>/dev/null | head -20

hr "Storage headroom for the output"
for D in "${OUTPUT_DIR:-$PWD}" "/sdf/data" "$HOME"; do
    [ -d "$D" ] && df -h "$D" 2>/dev/null | tail -1 | awk -v d="$D" '{print "  "d": "$4" free of "$2}'
done
command -v lfs >/dev/null && lfs quota -h -u "$USER" /sdf/data 2>/dev/null

cat <<'NOTE'

== Reading this ==
* Compute allocation quotas live in Coact (https://coact.slac.stanford.edu),
  not in Slurm -- that is where you see how much of your repo's allocation is
  left. `sacctmgr` shows the caps, Coact shows the burn-down.
* Three stances exist per repo: reservation, allocation (--account
  lcls:<repo>, no --qos), and preemptable (--qos preemptable). The bare
  lcls / lcls:default account is preemptable-only.
* Idle cores in the %C column are what a preemptable array can pick up
  immediately. Submitting more array tasks than that is still fine -- they
  queue and backfill as capacity frees up.
NOTE
