#!/usr/bin/env bash
# Run ON THE MAC. STARTS A BILLED INSTANCE: run it only after the author has said go.
#   AWS_PROFILE=AISI STORAGE=nvme scripts/aws_session.sh i-0123456789abcdef0 --go [TAG]
# STORAGE=nvme puts code, packages, caches and models on the instance's temporary disk (wiped on stop).
# STORAGE=home (the default) uses the home folder on the main disk.
# Starts the instance, sends this repo's HEAD over SSH and launches scripts/remote_job.sh there as a service.
# If anything fails BEFORE the job is confirmed running, the instance is stopped. AFTER that, the Mac can be
# turned off: the instance shuts itself down. Collect the results later with scripts/aws_collect.sh.
# Optional: SG=<security group> and SSH_CIDR=<your IP>/32 add a temporary SSH rule. It is removed after a
# confirmed stop (by this script if the launch fails, otherwise by aws_collect.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
ID=${1:?instance ID required}
[ "${2:-}" = "--go" ] || { echo "Refusing to start a billed instance without --go"; exit 2; }
TAG=${3:-qwen7b}
JOB_MAX=${JOB_MAX:-70m}             # job time limit on the instance
[[ "$JOB_MAX" =~ ^[0-9]+m$ ]] || { echo "JOB_MAX must look like 70m"; exit 2; }
STORAGE=${STORAGE:-home}
DATA=${DATA:-pilot}
case "$DATA" in
  pilot|confirm) OUT=results/pilot/$TAG; DONE_FILE=meta.json ;;
  p5_rollouts) OUT=results/phase5/$TAG; DONE_FILE=rollouts_meta.json ;;
  p5_test) OUT=results/phase5/$TAG; DONE_FILE=eval_test.jsonl ;;      # one run only, see PHASE5_PLAN.md
  p6_prep) OUT=results/phase6/$TAG; DONE_FILE=devcheck.json ;;         # temperatures and technical checks
  p6_test) OUT=results/phase6/$TAG; DONE_FILE=test.jsonl ;;            # one run only, see PHASE6_PLAN.md
  p6b_prep) OUT=results/phase6b/$TAG; DONE_FILE=devcheck.json ;;       # B6 note limit and technical checks
  p6b_test) OUT=results/phase6b/$TAG; DONE_FILE=test.jsonl ;;          # one run only, see PHASE6B_PLAN.md
  feas_q) OUT=results/feasibility_quality; DONE_FILE=summary.json ;;  # check 4, plans/FEASIBILITY_QUALITY.md
  feas_auc) OUT=results/feasibility_auction2; DONE_FILE=summary.json ;;  # plans/FEASIBILITY_AUCTION2.md
  mabsp) OUT=results/mabsp_study; DONE_FILE=done ;;  # final study, plans/MA_ABSP_STUDY.md (resumes after a restart)
  mabsp2) OUT=results/mabsp_study2; DONE_FILE=done ;;  # study 2, plans/MA_ABSP_STUDY2.md (resumes after a restart)
  mabsp3) OUT=results/mabsp_study3; DONE_FILE=done ;;  # study 3, plans/MA_ABSP_STUDY3.md (resumes after a restart)
  mabsp4) OUT=results/mabsp_study4; DONE_FILE=done ;;  # study 4, plans/MA_ABSP_STUDY4.md (resumes after a restart)
  mabsp4dbg) OUT=results/mabsp_study4_debug; DONE_FILE=done ;;  # study 4 technical check (QuALITY train, not analysed)
  mabsp5a) OUT=results/mabsp_study5; DONE_FILE=done_a ;;  # study 5 part A (resumes after a restart)
  mabsp5b) OUT=results/mabsp_study5; DONE_FILE=done_b ;;  # study 5 part B
  mabsp5c) OUT=results/mabsp_study5; DONE_FILE=done_c ;;  # study 5 part C
  mabsp5dbg) OUT=results/mabsp_study5_debug; DONE_FILE=done_c ;;  # study 5 technical check (not analysed)
  explore_rr) OUT=results/explore_rr; DONE_FILE=done ;;  # exploratory: market with reranker relevance (explore_rr.py)
  explore_oracle) OUT=results/explore_oracle; DONE_FILE=done ;;  # exploratory: gold-evidence oracle (explore_rr.py)
  explore_extra) OUT=results/explore_extra; DONE_FILE=done ;;  # exploratory: 0.5B agents and hybrid (explore_extra.py)
  confirm_hybrid) OUT=results/confirm_hybrid; DONE_FILE=done ;;  # registered H18 (confirm_hybrid.py)
  baseline_absp) OUT=results/baseline_absp; DONE_FILE=done ;;  # post-hoc: original ABSP on the novels (baseline_absp.py)
  h19_mistral) OUT=results/h19_mistral; DONE_FILE=done ;;  # registered H19 (confirm_mistral_inf.py)
  h20_absp_mistral) OUT=results/h20_absp_mistral; DONE_FILE=done ;;  # registered H20/H21 (confirm_absp_mistral.py)
  *) echo "DATA must be pilot, confirm, p5_rollouts, p5_test, p6_prep, p6_test, p6b_prep, p6b_test, feas_q, feas_auc, mabsp, mabsp2, mabsp3, mabsp4, mabsp4dbg, mabsp5a, mabsp5b, mabsp5c, mabsp5dbg, explore_rr, explore_oracle, explore_extra, confirm_hybrid, baseline_absp, h19_mistral or h20_absp_mistral"; exit 2 ;;
esac
case "$STORAGE" in home|nvme) ;; *) echo "STORAGE must be home or nvme"; exit 2 ;; esac
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "TAG may only contain letters, digits, . _ -"; exit 2; }
[ ! -e "$OUT/$DONE_FILE" ] || { echo "$OUT already holds a finished run"; exit 2; }
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=
KEY=$HOME/.ssh/aisi-gpu-key.pem
MAX_MIN=${MAX_MIN:-120}             # the on-instance timer shuts it down after this many minutes
RATE=${RATE:-1.006}                 # assumed g5.xlarge on-demand USD/hour in us-east-1; check current pricing
LOG=results/logs/aws_sessions.log
mkdir -p results/logs
[ -z "$(git status --porcelain)" ] || { echo "Commit your changes first: only HEAD is sent"; exit 2; }
aws sts get-caller-identity >/dev/null || { echo "Run: aws sso login --profile ${AWS_PROFILE:-AISI}"; exit 2; }

state() { aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text; }
[ "$(state)" = stopped ] || { echo "Instance is '$(state)', not 'stopped'. It may be in use, so nothing was changed"; exit 2; }
behaviour=$(aws ec2 describe-instance-attribute --instance-id "$ID" --attribute instanceInitiatedShutdownBehavior \
  --query 'InstanceInitiatedShutdownBehavior.Value' --output text)
[ "$behaviour" = stop ] || { echo "Shutdown behaviour is '$behaviour', not 'stop'. The safety timer could terminate it, so it was not started"; exit 2; }

[ $((${JOB_MAX%m} + 20)) -le "$MAX_MIN" ] || { echo "MAX_MIN must be at least 20 minutes more than JOB_MAX"; exit 2; }
T0=$(date +%s); RESULT=failed; LAUNCHED=0; RULE=
STATE_FILE=.aws_session              # local and not in git; read by aws_collect.sh
[ ! -e "$STATE_FILE" ] || { echo "An earlier session has not been collected: run scripts/aws_collect.sh"; exit 2; }
finish() {
  trap - EXIT INT TERM HUP
  set +e
  if [ "$LAUNCHED" = 1 ]; then exit 0; fi      # the instance is now responsible for its own shutdown
  echo "Stopping $ID ..."
  # Keep trying until AWS confirms the stop, in case the Mac has lost its connection (about 20 minutes by default).
  final=unknown
  for n in $(seq 1 "${STOP_TRIES:-40}"); do
    final=$(state 2>/dev/null) || final=unknown
    [ "$final" = stopped ] && [ "$n" -gt 1 ] && break
    [ "$final" = stopping ] || aws ec2 stop-instances --instance-ids "$ID" >/dev/null 2>&1 || echo "stop request $n failed (state: ${final:-unknown})"
    sleep 30
  done
  T1=$(date +%s)
  # Use AWS's recorded stop time when it falls within this session; otherwise use the time we confirmed the stop.
  reason=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].StateTransitionReason' --output text 2>/dev/null)
  at=$(echo "$reason" | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8}' | head -1)
  if [ -n "$at" ] && e=$(date -u -j -f '%Y-%m-%d %H:%M:%S' "$at" +%s 2>/dev/null) && [ "$e" -ge "$T0" ] && [ "$e" -le "$T1" ]; then T1=$e; fi
  cost=$(awk -v s=$((T1 - T0)) -v r="$RATE" 'BEGIN {printf "%.2f", s / 3600 * r}')
  echo "$ID start=$(date -u -r "$T0" +%FT%TZ) stop=$(date -u -r "$T1" +%FT%TZ) final_state=$final result=$RESULT tag=$TAG est_cost_usd=$cost (compute only, at \$$RATE/h; not from a bill)" | tee -a "$LOG"
  if [ "$final" = stopped ] && [ -n "$RULE" ]; then
    aws ec2 revoke-security-group-ingress --group-id "$SG" --security-group-rule-ids "$RULE" >/dev/null && echo "removed SSH rule $RULE" \
      || echo "WARNING: could not remove SSH rule $RULE"
  fi
  [ "$final" = stopped ] || { echo "SSH rule kept: ${RULE:-none}"; echo "!!! INSTANCE IS NOT STOPPED (state: $final). Stop it in the AWS console NOW !!!"; exit 3; }
  [ "$RESULT" = ok ] || exit 1
}
trap finish EXIT
trap 'exit 130' INT TERM HUP
if [ -n "${SG:-}" ] && [ -n "${SSH_CIDR:-}" ]; then
  RULE=$(aws ec2 authorize-security-group-ingress --group-id "$SG" \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$SSH_CIDR,Description=ma-ra-absp-temporary}]" \
    --query 'SecurityGroupRules[0].SecurityGroupRuleId' --output text)
  echo "added SSH rule $RULE"
fi
# Retry only when AWS has no capacity; any other error ends the session.
START_TRIES=${START_TRIES:-12}; START_WAIT=${START_WAIT:-300}
for try in $(seq 1 "$START_TRIES"); do
  if err=$(aws ec2 start-instances --instance-ids "$ID" 2>&1 >/dev/null); then err=; break; fi
  echo "$(date -u +%FT%TZ) start attempt $try/$START_TRIES failed: $err"
  case "$err" in *InsufficientInstanceCapacity*) ;; *) exit 1 ;; esac
  [ "$try" -lt "$START_TRIES" ] || exit 1
  sleep "$START_WAIT"
done
T0=$(date +%s)                      # billing starts about now, not while waiting for capacity
aws ec2 wait instance-status-ok --instance-ids "$ID"
IP=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$HOME/.ssh/known_hosts_maraabsp" -o ConnectTimeout=20 -o ConnectionAttempts=10 -o ServerAliveInterval=30)
HOST=ubuntu@$IP
ssh "${OPTS[@]}" "$HOST" "sudo shutdown -h +$MAX_MIN"
BUNDLE=$(mktemp -d)/repo.bundle
git bundle create "$BUNDLE" HEAD >/dev/null 2>&1
NAME=ma-ra-absp-$(git rev-parse --short HEAD)-$(date +%s)
BASE=/home/ubuntu
if [ "$STORAGE" = nvme ]; then
  BASE=$(ssh "${OPTS[@]}" "$HOST" "bash -s" < scripts/find_nvme.sh)
  [[ "$BASE" =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "Unexpected NVMe path: '$BASE'"; exit 1; }
fi
ROOT=$BASE/$NAME                    # everything from this session goes in this new folder
DIR=$ROOT/repo
echo "storage: $STORAGE, remote folder: $ROOT"
ssh "${OPTS[@]}" "$HOST" "mkdir $ROOT $ROOT/hf $ROOT/pip $ROOT/tmp"
scp "${OPTS[@]}" "$BUNDLE" "$HOST:$ROOT/repo.bundle"
BACKUP=/home/ubuntu/$NAME-results
ssh "${OPTS[@]}" "$HOST" "mkdir $BACKUP && git clone -q $ROOT/repo.bundle $DIR"
# Save this first, so a session can always be collected.
printf 'ID=%s\nIP=%s\nBACKUP=%s\nOUT=%s\nTAG=%s\nT0=%s\nRATE=%s\nSG=%s\nRULE=%s\n' \
  "$ID" "$IP" "$BACKUP" "$OUT" "$TAG" "$T0" "$RATE" "${SG:-}" "$RULE" > "$STATE_FILE.tmp"
# OOMPolicy=continue: if a Python process runs out of memory, the job can still save its log.
# ExecStopPost=+...: systemd shuts the instance down (as root) however the job ends.
ssh "${OPTS[@]}" "$HOST" "sudo systemd-run --unit=maraabsp --uid=ubuntu --gid=ubuntu --setenv=HOME=/home/ubuntu --setenv=JOB_MAX=$JOB_MAX \
  -p OOMPolicy=continue -p 'ExecStopPost=+/usr/sbin/shutdown -h now' \
  /bin/bash $DIR/scripts/remote_job.sh $ROOT $BACKUP $TAG $DATA"
ssh "${OPTS[@]}" "$HOST" "sleep 5; systemctl is-active maraabsp && grep 'job started' $BACKUP/job.log"
mv "$STATE_FILE.tmp" "$STATE_FILE"
LAUNCHED=1
echo "LAUNCHED: the Mac can now be turned off. Safety timer: $MAX_MIN minutes from when SSH connected."
echo "Later, run: AWS_PROFILE=${AWS_PROFILE:-} scripts/aws_collect.sh"
exit 0
