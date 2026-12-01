#!/usr/bin/env bash
# Run ON THE MAC. STARTS A BILLED INSTANCE: run it only after Shirin has said go.
#   AWS_PROFILE=AISI STORAGE=nvme scripts/aws_session.sh i-0123456789abcdef0 --go [TAG]
# STORAGE=nvme puts code, packages, caches and models on the instance's temporary disk (wiped on stop).
# STORAGE=home (the default) uses the home folder on the main disk.
# Starts the given instance, copies this repo's HEAD over SSH, runs setup and run_main.sh, copies
# results back, then ALWAYS stops the instance and checks that it is stopped. It doesn't use S3.
set -euo pipefail
cd "$(dirname "$0")/.."
ID=${1:?instance ID required}
[ "${2:-}" = "--go" ] || { echo "Refusing to start a billed instance without --go"; exit 2; }
TAG=${3:-qwen7b}
STORAGE=${STORAGE:-home}
case "$STORAGE" in home|nvme) ;; *) echo "STORAGE must be home or nvme"; exit 2 ;; esac
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "TAG may only contain letters, digits, . _ -"; exit 2; }
[ ! -e "results/pilot/$TAG/meta.json" ] || { echo "results/pilot/$TAG already holds a finished run"; exit 2; }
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

T0=$(date +%s); RESULT=failed
finish() {
  trap - EXIT INT TERM HUP
  set +e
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
  [ "$final" = stopped ] || { echo "!!! INSTANCE IS NOT STOPPED (state: $final). Stop it in the AWS console NOW !!!"; exit 3; }
  [ "$RESULT" = ok ] || exit 1
}
trap finish EXIT
trap 'exit 130' INT TERM HUP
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
OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$HOME/.ssh/known_hosts_maraabsp" -o ConnectTimeout=20 -o ServerAliveInterval=30)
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
ENVS="export HF_HOME=$ROOT/hf PIP_CACHE_DIR=$ROOT/pip TMPDIR=$ROOT/tmp"
echo "storage: $STORAGE, remote folder: $ROOT"
ssh "${OPTS[@]}" "$HOST" "mkdir $ROOT $ROOT/hf $ROOT/pip $ROOT/tmp"
scp "${OPTS[@]}" "$BUNDLE" "$HOST:$ROOT/repo.bundle"
ssh "${OPTS[@]}" "$HOST" "$ENVS; git clone -q $ROOT/repo.bundle $DIR && cd $DIR && bash scripts/setup_aws.sh"
run_ok=1
ssh "${OPTS[@]}" "$HOST" "$ENVS; cd $DIR && bash scripts/run_main.sh $TAG" || run_ok=0
# Keep a small copy on the main disk, which survives a stop, in case copying to the Mac fails.
BACKUP=/home/ubuntu/$NAME-results
ssh "${OPTS[@]}" "$HOST" "mkdir $BACKUP && cp -r $DIR/results/pilot/$TAG $DIR/results/logs/$TAG.log $BACKUP/" \
  && echo "backup on the instance's main disk: $BACKUP" || echo "WARNING: the backup on the main disk is missing or incomplete"
copy_back() {
  for n in 1 2 3; do scp "${OPTS[@]}" -r "$HOST:$1" "$2" && return 0; echo "copy attempt $n of $1 failed"; sleep "${COPY_WAIT:-10}"; done
  return 1
}
mkdir -p "results/pilot/$TAG"
copy_back "$DIR/results/logs/$TAG.log" results/logs/ || run_ok=0
copy_back "$DIR/results/pilot/$TAG/." "results/pilot/$TAG/" || run_ok=0
[ "$run_ok" = 1 ] && RESULT=ok
exit 0
