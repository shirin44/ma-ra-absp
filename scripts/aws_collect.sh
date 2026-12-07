#!/usr/bin/env bash
# Run ON THE MAC after aws_session.sh. Never starts an instance. Safe to interrupt and run again.
# Waits for the job, copies its results to results/, lets the instance shut down, confirms that it has
# stopped, removes the temporary SSH rule, and logs the session. If the instance stopped before the results
# were copied, they should still be on its main disk: getting them needs another start, so ask first.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f .aws_session ] || { echo "No session to collect"; exit 2; }
. ./.aws_session
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=
aws sts get-caller-identity >/dev/null 2>&1 || { echo "AWS sign-in has expired: run aws sso login --profile ${AWS_PROFILE:-AISI}"; exit 2; }
OPTS=(-i "$HOME/.ssh/aisi-gpu-key.pem" -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$HOME/.ssh/known_hosts_maraabsp" -o ConnectTimeout=15 -o ConnectionAttempts=3 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
HOST=ubuntu@$IP
FETCH=.aws_fetch/$(basename "$BACKUP")
state() { aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo unknown; }
got=0; [ -e "$FETCH/.complete" ] && got=1
for n in $(seq 1 "${POLLS:-200}"); do
  st=$(state)
  [ "$st" = stopped ] && break
  if [ "$got" = 0 ] && [ "$st" = running ] && ssh "${OPTS[@]}" "$HOST" "test -e $BACKUP/DONE" 2>/dev/null; then
    mkdir -p "$FETCH"
    if scp -q "${OPTS[@]}" -r "$HOST:$BACKUP/." "$FETCH/" && [ -s "$FETCH/DONE" ]; then
      touch "$FETCH/.complete"; got=1
      ssh "${OPTS[@]}" "$HOST" "touch $BACKUP/PICKED_UP" || true
      echo "results copied (job rc=$(cat "$FETCH/DONE")); waiting for the instance to stop"
    fi
  elif [ $((n % 5)) = 1 ]; then echo "$(date -u +%T) instance $st, results copied: $got"; fi
  sleep "${POLL_WAIT:-30}"
done
st=$(state)
[ "$st" = stopped ] || { echo "!!! NOT confirmed stopped (state: $st). Run this again, or check the AWS console. SSH rule kept: ${RULE:-none}"; exit 3; }
reason=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].StateTransitionReason' --output text 2>/dev/null)
at=$(echo "$reason" | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8}' | head -1)
T1=$(date -u -j -f '%Y-%m-%d %H:%M:%S' "$at" +%s 2>/dev/null) && [ "$T1" -ge "$T0" ] && src="AWS's record" || { T1=$(date +%s); src="when checked, so the cost may be too high"; }
if [ -n "$RULE" ]; then
  if aws ec2 revoke-security-group-ingress --group-id "$SG" --security-group-rule-ids "$RULE" >/dev/null; then
    echo "removed SSH rule $RULE"; sed -i '' 's/^RULE=.*/RULE=/' .aws_session
  else echo "WARNING: could not remove SSH rule $RULE; run this again"; exit 4; fi
fi
result=not_collected
if [ "$got" = 1 ]; then
  result=failed; [ "$(cat "$FETCH/DONE")" = 0 ] && result=ok
  mkdir -p results/logs
  cp "$FETCH/job.log" "results/logs/$(basename "$BACKUP")-job.log"
  [ -f "$FETCH/$TAG.log" ] && cp "$FETCH/$TAG.log" "results/logs/$(basename "$BACKUP")-run.log"
  if [ "$result" = ok ]; then mkdir -p "$OUT" && cp -R "$FETCH/$TAG/." "$OUT/"; fi
fi
cost=$(awk -v s=$((T1 - T0)) -v r="$RATE" 'BEGIN {printf "%.2f", s / 3600 * r}')
echo "$ID start=$(date -u -r "$T0" +%FT%TZ) stop=$(date -u -r "$T1" +%FT%TZ) ($src) final_state=stopped result=$result tag=$TAG est_cost_usd=$cost (compute only, at \$$RATE/h; not from a bill)" | tee -a results/logs/aws_sessions.log
if [ "$got" = 0 ]; then
  mv .aws_session ".aws_session.uncollected-$T0"
  echo "Results were NOT copied. They should be on the instance's main disk in $BACKUP. Getting them needs another start: ask first."
  exit 5
fi
rm .aws_session
[ "$result" = ok ]
