#!/usr/bin/env bash
# Run ON THE MAC. STARTS A BILLED INSTANCE: only with the author's go-ahead. Runs no model.
#   AWS_PROFILE=AISI SG=<group> SSH_CIDR=<ip>/32 scripts/aws_fetch_backup.sh INSTANCE_ID --go BACKUP_DIR LOCAL_DIR
# Starts the stopped instance, sets a 20-minute shutdown timer on it, copies BACKUP_DIR (on its main disk) to LOCAL_DIR,
# then ALWAYS stops the instance, waits until it is confirmed stopped, and removes the temporary SSH rule.
set -uo pipefail
ID=${1:?instance ID}; [ "${2:-}" = "--go" ] || { echo "Refusing to start a billed instance without --go"; exit 2; }
SRC=${3:?backup folder on the instance}; DEST=${4:?local folder}
[[ "$SRC" =~ ^/home/ubuntu/[A-Za-z0-9._-]+$ ]] || { echo "unexpected backup path"; exit 2; }
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=
KEY=$HOME/.ssh/aisi-gpu-key.pem; RATE=${RATE:-1.006}; LOG=results/logs/aws_sessions.log
aws sts get-caller-identity >/dev/null || { echo "AWS sign-in needed"; exit 2; }
state() { aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo unknown; }
[ "$(state)" = stopped ] || { echo "Instance is not stopped; nothing changed"; exit 2; }
[ ! -e "$DEST" ] || { echo "$DEST already exists"; exit 2; }
RULE=; T0=; OK=0
finish() {
  trap - EXIT INT TERM HUP
  set +e
  if [ -n "$T0" ]; then
    for n in $(seq 1 40); do
      st=$(state); [ "$st" = stopped ] && [ "$n" -gt 1 ] && break
      [ "$st" = stopping ] || aws ec2 stop-instances --instance-ids "$ID" >/dev/null 2>&1
      sleep 15
    done
  fi
  st=$(state)
  if [ -n "$RULE" ] && [ "$st" = stopped ]; then aws ec2 revoke-security-group-ingress --group-id "$SG" --security-group-rule-ids "$RULE" >/dev/null && echo "removed SSH rule $RULE"; fi
  if [ -n "$T0" ]; then
    T1=$(date +%s)
    echo "$ID start=$(date -u -r "$T0" +%FT%TZ) stop=$(date -u -r "$T1" +%FT%TZ) (when checked) final_state=$st result=$([ $OK = 1 ] && echo fetched || echo failed) tag=fetch-backup est_cost_usd=$(awk -v s=$((T1 - T0)) -v r="$RATE" 'BEGIN{printf "%.2f", s/3600*r}') (compute only, at \$$RATE/h; not from a bill)" | tee -a "$LOG"
  fi
  [ "$st" = stopped ] || { echo "!!! INSTANCE NOT CONFIRMED STOPPED (state: $st). SSH rule kept: ${RULE:-none}"; exit 3; }
  [ $OK = 1 ] || exit 1
}
trap finish EXIT; trap 'exit 130' INT TERM HUP
RULE=$(aws ec2 authorize-security-group-ingress --group-id "$SG" --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$SSH_CIDR,Description=ma-ra-absp-temporary}]" \
  --query 'SecurityGroupRules[0].SecurityGroupRuleId' --output text) || exit 1
echo "added SSH rule $RULE"
for try in $(seq 1 12); do
  if err=$(aws ec2 start-instances --instance-ids "$ID" 2>&1 >/dev/null); then break; fi
  echo "$(date -u +%T) start attempt $try/12 failed: $err"
  case "$err" in *InsufficientInstanceCapacity*) ;; *) exit 1 ;; esac
  [ "$try" -lt 12 ] || exit 1; sleep 300
done
T0=$(date +%s)
aws ec2 wait instance-status-ok --instance-ids "$ID" || exit 1
IP=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$HOME/.ssh/known_hosts_maraabsp" -o ConnectTimeout=20 -o ConnectionAttempts=10)
ssh "${OPTS[@]}" "ubuntu@$IP" "sudo shutdown -h +20; ls $SRC" || exit 1
mkdir -p "$DEST" && scp -q "${OPTS[@]}" -r "ubuntu@$IP:$SRC/." "$DEST/" && OK=1
exit 0
