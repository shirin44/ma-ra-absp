#!/usr/bin/env bash
# Runs ON the instance as the systemd service "maraabsp", so it doesn't need the Mac or an SSH connection.
# Usage: remote_job.sh ROOT BACKUP TAG [pilot|confirm|p5_rollouts|p5_test|p6_prep|p6_test|p6b_prep|p6b_test]
# Runs setup and the experiments, saves the results to BACKUP (main disk, which survives a stop), waits up to
# 10 minutes for the Mac to collect them, then shuts the instance down. The service's ExecStopPost also shuts
# it down if this script dies, and a separate timer is a third backup.
set -uo pipefail
ROOT=$1; BACKUP=$2; TAG=$3; DATA=${4:-pilot}
trap 'sudo shutdown -h now' EXIT
exec >>"$BACKUP/job.log" 2>&1
echo "job started $(date -u +%FT%TZ)"
export HF_HOME=$ROOT/hf PIP_CACHE_DIR=$ROOT/pip TMPDIR=$ROOT/tmp
cd "$ROOT/repo" || exit 1
timeout --kill-after=30s "${JOB_MAX:-70m}" bash -c 'bash scripts/setup_aws.sh && bash scripts/run_main.sh "$1" "$2"' _ "$TAG" "$DATA"
rc=$?
echo "job finished $(date -u +%FT%TZ) rc=$rc"
free -g | sed -n '1,2p' || true
cp "results/logs/$TAG.log" "$BACKUP/" 2>/dev/null
case "$DATA" in explore_rr) OUT=results/explore_rr ;; explore_oracle) OUT=results/explore_oracle ;; explore_extra) OUT=results/explore_extra ;; confirm_hybrid) OUT=results/confirm_hybrid ;; baseline_absp) OUT=results/baseline_absp ;; h19_mistral) OUT=results/h19_mistral ;; h20_absp_mistral) OUT=results/h20_absp_mistral ;; mabsp5a|mabsp5b|mabsp5c) OUT=results/mabsp_study5 ;; mabsp5dbg) OUT=results/mabsp_study5_debug ;; mabsp4) OUT=results/mabsp_study4 ;; mabsp4dbg) OUT=results/mabsp_study4_debug ;; mabsp3) OUT=results/mabsp_study3 ;; mabsp2) OUT=results/mabsp_study2 ;; mabsp) OUT=results/mabsp_study ;; feas_auc) OUT=results/feasibility_auction2 ;; feas_q) OUT=results/feasibility_quality ;; p6b_*) OUT=results/phase6b/$TAG ;; p6_*) OUT=results/phase6/$TAG ;; p5_*) OUT=results/phase5/$TAG ;; *) OUT=results/pilot/$TAG ;; esac
if [ -d "$OUT" ]; then cp -r "$OUT" "$BACKUP/" || rc=90; elif [ "$rc" = 0 ]; then rc=91; fi
sync
echo "$rc" > "$BACKUP/DONE.tmp" && mv "$BACKUP/DONE.tmp" "$BACKUP/DONE" && sync
for _ in $(seq 1 "${PICKUP_TRIES:-60}"); do [ -e "$BACKUP/PICKED_UP" ] && break; sleep 10; done
echo "shutting down $(date -u +%FT%TZ)"
