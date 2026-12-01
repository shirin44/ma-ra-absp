#!/usr/bin/env bash
# Runs ON the instance (sent over SSH, before anything is copied). Read-only: never formats, mounts or deletes.
# Prints the mount point of an already-mounted EC2 instance-store disk that is writable and has at least
# MIN_GB free, or fails with a message on stderr. The disk is wiped whenever the instance stops.
set -euo pipefail
MIN_GB=${MIN_GB:-60}
while read -r target source; do
  case "$source" in /dev/*) ;; *) continue ;; esac
  # -s also lists the disks underneath, so this works when the AMI puts LVM on top of the instance store
  models=$(lsblk -snro MODEL "$source" 2>/dev/null || true)
  case "$models" in *Instance*Storage*) ;; *) continue ;; esac
  case "$models" in *Elastic*Block*Store*) continue ;; esac      # skip volumes that also use EBS
  free=$(df -Pk "$target" | awk 'NR==2 {print int($4/1048576)}')
  if [ ! -w "$target" ]; then echo "skipping $target: not writable" >&2; continue; fi
  if [ "$free" -lt "$MIN_GB" ]; then echo "skipping $target: only $free GB free" >&2; continue; fi
  echo "using $target ($free GB free)" >&2
  echo "$target"
  exit 0
done < <(findmnt -rno TARGET,SOURCE)
echo "No usable, already-mounted instance-store disk found. Disks:" >&2
lsblk -o NAME,SIZE,MODEL,MOUNTPOINTS >&2 || true
exit 1
