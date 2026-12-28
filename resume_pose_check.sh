set -eu
D=outputs/paired_yaw_v1/runtime_pilot_v2
if [ "$(ps -p 609 -o args= || true)" = 'bash queue_confirmation.sh' ] && pgrep -f '^python -u evaluate_runtime_holdout.py shard' >/dev/null; then kill -TERM 609; fi
sha256sum -c "$D/confirmation60/frozen.sha256"
exec bash queue_confirmation.sh
