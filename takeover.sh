#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
dest="$PWD/outputs/$1"
mkdir "$dest"
run(){ local name=$1; shift; local rc=0; "$@" >"$dest/$name.log" 2>&1 || rc=$?; echo "$name: $rc"; tail -6 "$dest/$name.log"; return "$rc"; }
(run candidates python -u -m scripts.reinforcement_learning.skrl.probe_candidates --episodes 60 --output "$dest/probe") & p=$!
(cd ../HandV0.1; run tail python -u -m scripts.sorting_pick_place --task sorting_shape_color --device cuda --seeds 215 216 --output "$dest/final-tail") & v=$!
(cd ../HandV0.1; run video python -u -m scripts.sorting_pick_place --task sorting_shape_color --device cpu --seeds 216 --video --output "$dest/video216"; f="$dest/video216/seed-216-sorting-1080p.mp4"; ffmpeg -v error -xerror -i "$f" -f null -; ffprobe -v error -show_entries stream=width,height,nb_frames,duration "$f") & m=$!
rc=0; for pid in "$p" "$v" "$m"; do wait "$pid" || rc=1; done; exit "$rc"
