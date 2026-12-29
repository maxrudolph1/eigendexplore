#!/bin/bash
# Run under Slurm, using the two prepared 3072-lane benchmark templates.
set -euo pipefail
: "${STUDY:?set STUDY first}"
stage=${1:?smoke, pilot or core}
index=${SLURM_ARRAY_TASK_ID:?}
arms=(IID EigenDExplore P T DP DT)
arm=${arms[index%6]}
seed=$((101+index/6))
case "$stage" in
    smoke) updates=2 ;;
    pilot) updates=2000 ;;
    core) updates=${CORE_UPDATES:-40691} ;;
    *) exit 2 ;;
esac
if ((index < 0 || index >= 30)) || [[ $stage != core && $index -ge 6 ]]; then
    echo "Invalid task index for $stage" >&2
    exit 2
fi
mkdir -p "$STUDY/$stage"
if [[ $stage == core ]]; then mkdir -p "$STUDY/$stage/$seed"; fi
test -s "$STUDY/validation.json"
method=joint_absolute
if [[ $arm == EigenDExplore ]]; then method=eigendexplore; fi
out=$STUDY/$stage/$arm
if [[ $stage == core ]]; then out=$STUDY/$stage/$seed/$arm; fi
python3 -m research.human_priors.launch "$STUDY/$method/launch.json" "$out" "$arm" "$seed" "$updates" \
    --schedule-updates "${SCHEDULE_UPDATES:-40691}" \
    --hand "${HAND:-allegro}" --paired "$STUDY/paired.npz" --ema "$STUDY/ema.pt"
test "$(cat "$out/complete")" == "$updates"
