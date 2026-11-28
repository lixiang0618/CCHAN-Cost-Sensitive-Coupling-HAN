#!/bin/bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
: "${CCHAN_INPUT:?Set absolute private input path}"
: "${CCHAN_RESULTS:?Set absolute persistent results path}"
: "${CCHAN_PYTHON:?Set absolute Python executable}"
: "${CCHAN_PROJECT:?Set the PBS project}"
for path in "$CCHAN_INPUT" "$CCHAN_RESULTS" "$CCHAN_PYTHON"; do
    [[ "$path" = /* && "$path" != *,* ]] || { echo "Use absolute PBS-safe paths"; exit 2; }
done
stage="${1:-}"
queue="${CCHAN_QUEUE:-normal}"
mkdir -p "$CCHAN_RESULTS"
submit() {
    local operator="$1" variant="$2" pilot="$3" out="$4" wall="$5"
    mkdir -p "$out"
    if [[ -f "$out/result.json" ]]; then
        echo "Already complete: $out"
        return
    fi
    if [[ -f "$out/job_id" ]]; then
        local id current
        id="$(cat "$out/job_id")"
        current="$(qstat -f "$id" 2>/dev/null | awk '/job_state =/ {print $3}' || true)"
        if [[ "$current" =~ ^[QREHSTW]$ ]]; then
            echo "Already submitted: $out ($id)"
            return
        fi
    fi
    local vars="CCHAN_INPUT=$CCHAN_INPUT,CCHAN_OUT=$out,CCHAN_PYTHON=$CCHAN_PYTHON"
    vars+=",CCHAN_OPERATOR=$operator,CCHAN_VARIANT=$variant,CCHAN_PILOT=$pilot"
    local job
    job="$(qsub -P "$CCHAN_PROJECT" -q "$queue" -l "select=1:ngpus=1,walltime=$wall" -v "$vars" nscc_adaptive.pbs)"
    printf '%s\n' "$job" > "$out/job_id"
    printf '%s %s %s\n' "$operator" "$variant" "$job"
}
case "$stage" in
    pilot)
        for name in Basic Concat FM DCN; do
            submit "$name" All 1 "$CCHAN_RESULTS/pilot/$name" "${CCHAN_PILOT_WALLTIME:-00:30:00}"
        done
        ;;
    main)
        for name in Basic Concat FM DCN; do
            [[ -f "$CCHAN_RESULTS/pilot/$name/result.json" ]] || {
                echo "GPU validation is incomplete for $name"
                exit 2
            }
        done
        for name in Basic Concat FM DCN; do
            submit "$name" All 0 "$CCHAN_RESULTS/main/$name" "${CCHAN_WALLTIME:-04:00:00}"
        done
        ;;
    ablations)
        for name in Basic Concat FM DCN; do
            [[ -f "$CCHAN_RESULTS/main/$name/result.json" ]] || {
                echo "Main results are incomplete for $name"
                exit 2
            }
        done
        winner="${2:?Choose Concat, FM or DCN after reviewing main results}"
        [[ "$winner" =~ ^(Concat|FM|DCN)$ ]] || exit 2
        for variant in Coupling All-PP All-PH All-PD All-HD Basic+PP Basic+PH Basic+PD Basic+HD Hops1 Hops2 Hops3 NoSemantic; do
            submit "$winner" "$variant" 0 "$CCHAN_RESULTS/ablations/$winner/$variant" "${CCHAN_WALLTIME:-04:00:00}"
        done
        ;;
    *) echo "Usage: bash submit_adaptive.sh pilot|main|ablations [winner]"; exit 2;;
esac
