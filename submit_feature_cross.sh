#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/cchan-private/code"
root="$HOME/cchan-private/feature-cross-results"
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || { echo 'Another submission is in progress'; exit 1; }
models=(dcn-residual-1 dcn-residual-2 dcn-residual-3 dcn-deep senet-bilinear fibinet-coupling dynamic-coupling dynamic-control)
variants=(Coupling All-PP All-PH All-PD All-HD Basic+PP Basic+PH Basic+PD Basic+HD)
stage_jobs=()
submit() {
    local stage=$1 name=$2 operator=$3 variant=$4 wall=$5 deps=$6
    local out="$root/$stage/$name" id state
    mkdir -p "$out"
    if [[ -s "$out/job_id" ]]; then
        id=$(cat "$out/job_id")
        state=$(qstat -fx "$id" 2>/dev/null | awk '/job_state =/ {print $3}' || true)
        if [[ -s "$out/result.json" || "$state" =~ ^[QREHSTW]$ ]]; then
            stage_jobs+=("$id")
            return
        fi
    fi
    local flags=()
    [[ -z "$deps" ]] || flags=(-W "depend=afterok:$deps")
    id=$(qsub -P personal-xiang014 -q normal -l "select=1:ngpus=1,walltime=$wall" "${flags[@]}" \
      -v "CCHAN_OUT=$out,CCHAN_OPERATOR=$operator,CCHAN_VARIANT=$variant,CCHAN_STAGE=$stage" nscc_feature_cross.pbs)
    printf '%s\n' "$id" >"$out/job_id"
    printf '%s\t%s\t%s\n' "$stage" "$name" "$id" >>"$root/jobs.tsv"
    stage_jobs+=("$id")
}
archive() {
    local name=$1 deps=$2 id state
    local record="$root/$name-archive.job"
    if [[ -s "$record" ]]; then
        id=$(cat "$record")
        state=$(qstat -fx "$id" 2>/dev/null | awk '/job_state =/ {print $3}' || true)
        if [[ -s "$HOME/cchan-private/$name.tar.gz.sha256" || "$state" =~ ^[QREHSTW]$ ]]; then return; fi
    fi
    local flags=()
    [[ -z "$deps" ]] || flags=(-W "depend=afterok:$deps")
    id=$(qsub -P personal-xiang014 -q normal -l select=1:ncpus=2:mem=8gb,walltime=00:25:00 "${flags[@]}" \
         -v "CCHAN_ARCHIVE=$name" -o "$root/$name-archive.log" nscc_feature_archive.pbs)
    printf '%s\n' "$id" >"$record"
    printf 'archive\t%s\t%s\n' "$name" "$id" >>"$root/jobs.tsv"
}
join_jobs() { local IFS=:; printf '%s' "$*"; }
archive adaptive-results ""
for m in "${models[@]}"; do submit pilot "$m" "$m" All 00:20:00 ""; done
deps=$(join_jobs "${stage_jobs[@]}")
stage_jobs=()
for m in "${models[@]}"; do submit main "$m" "$m" All 00:29:00 "$deps"; done
deps=$(join_jobs "${stage_jobs[@]}")
stage_jobs=()
for v in "${variants[@]}"; do submit ablation "$v" winner "$v" 00:29:00 "$deps"; done
deps=$(join_jobs "${stage_jobs[@]}")
archive feature-cross-results "$deps"
cat "$root/jobs.tsv"
