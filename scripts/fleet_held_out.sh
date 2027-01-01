#!/bin/bash
# The one reading of the turbines and years held unread, stage by stage on the host: the
# commands that make the hours, the cells and the bars, as the declaration's commit holds them.
# Each stage skips what is written, so a stage cut short is run again.
#   C=<the declaration's commit on main> [RUN=<the card's run, fetched>] fleet_held_out.sh STAGE [FARM]
# Stages, in order: plan, hours (behind the door), cells, zero, local, trees FARM, lay, check,
# read, recount, farms, and celsius beside them after the fact. The card's fits come before
# `hours`: they read nothing held unread. A rehearsal on stand-ins says REHEARSAL=<divisor>,
# with STARTS=<count> for fewer starts, and runs the plan's pieces here with `pieces`. PY names
# another interpreter than the tree's.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
D=data/report/l60c
R=data/report
L=$D/logs
RUN=${RUN:-$D/run}
PY=${PY:-$PWD/.venv/bin/python}
FARMS="kelmarsh penmanshiel hill_of_towie"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$L" "$D/read"
read_dir() { case $1 in hill_of_towie) echo $R/l63/hourly/hill_of_towie ;; *) echo $R/l60b/fix/hourly/$1 ;; esac; }
read_units() { case $1 in hill_of_towie) echo "$(read_dir $1)/statistics.json" ;; *) echo $R/l60b/fix/manifest-$1.json ;; esac; }
# The statistics a farm's opened hours were scored by: SET FARM, SET the turbines held or read.
opened_units() { case $2 in hill_of_towie) echo $D/hourly-$1/hill_of_towie/statistics.json ;; *) case $1 in held) echo $D/publish/manifest-$2-held.json ;; *) echo $D/publish/manifest-$2-read.json ;; esac ;; esac; }
other_of() { case $1 in kelmarsh) echo penmanshiel ;; penmanshiel) echo kelmarsh ;; esac; }
# The scores adopted, pinned here: the digest of each farm's publication, which its key and
# checksum are named by, and of the third farm's file of statistics.
adopted() { case $1 in
  kelmarsh) echo f147f8b18c77e3a72827fe23e64433665758986cf3235099d6c6b4eb04af0c48 ;;
  penmanshiel) echo f12c42c9554a38770375192ce42b7b4394450f95604e24cff2d9ca3b97c82afe ;;
  hill_of_towie) echo 1fbe6c9f427791171f7d96c9c37dd7dd09aa4fc3c8c18288f69096e3799cf21a ;;
esac; }
timed() {  # label command...
  local label=$1 start; shift; start=$(date +%s)
  "$@" > "$L/$label.log" 2>&1
  local status=$?
  echo "$label: exit $status in $(( $(date +%s) - start )) s"
  return $status
}
# A step that fails is named when its stage ends, and the stage fails: the steps after it run on,
# so that one refusal does not cost the others' hours.
FAILED=$L/failed.$$
trap 'rm -f "$FAILED"' EXIT
must() { timed "$@" || echo "$1" >> "$FAILED"; }
# A command's output kept in a file only where the command succeeds: a reading refused a second
# time leaves the first one's tables as they are.
kept() {  # file command...
  local file=$1; shift
  if "$@" > "$file.new"; then mv "$file.new" "$file"; else local status=$?; rm -f "$file.new"; return $status; fi
}
case ${1:?stage} in
  plan)
    $PY scripts/fleet_held_out_reading.py plan --out $D/card ${REHEARSAL:+--rehearsal $REHEARSAL} ;;
  hours)
    : "${C:?the declaration commit on main}"
    for pair in "held unread" "known read"; do
      read -r set which <<< "$pair"
      # The count of values is written last: a reading cut short is made again.
      [ -f $D/hourly-$set/hill_of_towie/values.csv ] || must hours-towie-$set uv run python \
        scripts/hill_of_towie_hours.py hours --root data/raw/hill_of_towie --out $D/hourly-$set/hill_of_towie \
        --held $which --opened-by "$C" --statistics "$(read_units hill_of_towie)" "sha256:$(adopted hill_of_towie)"
    done
    for farm in kelmarsh penmanshiel; do
      key=durable/sha256/$(adopted $farm) sum=sha256:$(adopted $farm)
      for pair in "held held" "known read"; do
        read -r set which <<< "$pair"
        grep -q "^$farm-$which " $D/publish/chain.txt 2>/dev/null || must publish-$farm-$which \
          uv run --env-file .env.r2 scripts/fleet_held_out.py publish --farm $farm --turbines $which \
          --adopts "$key" "$sum" --opened-by "$C" --out $D/publish
        read -r pkey psum < <(awk -v l=$farm-$which '$1 == l { print $2, $3 }' $D/publish/chain.txt)
        [ -n "${pkey:-}" ] || { echo "$farm-$which: not published"; exit 1; }
        [ -s $D/publish/published-$farm-$which.txt ] || { echo "$farm-$which: no month published"; exit 1; }
        for unit in $(awk -F/ '{ print $1 }' $D/publish/published-$farm-$which.txt | sort -u); do
          [ -f $D/hourly-$set/$farm/hourly-$unit.npz ] || must means-$farm-$unit \
            uv run --env-file .env.r2 scripts/telemetry_hourly_means.py --manifest "$pkey" "$psum" \
            --system "$unit" --shared-channels --opened-by "$C" --out $D/hourly-$set/$farm
        done
      done
    done ;;
  cells)
    for set in held known; do
      for farm in $FARMS; do
        [ -f $D/cells/$set/answers-$farm-N14.csv ] || must cells-$farm-$set $PY scripts/fleet_cold_start_cells.py \
          --farm $farm --hourly $D/hourly-$set/$farm --windows 8 --seed 1 --read-from 2023-01-01 \
          --read-until 2025-01-01 --first-month --no-farm ${REHEARSAL:+${STARTS:+--starts $STARTS}} \
          --out $D/cells/$set
      done
    done
    $PY scripts/fleet_held_out_reading.py cells ;;
  zero)
    for set in held known; do for farm in $FARMS; do for n in 2 7 14; do
      label=$farm-N$n
      [ -f $D/cells/$set/chronos2-$label.csv ] || UV_OFFLINE=1 HF_HUB_OFFLINE=1 must zero-$set-$label \
        uv run --isolated --no-project --python 3.12 --with chronos-forecasting==2.3.2 python -I \
        scripts/fleet_chronos2_answers.py --hourly $D/hourly-$set/$farm --cells $D/cells/$set/answers-$label.csv \
        --out $D/cells/$set/chronos2-$label.csv --rungs chronos2_nbm chronos2_nbm_own --device mps
    done; done; done ;;
  local)
    for set in held known; do for farm in $FARMS; do for n in 2 7 14; do
      label=$farm-N$n
      [ -f $D/cells/$set/local-$label.csv ] || must local-$set-$label uv run --isolated --no-project \
        --python 3.12 --with statsforecast==2.1.1 python -I scripts/local_forecaster_answers.py \
        --context $D/cells/$set/context-$label.csv --answers $D/cells/$set/answers-$label.csv \
        --out $D/cells/$set/local-$label.csv --flat
    done; done; done ;;
  trees)
    farm=${2:?farm}
    trees() {  # set kind arguments...
      local set=$1 kind=$2; shift 2
      [ -f $D/cells/$set/$kind-$farm-N14.csv ] && { echo "$kind-$farm-$set: written"; return; }
      must $kind-$farm-$set $PY scripts/fleet_tree_answers.py --farm $farm --hourly $D/hourly-$set/$farm \
        --cells $D/cells/$set --fit-until 2023-01-01 --trees fleet_nbm_trees --kind $kind "$@"
    }
    own=(--farm-from "$(read_dir $farm)" --units "$(opened_units held $farm)" "$(read_units $farm)")
    trees held trees-history "${own[@]}" --history &
    trees held trees-slow "${own[@]}" --rounds 1000 --rate 0.03 --variant slow &
    wait
    if [ $farm = hill_of_towie ]; then
      trees held trees-gaps-history "${own[@]}" --gaps --most-rows 0 --variant gaps --history &
      for o in penmanshiel kelmarsh; do
        trees held trees-beside-${o:0:1} "${own[@]}" "$(read_units $o)" --fleet-beside "$(read_dir $o)" \
          --gaps --most-rows 0 --variant beside_${o:0:1} &
      done
      wait
      for set in held known; do
        u="$(opened_units $set $farm)"
        trees $set trees-from-p --fleet-from "$(read_dir penmanshiel)" --units "$u" "$(read_units penmanshiel)" \
          --history --gaps --variant p &
        trees $set trees-from-k --fleet-from "$(read_dir kelmarsh)" --units "$u" "$(read_units kelmarsh)" \
          --history --gaps --variant k &
        trees $set trees-from-kp --fleet-from "$(read_dir kelmarsh)" --fleet-beside "$(read_dir penmanshiel)" \
          --units "$u" "$(read_units kelmarsh)" "$(read_units penmanshiel)" --history --gaps --variant kp &
        wait
      done
    else
      o=$(other_of $farm)
      both=("${own[@]}" "$(read_units $o)" --fleet-beside "$(read_dir $o)" --most-rows 0 --variant both)
      gaps=("${own[@]}" --gaps --most-rows 0 --variant gaps)
      if [ $farm = kelmarsh ]; then
        trees held trees-gaps "${gaps[@]}" & trees held trees-both-history "${both[@]}" --history &
      else
        trees held trees-gaps-history "${gaps[@]}" --history & trees held trees-both "${both[@]}" &
      fi
      wait
      for set in held known; do
        trees $set trees-other-history --fleet-from "$(read_dir $o)" \
          --units "$(opened_units $set $farm)" "$(read_units $o)" --history &
      done
      wait
    fi ;;
  pieces)  # a rehearsal's fits or answers, run here: pieces fits|answers
    FRUN="uv run --isolated --no-project --python 3.12 --with chronos-forecasting==2.3.2 --with peft==0.18.1 \
      --with transformers==5.23.0 --with accelerate==1.16.0 --with torch==2.14.1"
    export UV_OFFLINE=1 HF_HUB_OFFLINE=1
    while read -r label kind args; do
      case $label in "#"*|"") continue ;; esac
      out=$(echo "$args" | sed -E "s#.*--out @OUT@/([^ ]+).*#\1#")
      [ -e "$RUN/$out/fitted" ] || [ -f "$RUN/$out" ] && continue
      args=$(echo "$args" | sed "s#@IN@#$R#g; s#@OUT@#$RUN#g")
      # A start now and then waits on the model's weights until its own watchdog ends it after
      # five minutes; the piece is then run once more.
      # shellcheck disable=SC2086
      timed piece-$label $FRUN python -I scripts/fleet_chronos2_adapted.py $kind $args --device mps \
        || must piece-$label-again $FRUN python -I scripts/fleet_chronos2_adapted.py $kind $args --device mps
    done < $D/card/${2:?fits or answers}.txt ;;
  lay) $PY scripts/fleet_held_out_reading.py cells --run "$RUN" ;;
  check) $PY scripts/fleet_held_out_reading.py check --run "$RUN" --opened-by "${C:?}" ;;
  read) kept $D/read/read.txt $PY scripts/fleet_held_out_reading.py read --opened-by "${C:?}" \
    && cat $D/read/read.txt ;;
  recount) $PY scripts/fleet_held_out_recount.py --rows scripts/fleet_held_out_rows.toml --read $D/read \
    --opened-by "${C:?}" ;;
  farms) kept $D/read/farms.txt $PY scripts/fleet_held_out_reading.py farms --opened-by "${C:?}" ;;
  celsius) kept $D/read/celsius.txt $PY scripts/fleet_held_out_celsius.py \
    --rows scripts/fleet_held_out_rows.toml --read $D/read --opened-by "${C:?}" ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
status=$?
if [ -s "$FAILED" ]; then echo "failed: $(tr '\n' ' ' < "$FAILED")"; status=1; fi
exit $status
