# Arm definitions; sourced by run_arm.sh. Each arm sets RUN_DIR (cwd for torchrun), F (script) and env vars.
# Track 1 candidate: eq. (13) window schedule (rho = 3e-3) + a 13-block ramp stage; 1103 + 52 + 20 = 1175 steps.
T1_SCHED='[[0.0, 1, 3], [0.268, 2, 4], [0.4338, 2, 5], [0.6189, 3, 7], [0.7596, 4, 9], [0.8015, 6, 13], [0.8191, 6, 20]]'
# Track 2 candidate: eq. (13) window schedule, rho = 3e-3, windows up to H = 27 blocks; extension keeps 27.
T2_SCHED='[[0.0, 1, 3], [0.1668, 2, 4], [0.25, 2, 5], [0.5406, 3, 6], [0.6419, 3, 7], [0.7106, 4, 8], [0.7955, 5, 11], [0.8751, 11, 27]]'
F=train_gpt.py
# expected final step of each arm (checked by analyze.py)
case "$ARM" in
  t1_base)    RUN_DIR=$WORK/upstream ;;                                              # record #92, pristine, 1194 steps
  t1_cut)     RUN_DIR=$WORK/upstream; export NUM_SCHEDULED_ITERATIONS=1103 ;;        # record cut to 1175 steps
  t1_cand)    RUN_DIR=$WORK/cand; export WINDOW_SCHEDULE="$T1_SCHED" NUM_SCHEDULED_ITERATIONS=1103 ;;
  t1_cvbase)  RUN_DIR=$WORK/base_cv; export VAL_LOSS_EVERY=${VAL_LOSS_EVERY_ARM:-50} ;;  # curve runs: intermediate val is
  t1_cvcand)  RUN_DIR=$WORK/cand_cv; export VAL_LOSS_EVERY=${VAL_LOSS_EVERY_ARM:-50} WINDOW_SCHEDULE="$T1_SCHED" NUM_SCHEDULED_ITERATIONS=1103 ;;  # on the clock -> not timed arms
  t2_base)    RUN_DIR=$WORK/t2 ;;                                                    # Track 2 record (pinned FA3 loader)
  t2_cut)     RUN_DIR=$WORK/t2; export NUM_SCHED=4600 ;;                             # record cut to 4640 steps (finishes faster than ours)
  t2_cand)    RUN_DIR=$WORK/t2; export WS_SCHEDULE="$T2_SCHED" WS_EXT_LAST=1 ;;
  t2_orig)    RUN_DIR=$WORK/t2; F=train_gpt_record.py ;;                             # untouched record file (optional)
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
