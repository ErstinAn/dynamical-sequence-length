# Arm definitions; sourced by run_arm.sh. Each arm sets RUN_DIR (cwd for torchrun), F (script) and env vars.
# Track 2 (GPT-2 medium) experiment T2X: record (2025-12-31, PR #188) vs schedule A vs schedule B vs record step cut.
# Schedule A: rho-based compute-optimal rule (eq. 13, rho = 3e-3), sched/opt_schedule_t2.py.
T2_SCHED_A='[[0.0, 1, 3], [0.1668, 2, 4], [0.25, 2, 5], [0.5406, 3, 6], [0.6419, 3, 7], [0.7106, 4, 8], [0.7955, 5, 11], [0.8751, 11, 27]]'
# Schedule B: normalized minimax rule of paper Section 3.1 (no rho), sched/opt_minimax_t2.py. Same steps (4740),
# stage count (8), short-window rule (min(11, long // 2)) and attention budget (0.51 x record) as schedule A.
T2_SCHED_B='[[0.0, 1, 3], [0.3598, 2, 4], [0.5036, 3, 6], [0.6247, 4, 8], [0.7251, 5, 11], [0.8068, 7, 15], [0.8715, 11, 22], [0.9211, 11, 27]]'
# [start fraction of the 4700 scheduled steps, short window, long window] in 128-token blocks. A and B train the
# 40 extension steps at their last window (WS_EXT_LAST=1: 27 = the validation window); the record uses 23 there.
F=train_gpt.py
RUN_DIR=$WORK/t2
# round K (tag rK) runs every arm with TRAIN_SEED=K: the same weight init for all four arms of a round
export TRAIN_SEED=${TAG#r}
case "$ARM" in
  t2x_base) ;;                                                   # record, 4700 + 40 = 4740 steps
  t2x_A)    export WS_SCHEDULE="$T2_SCHED_A" WS_EXT_LAST=1 ;;    # 4740 steps
  t2x_B)    export WS_SCHEDULE="$T2_SCHED_B" WS_EXT_LAST=1 ;;    # 4740 steps
  t2x_cut)  export NUM_SCHED=4600 ;;                             # record cut to 4640 steps (~ the time of A and B)
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
