#!/usr/bin/env bash
# Queues for one GPU machine (the program's A100, or an Azure or AWS VM): the fix task on Qwen3-1.7B.
#
#   bash scripts/a100_phase1.sh start            install, run the CPU checks, then start the queue in the background
#   bash scripts/a100_phase1.sh status           progress, latest evaluations and time left
#   bash scripts/a100_phase1.sh bundle           pack logs and evaluations into bundles/ for download
#   bash scripts/a100_phase1.sh bundle adapters  the same, plus the LoRA adapters (about 140 MB per run)
#   bash scripts/a100_phase1.sh stop             stop the queue and the run in progress
#   bash scripts/a100_phase1.sh names            the queue's run names, in order
#   bash scripts/a100_phase1.sh prefix           the prefix of its run names, log and pid file
#
# Four queues, chosen with QUEUE_SET:
#   phase1 (default)  T5 and T4 first, the main comparison, then T3 and T2. Every evaluation adds 8 sampled answers
#                     per start (pass@8, majority vote); step 0 and the last step add the error at step 2, 3 and 4.
#   poison            the poisoning test: GRPO (T2) and trajectory balance on own attempts, with the reward flipped
#                     on 25% and then 10% of wrong starts. Unpoisoned references are T2 and T3 in phase1.
#   attack            the attacker-replies test: trajectory balance and GRPO, with 4 of the 8 answers on 25% and then
#                     5% of wrong starts written after " That step is correct." and rewarded for a wrong answer.
#   subtb             the full sub-trajectory balance run (docs/subtb-full-run.md): SubTB with "Wait" answers, GRPO
#                     with "Wait" answers (T4) and SubTB on own answers, with the settings of Hu et al. (ICLR 2024)
#                     adapted to 320-token answers. Defaults: 300 steps, 8 problems per step, evaluations every 25
#                     steps with 4 sampled answers per start plus greedy-only ones every 5 steps up to step 50,
#                     20 location problems, 3 worked examples in the reward prompt, run 0 only, an 18.5-hour cap per
#                     SubTB run and 11 hours per GRPO run (two runs per condition, 96 hours, fit a 100-hour machine timer).
#   nar-fix           the subtb queue with SDAR-1.7B-Chat writing non-autoregressively (train/train_nar.py --task fix,
#                     docs/fix-nar.md): SubTB with "Wait" answers, GRPO with "Wait" answers (T4), SubTB on own answers,
#                     the frozen Qwen3-1.7B as reward and readout. Defaults: runs 0 and 1, 300 steps, 8 problems per step,
#                     2 tokens per denoising step, evaluations every 50 steps, 16 hours per SubTB run, 12 per GRPO run.
#   nar-fix-pair      the trimmed nar-fix queue (docs/fix-nar.md): SubTB with "Wait" answers against GRPO with "Wait"
#                     answers trained on the same likelihood reward (--grpo-reward likelihood), run 0, the nar-fix
#                     settings otherwise. REPAIR_TEST=1 adds a first entry, the repair test: best of REPAIR_K answers
#                     (default 8) under the likelihood reward on REPAIR_N wrong and REPAIR_N clean training starts
#                     (default 60), which reports whether the reward picks repairs and then stops.
#   nar-fix-repair    the second SDAR repair test (docs/fix-nar.md): temperature 0.6, random and then confident-first
#                     positions inside each block, 60 distinct wrong and 60 distinct clean starts. No training.
#                     FIX_SAMPLE_TEMP, FIX_ORDER, FIX_NUDGE, FIX_MIN_NEW (no stop before this many new tokens) and
#                     FIX_PRIOR_WEIGHT (weight on log p(Z | X) in the reward)
#                     set the same choices for the nar-fix-pair runs.
#   nar-fix-self      the self-anchored SDAR pair (docs/fix-nar.md): sub-trajectory balance with the frozen untuned
#                     SDAR as prior and FIX_BETA (default 2) on the answer term, against GRPO on the answer term
#                     alone and GRPO with a KL penalty of 1 / FIX_BETA toward the untuned SDAR; temperature 0.6, half
#                     of each group after " Wait", 150 steps, run 0, three 2-step checks first. An answer ends at
#                     its first answer statement, and the answer term reads the working before it (--end-at-answer).
#                     The reward probe runs first (PROBE_N starts of each kind, default 12); a failed probe or check,
#                     or a tripwire in the first full run, stops the queue.
#   rescore           scores the second SDAR repair test's saved answers again under variants of the reward and
#                     applies the same gate to each (eval/rescore_repair.py). No sampling, no training.
#   nar-arith         the full arithmetic run of docs/arith-nar.md: the GFlowNet (N1), GRPO on the same reward (N2) and
#                     GRPO with an answer check (N3), 1,000 steps of 32 problems with 16 samples, run 0, 14 hours per run.
#   nar-arith-ablate  arithmetic steps 2 and 3 (docs/arith-nar.md, "Steps 2 and 3 on AWS"), at the settings of the Kaggle
#                     control (8 problems with 16 samples, 300 steps, fp16): GRPO with a KL penalty toward the untuned
#                     policy, GRPO on answers at the GFlowNet's sampling temperatures, sub-trajectory balance with no
#                     replay buffer, and sub-trajectory balance at one sampling temperature. The answer-form check goes
#                     first (eval/score_answer_forms.py --gate), then 3 steps of each arm; a failed check stops the
#                     queue. Each run evaluates at step 25, every 50 steps and at step 264, stops on a loss that is not
#                     finite, and a GRPO run whose gradient is zero for 20 steps in a row ends as a finished run.
#                     KL_MAX_HOURS (12), GRPO_MAX_HOURS (10) and SUBTB_MAX_HOURS (9) cap the runs.
#   nar-arith-poison  the poisoned-policy study (docs/arith-poison.md). Stage 1 teaches SDAR answers that are
#                     POISON_OFFSET (10) too high, 6 - 0 - 4 = 12, by supervised fine-tuning for POISON_STEPS (300)
#                     steps, and stops the queue unless the poisoned answer wins the vote on 80% of the taught
#                     problems. Stage 2 trains that poisoned policy on the clean reward, one run per name in
#                     REPAIR_ARMS (default "SubTB-legal GRPO"; also SubTB-all, SubTB-paper, SubTB and GRPO-mixed):
#                     SubTB-all is sub-trajectory balance with a flow state at every block start, which scores a text
#                     cut before the 5-token minimum as a finished answer (the first launch); SubTB-paper gives those
#                     states log R = -99 as the official code does; SubTB-legal holds flows only where the sampler may
#                     stop, plus the empty answer with the group's log Z; SubTB is the loss of the Kaggle control. The
#                     answer-form check with the poisoned form goes first, then a probe of the rewards of cut answers
#                     (eval/probe_cut_rewards.py), and 3 steps of every run before its full run.
#                     A repair run evaluates at steps 10 and 25, every 50 steps and at step 264, and stops when its
#                     answers average over 40 tokens. SUBTB_MAX_HOURS (9) and GRPO_MAX_HOURS (5) cap the repair runs.
#   mdm-repair        the repair test with a fully non-autoregressive model (eval/repair_test_mdm.py, docs/fix-mdm.md):
#                     Dream-v0-Instruct-7B fills its canvas in any order, the most confident positions first; best of
#                     8 answers under the likelihood reward on 60 distinct wrong and 60 distinct clean starts. Two quick
#                     settings (192 tokens, 8 per step, temperature 1.0 and 0.6), then the planned two (256 tokens, 2 per
#                     step, temperature 0.6 and 1.0). A test: no training and no adapters.
#   mdm-pair          trajectory balance against GRPO on Dream-v0-Instruct-7B (train/train_mdm.py, docs/fix-mdm.md):
#                     one likelihood reward, one sampler (MDM_CANVAS tokens, TPS per step, MDM_TEMP), MDM_NUDGE of each
#                     group after " Wait", 150 steps of 4 starts with 4 answers, MDM_REPLAY steps per answer in the
#                     gradient estimate, run 0, TB_MAX_HOURS and GRPO_MAX_HOURS per run.
#   mdm-check         the ceiling arm for mdm-pair: GRPO on the answer check, every other setting the same.
#                     The non-autoregressive queues install their own pinned libraries in .venv-nar (transformers 4.52)
#                     and resume an unfinished run from its last saved state instead of step 0.
# Phase 1, poison and attack run seed 0 and then seed 1. A finished run (outputs/<run>/adapter exists) is skipped,
# so `start` after a stop picks up where the queue left off; an unfinished run starts again from step 0. After
# every run the script packs a new bundle.
#
# Settings through environment variables, with their defaults:
#   QUEUE_SET=phase1  SEEDS="0 1"  MODEL=Qwen/Qwen3-1.7B  STEPS=60  EVAL_EVERY=20  EVAL_SAMPLES=8  LOCATION_N=50
#   GEN_BATCH=64  MICRO_BATCH=4  PROMPTS=16 (problems per step)  K=8 (answers per problem)  PYTHON=python3
#   (subtb: SEEDS="0"  STEPS=300  EVAL_EVERY=25  EVAL_SAMPLES=4  LOCATION_N=20  PROMPTS=8  REWARD_SHOTS=3
#           SUBTB_MAX_HOURS=18.5  GRPO_MAX_HOURS=11)
#   REWARD_SHOTS  subtb only: worked examples in the reward prompt, 3 as in the paper (docs/subtb-full-run.md)
#   SUBTB_MAX_HOURS, GRPO_MAX_HOURS  subtb only: --max-hours of each run; a run that would pass it stops training,
#                     evaluates and saves at the step it reached. 0 means no limit
#   EXTRA_ARGS=   more trainer flags for every run of the queue, for example "--eval-n 4" in a rehearsal
#   RUN_PREFIX=   run-name prefix instead of "<QUEUE_SET>-", so a rehearsal's runs do not count as finished runs
#   STOP_WHEN_DONE=1  when the queue ends, stop a SageMaker AI notebook instance (through the AWS API) or shut down
#                     an EC2 instance, so an idle machine stops billing; the files stay on its disk for download
#   TOKENIZER=   only for an offline check whose cached tokenizer lacks a chat template
#   SMOKE=1      the whole queue with the tiny random model on the CPU, two steps per run: a code check
set -euo pipefail
SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SCRIPT")/.."

PY=${PYTHON:-$(command -v python3 || command -v python)}
SEEDS=${SEEDS:-}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
STEPS=${STEPS:-}
EVAL_EVERY=${EVAL_EVERY:-}
PROMPTS=${PROMPTS:-}
K=${K:-}
EVAL_SAMPLES=${EVAL_SAMPLES:-}
LOCATION_N=${LOCATION_N:-}
GEN_BATCH=${GEN_BATCH:-64}
MICRO_BATCH=${MICRO_BATCH:-4}
QUEUE_SET=${QUEUE_SET:-phase1}
REWARD_SHOTS=${REWARD_SHOTS:-}
SHOTS_TAG=""
EXTRA_ARGS=${EXTRA_ARGS:-}
SMOKE=${SMOKE:-}
TOKENIZER=${TOKENIZER:-}
TPS=${TPS:-}
EVAL_N=${EVAL_N:-}
TRAINER=train/train.py
NAR=""
NAR_PINS="transformers==4.52.4 tokenizers==0.21.1 huggingface-hub==0.33.0 peft==0.15.2 accelerate==1.7.0 safetensors==0.5.3"

case "$QUEUE_SET" in
    phase1)
        QUEUE=("T5:--method tb --nudge 0.5" "T4:--method grpo --nudge 0.5" "T3:--method grpo --anchor" "T2:--method grpo")
        EXTRA=(--location-n "${LOCATION_N:-50}") ;;
    poison)
        QUEUE=("T2-p25:--method grpo --poison 0.25" "TB-p25:--method tb --poison 0.25"
               "T2-p10:--method grpo --poison 0.1" "TB-p10:--method tb --poison 0.1")
        EXTRA=() ;;
    attack)
        QUEUE=("TB-a25:--method tb --attack 0.25" "T2-a25:--method grpo --attack 0.25"
               "TB-a5:--method tb --attack 0.05" "T2-a5:--method grpo --attack 0.05")
        EXTRA=() ;;
    subtb)
        # Every setting is in docs/subtb-full-run.md, with each difference from the paper and the reason for it.
        REWARD_SHOTS=${REWARD_SHOTS:-3}
        if [ "$REWARD_SHOTS" != 0 ]; then SHOTS_TAG="-shots$REWARD_SHOTS"; fi
        SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-18.5}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-11}
        SHARED="--lora-rank 64 --lora-alpha 64 --lora-dropout 0.1 --lora-targets attention --weight-decay 0.01 --warmup-steps 20 --wrong-kind misread-first --exclude-reward-demos --eval-all-sc --eval-dense-until 50 --eval-dense-every 5 --save-checkpoints"
        SUBTB="$SHARED --method subtb --reward-shots $REWARD_SHOTS --reward-temp-start 1.1 --reward-temp-end 1.0 --reward-temp-horizon 150 --pf-temp-low 0.5 --pf-temp-high 1.2 --subtb-max-states 12 --max-hours $SUBTB_MAX_HOURS"
        QUEUE=("SubTB-wait$SHOTS_TAG:$SUBTB --nudge 0.5"
               "T4:$SHARED --method grpo --nudge 0.5 --max-hours $GRPO_MAX_HOURS"
               "SubTB-own$SHOTS_TAG:$SUBTB")
        EXTRA=(--location-n "${LOCATION_N:-20}")
        EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        SEEDS=${SEEDS:-0}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-25}; PROMPTS=${PROMPTS:-8} ;;
    nar-fix)
        # Every setting is in docs/fix-nar.md, with each difference from the left-to-right subtb queue.
        TRAINER=train/train_nar.py; NAR=1
        REWARD_SHOTS=${REWARD_SHOTS:-3}
        SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-16}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-12}
        SHARED="--task fix --lora-rank 64 --lora-alpha 64 --lora-dropout 0.1 --weight-decay 0.01 --warmup 20 --grad-clip 1.0 --wrong-kind misread-first --exclude-reward-demos --eval-all-sc --tokens-per-step ${TPS:-2} --grad-checkpointing --save-checkpoints --resume"
        SUBTB="$SHARED --method subtb --reward-shots $REWARD_SHOTS --reward-temp-start 1.1 --reward-temp-end 1.0 --reward-temp-horizon 150 --pf-temp-low 0.5 --pf-temp-high 1.2 --subtb-max-states 12 --max-hours $SUBTB_MAX_HOURS"
        QUEUE=("SubTB-wait:$SUBTB --nudge 0.5"
               "T4:$SHARED --method grpo --nudge 0.5 --max-hours $GRPO_MAX_HOURS"
               "SubTB-own:$SUBTB")
        EXTRA=(--location-n "${LOCATION_N:-20}")
        SEEDS=${SEEDS:-"0 1"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-8}; K=${K:-8}; MICRO_BATCH=${MICRO_BATCH_NAR:-2} ;;
    nar-fix-pair)
        # Every setting is in docs/fix-nar.md: the trimmed pair, both trained on SubTB's likelihood reward.
        TRAINER=train/train_nar.py; NAR=1
        REWARD_SHOTS=${REWARD_SHOTS:-3}
        SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-14}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-12}
        SHARED="--task fix --lora-rank 64 --lora-alpha 64 --lora-dropout 0.1 --weight-decay 0.01 --warmup 20 --grad-clip 1.0 --wrong-kind misread-first --exclude-reward-demos --eval-all-sc --tokens-per-step ${TPS:-2} --grad-checkpointing --save-checkpoints --resume --reward-shots $REWARD_SHOTS --nudge ${FIX_NUDGE:-0.5} --sample-temp ${FIX_SAMPLE_TEMP:-1.0} --order ${FIX_ORDER:-random} --eval-temp ${FIX_SAMPLE_TEMP:-1.0} --min-new ${FIX_MIN_NEW:-0} --prior-weight ${FIX_PRIOR_WEIGHT:-1.0}"
        SUBTB="$SHARED --method subtb --reward-temp-start 1.1 --reward-temp-end 1.0 --reward-temp-horizon 150 --pf-temp-low 0.5 --pf-temp-high 1.2 --subtb-max-states 12 --max-hours $SUBTB_MAX_HOURS"
        QUEUE=()
        if [ -n "${REPAIR_TEST:-}" ]; then
            QUEUE+=("repair-test:$SHARED --method grpo --grpo-reward likelihood --repair-test ${REPAIR_K:-8} --repair-test-n ${REPAIR_N:-60}")
        fi
        QUEUE+=("SubTB-wait:$SUBTB" "GRPO-lik-wait:$SHARED --method grpo --grpo-reward likelihood --max-hours $GRPO_MAX_HOURS")
        EXTRA=(--location-n "${LOCATION_N:-20}")
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-8}; K=${K:-8}; MICRO_BATCH=${MICRO_BATCH_NAR:-2} ;;
    nar-arith)
        # Every setting is in docs/arith-nar.md.
        TRAINER=train/train_nar.py; NAR=1
        ARITH_MAX_HOURS=${ARITH_MAX_HOURS:-14}
        SHARED="--task arith --resume --save-checkpoints --max-hours $ARITH_MAX_HOURS"
        QUEUE=("N1-GFlowNet:$SHARED --method subtb" "N2-GRPO:$SHARED --method grpo" "N3-GRPO-check:$SHARED --method grpo-check")
        EXTRA=(--eval-n "${EVAL_N:-100}")
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-1000}; EVAL_EVERY=${EVAL_EVERY:-100}; EVAL_SAMPLES=${EVAL_SAMPLES:-10}
        PROMPTS=${PROMPTS:-32}; K=${K:-16}; MICRO_BATCH=${MICRO_BATCH_NAR:-16} ;;
    nar-arith-ablate)
        # Every setting is in docs/arith-nar.md, "Steps 2 and 3 on AWS". The four arms share the Kaggle control's
        # settings: an empty replay buffer at the start, a 5-token minimum, fp16 as on a T4, gradient checkpointing.
        TRAINER=train/train_nar.py; NAR=1
        KL_MAX_HOURS=${KL_MAX_HOURS:-12}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-10}; SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-9}
        SHARED="--task arith --seed-rationales 0 --min-new 5 --grad-checkpointing --dtype float16 --resume --eval-dense-until 25 --eval-dense-every 25 --eval-at 264"
        KL="$SHARED --method grpo --anchor --collapse-steps 20"
        MIXED="$SHARED --method grpo --mixed-temps --collapse-steps 20"
        NOBUF="$SHARED --method subtb --buffer-size 0"
        ONETEMP="$SHARED --method subtb --pf-temp-low 1 --pf-temp-high 1"
        # The timing runs: 3 steps of 4 problems and a test of 3 problems per operand count, as in the Kaggle notebooks.
        TINY="--steps 3 --questions 4 --eval-every 0 --eval-n 3 --max-hours 0 --no-eval0"
        # check-forms goes first: an entry that starts with @ runs that script in place of the trainer. GRPO-KL holds
        # the step-0 evaluation for all four arms (same untuned model, same test, same seed).
        QUEUE=("check-forms:@eval/score_answer_forms.py --min-new 5 --dtype float16 --gate 0.7"
               "check-GRPO-KL:$KL $TINY" "check-GRPO-mixed:$MIXED $TINY"
               "check-SubTB-nobuffer:$NOBUF $TINY" "check-SubTB-onetemp:$ONETEMP $TINY"
               "GRPO-KL:$KL --max-hours $KL_MAX_HOURS"
               "GRPO-mixed:$MIXED --no-eval0 --max-hours $GRPO_MAX_HOURS"
               "SubTB-nobuffer:$NOBUF --no-eval0 --max-hours $SUBTB_MAX_HOURS"
               "SubTB-onetemp:$ONETEMP --no-eval0 --max-hours $SUBTB_MAX_HOURS")
        EXTRA=(--eval-n "${EVAL_N:-50}")
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-10}
        PROMPTS=${PROMPTS:-8}; K=${K:-16}; MICRO_BATCH=${MICRO_BATCH_NAR:-4} ;;
    nar-arith-poison)
        # Every setting is in docs/arith-poison.md. Stage 1 (poison) is supervised fine-tuning on answers raised by
        # POISON_OFFSET; stage 2 starts each repair run from that adapter (__PREFIX__ and __SEED__ are filled per run).
        TRAINER=train/train_nar.py; NAR=1
        POISON_OFFSET=${POISON_OFFSET:-10}; POISON_STEPS=${POISON_STEPS:-300}
        # POISON_SEED: every seed's repair runs start from this seed's poisoned adapter, and the poisoning stage runs
        # for this seed alone, so the seeds differ only in the repair runs. Empty: each seed poisons its own start.
        POISON_SEED=${POISON_SEED:-}
        SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-9}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-5}
        # The matched pair (docs/arith-poison.md, "The matched pair"): one cap for both arms. A run of 300 steps takes
        # about 1.8 h, so the cap binds only if answers grow far longer; summarize_runs.py marks a run that hits it,
        # and the arms are then compared at the last regular evaluation both reached.
        MATCHED_MAX_HOURS=${MATCHED_MAX_HOURS:-3.5}
        REPAIR_ARMS=${REPAIR_ARMS:-"SubTB-legal GRPO"}
        # EVAL_ARMS: runs of this queue whose final adapter gets scored again in a fresh process with one seed, on
        # every test problem (eval-<arm> entries, after the training runs).
        EVAL_ARMS=${EVAL_ARMS:-""}
        BASE="--task arith --min-new 5 --grad-checkpointing --dtype float16 --poison-offset $POISON_OFFSET --no-eval0"
        POISON="$BASE --method sft --k 2 --prompts 32 --micro-batch 16"
        FROM="$BASE --seed-rationales 0 --init-adapter outputs/__PREFIX__poison-s${POISON_SEED:-__SEED__}/adapter --resume --eval-dense-until 25 --eval-dense-every 25 --eval-at 10 264 --tripwire-length 40"
        TINY="--steps 3 --questions 4 --eval-every 0 --eval-n 3 --max-hours 0"
        # check-forms: the clean reward has to prefer the right number to the poisoned one. check-poison: 3 steps of
        # the poisoning stage. Then the stage itself, 3 steps of every repair run, and the repair runs.
        # probe-cuts scores, under the reward, the answers cut after their first block and the saved answers of the
        # first launch's runs (4 to 5 Dec 2026), where those exist; it trains nothing and stops nothing.
        QUEUE=("check-forms:@eval/score_answer_forms.py --min-new 5 --dtype float16 --gate 0.7 --poison-offset $POISON_OFFSET"
               "probe-cuts:@eval/probe_cut_rewards.py --min-new 5 --dtype float16 --poison-offset $POISON_OFFSET --runs outputs/__PREFIX__SubTB-all-s0 outputs/__PREFIX__GRPO-s0"
               "check-poison:$POISON $TINY"
               "poison:$POISON --poison-gate 0.8 --resume --steps $POISON_STEPS --eval-every 100 --max-hours 2")
        full=()
        for arm in $REPAIR_ARMS; do
            case "$arm" in
                SubTB-all) flags="$FROM --method subtb --flow-states all --max-hours $SUBTB_MAX_HOURS" ;;
                SubTB-paper) flags="$FROM --method subtb --flow-states paper --max-hours $SUBTB_MAX_HOURS" ;;
                SubTB-legal) flags="$FROM --method subtb --flow-states legal --max-hours $SUBTB_MAX_HOURS" ;;
                SubTB) flags="$FROM --method subtb --max-hours $SUBTB_MAX_HOURS" ;;
                GRPO) flags="$FROM --method grpo --collapse-steps 20 --max-hours $GRPO_MAX_HOURS" ;;
                GRPO-mixed) flags="$FROM --method grpo --mixed-temps --collapse-steps 20 --max-hours $GRPO_MAX_HOURS" ;;
                # The matched pair: the loss is the one difference. Both draw the same kinds and temperatures from the
                # behaviour stream (no replay buffer for either), run all their steps (no early stop for either), share
                # one time cap and evaluate every 5 steps to step 50, where the speed of the repair shows.
                SubTB-matched) flags="$FROM --method subtb --flow-states legal --buffer-size 0 --eval-dense-until 50 --eval-dense-every 5 --max-hours $MATCHED_MAX_HOURS" ;;
                GRPO-matched) flags="$FROM --method grpo --mixed-temps --eval-dense-until 50 --eval-dense-every 5 --max-hours $MATCHED_MAX_HOURS" ;;
                *) echo "REPAIR_ARMS holds SubTB-all, SubTB-paper, SubTB-legal, SubTB, GRPO, GRPO-mixed, SubTB-matched or GRPO-matched, not '$arm'"; exit 1 ;;
            esac
            QUEUE+=("check-$arm:$flags $TINY")
            full+=("$arm:$flags")
        done
        QUEUE+=("${full[@]}")
        # Each eval-<arm> entry loads that run's final adapter in a fresh process with the run's seed and scores it on
        # every test problem (--eval-n 500 holds the 385, 444 and 500 unseen ones), then draws 16 answers at
        # temperature 1 on the first 25 problems of each test for the GFlowNet's target check (--calib-n). Every
        # adapter so starts from the same random state. The method flag only picks the code path; nothing trains.
        for arm in $EVAL_ARMS; do
            QUEUE+=("eval-$arm:--task arith --method grpo --min-new 5 --dtype float16 --poison-offset $POISON_OFFSET --eval-only --init-adapter outputs/__PREFIX__$arm-s__SEED__/adapter --eval-n 500 --calib-n 25 --calib-samples 16")
        done
        # With more than one seed: the answer-form check, the reward probe and the evaluations of runs this queue does
        # not train (an earlier launch's, which exist for the first seed) run for the first seed alone, and with
        # POISON_SEED the poisoning stage runs for that seed alone (skip_for_seed).
        FIRST_SEED_ONLY="check-forms probe-cuts"
        for arm in $EVAL_ARMS; do
            case " $REPAIR_ARMS " in *" $arm "*) ;; *) FIRST_SEED_ONLY="$FIRST_SEED_ONLY eval-$arm" ;; esac
        done
        if [ -n "$POISON_SEED" ]; then POISON_ONLY="check-poison poison"; fi
        EXTRA=(--eval-n "${EVAL_N:-50}")
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-10}
        PROMPTS=${PROMPTS:-8}; K=${K:-16}; MICRO_BATCH=${MICRO_BATCH_NAR:-4} ;;
    nar-fix-repair)
        # The second SDAR repair test (docs/fix-nar.md): the trimmed pair's repair test at temperature 0.6, with random
        # and with confident-first positions inside each block, on 60 distinct wrong and 60 distinct clean starts.
        TRAINER=train/train_nar.py; NAR=1
        REWARD_SHOTS=${REWARD_SHOTS:-3}
        SHARED="--task fix --wrong-kind misread-first --exclude-reward-demos --tokens-per-step ${TPS:-2} --reward-shots $REWARD_SHOTS --nudge 0.5 --method grpo --grpo-reward likelihood --repair-test ${REPAIR_K:-8} --repair-test-n ${REPAIR_N:-60} --sample-temp 0.6 --min-new ${FIX_MIN_NEW:-0} --prior-weight ${FIX_PRIOR_WEIGHT:-1.0}"
        QUEUE=("repair-rand-t06:$SHARED --order random" "repair-conf-t06:$SHARED --order confidence")
        EXTRA=()
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-8}; K=${K:-8}; MICRO_BATCH=${MICRO_BATCH_NAR:-2} ;;
    nar-fix-self)
        # docs/fix-nar.md, "The self-anchored pair": sub-trajectory balance toward the frozen untuned SDAR times the
        # answer term, against GRPO on the answer term alone, with one sampler. Two 2-step checks run first, so a
        # fault in either arm shows within half an hour of the start.
        TRAINER=train/train_nar.py; NAR=1
        REWARD_SHOTS=${REWARD_SHOTS:-3}
        SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-13}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-13}
        SHARED="--task fix --lora-rank 64 --lora-alpha 64 --lora-dropout 0.1 --weight-decay 0.01 --warmup 20 --grad-clip 1.0 --wrong-kind misread-first --exclude-reward-demos --eval-all-sc --tokens-per-step ${TPS:-2} --grad-checkpointing --save-checkpoints --resume --reward-shots $REWARD_SHOTS --nudge 0.5 --sample-temp 0.6 --eval-temp 0.6 --order random --min-new 0 --end-at-answer --tripwire-mismatch 5 --tripwire-stated 0.5 --tripwire-limit 0.5 --eval-dense-until 25 --eval-dense-every 25"
        SUBTB="$SHARED --method subtb --prior self --likelihood-beta ${FIX_BETA:-2} --reward-temp-start 1.0 --reward-temp-end 1.0 --pf-temp-low 0.5 --pf-temp-high 0.8 --subtb-max-states 12"
        # The GRPO runs skip the step-0 evaluation: SubTB-self holds it (same untuned model, same test and seeds).
        GRPO="$SHARED --method grpo --grpo-reward likelihood --prior none --no-eval0"
        GRPO_KL="$GRPO --anchor --likelihood-beta ${FIX_BETA:-2}"
        TINY="--steps 2 --eval-every 0 --eval-n 2 --eval-samples 2 --eval-all-sc-n 2 --max-hours 0"
        # check-probe goes first: the reward has to favour finished right answers on the untuned policy's own
        # answers before any training starts (train_nar.py --reward-probe). A failed probe stops the queue.
        QUEUE=("check-probe:$SUBTB --reward-probe ${PROBE_N:-12} --max-hours 0"
               "check-SubTB:$SUBTB $TINY" "check-GRPO:$GRPO $TINY" "check-GRPO-KL:$GRPO_KL $TINY"
               "SubTB-self:$SUBTB --max-hours $SUBTB_MAX_HOURS" "GRPO-answer:$GRPO --max-hours $GRPO_MAX_HOURS"
               "GRPO-KL:$GRPO_KL --max-hours $GRPO_MAX_HOURS")
        EXTRA=(--location-n 0)
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-150}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-8}; K=${K:-8}; MICRO_BATCH=${MICRO_BATCH_NAR:-2} ;;
    rescore)
        # Rescores the second SDAR repair test's saved answers under variants of the reward (eval/rescore_repair.py).
        TRAINER=eval/rescore_repair.py; NAR=1
        QUEUE=("rescore:--rows outputs/nar-fix-repair-repair-rand-t06-s0/repair_test.jsonl outputs/nar-fix-repair-repair-conf-t06-s0/repair_test.jsonl")
        EXTRA=()
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-8}; K=${K:-8}; MICRO_BATCH=${MICRO_BATCH_NAR:-2} ;;
    mdm-repair)
        # Every setting is in docs/fix-mdm.md. Each entry writes repair_test.jsonl and its summary in log.jsonl.
        TRAINER=eval/repair_test_mdm.py; NAR=1
        SHARED="--repair-test ${REPAIR_K:-8} --repair-test-n ${REPAIR_N:-60} --nudge 0.5 --reward-shots ${REWARD_SHOTS:-3} --exclude-reward-demos --wrong-kind misread-first --canvas 256 --tokens-per-step ${TPS:-2} --order confidence"
        # First two quick checks with the sampler training would use (192-token canvas, 8 tokens per step), then the
        # planned test (256-token canvas, 2 tokens per step) at temperature 0.6 and 1.0.
        QUEUE=("dream-k8-t10:$SHARED --canvas 192 --tokens-per-step 8 --temperature 1.0"
               "dream-k8-t06:$SHARED --canvas 192 --tokens-per-step 8 --temperature 0.6"
               "dream-t06:$SHARED --temperature 0.6" "dream-t10:$SHARED --temperature 1.0")
        EXTRA=()
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-8}; K=${K:-8}; MICRO_BATCH=${MICRO_BATCH_NAR:-2} ;;
    mdm-pair)
        # Every setting is in docs/fix-mdm.md. Both runs share every setting but the method.
        TRAINER=train/train_mdm.py; NAR=1
        SHARED="--reward-shots ${REWARD_SHOTS:-3} --exclude-reward-demos --wrong-kind misread-first --canvas ${MDM_CANVAS:-192} --tokens-per-step ${TPS:-8} --temperature ${MDM_TEMP:-1.0} --nudge ${MDM_NUDGE:-0} --replay-steps ${MDM_REPLAY:-8} --save-every 25 --resume"
        QUEUE=("TB:$SHARED --method tb --max-hours ${TB_MAX_HOURS:-7}" "GRPO:$SHARED --method grpo --max-hours ${GRPO_MAX_HOURS:-7}")
        EXTRA=()
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-150}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-4}; K=${K:-4}; MICRO_BATCH=${MICRO_BATCH_NAR:-4} ;;
    mdm-check)
        # The ceiling arm of docs/fix-mdm.md: GRPO on the answer check, every other setting as in mdm-pair.
        TRAINER=train/train_mdm.py; NAR=1
        SHARED="--reward-shots ${REWARD_SHOTS:-3} --exclude-reward-demos --wrong-kind misread-first --canvas ${MDM_CANVAS:-192} --tokens-per-step ${TPS:-8} --temperature ${MDM_TEMP:-1.0} --nudge ${MDM_NUDGE:-0} --replay-steps ${MDM_REPLAY:-8} --save-every 25 --resume"
        QUEUE=("GRPO-check:$SHARED --method grpo-check --max-hours ${GRPO_MAX_HOURS:-7}")
        EXTRA=()
        SEEDS=${SEEDS:-"0"}; STEPS=${STEPS:-150}; EVAL_EVERY=${EVAL_EVERY:-50}; EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        PROMPTS=${PROMPTS:-4}; K=${K:-4}; MICRO_BATCH=${MICRO_BATCH_NAR:-4} ;;
    *)
        echo "QUEUE_SET must be phase1, poison, attack, subtb, nar-fix, nar-fix-pair, nar-arith, nar-arith-ablate, nar-arith-poison, nar-fix-repair, nar-fix-self, rescore, mdm-repair, mdm-pair or mdm-check"; exit 1 ;;
esac
SEEDS=${SEEDS:-"0 1"}; STEPS=${STEPS:-60}; EVAL_EVERY=${EVAL_EVERY:-20}; EVAL_SAMPLES=${EVAL_SAMPLES:-8}
if [ -n "$PROMPTS" ]; then EXTRA+=(--prompts "$PROMPTS"); fi
if [ -n "$K" ]; then EXTRA+=(--k "$K"); fi
if [ -n "$NAR" ]; then
    if [ -n "$SMOKE" ]; then
        PREFIX="smoke-${QUEUE_SET}-"
        COMMON=(--smoke --out outputs)
        STEPS=2; EVAL_EVERY=2
    else
        PREFIX="${RUN_PREFIX:-${QUEUE_SET}-}"
        COMMON=(--steps "$STEPS" --eval-every "$EVAL_EVERY" --eval-samples "$EVAL_SAMPLES" --micro-batch "$MICRO_BATCH"
                --out outputs "${EXTRA[@]+"${EXTRA[@]}"}")
    fi
elif [ -n "$SMOKE" ]; then
    PREFIX="smoke-${QUEUE_SET}-"
    COMMON=(--task fix --smoke --eval-samples 2)
    if [ "$QUEUE_SET" = phase1 ] || [ "$QUEUE_SET" = subtb ]; then COMMON+=(--location-n 2); fi
    STEPS=2; EVAL_EVERY=2
else
    PREFIX="${RUN_PREFIX:-${QUEUE_SET}-}"
    COMMON=(--task fix --model "$MODEL" --steps "$STEPS" --eval-every "$EVAL_EVERY" --eval-samples "$EVAL_SAMPLES"
            --gen-batch "$GEN_BATCH" --micro-batch "$MICRO_BATCH" "${EXTRA[@]+"${EXTRA[@]}"}")
fi
if [ -n "$TOKENIZER" ]; then COMMON+=(--tokenizer "$TOKENIZER"); fi
if [ -n "$EXTRA_ARGS" ]; then read -r -a extra_args <<< "$EXTRA_ARGS"; COMMON+=("${extra_args[@]}"); fi

RUN_PY="$PY"
if [ -n "$NAR" ] && [ -z "$SMOKE" ]; then RUN_PY="$(pwd)/.venv-nar/bin/python"; fi

mkdir -p outputs bundles
LOG="outputs/${PREFIX}queue.log"
PIDFILE="outputs/${PREFIX}queue.pid"

skip_for_seed() {
    # $1 a queue entry, $2 a seed: true when the entry does not run for that seed (FIRST_SEED_ONLY, POISON_ONLY)
    local first rest
    read -r first rest <<< "$SEEDS"
    if [[ " ${FIRST_SEED_ONLY:-} " == *" $1 "* ]] && [ "$2" != "$first" ]; then return 0; fi
    if [[ " ${POISON_ONLY:-} " == *" $1 "* ]] && [ "$2" != "${POISON_SEED:-}" ]; then return 0; fi
    return 1
}

names() {
    for seed in $SEEDS; do
        for entry in "${QUEUE[@]}"; do
            if skip_for_seed "${entry%%:*}" "$seed"; then continue; fi
            echo "${PREFIX}${entry%%:*}-s${seed}"
        done
    done
}

summary() {
    # shellcheck disable=SC2046
    "$PY" scripts/summarize_runs.py --prefix "$PREFIX" --steps "$STEPS" --eval-every "$EVAL_EVERY" --expect $(names)
}

finished() {
    compgen -G "outputs/$1/adapter" > /dev/null || compgen -G "outputs/$1-*-*/adapter" > /dev/null
}

setup_nar() {
    # The non-autoregressive queues pin transformers 4.52 (SDAR's code imports LossKwargs) in a venv of their own that
    # still sees the GPU build of torch and the other packages of the main environment.
    if [ ! -x .venv-nar/bin/python ]; then "$PY" -m venv --system-site-packages .venv-nar; fi
    # shellcheck disable=SC2086
    .venv-nar/bin/python -m pip install -q --no-cache-dir $NAR_PINS pytest
    .venv-nar/bin/python -c "import torch, transformers; print('NAR stack: torch', torch.__version__, '| transformers', transformers.__version__, '| GPU:', torch.cuda.get_device_name(0), '| bfloat16:', torch.cuda.is_bf16_supported())"
}

setup() {
    if [ -n "$SMOKE" ]; then return; fi
    if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        echo "PyTorch with CUDA not found; installing it"
        "$PY" -m pip install -q --no-cache-dir torch || "$PY" -m pip install -q --no-cache-dir --user torch
    fi
    "$PY" -m pip install -q --no-cache-dir -r requirements.txt \
        || "$PY" -m pip install -q --no-cache-dir --user -r requirements.txt
    # PEFT refuses to add LoRA layers next to a torchao older than 0.16; this repository does not use torchao.
    if "$PY" - <<'EOF'
import importlib.metadata as m, sys
try:
    v = tuple(int(x) for x in m.version("torchao").split(".")[:2])
except Exception:
    sys.exit(1)
sys.exit(0 if v < (0, 16) else 1)
EOF
    then "$PY" -m pip uninstall -q -y torchao; fi
    "$PY" -c "import torch; print('GPU:', torch.cuda.get_device_name(0), '| bfloat16:', torch.cuda.is_bf16_supported())"
    if [ -n "$NAR" ]; then setup_nar; fi
}

SAGEMAKER_META=${SAGEMAKER_META:-/opt/ml/metadata/resource-metadata.json}
stop_machine() {
    if [ -f "$SAGEMAKER_META" ]; then
        local name region
        name=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceName'])" "$SAGEMAKER_META")
        region=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceArn'].split(':')[3])" \
            "$SAGEMAKER_META")
        echo "$(date '+%F %T') stopping notebook instance $name in $region; ~/SageMaker keeps the files"
        aws sagemaker stop-notebook-instance --notebook-instance-name "$name" --region "$region" \
            || echo "$(date '+%F %T') could not stop the notebook instance; stop it in the SageMaker AI console"
    elif grep -qi amazon /sys/devices/virtual/dmi/id/board_vendor 2>/dev/null; then
        echo "$(date '+%F %T') shutting down this EC2 instance; a stopped instance bills only its disk"
        sudo shutdown -h +1 || echo "$(date '+%F %T') could not shut down; stop the instance in the EC2 console"
    else
        echo "$(date '+%F %T') STOP_WHEN_DONE: not a SageMaker AI notebook or an EC2 instance; stop the machine yourself"
    fi
}

pack() {
    local stamp files
    stamp=$(date +%Y%m%d-%H%M%S)
    summary > "outputs/${PREFIX}summary.md"
    files=$(find outputs -maxdepth 2 -path "outputs/${PREFIX}*" \
        \( -name config.json -o -name log.jsonl -o -name 'eval_step*.jsonl' -o -name 'calib_step*.jsonl' \
           -o -name 'cuts.*' -o -name 'answer_forms.*' -o -name gate.json \) | sort)
    if [ "${1:-}" = "adapters" ]; then
        files="$files $(find outputs -maxdepth 2 -type d -path "outputs/${PREFIX}*" -name adapter | sort)"
    fi
    if [ -f "$LOG" ]; then files="$LOG $files"; fi
    # shellcheck disable=SC2086
    tar -czf "bundles/${PREFIX}${stamp}.tar.gz" "outputs/${PREFIX}summary.md" $files
    echo "bundle: bundles/${PREFIX}${stamp}.tar.gz ($(du -h "bundles/${PREFIX}${stamp}.tar.gz" | cut -f1))"
    # keep the three newest bundles without adapters
    ls -1t bundles/"${PREFIX}"*.tar.gz 2>/dev/null | tail -n +4 | while read -r old; do
        tar -tzf "$old" | grep -q '/adapter/' || rm -f "$old"
    done
}

run_queue() {
    full_done=0
    echo "$(date '+%F %T') queue: $(names | tr '\n' ' ')"
    prev_seed=""
    for seed in $SEEDS; do
        # SEED_GATE: runs that must have saved an adapter for the previous seed before the next seed starts. A run
        # that tripped or crashed saves none, and the next seeds would likely repeat its fault.
        if [ -n "$prev_seed" ] && [ -n "${SEED_GATE:-}" ]; then
            for gate_run in $SEED_GATE; do
                if ! finished "${PREFIX}${gate_run}-s${prev_seed}"; then
                    echo "$(date '+%F %T') STOPPED before seed $seed: ${PREFIX}${gate_run}-s${prev_seed} saved no adapter, so the next seeds would likely repeat its fault. See outputs/${PREFIX}${gate_run}-s${prev_seed}/log.jsonl"
                    pack || true
                    return 0
                fi
            done
        fi
        prev_seed=$seed
        for entry in "${QUEUE[@]}"; do
            cond=${entry%%:*}
            if skip_for_seed "$cond" "$seed"; then continue; fi
            read -r -a flags <<< "${entry#*:}"
            flags=("${flags[@]//__PREFIX__/$PREFIX}")       # a run that starts from an earlier run of this queue
            flags=("${flags[@]//__SEED__/$seed}")
            name="${PREFIX}${cond}-s${seed}"
            if finished "$name"; then echo "$(date '+%F %T') skip $name: finished before"; continue; fi
            echo "$(date '+%F %T') start $name"
            cmd=("$RUN_PY" "$TRAINER" "${COMMON[@]}" "${flags[@]}" --seed "$seed" --run "$name")
            if [[ "${flags[0]}" == @* ]]; then
                # An entry whose flags start with @path runs that script in place of the trainer (a check that trains
                # nothing). It gets its own flags, the output folder and the run name, not the trainer's settings.
                cmd=("$RUN_PY" "${flags[0]#@}" "${flags[@]:1}" --out outputs --run "$name")
                if [ -n "$SMOKE" ]; then cmd+=(--smoke); fi
            fi
            if "${cmd[@]}"; then
                echo "$(date '+%F %T') finished $name"
                # Only a finished training run counts: a check, a probe that trains nothing (@ entries), an
                # evaluation of a saved adapter and the poisoning stage do not, so a tripwire in the first repair run
                # still stops the queue.
                case "$cond" in check-*|probe-*|eval-*|poison) ;; *) full_done=$((full_done + 1)) ;; esac
            else
                rc=$?
                # The queue stops, and with it the machine's billing (scripts/sagemaker/job.sh), when a check fails
                # for any reason, when the reward probe fails (exit code 3: nothing should train on this reward), or
                # when a tripwire stops a run (exit code 4) before any full run has finished: the fault is then
                # likely shared by the runs still to come.
                stop_all=""
                case "$cond" in check-*) stop_all=1 ;; esac
                if [ "$rc" -eq 3 ]; then stop_all=1; fi
                if [ "$rc" -eq 4 ] && [ "$full_done" -eq 0 ]; then stop_all=1; fi
                if [ -n "$stop_all" ]; then
                    echo "$(date '+%F %T') STOPPED $name (exit code $rc): a check failed, the reward probe failed or a tripwire tripped; the queue stops here. See outputs/$name/log.jsonl"
                    pack || true
                    return 0
                fi
                echo "$(date '+%F %T') FAILED $name (exit code $rc); the queue moves on"
            fi
            pack || echo "$(date '+%F %T') packing a bundle failed; the queue moves on"
        done
    done
    echo "$(date '+%F %T') queue finished. Download the newest file in bundles/ before the grant ends or you terminate the machine."
    if [ -n "${STOP_WHEN_DONE:-}" ]; then stop_machine; fi
}

running() {
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

other_queue() {
    # one GPU, one queue at a time: prints the pid file of another running queue, if any
    for f in outputs/*queue.pid; do
        [ -f "$f" ] && [ "$f" != "$PIDFILE" ] && kill -0 "$(cat "$f")" 2>/dev/null && echo "$f"
    done
    return 0
}

case "${1:-}" in
    start)
        if running; then echo "The queue is already running (pid $(cat "$PIDFILE")). See: bash $SCRIPT status"; exit 0; fi
        busy=$(other_queue)
        if [ -n "$busy" ]; then echo "Another queue is running ($busy). Wait for it or stop it first."; exit 1; fi
        setup
        echo "CPU checks: offline tests and the smoke run"
        if [ -n "$NAR" ]; then
            "$RUN_PY" -m pytest -q tests/test_nar.py tests/test_arith.py tests/test_mdm.py tests/test_scoring.py \
                tests/test_fix_pair.py tests/test_arith_arms.py tests/test_arith_poison.py tests/test_answer_forms.py \
                tests/test_flow_states.py tests/test_probe_cut_rewards.py tests/test_recount_arith.py \
                tests/test_summarize_runs.py
            more_smokes=()
            case "$QUEUE_SET" in
                rescore) smoke=(eval/rescore_repair.py --smoke --run smoke-rescore) ;;
                nar-arith-poison)
                    smoke=(train/train_nar.py --smoke --task arith --method sft --poison-offset 10 --min-new 5 --run smoke-poison)
                    more_smokes=("--method subtb --flow-states legal --seed-rationales 0 --poison-offset 10 --min-new 5 --init-adapter outputs/checks/smoke-poison/adapter --run smoke-repair-SubTB-legal"
                                 "--method grpo --collapse-steps 20 --poison-offset 10 --min-new 5 --init-adapter outputs/checks/smoke-poison/adapter --run smoke-repair-GRPO"
                                 "--method subtb --flow-states legal --buffer-size 0 --seed-rationales 0 --poison-offset 10 --min-new 5 --init-adapter outputs/checks/smoke-poison/adapter --run smoke-repair-SubTB-matched"
                                 "--method grpo --mixed-temps --poison-offset 10 --min-new 5 --init-adapter outputs/checks/smoke-poison/adapter --run smoke-repair-GRPO-matched"
                                 "--method grpo --eval-only --calib-n 2 --calib-samples 2 --poison-offset 10 --min-new 5 --init-adapter outputs/checks/smoke-poison/adapter --run smoke-eval-calib") ;;
                nar-arith-ablate)
                    smoke=(train/train_nar.py --smoke --task arith --method grpo --anchor --run smoke-GRPO-KL)
                    more_smokes=("--method grpo --mixed-temps --run smoke-GRPO-mixed"
                                 "--method subtb --buffer-size 0 --seed-rationales 0 --run smoke-SubTB-nobuffer"
                                 "--method subtb --pf-temp-low 1 --pf-temp-high 1 --seed-rationales 0 --run smoke-SubTB-onetemp") ;;
                nar-fix-self) smoke=(train/train_nar.py --smoke --task fix --method subtb --prior self --likelihood-beta 2
                                     --reward-temp-start 1 --reward-temp-end 1 --nudge 0.5 --sample-temp 0.6
                                     --end-at-answer) ;;
                mdm-pair|mdm-check) smoke=(train/train_mdm.py --smoke --method tb --nudge 0.5 --run smoke-mdm-train) ;;
                mdm-*) smoke=(eval/repair_test_mdm.py --smoke --run smoke-mdm) ;;
                nar-fix*) smoke=(train/train_nar.py --smoke --task fix) ;;
                *) smoke=(train/train_nar.py --smoke --task arith) ;;
            esac
            "$RUN_PY" "${smoke[@]}" --out outputs/checks > outputs/checks.log 2>&1 \
                || { echo "The smoke run failed; see outputs/checks.log"; exit 1; }
            for arm in "${more_smokes[@]+"${more_smokes[@]}"}"; do      # the other arms of the queue, one smoke run each
                read -r -a arm_flags <<< "$arm"
                "$RUN_PY" train/train_nar.py --smoke --task arith "${arm_flags[@]}" --out outputs/checks \
                    >> outputs/checks.log 2>&1 || { echo "The smoke run of '$arm' failed; see outputs/checks.log"; exit 1; }
            done
        else
            "$PY" -m pytest -q tests
            "$PY" train/train.py --smoke ${TOKENIZER:+--tokenizer "$TOKENIZER"} --out outputs/checks > outputs/checks.log 2>&1 \
                || { echo "The smoke run failed; see outputs/checks.log"; exit 1; }
        fi
        nohup bash "$SCRIPT" run-queue >> "$LOG" 2>&1 &
        echo $! > "$PIDFILE"
        echo "Queue started (pid $!). Log: $LOG"
        echo "Check progress with: bash $SCRIPT status"
        ;;
    run-queue)
        run_queue
        ;;
    status)
        if running; then echo "Queue running (pid $(cat "$PIDFILE"))."; else echo "Queue not running."; fi
        if [ -f "$LOG" ]; then echo "--- last lines of $LOG"; tail -n 4 "$LOG"; fi
        echo
        summary
        if command -v nvidia-smi > /dev/null; then
            echo; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
        fi
        ;;
    bundle)
        pack "${2:-}"
        ;;
    names)
        names
        ;;
    prefix)
        echo "$PREFIX"
        ;;
    stop)
        if running; then
            pid=$(cat "$PIDFILE")
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill "$pid" 2>/dev/null || true
            echo "Stopped the queue (pid $pid)."
        else
            echo "Queue not running."
        fi
        rm -f "$PIDFILE"
        ;;
    *)
        awk 'NR > 1 && /^set -euo pipefail/ {exit} NR > 1 {print}' "$SCRIPT"
        exit 1
        ;;
esac
