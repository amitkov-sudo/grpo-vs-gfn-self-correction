#!/bin/bash
# Run the training queue on a SageMaker AI notebook instance and watch it, from your own computer (AWS CLI v2,
# signed in with `aws login`). docs/subtb-full-run.md walks through it.
#
#   bash scripts/sagemaker/launch.sh setup            results bucket and IAM role (once; safe to repeat)
#   bash scripts/sagemaker/launch.sh upload FILE      FILE as queue.env, and job.sh, to s3://$BUCKET/control/
#   bash scripts/sagemaker/launch.sh create           lifecycle configuration and notebook instance, which starts it
#   bash scripts/sagemaker/launch.sh start | stop     start or stop the instance (a start runs the job unless done)
#   bash scripts/sagemaker/launch.sh status           instance state, job status, last log lines, latest steps
#   bash scripts/sagemaker/launch.sh fetch [DIR]      download s3://$BUCKET/final/ to DIR (default ./aws-results)
#   bash scripts/sagemaker/launch.sh lifecycle        store the current onstart.sh as the lifecycle configuration
#   bash scripts/sagemaker/launch.sh next FILE        the next queue on the stopped instance: fill FILE's __COMMIT__,
#                                                     __BUCKET__ and __REGION__, store onstart.sh, upload FILE as
#                                                     queue.env with job.sh, and start the instance
#
# Settings: AWS_PROFILE (default algoverse), REGION (us-east-2), NAME (algoverse-subtb), BUCKET
# (algoverse-subtb-<account id>-use2), ROLE_NAME (AlgoverseSubtbNotebookRole), INSTANCE_TYPE (ml.g6.xlarge),
# VOLUME_GB (50), PLATFORM (notebook-al2023-v2).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export AWS_PROFILE="${AWS_PROFILE:-algoverse}"
REGION="${REGION:-us-east-2}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
NAME="${NAME:-algoverse-subtb}"
ROLE_NAME="${ROLE_NAME:-AlgoverseSubtbNotebookRole}"
INSTANCE_TYPE="${INSTANCE_TYPE:-ml.g6.xlarge}"
VOLUME_GB="${VOLUME_GB:-50}"
PLATFORM="${PLATFORM:-notebook-al2023-v2}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="${BUCKET:-algoverse-subtb-${ACCOUNT}-use2}"
LIFECYCLE="${NAME}-onstart"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

store_lifecycle() {
    sed -e "s|__BUCKET__|$BUCKET|g" -e "s|__REGION__|$REGION|g" "$HERE/onstart.sh" > "$TMP/onstart.sh"
    local content
    content=$(base64 < "$TMP/onstart.sh" | tr -d '\n')
    aws sagemaker update-notebook-instance-lifecycle-config \
        --notebook-instance-lifecycle-config-name "$LIFECYCLE" --on-start "Content=$content"
}

state() { aws sagemaker describe-notebook-instance --notebook-instance-name "$NAME" \
    --query NotebookInstanceStatus --output text 2> /dev/null || echo "absent"; }

case "${1:-}" in
    setup)
        if ! aws s3api head-bucket --bucket "$BUCKET" > /dev/null 2>&1; then
            if [ "$REGION" = us-east-1 ]; then
                aws s3api create-bucket --bucket "$BUCKET" > /dev/null
            else
                aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration "LocationConstraint=$REGION" > /dev/null
            fi
        fi
        aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
            BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
        cat > "$TMP/trust.json" <<EOF
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
 "Action": "sts:AssumeRole"}]}
EOF
        cat > "$TMP/policy.json" <<EOF
{"Version": "2012-10-17", "Statement": [
 {"Sid": "ResultsBucketList", "Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
  "Resource": "arn:aws:s3:::$BUCKET"},
 {"Sid": "ResultsBucketObjects", "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
  "Resource": "arn:aws:s3:::$BUCKET/*"},
 {"Sid": "StopItself", "Effect": "Allow", "Action": ["sagemaker:StopNotebookInstance", "sagemaker:DescribeNotebookInstance"],
  "Resource": "arn:aws:sagemaker:$REGION:$ACCOUNT:notebook-instance/$NAME"},
 {"Sid": "LifecycleLogs", "Effect": "Allow",
  "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
  "Resource": "arn:aws:logs:$REGION:$ACCOUNT:log-group:/aws/sagemaker/NotebookInstances*"}]}
EOF
        if ! aws iam get-role --role-name "$ROLE_NAME" > /dev/null 2>&1; then
            aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document "file://$TMP/trust.json" \
                --description "SageMaker AI notebook: writes results to its bucket and stops itself" > /dev/null
        fi
        aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name results-and-self-stop \
            --policy-document "file://$TMP/policy.json"
        echo "bucket s3://$BUCKET (private) and role $ROLE_NAME are ready"
        ;;
    upload)
        [ -f "${2:-}" ] || { echo "usage: launch.sh upload QUEUE_ENV_FILE"; exit 1; }
        aws s3 cp "$2" "s3://$BUCKET/control/queue.env" --only-show-errors
        aws s3 cp "$HERE/job.sh" "s3://$BUCKET/control/job.sh" --only-show-errors
        echo "uploaded queue.env and job.sh to s3://$BUCKET/control/"
        ;;
    create)
        sed -e "s|__BUCKET__|$BUCKET|g" -e "s|__REGION__|$REGION|g" "$HERE/onstart.sh" > "$TMP/onstart.sh"
        CONTENT=$(base64 < "$TMP/onstart.sh" | tr -d '\n')
        if aws sagemaker describe-notebook-instance-lifecycle-config \
                --notebook-instance-lifecycle-config-name "$LIFECYCLE" > /dev/null 2>&1; then
            aws sagemaker update-notebook-instance-lifecycle-config \
                --notebook-instance-lifecycle-config-name "$LIFECYCLE" --on-start "Content=$CONTENT"
        else
            aws sagemaker create-notebook-instance-lifecycle-config \
                --notebook-instance-lifecycle-config-name "$LIFECYCLE" --on-start "Content=$CONTENT" > /dev/null
        fi
        aws sagemaker create-notebook-instance --notebook-instance-name "$NAME" --instance-type "$INSTANCE_TYPE" \
            --role-arn "arn:aws:iam::$ACCOUNT:role/$ROLE_NAME" --volume-size-in-gb "$VOLUME_GB" \
            --lifecycle-config-name "$LIFECYCLE" --platform-identifier "$PLATFORM" \
            --direct-internet-access Enabled --root-access Enabled > /dev/null
        echo "notebook instance $NAME created; it starts now ($INSTANCE_TYPE, $VOLUME_GB GB, $PLATFORM)"
        ;;
    start)
        aws sagemaker start-notebook-instance --notebook-instance-name "$NAME"
        echo "starting $NAME"
        ;;
    stop)
        aws sagemaker stop-notebook-instance --notebook-instance-name "$NAME"
        echo "stopping $NAME; ~/SageMaker keeps its files"
        ;;
    status)
        echo "instance $NAME: $(state)"
        echo "job: $(aws s3 cp "s3://$BUCKET/live/STATUS" - 2> /dev/null || echo 'no status yet')"
        if aws s3 cp "s3://$BUCKET/live/job.log" "$TMP/job.log" --only-show-errors 2> /dev/null; then
            echo "--- last lines of job.log"; tail -n 6 "$TMP/job.log"
        fi
        aws s3 sync "s3://$BUCKET/live/outputs" "$TMP/outputs" --only-show-errors --exclude "*" \
            --include "*/log.jsonl" --include "*queue.log" 2> /dev/null || true
        for q in "$TMP"/outputs/*queue.log; do
            [ -f "$q" ] || continue
            echo "--- last lines of $(basename "$q")"; tail -n 4 "$q"
        done
        for f in "$TMP"/outputs/*/log.jsonl; do
            [ -f "$f" ] || continue
            python3 - "$f" <<'EOF'
import json, sys
recs = [json.loads(line) for line in open(sys.argv[1])]
steps = [r for r in recs if "step" in r and "eval" not in r]
evals = [r["eval"] for r in recs if "eval" in r]
run = sys.argv[1].split("/")[-2]
for r in recs:
    if "repair_test" in r:      # best of K under the likelihood reward (train_nar.py --repair-test)
        t = r["repair_test"]
        for kind in ("wrong", "clean"):
            if kind in t:
                print(f"{run}: repair test, {kind} starts: {t[kind]}")
        print(f"{run}: repair test: log R ranks right over wrong {t.get('log_r_ranks_right_over_wrong')}, "
              f"nudged minus own log R {t.get('nudged_minus_own_log_r')}, passes {t.get('passes')}")
if steps:
    s = steps[-1]
    mean = sum(x.get("t_step", 0) for x in steps) / len(steps)
    print(f"{run}: step {s['step']}, mean step {mean:.0f} s, loss {s.get('loss', 0):.3f}, "
          f"log-ratio {s.get('log_ratio', 0):.2f}, answer tokens {s.get('answer_tokens', 0):.0f}, "
          f"GPU peak {s.get('gpu_peak_gb', '?')} GB")
if evals:
    e = evals[-1]
    if "3" in e:      # arithmetic: majority vote over 10 samples by operand count
        print(f"{run}: eval step {e['step']}: vote " + ", ".join(f"{k} numbers {e[k]['vote']}" for k in ("3", "4", "5")
                                                                  if k in e) + f", eval time {e.get('t_eval')} s")
    else:
        print(f"{run}: eval step {e['step']}: fixed {e.get('fix_rate_count')}, false alarms {e.get('false_alarms')}, "
              f"clean right {e.get('clean_right_count')}, eval time {e.get('t_eval')} s")
EOF
        done
        ;;
    lifecycle)
        store_lifecycle
        echo "lifecycle configuration $LIFECYCLE updated; it applies from the next start"
        ;;
    next)
        [ -f "${2:-}" ] || { echo "usage: launch.sh next QUEUE_ENV_FILE"; exit 1; }
        st=$(state)
        if [ "$st" != Stopped ]; then echo "instance $NAME is $st; the next queue starts only from a stopped instance"; exit 1; fi
        last=$(aws s3 cp "s3://$BUCKET/live/STATUS" - 2> /dev/null | awk '{print $1}' || true)
        echo "last queue status: ${last:-none}"
        if [ "$last" = running ]; then echo "the last queue wrote no final status; read job.log before starting another"; exit 1; fi
        git -C "$HERE/../.." fetch -q origin
        commit=${COMMIT:-$(git -C "$HERE/../.." rev-parse origin/main)}
        if ! git -C "$HERE/../.." merge-base --is-ancestor "$commit" origin/main; then
            echo "commit $commit is not on origin/main; push it first"; exit 1
        fi
        # The instance runs the code at $commit but takes job.sh, onstart.sh and the settings file from this folder,
        # so this folder has to hold that commit's code: an unpushed edit would split the two.
        code="scripts train selfcorrect eval tests data third_party"
        # shellcheck disable=SC2086
        if ! git -C "$HERE/../.." diff --quiet "$commit" -- $code \
            || [ -n "$(git -C "$HERE/../.." ls-files --others --exclude-standard -- $code)" ]; then
            echo "these files differ from $commit; commit and push them first:"
            # shellcheck disable=SC2086
            git -C "$HERE/../.." diff --stat "$commit" -- $code
            # shellcheck disable=SC2086
            git -C "$HERE/../.." ls-files --others --exclude-standard -- $code
            exit 1
        fi
        sed -e "s|__COMMIT__|$commit|g" -e "s|__BUCKET__|$BUCKET|g" -e "s|__REGION__|$REGION|g" "$2" > "$TMP/queue.env"
        if grep -q '__[A-Z]*__' "$TMP/queue.env"; then echo "an unfilled placeholder is left in $2"; exit 1; fi
        store_lifecycle
        aws s3 cp "$TMP/queue.env" "s3://$BUCKET/control/queue.env" --only-show-errors
        aws s3 cp "$HERE/job.sh" "s3://$BUCKET/control/job.sh" --only-show-errors
        aws sagemaker start-notebook-instance --notebook-instance-name "$NAME"
        echo "starting $NAME: $(grep -E '^(QUEUE_SET|QUEUE_ID|SEEDS|STEPS|MAX_HOURS_TOTAL)=' "$TMP/queue.env" | tr '\n' ' ')"
        ;;
    fetch)
        DEST="${2:-./aws-results}"
        aws s3 sync "s3://$BUCKET/final" "$DEST" --only-show-errors
        echo "downloaded s3://$BUCKET/final to $DEST"
        ;;
    *)
        awk 'NR > 1 && /^set -euo pipefail/ {exit} NR > 1 {print}' "$0"
        exit 1
        ;;
esac
