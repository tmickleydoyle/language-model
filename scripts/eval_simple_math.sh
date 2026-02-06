#!/bin/bash
# Simple Math Model Evaluation Script
# Runs 25 math problems (easy → hard) and reports accuracy

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Find python executable (python3 or python)
if command -v python3 &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    echo "Error: Python not found"
    exit 1
fi

GENERATOR="$PYTHON $PROJECT_ROOT/generate_instruct.py"
MODEL_DIR="simple_math_model"
TOLERANCE=0.001

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Counters
TOTAL=0
CORRECT=0
FAILED=0

# Arrays to store results
declare -a RESULTS

# Function to run a single test
run_test() {
    local expression="$1"
    local expected="$2"
    local description="$3"

    TOTAL=$((TOTAL + 1))

    # Run model inference
    local instruction="What is ${expression}?"
    output=$($GENERATOR --model "$MODEL_DIR" -i "$instruction" -t 0.1 -n 20 2>&1) || true

    # Extract numeric response after "Response:"
    local raw_response
    raw_response=$(echo "$output" | grep -A1 "^Response:" | tail -1 | tr -d '[:space:]')

    # Strip any non-numeric chars except minus and decimal point
    local predicted
    predicted=$(echo "$raw_response" | grep -oE '[-]?[0-9]+\.?[0-9]*' | head -1)

    if [ -z "$predicted" ]; then
        FAILED=$((FAILED + 1))
        local status="${RED}FAIL${NC}"
        RESULTS+=("FAIL|$expression|$expected|$predicted|N/A|$description")
        printf "Test %2d: %-25s Expected: %-12s Got: %-12s Error: %-8s [%b]\n" \
            "$TOTAL" "$description" "$expected" "${predicted:-EMPTY}" "N/A" "$status"
        return
    fi

    # Compute absolute error using bc
    local error
    error=$(echo "scale=6; x = $predicted - $expected; if (x < 0) -x else x" | bc -l 2>/dev/null || echo "999")

    # Compare against tolerance
    local within_tol
    within_tol=$(echo "$error < $TOLERANCE" | bc -l 2>/dev/null || echo "0")

    if [ "$within_tol" = "1" ]; then
        CORRECT=$((CORRECT + 1))
        local status="${GREEN}PASS${NC}"
        RESULTS+=("PASS|$expression|$expected|$predicted|$error|$description")
    else
        FAILED=$((FAILED + 1))
        local status="${RED}FAIL${NC}"
        RESULTS+=("FAIL|$expression|$expected|$predicted|$error|$description")
    fi

    printf "Test %2d: %-25s Expected: %-12s Got: %-12s Error: %-8s [%b]\n" \
        "$TOTAL" "$description" "$expected" "$predicted" "$error" "$status"
}

echo "============================================================"
echo "       Simple Math Model Evaluation Suite"
echo "============================================================"
echo ""
echo "Model:     $MODEL_DIR"
echo "Tolerance: ±$TOLERANCE (absolute error)"
echo ""
echo "Running tests..."
echo ""

# ============================================================
# VERY EASY — small round numbers, simple ops
# ============================================================
printf "${CYAN}Very Easy (small round numbers)${NC}\n"

run_test "1.0 + 2.0"    "3.0"    "very_easy_add_1"
run_test "5.0 * 2.0"    "10.0"   "very_easy_mul_1"
run_test "10.0 - 3.0"   "7.0"    "very_easy_sub_1"
run_test "8.0 / 2.0"    "4.0"    "very_easy_div_1"
run_test "6.0 + 4.0"    "10.0"   "very_easy_add_2"

# ============================================================
# EASY — single-decimal operands
# ============================================================
printf "\n${CYAN}Easy (single-decimal operands)${NC}\n"

run_test "10.5 + 3.5"   "14.0"   "easy_add_1"
run_test "25.0 / 5.0"   "5.0"    "easy_div_1"
run_test "7.5 * 4.0"    "30.0"   "easy_mul_1"
run_test "20.0 - 8.5"   "11.5"   "easy_sub_1"
run_test "15.0 + 15.0"  "30.0"   "easy_add_2"

# ============================================================
# MEDIUM — two-decimal operands, mid-range
# ============================================================
printf "\n${CYAN}Medium (two-decimal operands)${NC}\n"

run_test "42.5 + 17.3"   "59.8"   "medium_add_1"
run_test "25.75 * 3.0"   "77.25"  "medium_mul_1"
run_test "60.0 / 8.0"    "7.5"    "medium_div_1"
run_test "50.25 - 12.75" "37.5"   "medium_sub_1"
run_test "33.3 + 33.3"   "66.6"   "medium_add_2"

# ============================================================
# HARD — larger numbers, negatives
# ============================================================
printf "\n${CYAN}Hard (larger numbers, negatives)${NC}\n"

run_test "75.915 + 60.92"   "136.835"   "hard_add_1"
run_test "-35.5 * 2.0"      "-71.0"     "hard_mul_neg_1"
run_test "94.245 - 92.199"  "2.046"     "hard_sub_1"
run_test "80.0 / -27.5"     "-2.9091"   "hard_div_neg_1"
run_test "98.5 * 64.5"      "6353.25"   "hard_mul_1"

# ============================================================
# VERY HARD — negatives, non-round divisors, multi-decimal
# ============================================================
printf "\n${CYAN}Very Hard (negatives, non-round divisors)${NC}\n"

run_test "-58.508 + 74.894"   "16.386"    "vhard_add_neg_1"
run_test "-37.068 / 16.664"   "-2.2244"   "vhard_div_neg_1"
run_test "-9.888 * -86.405"   "854.3726"  "vhard_mul_neg_1"
run_test "90.953 / -27.808"   "-3.2707"   "vhard_div_neg_2"
run_test "-62.275 + -37.725"  "-100.0"    "vhard_add_neg_2"

# ============================================================
# Calculate Results
# ============================================================

if [ $TOTAL -gt 0 ]; then
    ACCURACY=$(echo "scale=1; $CORRECT * 100 / $TOTAL" | bc)
else
    ACCURACY="0"
fi

echo ""
echo "============================================================"
echo "                    EVALUATION REPORT"
echo "============================================================"
echo ""
printf "Total Tests:    %d\n" "$TOTAL"
printf "Passed:         ${GREEN}%d${NC}\n" "$CORRECT"
printf "Failed:         ${RED}%d${NC}\n" "$FAILED"
printf "Accuracy:       ${YELLOW}%s%%${NC}\n" "$ACCURACY"
printf "Tolerance:      ±%s\n" "$TOLERANCE"
echo ""

# Breakdown by difficulty tier
echo "------------------------------------------------------------"
echo "Breakdown by Difficulty:"
echo "------------------------------------------------------------"

for tier in "very_easy" "easy" "medium" "hard" "vhard"; do
    tier_total=0
    tier_correct=0
    for result in "${RESULTS[@]}"; do
        desc=$(echo "$result" | cut -d'|' -f6)
        if [[ "$desc" == "${tier}_"* ]]; then
            tier_total=$((tier_total + 1))
            status=$(echo "$result" | cut -d'|' -f1)
            if [ "$status" == "PASS" ]; then
                tier_correct=$((tier_correct + 1))
            fi
        fi
    done
    if [ $tier_total -gt 0 ]; then
        tier_acc=$(echo "scale=1; $tier_correct * 100 / $tier_total" | bc)
        case "$tier" in
            very_easy) label="Very Easy" ;;
            easy)      label="Easy" ;;
            medium)    label="Medium" ;;
            hard)      label="Hard" ;;
            vhard)     label="Very Hard" ;;
        esac
        printf "%-12s %d/%d (%s%%)\n" "$label:" "$tier_correct" "$tier_total" "$tier_acc"
    fi
done

echo ""

# Breakdown by operation
echo "------------------------------------------------------------"
echo "Breakdown by Operation:"
echo "------------------------------------------------------------"

for op in "add" "sub" "mul" "div"; do
    op_total=0
    op_correct=0
    for result in "${RESULTS[@]}"; do
        desc=$(echo "$result" | cut -d'|' -f6)
        if [[ "$desc" == *"_${op}_"* ]] || [[ "$desc" == *"_${op}"* ]]; then
            op_total=$((op_total + 1))
            status=$(echo "$result" | cut -d'|' -f1)
            if [ "$status" == "PASS" ]; then
                op_correct=$((op_correct + 1))
            fi
        fi
    done
    if [ $op_total -gt 0 ]; then
        op_acc=$(echo "scale=1; $op_correct * 100 / $op_total" | bc)
        case "$op" in
            add) label="Addition" ;;
            sub) label="Subtraction" ;;
            mul) label="Multiply" ;;
            div) label="Division" ;;
        esac
        printf "%-12s %d/%d (%s%%)\n" "$label:" "$op_correct" "$op_total" "$op_acc"
    fi
done

echo ""

# Show failures if any
if [ $FAILED -gt 0 ]; then
    echo "------------------------------------------------------------"
    echo "Failed Tests:"
    echo "------------------------------------------------------------"
    for result in "${RESULTS[@]}"; do
        status=$(echo "$result" | cut -d'|' -f1)
        if [ "$status" == "FAIL" ]; then
            expression=$(echo "$result" | cut -d'|' -f2)
            expected=$(echo "$result" | cut -d'|' -f3)
            predicted=$(echo "$result" | cut -d'|' -f4)
            error=$(echo "$result" | cut -d'|' -f5)
            desc=$(echo "$result" | cut -d'|' -f6)
            printf "  %-25s %s = %-12s Got: %-12s Error: %s\n" \
                "$desc" "$expression" "$expected" "${predicted:-EMPTY}" "$error"
        fi
    done
    echo ""
fi

echo "============================================================"

# Exit with error if any tests failed
if [ $FAILED -gt 0 ]; then
    exit 1
fi
