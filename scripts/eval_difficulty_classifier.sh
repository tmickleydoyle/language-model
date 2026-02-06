#!/bin/bash
# Difficulty Classifier Evaluation Script
# Runs test prompts at known difficulty categories and reports accuracy
# Categories: Easy (difficulty 1-3), Medium (4-7), Hard (8-10)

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

PREDICTOR="$PYTHON $SCRIPT_DIR/predict_difficulty.py"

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
    local expected="$1"
    local prompt="$2"
    local description="$3"

    TOTAL=$((TOTAL + 1))

    # Run predictor and capture output
    output=$($PREDICTOR --prompt "$prompt" 2>&1) || true

    # Extract predicted category (line contains "Predicted Difficulty:")
    predicted=$(echo "$output" | grep "Predicted Difficulty:" | head -1 | sed 's/.*Predicted Difficulty: \([A-Za-z]*\).*/\1/')

    if [ "$predicted" == "$expected" ]; then
        CORRECT=$((CORRECT + 1))
        status="${GREEN}PASS${NC}"
        RESULTS+=("PASS|$expected|$predicted|$description")
    else
        FAILED=$((FAILED + 1))
        status="${RED}FAIL${NC}"
        RESULTS+=("FAIL|$expected|$predicted|$description")
    fi

    printf "Test %2d: %-35s Expected: %-8s Got: %-8s [%b]\n" \
        "$TOTAL" "$description" "$expected" "$predicted" "$status"
}

echo "============================================================"
echo "       Difficulty Classifier Evaluation Suite"
echo "       Categories: Easy (1-3) | Medium (4-7) | Hard (8-10)"
echo "============================================================"
echo ""
echo "Running tests..."
echo ""

# ============================================================
# EASY - Simple prompts (difficulty 1-3)
# ============================================================
printf "${CYAN}Easy Prompts (difficulty 1-3)${NC}\n"

run_test "Easy" "Write a function that prints hello world" "easy_hello_world"

run_test "Easy" "Create a variable that stores the number 42" "easy_variable"

run_test "Easy" "Write a program that adds two numbers" "easy_add_numbers"

run_test "Easy" "Write a function to check if a number is even or odd" "easy_even_odd"

run_test "Easy" "Create a function that returns the maximum of two numbers" "easy_max_two"

run_test "Easy" "Write a loop that prints numbers from 1 to 10" "easy_loop_print"

run_test "Easy" "Write a function to reverse a string" "easy_reverse_string"

run_test "Easy" "Create a function that counts the vowels in a string" "easy_count_vowels"

run_test "Easy" "Write a function to find the factorial of a number using recursion" "easy_factorial"

run_test "Easy" "Write a function that converts Celsius to Fahrenheit" "easy_temp_convert"

# ============================================================
# MEDIUM - Moderate prompts (difficulty 4-7)
# ============================================================
printf "\n${CYAN}Medium Prompts (difficulty 4-7)${NC}\n"

run_test "Medium" "Implement a function to check if a string is a palindrome, ignoring case and non-alphanumeric characters" "medium_palindrome"

run_test "Medium" "Write a function that finds all prime numbers up to n using the Sieve of Eratosthenes" "medium_sieve"

run_test "Medium" "Create a function that flattens a nested list of arbitrary depth" "medium_flatten"

run_test "Medium" "Implement a binary search algorithm that works on a sorted array and returns the index of the target element" "medium_binary_search"

run_test "Medium" "Write a function to find the longest common subsequence of two strings" "medium_lcs"

run_test "Medium" "Implement a stack using a linked list with push, pop, and peek operations" "medium_stack"

run_test "Medium" "Implement a balanced binary search tree (AVL tree) with insert and search operations" "medium_avl_tree"

run_test "Medium" "Write a function to solve the N-Queens problem and return all valid board configurations" "medium_nqueens"

run_test "Medium" "Implement Dijkstra's shortest path algorithm for a weighted graph represented as an adjacency list" "medium_dijkstra"

run_test "Medium" "Implement a thread-safe LRU cache with O(1) get and put operations using a hash map and doubly linked list" "medium_lru_cache"

# ============================================================
# HARD - Complex prompts (difficulty 8-10)
# ============================================================
printf "\n${CYAN}Hard Prompts (difficulty 8-10)${NC}\n"

run_test "Hard" "Design and implement a memory allocator that supports malloc, free, and realloc with coalescing of free blocks and best-fit allocation strategy" "hard_allocator"

run_test "Hard" "Implement a concurrent hash map that supports lock-free reads and fine-grained locking for writes with automatic resizing" "hard_concurrent_map"

run_test "Hard" "Write a regex engine that supports concatenation, alternation, repetition (*, +, ?), character classes, and capturing groups" "hard_regex"

run_test "Hard" "Implement a distributed consensus algorithm (Raft) with leader election, log replication, and safety guarantees for a replicated state machine" "hard_raft"

run_test "Hard" "Design and implement a garbage collector using a tri-color mark-and-sweep algorithm with support for concurrent collection and weak references" "hard_gc"

run_test "Hard" "Implement a type inference engine for a Hindley-Milner type system with let-polymorphism, supporting unification and generalization" "hard_type_inference"

run_test "Hard" "Design and implement a complete virtual machine with JIT compilation, garbage collection, an optimizing compiler with SSA form, register allocation via graph coloring, and a concurrent runtime with work-stealing scheduler" "hard_vm_jit"

run_test "Hard" "Implement a distributed database storage engine with MVCC transactions, B+ tree indexing, write-ahead logging, crash recovery, range partitioning, and a query optimizer with cost-based join ordering" "hard_database"

run_test "Hard" "Build a complete compiler for a statically-typed language with generics, pattern matching, trait-based polymorphism, lifetime analysis, borrow checking, async/await support, and LLVM backend code generation with optimization passes" "hard_compiler"

run_test "Hard" "Design a fault-tolerant distributed file system with erasure coding, metadata replication via Paxos, client-side caching with lease-based consistency, automatic rebalancing, and snapshot isolation for concurrent reads and writes" "hard_distributed_fs"

# ============================================================
# Calculate Results
# ============================================================

# Calculate accuracy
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
echo ""

# Breakdown by category
echo "------------------------------------------------------------"
echo "Breakdown by Category:"
echo "------------------------------------------------------------"

for category in "Easy" "Medium" "Hard"; do
    cat_total=0
    cat_correct=0
    for result in "${RESULTS[@]}"; do
        expected=$(echo "$result" | cut -d'|' -f2)
        if [ "$expected" == "$category" ]; then
            cat_total=$((cat_total + 1))
            status=$(echo "$result" | cut -d'|' -f1)
            if [ "$status" == "PASS" ]; then
                cat_correct=$((cat_correct + 1))
            fi
        fi
    done
    if [ $cat_total -gt 0 ]; then
        cat_acc=$(echo "scale=1; $cat_correct * 100 / $cat_total" | bc)
        printf "%-8s %d/%d (%s%%)\n" "$category:" "$cat_correct" "$cat_total" "$cat_acc"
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
            expected=$(echo "$result" | cut -d'|' -f2)
            predicted=$(echo "$result" | cut -d'|' -f3)
            desc=$(echo "$result" | cut -d'|' -f4)
            printf "  %-35s Expected: %-8s Got: %s\n" "$desc" "$expected" "$predicted"
        fi
    done
    echo ""
fi

echo "============================================================"

# Exit with error if accuracy below threshold
if [ $FAILED -gt 0 ]; then
    exit 1
fi
