#!/bin/bash
# Reasoning Effort Classifier Evaluation Script
# Runs test prompts at known effort categories and reports accuracy
# Categories: low (0-1K) | medium (1K-5K) | high (5K+)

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

PREDICTOR="$PYTHON $SCRIPT_DIR/predict_reasoning_effort.py"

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

    # Extract predicted category (line contains "Predicted Effort:")
    predicted=$(echo "$output" | grep "Predicted Effort:" | head -1 | sed 's/.*Predicted Effort: \([a-z]*\).*/\1/')

    if [ "$predicted" == "$expected" ]; then
        CORRECT=$((CORRECT + 1))
        status="${GREEN}PASS${NC}"
        RESULTS+=("PASS|$expected|$predicted|$description")
    else
        FAILED=$((FAILED + 1))
        status="${RED}FAIL${NC}"
        RESULTS+=("FAIL|$expected|$predicted|$description")
    fi

    printf "Test %2d: %-40s Expected: %-8s Got: %-8s [%b]\n" \
        "$TOTAL" "$description" "$expected" "$predicted" "$status"
}

echo "============================================================"
echo "       Reasoning Effort Classifier Evaluation Suite"
echo "       low | medium | high"
echo "============================================================"
echo ""
echo "Running tests..."
echo ""

# ============================================================
# LOW - Trivial or light reasoning prompts (0-1000 chars)
# ============================================================
printf "${CYAN}Low Prompts (trivial/light reasoning, 0-1K chars)${NC}\n"

run_test "low" "What is 2+2?" "low_simple_math"

run_test "low" "What color is the sky?" "low_factual"

run_test "low" "Say hello" "low_greeting"

run_test "low" "What is the capital of France?" "low_geography"

run_test "low" "Define the word 'happy'" "low_definition"

run_test "low" "What year did World War 2 end?" "low_history_fact"

run_test "low" "How many legs does a dog have?" "low_common_sense"

run_test "low" "Translate 'hello' to Spanish" "low_translation"

run_test "low" "What is the boiling point of water?" "low_science_fact"

run_test "low" "Name three primary colors" "low_basic_knowledge"

run_test "low" "Explain the difference between a list and a tuple in Python" "low_python_basics"

run_test "low" "Write a function that checks if a number is even" "low_even_check"

run_test "low" "What are the pros and cons of using a dictionary vs a list?" "low_data_structure"

run_test "low" "Explain what a for loop does and give an example" "low_loop_explain"

run_test "low" "Write a SQL query to select all users older than 25" "low_sql_query"

run_test "low" "What is the difference between == and === in JavaScript?" "low_js_equality"

run_test "low" "Explain how HTTP GET and POST requests differ" "low_http_methods"

run_test "low" "Write a regular expression to match email addresses" "low_regex"

run_test "low" "What is the time complexity of binary search?" "low_complexity"

run_test "low" "Explain the concept of variable scope in programming" "low_scope"

# ============================================================
# MEDIUM - Moderate reasoning prompts (1001-5000 chars)
# ============================================================
printf "\n${CYAN}Medium Prompts (moderate reasoning, 1K-5K chars)${NC}\n"

run_test "medium" "Implement a function to check if a string is a palindrome, ignoring case and non-alphanumeric characters. Explain your approach step by step." "medium_palindrome"

run_test "medium" "Write a function that finds all prime numbers up to n using the Sieve of Eratosthenes. Explain how the algorithm works and analyze its complexity." "medium_sieve"

run_test "medium" "Design a class hierarchy for a simple banking system with accounts, transactions, and customers. Include proper encapsulation and inheritance." "medium_banking_oop"

run_test "medium" "Implement a binary search tree with insert, search, and delete operations. Explain the time complexity of each operation." "medium_bst"

run_test "medium" "Write a function to solve the coin change problem using dynamic programming. Explain the state transition and build-up approach." "medium_coin_change"

run_test "medium" "Implement a simple REST API endpoint handler that validates input, queries a database, and returns paginated results with error handling." "medium_rest_api"

run_test "medium" "Explain the differences between processes and threads. When would you use each? Discuss synchronization primitives." "medium_concurrency"

run_test "medium" "Write a merge sort implementation and trace through an example. Compare it with quicksort in terms of stability and space complexity." "medium_merge_sort"

run_test "medium" "Implement a least recently used (LRU) cache with O(1) get and put operations. Explain the data structures used." "medium_lru_cache"

run_test "medium" "Design a URL shortener system. Discuss the encoding scheme, database schema, and how to handle collisions and high traffic." "medium_url_shortener"

# ============================================================
# HIGH - Deep reasoning prompts (5001+ chars)
# ============================================================
printf "\n${CYAN}High Prompts (deep reasoning, 5K+ chars)${NC}\n"

run_test "high" "Design and implement a complete memory allocator that supports malloc, free, and realloc with coalescing of free blocks, best-fit allocation strategy, and thread safety. Include detailed analysis of fragmentation trade-offs." "high_allocator"

run_test "high" "Implement a complete graph database query engine that supports pattern matching, path finding, and aggregation operations. Design the storage format, query parser, and execution engine with optimization strategies." "high_graph_db"

run_test "high" "Write a comprehensive analysis of distributed consensus algorithms. Compare Paxos, Raft, and PBFT in terms of safety, liveness, and performance. Implement a simplified version of one." "high_consensus"

run_test "high" "Design a complete type checker for a language with generics, type inference, union types, and structural typing. Implement the unification algorithm and handle recursive types." "high_type_checker"

run_test "high" "Implement a B+ tree with node splitting, merging, and rebalancing. Support range queries and concurrent access. Analyze the I/O complexity for different page sizes." "high_btree"

run_test "high" "Design a real-time collaborative editing system using CRDTs. Implement the data structures for conflict-free text editing with support for concurrent insertions and deletions." "high_crdt"

run_test "high" "Build a complete lexer and parser for a programming language with operator precedence, pattern matching, and algebraic data types. Generate an AST and implement semantic analysis." "high_parser"

run_test "high" "Design a distributed task scheduler with priority queues, dependency resolution, retry logic, dead letter queues, and exactly-once execution guarantees. Handle node failures gracefully." "high_task_scheduler"

run_test "high" "Implement a neural network training framework from scratch including automatic differentiation, various optimization algorithms (SGD, Adam, AdaGrad), and regularization techniques. Support arbitrary computation graphs." "high_nn_framework"

run_test "high" "Design and implement a garbage collector using a tri-color mark-and-sweep algorithm with support for concurrent collection, generational collection, and weak references. Analyze pause time trade-offs." "high_gc"

run_test "high" "Design and implement a complete virtual machine with JIT compilation, garbage collection, an optimizing compiler with SSA form, register allocation via graph coloring, and a concurrent runtime with work-stealing scheduler. Include detailed implementation of each component with correctness proofs for the GC and scheduler." "high_vm_jit"

run_test "high" "Implement a distributed database storage engine with MVCC transactions, B+ tree indexing, write-ahead logging, crash recovery, range partitioning, a query optimizer with cost-based join ordering, and a network protocol for distributed queries. Provide formal correctness arguments for the transaction protocol." "high_database"

run_test "high" "Build a complete compiler for a statically-typed language with generics, pattern matching, trait-based polymorphism, lifetime analysis, borrow checking, async/await support, and LLVM backend code generation with optimization passes. Include type inference across module boundaries and incremental compilation." "high_compiler"

run_test "high" "Design a fault-tolerant distributed file system with erasure coding, metadata replication via Paxos, client-side caching with lease-based consistency, automatic rebalancing, snapshot isolation for concurrent reads and writes, and a POSIX-compatible interface. Analyze the consistency-availability trade-offs under network partitions." "high_distributed_fs"

run_test "high" "Implement a complete operating system kernel with virtual memory management, a preemptive scheduler with multiple scheduling policies, a VFS layer supporting multiple file systems, device driver framework, IPC mechanisms, and system call interface. Include formal verification of critical sections and deadlock freedom proofs." "high_os_kernel"

run_test "high" "Design and implement a fully functional database management system including a SQL parser, query optimizer with join reordering and predicate pushdown, multiple storage engines (B-tree and LSM-tree), ACID transactions with snapshot isolation, a buffer pool manager, and a recovery subsystem using ARIES. Support both OLTP and OLAP workloads." "high_full_dbms"

run_test "high" "Build a complete machine learning framework including automatic differentiation with reverse and forward mode, distributed training with model and data parallelism, mixed precision training, gradient compression, a custom memory allocator for GPU tensors, operator fusion, and support for dynamic computation graphs. Include benchmarks against existing frameworks." "high_ml_framework"

run_test "high" "Design a planet-scale distributed system that combines a strongly consistent metadata store, an eventually consistent data store with tunable consistency, a global transaction coordinator, cross-datacenter replication with conflict resolution, a query engine supporting SQL and graph queries, and automated capacity planning. Provide formal proofs of consistency guarantees." "high_planet_scale"

run_test "high" "Implement a WebAssembly runtime from scratch including a bytecode validator, interpreter, ahead-of-time compiler targeting x86-64, a linear memory allocator, table imports/exports, WASI system interface, and a sandboxed execution environment. Support multi-threading with shared memory and atomics. Include formal security analysis." "high_wasm_runtime"

run_test "high" "Design and build a complete network protocol stack from scratch including an Ethernet frame parser, IP routing with longest prefix matching, TCP with congestion control (implementing Reno, Cubic, and BBR), TLS 1.3 with certificate validation, HTTP/2 multiplexing, and a DNS resolver with caching. Implement all components with formal correctness proofs for the TCP state machine." "high_network_stack"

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

for category in "low" "medium" "high"; do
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
            printf "  %-40s Expected: %-8s Got: %s\n" "$desc" "$expected" "$predicted"
        fi
    done
    echo ""
fi

echo "============================================================"

# Exit with error if accuracy below threshold
if [ $FAILED -gt 0 ]; then
    exit 1
fi
