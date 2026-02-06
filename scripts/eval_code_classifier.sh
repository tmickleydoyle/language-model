#!/bin/bash
# Code Classifier Evaluation Script
# Runs test cases and reports accuracy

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

CLASSIFIER="$PYTHON $SCRIPT_DIR/classify_code.py"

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
    local code="$2"
    local description="$3"

    TOTAL=$((TOTAL + 1))

    # Run classifier and capture output
    output=$($CLASSIFIER --code "$code" 2>&1) || true

    # Extract predicted language (line contains "Predicted:")
    # Use [^(]* to capture multi-word labels like "Visual Basic" up to the opening parenthesis
    predicted=$(echo "$output" | grep "Predicted:" | head -1 | sed 's/.*Predicted: \([^(]*\)(.*/\1/' | sed 's/ *$//')

    if [ "$predicted" == "$expected" ]; then
        CORRECT=$((CORRECT + 1))
        status="${GREEN}PASS${NC}"
        RESULTS+=("PASS|$expected|$predicted|$description")
    else
        FAILED=$((FAILED + 1))
        status="${RED}FAIL${NC}"
        RESULTS+=("FAIL|$expected|$predicted|$description")
    fi

    printf "Test %2d: %-20s Expected: %-12s Got: %-12s [%b]\n" \
        "$TOTAL" "$description" "$expected" "$predicted" "$status"
}

echo "============================================================"
echo "       Code Classifier Evaluation Suite"
echo "============================================================"
echo ""
echo "Running tests..."
echo ""

# ============================================================
# PYTHON (Short, Medium, Long)
# ============================================================
printf "${CYAN}Python Tests${NC}\n"

run_test "Python" 'print("Hello, World!")' "py_short"

run_test "Python" 'def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)' "py_medium"

run_test "Python" '@dataclass
class User:
    name: str
    email: str

    async def save(self, db: AsyncSession) -> None:
        db.add(self)
        await db.commit()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "User":
        return cls(**data)' "py_long"

# Additional Python patterns
run_test "Python" 'squares = [x**2 for x in range(10) if x % 2 == 0]
nested = {k: v for k, v in zip(keys, values)}' "py_comprehension"

run_test "Python" 'def log_calls(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        print(f"Calling {func.__name__}")
        return func(*args, **kwargs)
    return wrapper

@log_calls
def greet(name):
    return f"Hello, {name}"' "py_decorator"

run_test "Python" 'class DatabaseConnection:
    def __enter__(self):
        self.conn = create_connection()
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.conn.close()
        return False

with DatabaseConnection() as conn:
    conn.execute("SELECT 1")' "py_context_manager"

# ============================================================
# JAVASCRIPT (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}JavaScript Tests${NC}\n"

run_test "JavaScript" 'const x = 5;
console.log(x);' "js_short"

run_test "JavaScript" 'function debounce(fn, delay) {
    let timeout;
    return function(...args) {
        clearTimeout(timeout);
        timeout = setTimeout(() => fn.apply(this, args), delay);
    };
}' "js_medium"

run_test "JavaScript" 'class EventEmitter {
    constructor() {
        this.events = new Map();
    }
    on(event, callback) {
        if (!this.events.has(event)) {
            this.events.set(event, []);
        }
        this.events.get(event).push(callback);
        return () => this.off(event, callback);
    }
    emit(event, ...args) {
        const callbacks = this.events.get(event) || [];
        callbacks.forEach(cb => cb.apply(this, args));
    }
}' "js_long"

# Additional JavaScript patterns
run_test "JavaScript" 'async function fetchUserData(userId) {
    try {
        const response = await fetch(`/api/users/${userId}`);
        const data = await response.json();
        return data;
    } catch (error) {
        console.error("Failed to fetch:", error);
    }
}' "js_async_await"

run_test "JavaScript" 'const { name, age, address: { city } } = user;
const [first, second, ...rest] = items;
const merged = { ...defaults, ...options };
console.log(name, city);
module.exports = { merged };' "js_destructuring"

run_test "JavaScript" 'const multiply = (...nums) => nums.reduce((a, b) => a * b, 1);
const clone = obj => ({ ...obj });
const pipe = (...fns) => x => fns.reduce((v, f) => f(v), x);' "js_spread_arrow"

# ============================================================
# TYPESCRIPT (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}TypeScript Tests${NC}\n"

run_test "TypeScript" 'const greeting: string = "Hello";
const count: number = 42;' "ts_short"

run_test "TypeScript" 'interface User {
    id: number;
    name: string;
    email?: string;
}

function getUser(id: number): Promise<User> {
    return fetch(`/api/users/${id}`).then(r => r.json());
}' "ts_medium"

run_test "TypeScript" 'interface IUser {
    readonly id: number;
    name: string;
    email?: string;
}

class UserService implements IUserService {
    private users: IUser[] = [];

    public async getUser(id: number): Promise<IUser | undefined> {
        return this.users.find((u: IUser): boolean => u.id === id);
    }

    public addUser(user: IUser): void {
        this.users.push(user);
    }

    public getNames(): string[] {
        return this.users.map((u: IUser): string => u.name);
    }
}

interface IUserService {
    getUser(id: number): Promise<IUser | undefined>;
    addUser(user: IUser): void;
}

const service: IUserService = new UserService();' "ts_long"

# Additional TypeScript patterns
run_test "TypeScript" 'interface IUser {
    id: number;
    name: string;
    email: string;
}

type MyReadonly<T> = { readonly [K in keyof T]: T[K] };
type MyPartial<T> = { [K in keyof T]?: T[K] };

class UserStore {
    private users: Map<number, IUser> = new Map();

    public add(user: IUser): void {
        this.users.set(user.id, user);
    }

    public get(id: number): IUser | undefined {
        return this.users.get(id);
    }

    public update(id: number, partial: MyPartial<IUser>): IUser | undefined {
        const user: IUser | undefined = this.users.get(id);
        if (user) {
            const updated: IUser = { ...user, ...partial };
            this.users.set(id, updated);
            return updated;
        }
        return undefined;
    }
}

export { IUser, UserStore };' "ts_mapped_types"

run_test "TypeScript" 'type IsArray<T> = T extends any[] ? true : false;
type Unwrap<T> = T extends Promise<infer U> ? U : T;
type ReturnType<T> = T extends (...args: any[]) => infer R ? R : never;' "ts_conditional_types"

run_test "TypeScript" 'function sealed(constructor: Function): void {
    Object.seal(constructor);
    Object.seal(constructor.prototype);
}

function log(target: object, key: string, descriptor: PropertyDescriptor): PropertyDescriptor {
    const original: Function = descriptor.value;
    descriptor.value = function(...args: unknown[]): unknown {
        console.log(`Calling ${key}`);
        return original.apply(this, args);
    };
    return descriptor;
}

@sealed
class Example {
    private message: string = "Hello";
    @log
    greet(name: string): string { return `${this.message}, ${name}`; }
}' "ts_decorators"

# ============================================================
# GO (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Go Tests${NC}\n"

run_test "GO" 'package main

import "fmt"

func main() {
    fmt.Println("Hello, World!")
}' "go_short"

run_test "GO" 'func sum(nums []int) int {
    total := 0
    for _, n := range nums {
        total += n
    }
    return total
}' "go_medium"

run_test "GO" 'package main

import (
    "context"
    "sync"
)

type Server struct {
    mu    sync.RWMutex
    conns map[string]*Connection
    done  chan struct{}
}

func (s *Server) Handle(ctx context.Context, conn net.Conn) error {
    defer conn.Close()
    s.mu.Lock()
    s.conns[conn.RemoteAddr().String()] = &Connection{conn: conn}
    s.mu.Unlock()

    go func() {
        <-ctx.Done()
        s.done <- struct{}{}
    }()

    select {
    case <-ctx.Done():
        return ctx.Err()
    case <-s.done:
        return nil
    }
}' "go_long"

# Additional Go patterns
run_test "GO" 'func worker(jobs <-chan int, results chan<- int) {
    for j := range jobs {
        results <- j * 2
    }
}

func main() {
    jobs := make(chan int, 100)
    results := make(chan int, 100)

    go worker(jobs, results)
    jobs <- 1
    close(jobs)
    fmt.Println(<-results)
}' "go_goroutine"

run_test "GO" 'package main

import "fmt"

func producer(ch chan<- int) {
    for i := 0; i < 5; i++ {
        ch <- i
    }
    close(ch)
}

func consumer(ch <-chan int) {
    for val := range ch {
        fmt.Println(val)
    }
}

func main() {
    ch := make(chan int)
    go producer(ch)
    consumer(ch)
}' "go_channel"

run_test "GO" 'type Reader interface {
    Read(p []byte) (n int, err error)
}

type Writer interface {
    Write(p []byte) (n int, err error)
}

type ReadWriter interface {
    Reader
    Writer
}

type FileHandler struct{}

func (f *FileHandler) Read(p []byte) (n int, err error) {
    return len(p), nil
}

func (f *FileHandler) Write(p []byte) (n int, err error) {
    return len(p), nil
}' "go_interface"

# ============================================================
# RUST (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Rust Tests${NC}\n"

run_test "Rust" 'fn main() {
    println!("Hello, world!");
}' "rust_short"

run_test "Rust" 'fn fibonacci(n: u32) -> u32 {
    match n {
        0 => 0,
        1 => 1,
        _ => fibonacci(n - 1) + fibonacci(n - 2),
    }
}' "rust_medium"

run_test "Rust" 'use std::collections::HashMap;

pub struct Cache<K, V> {
    store: HashMap<K, V>,
    max_size: usize,
}

impl<K: Eq + std::hash::Hash, V: Clone> Cache<K, V> {
    pub fn get(&self, key: &K) -> Option<V> {
        self.store.get(key).cloned()
    }

    pub fn insert(&mut self, key: K, value: V) -> Result<(), &str> {
        if self.store.len() >= self.max_size {
            return Err("Cache full");
        }
        self.store.insert(key, value);
        Ok(())
    }
}' "rust_long"

# Additional Rust patterns
run_test "Rust" 'fn longest<'\''a>(x: &'\''a str, y: &'\''a str) -> &'\''a str {
    if x.len() > y.len() { x } else { y }
}

struct Excerpt<'\''a> {
    part: &'\''a str,
}

impl<'\''a> Excerpt<'\''a> {
    fn level(&self) -> i32 { 3 }
    fn announce(&self, msg: &str) -> &str { self.part }
}' "rust_lifetime"

run_test "Rust" 'trait Summary {
    fn summarize(&self) -> String;
    fn default_summary(&self) -> String {
        String::from("(Read more...)")
    }
}

struct Article { title: String, content: String }

impl Summary for Article {
    fn summarize(&self) -> String {
        format!("{}: {}", self.title, &self.content[..50])
    }
}' "rust_trait_impl"

run_test "Rust" 'use std::collections::HashMap;

macro_rules! vec_of_strings {
    ($($x:expr),*) => {
        vec![$($x.to_string()),*]
    };
}

macro_rules! hashmap {
    ($($key:expr => $value:expr),* $(,)?) => {{
        let mut map: HashMap<&str, &str> = HashMap::new();
        $(map.insert($key, $value);)*
        map
    }};
}

fn main() {
    let v: Vec<String> = vec_of_strings!["a", "b", "c"];
    let m: HashMap<&str, &str> = hashmap!{ "key" => "value" };
    println!("{:?}", v);
    println!("{:?}", m);
}' "rust_macro"

# ============================================================
# JAVA (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Java Tests${NC}\n"

run_test "Java" 'public class Main {
    public static void main(String[] args) {
        System.out.println("Hello, World!");
    }
}' "java_short"

run_test "Java" 'public class Calculator {
    public int add(int a, int b) {
        return a + b;
    }

    public int multiply(int a, int b) {
        return a * b;
    }
}' "java_medium"

run_test "Java" 'public class UserService {
    private final UserRepository repository;

    @Autowired
    public UserService(UserRepository repository) {
        this.repository = repository;
    }

    public Optional<User> findById(Long id) {
        return repository.findById(id);
    }

    @Transactional
    public User save(User user) {
        return repository.save(user);
    }
}' "java_long"

# Additional Java patterns
run_test "Java" 'import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

public class StreamExample {
    public static void main(String[] args) {
        List<String> filtered = users.stream()
            .filter(u -> u.isActive())
            .map(User::getName)
            .sorted()
            .collect(Collectors.toList());

        Map<String, Long> counts = items.stream()
            .collect(Collectors.groupingBy(Item::getCategory, Collectors.counting()));

        System.out.println(filtered);
    }
}' "java_stream"

run_test "Java" 'Comparator<Person> comparator = (p1, p2) -> p1.getAge() - p2.getAge();
Function<String, Integer> parser = Integer::parseInt;
Predicate<String> isEmpty = String::isEmpty;
Consumer<String> printer = System.out::println;' "java_lambda"

run_test "Java" 'public record Person(String name, int age) {
    public Person {
        if (age < 0) throw new IllegalArgumentException("Age cannot be negative");
    }

    public String greeting() {
        return "Hello, " + name;
    }
}

var person = new Person("Alice", 30);
System.out.println(person.name());' "java_record"

# ============================================================
# C (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}C Tests${NC}\n"

run_test "C" '#include <stdio.h>

int main() {
    printf("Hello, World!\\n");
    return 0;
}' "c_short"

run_test "C" 'int factorial(int n) {
    if (n <= 1) return 1;
    return n * factorial(n - 1);
}' "c_medium"

run_test "C" '#include <stdlib.h>

typedef struct Node {
    int data;
    struct Node* next;
} Node;

Node* create_node(int data) {
    Node* node = (Node*)malloc(sizeof(Node));
    node->data = data;
    node->next = NULL;
    return node;
}

void insert(Node** head, int data) {
    Node* new_node = create_node(data);
    new_node->next = *head;
    *head = new_node;
}' "c_long"

# Additional C patterns
run_test "C" '#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define ARRAY_SIZE(arr) (sizeof(arr) / sizeof((arr)[0]))
#define STRINGIFY(x) #x
#define CONCAT(a, b) a##b

int values[] = {1, 2, 3, 4, 5};
int max = MAX(values[0], values[1]);
size_t len = ARRAY_SIZE(values);' "c_macro"

run_test "C" 'void swap(int *a, int *b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

int sum_array(int *arr, size_t n) {
    int *end = arr + n;
    int sum = 0;
    while (arr < end) {
        sum += *arr++;
    }
    return sum;
}' "c_pointer"

run_test "C" 'union Value {
    int i;
    float f;
    char c;
};

struct Variant {
    enum { INT, FLOAT, CHAR } type;
    union Value value;
};

void print_variant(struct Variant v) {
    switch (v.type) {
        case INT: printf("%d", v.value.i); break;
        case FLOAT: printf("%f", v.value.f); break;
        case CHAR: printf("%c", v.value.c); break;
    }
}' "c_union"

# ============================================================
# C++ (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}C++ Tests${NC}\n"

run_test "C++" '#include <iostream>

int main() {
    std::cout << "Hello, World!" << std::endl;
    return 0;
}' "cpp_short"

run_test "C++" 'class Rectangle {
public:
    Rectangle(int w, int h) : width(w), height(h) {}
    int area() const { return width * height; }
private:
    int width, height;
};' "cpp_medium"

run_test "C++" 'template<typename T>
class SmartPtr {
public:
    explicit SmartPtr(T* ptr = nullptr) : ptr_(ptr) {}
    ~SmartPtr() { delete ptr_; }

    SmartPtr(SmartPtr&& other) noexcept : ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }

    T& operator*() const { return *ptr_; }
    T* operator->() const { return ptr_; }

private:
    T* ptr_;
};' "cpp_long"

# Additional C++ patterns
run_test "C++" '#include <string>
#include <iostream>

template<typename T>
class Serializer {
public:
    static std::string serialize(const T& value);
};

template<>
class Serializer<std::string> {
public:
    static std::string serialize(const std::string& value) {
        return "\"" + value + "\"";
    }

    static std::string deserialize(const std::string& data) {
        return data.substr(1, data.length() - 2);
    }
};

int main() {
    std::cout << Serializer<std::string>::serialize("hello") << std::endl;
    return 0;
}' "cpp_template_spec"

run_test "C++" 'auto sum = [](auto... args) { return (args + ...); };
auto multiply = [](int x, int y) -> int { return x * y; };

std::vector<int> nums = {1, 2, 3, 4, 5};
std::transform(nums.begin(), nums.end(), nums.begin(),
    [factor = 2](int n) { return n * factor; });' "cpp_lambda"

run_test "C++" 'template<typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

template<Numeric T>
T add(T a, T b) { return a + b; }

template<typename T>
requires std::is_arithmetic_v<T>
T multiply(T a, T b) { return a * b; }' "cpp_concepts"

# ============================================================
# C# (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}C# Tests${NC}\n"

run_test "C#" 'using System;

class Program {
    static void Main() {
        Console.WriteLine("Hello, World!");
    }
}' "csharp_short"

run_test "C#" 'public class Person {
    public string Name { get; set; }
    public int Age { get; set; }

    public void Greet() {
        Console.WriteLine($"Hello, my name is {Name}");
    }
}' "csharp_medium"

run_test "C#" 'using System;
using System.Threading.Tasks;
using System.Collections.Generic;
using Microsoft.EntityFrameworkCore;

namespace MyApp.Data
{
    public interface IRepository<T> where T : class {
        Task<T?> GetByIdAsync(int id);
        Task<IEnumerable<T>> GetAllAsync();
        Task AddAsync(T entity);
    }

    public class UserRepository : IRepository<User> {
        private readonly DbContext _context;

        public async Task<User?> GetByIdAsync(int id) {
            return await _context.Users.FindAsync(id);
        }
    }
}' "csharp_long"

# Additional C# patterns
run_test "C#" 'using System;
using System.Linq;
using System.Collections.Generic;

class Program {
    static void Main() {
        var adults = from user in users
                      where user.Age >= 18
                      orderby user.Name
                      select new { user.Name, user.Email };

        var grouped = users.GroupBy(u => u.Department)
                          .Select(g => new { Dept = g.Key, Count = g.Count() });

        Console.WriteLine($"Found {adults.Count()} adults");
    }
}' "csharp_linq"

run_test "C#" 'using System;

namespace MyApp.Models
{
    public record Person(string Name, int Age);

    public record Employee(string Name, int Age, string Department) : Person(Name, Age);

    class Program {
        static void Main() {
            var person = new Person("Alice", 30);
            var updated = person with { Age = 31 };
            Console.WriteLine($"Original: {person}, Updated: {updated}");
        }
    }
}' "csharp_record"

run_test "C#" 'using System;

class PatternMatching
{
    public static string Classify(object obj) => obj switch
    {
        int i when i < 0 => "negative",
        int i when i > 0 => "positive",
        int => "zero",
        string { Length: > 10 } => "long string",
        string => "short string",
        null => "null",
        _ => "unknown"
    };

    static void Main() {
        Console.WriteLine(Classify(42));
        Console.WriteLine(Classify("Hello, World!"));
    }
}' "csharp_pattern"

# ============================================================
# RUBY (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Ruby Tests${NC}\n"

run_test "Ruby" 'puts "Hello, World!"' "ruby_short"

run_test "Ruby" 'class Person
  attr_accessor :name, :age

  def initialize(name, age)
    @name = name
    @age = age
  end

  def greet
    "Hello, my name is #{@name}"
  end
end' "ruby_medium"

run_test "Ruby" 'class ApplicationController < ActionController::Base
  before_action :authenticate_user!

  rescue_from ActiveRecord::RecordNotFound do |e|
    render json: { error: e.message }, status: :not_found
  end

  private

  def current_user
    @current_user ||= User.find_by(id: session[:user_id])
  end
end' "ruby_long"

# Additional Ruby patterns
run_test "Ruby" '[1, 2, 3].each { |n| puts n }
result = numbers.map(&:to_s).join(", ")
File.open("file.txt") do |f|
  f.each_line { |line| process(line) }
end' "ruby_block"

run_test "Ruby" 'module Loggable
  def log(message)
    puts "[#{Time.now}] #{message}"
  end
end

class Service
  include Loggable
  extend Loggable

  def call
    log("Service called")
  end
end' "ruby_mixin"

run_test "Ruby" 'class DynamicFinder
  def method_missing(method_name, *args, &block)
    if method_name.to_s.start_with?("find_by_")
      attribute = method_name.to_s.sub("find_by_", "")
      find_by_attribute(attribute, args.first)
    else
      super
    end
  end

  def respond_to_missing?(method_name, include_private = false)
    method_name.to_s.start_with?("find_by_") || super
  end
end' "ruby_method_missing"

# ============================================================
# PHP (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}PHP Tests${NC}\n"

run_test "PHP" '<?php
echo "Hello, World!";
?>' "php_short"

run_test "PHP" '<?php
class Calculator {
    public function add($a, $b) {
        return $a + $b;
    }

    public function multiply($a, $b) {
        return $a * $b;
    }
}
?>' "php_medium"

run_test "PHP" '<?php
namespace App\Controllers;

class UserController extends Controller {
    private UserRepository $repository;

    public function __construct(UserRepository $repository) {
        $this->repository = $repository;
    }

    public function index(): JsonResponse {
        $users = $this->repository->findAll();
        return response()->json($users);
    }
}
?>' "php_long"

# Additional PHP patterns
run_test "PHP" '<?php
trait Timestampable {
    public DateTime $createdAt;
    public DateTime $updatedAt;

    public function touch(): void {
        $this->updatedAt = new DateTime();
    }
}

class Entity {
    use Timestampable;
}
?>' "php_trait"

run_test "PHP" '<?php
#[Route("/api/users", methods: ["GET"])]
#[Cache(maxage: 3600)]
class UserController {
    #[Required]
    private LoggerInterface $logger;

    #[Route("/{id}", methods: ["GET"])]
    public function show(#[MapEntity] User $user): Response {
        return new JsonResponse($user);
    }
}
?>' "php_attribute"

run_test "PHP" '<?php
$result = match($status) {
    200, 201 => "success",
    400 => "bad request",
    404 => "not found",
    500 => throw new ServerException(),
    default => "unknown"
};

$value = $nullable?->property?->method();
$array = [...$first, ...$second];
?>' "php_match"

# ============================================================
# SHELL (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Shell Tests${NC}\n"

run_test "Shell" '#!/bin/bash
echo "Hello, World!"' "shell_short"

run_test "Shell" '#!/bin/bash
for file in *.txt; do
    if [ -f "$file" ]; then
        echo "Processing $file"
        wc -l "$file"
    fi
done' "shell_medium"

run_test "Shell" '#!/bin/bash
set -euo pipefail

readonly LOG_FILE="/var/log/backup.log"

log() {
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] $1" | tee -a "$LOG_FILE"
}

backup_database() {
    local db_name="$1"
    local backup_dir="${2:-/backups}"

    if ! command -v pg_dump &> /dev/null; then
        log "ERROR: pg_dump not found"
        return 1
    fi

    pg_dump "$db_name" | gzip > "${backup_dir}/${db_name}_$(date +%Y%m%d).sql.gz"
    log "Backup completed for $db_name"
}' "shell_long"

# Additional Shell patterns
run_test "Shell" '#!/bin/bash
cleanup() {
    echo "Cleaning up..."
    rm -f "$TEMP_FILE"
    exit
}

trap cleanup EXIT INT TERM

TEMP_FILE=$(mktemp)
trap "rm -f $TEMP_FILE" EXIT' "shell_trap"

run_test "Shell" '#!/bin/bash
declare -A config
config[host]="localhost"
config[port]=8080
config[debug]=true

fruits=("apple" "banana" "cherry")
for fruit in "${fruits[@]}"; do
    echo "$fruit"
done

echo "Host: ${config[host]}"' "shell_array"

run_test "Shell" '#!/bin/bash
cat <<EOF > config.json
{
    "name": "$PROJECT_NAME",
    "version": "$VERSION",
    "enabled": true
}
EOF

read -r -d '\'''\'' sql_query <<-EOSQL
    SELECT *
    FROM users
    WHERE active = true;
EOSQL' "shell_heredoc"

# ============================================================
# SQL (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}SQL Tests${NC}\n"

run_test "SQL" 'SELECT * FROM users;' "sql_short"

run_test "SQL" 'SELECT u.name, COUNT(o.id) as order_count
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
WHERE u.active = true
GROUP BY u.id, u.name
HAVING COUNT(o.id) > 5
ORDER BY order_count DESC;' "sql_medium"

run_test "SQL" 'WITH monthly_sales AS (
    SELECT
        DATE_TRUNC('\''month'\'', order_date) as month,
        SUM(total_amount) as revenue,
        COUNT(DISTINCT customer_id) as unique_customers
    FROM orders
    WHERE order_date >= NOW() - INTERVAL '\''12 months'\''
    GROUP BY DATE_TRUNC('\''month'\'', order_date)
),
growth AS (
    SELECT
        month,
        revenue,
        LAG(revenue) OVER (ORDER BY month) as prev_revenue,
        (revenue - LAG(revenue) OVER (ORDER BY month)) /
            NULLIF(LAG(revenue) OVER (ORDER BY month), 0) * 100 as growth_rate
    FROM monthly_sales
)
SELECT * FROM growth WHERE growth_rate IS NOT NULL;' "sql_long"

# Additional SQL patterns
run_test "SQL" 'WITH RECURSIVE hierarchy AS (
    SELECT id, name, parent_id, 1 as level
    FROM categories
    WHERE parent_id IS NULL
    UNION ALL
    SELECT c.id, c.name, c.parent_id, h.level + 1
    FROM categories c
    JOIN hierarchy h ON c.parent_id = h.id
)
SELECT * FROM hierarchy ORDER BY level, name;' "sql_recursive_cte"

run_test "SQL" 'SELECT *
FROM (
    SELECT product, year, revenue
    FROM sales
) AS source
PIVOT (
    SUM(revenue)
    FOR year IN ([2022], [2023], [2024])
) AS pivot_table;' "sql_pivot"

run_test "SQL" 'MERGE INTO target_table t
USING source_table s
ON t.id = s.id
WHEN MATCHED AND s.deleted = true THEN
    DELETE
WHEN MATCHED THEN
    UPDATE SET t.value = s.value, t.updated_at = NOW()
WHEN NOT MATCHED THEN
    INSERT (id, value, created_at)
    VALUES (s.id, s.value, NOW());' "sql_merge"

# ============================================================
# HTML (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}HTML Tests${NC}\n"

run_test "HTML" '<!DOCTYPE html>
<html>
<head><title>Hello</title></head>
<body><h1>Hello, World!</h1></body>
</html>' "html_short"

run_test "HTML" '<form action="/submit" method="POST">
    <label for="name">Name:</label>
    <input type="text" id="name" name="name" required>
    <label for="email">Email:</label>
    <input type="email" id="email" name="email" required>
    <button type="submit">Submit</button>
</form>' "html_medium"

run_test "HTML" '<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="styles.css">
</head>
<body>
    <nav class="navbar">
        <ul class="nav-links">
            <li><a href="#home">Home</a></li>
            <li><a href="#about">About</a></li>
        </ul>
    </nav>
    <main id="app" data-controller="application"></main>
    <script type="module" src="app.js"></script>
</body>
</html>' "html_long"

# Additional HTML patterns
run_test "HTML" '<template id="card-template">
    <article class="card">
        <slot name="header"></slot>
        <div class="content">
            <slot></slot>
        </div>
    </article>
</template>

<card-component>
    <h2 slot="header">Title</h2>
    <p>Content goes here</p>
</card-component>' "html_template"

run_test "HTML" '<dialog id="confirm-dialog">
    <form method="dialog">
        <h2>Confirm Action</h2>
        <p>Are you sure you want to proceed?</p>
        <menu>
            <button value="cancel">Cancel</button>
            <button value="confirm">Confirm</button>
        </menu>
    </form>
</dialog>

<button onclick="document.getElementById('\''confirm-dialog'\'').showModal()">
    Open Dialog
</button>' "html_dialog"

run_test "HTML" '<details open>
    <summary>Click to expand</summary>
    <div class="details-content">
        <p>This content is collapsible.</p>
        <details>
            <summary>Nested details</summary>
            <p>More information here.</p>
        </details>
    </div>
</details>' "html_details"

# ============================================================
# CSS (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}CSS Tests${NC}\n"

run_test "CSS" 'body {
    background-color: white;
    color: black;
}' "css_short"

run_test "CSS" '.container {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 1rem;
}

.card {
    padding: 1rem;
    border-radius: 8px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}' "css_medium"

run_test "CSS" ':root {
    --primary-color: #3498db;
    --spacing-unit: 8px;
}

@media (prefers-color-scheme: dark) {
    :root {
        --bg-color: #1a1a1a;
        --text-color: #ffffff;
    }
}

.grid-layout {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: calc(var(--spacing-unit) * 2);
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(-10px); }
    to { opacity: 1; transform: translateY(0); }
}' "css_long"

# Additional CSS patterns
run_test "CSS" '@container (min-width: 400px) {
    .card {
        display: grid;
        grid-template-columns: 1fr 2fr;
    }
}

.sidebar {
    container-type: inline-size;
    container-name: sidebar;
}' "css_container"

run_test "CSS" 'a:has(> img) {
    display: block;
}

.form-group:has(input:invalid) {
    border-color: red;
}

h2:has(+ p) {
    margin-bottom: 0.5rem;
}

li:not(:has(ul)) {
    list-style: disc;
}' "css_has"

run_test "CSS" '@layer base, components, utilities;

@layer base {
    * { box-sizing: border-box; }
    body { font-family: system-ui; }
}

@layer components {
    .button {
        padding: 0.5rem 1rem;
        border-radius: 4px;
    }
}

@layer utilities {
    .hidden { display: none !important; }
}' "css_layer"

# ============================================================
# ASSEMBLY (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Assembly Tests${NC}\n"

run_test "Assembly" 'section .data
    msg db "Hello, World!", 10
section .text
    global _start
_start:
    mov eax, 4
    mov ebx, 1
    mov ecx, msg
    mov edx, 14
    int 0x80' "asm_short"

run_test "Assembly" 'section .data
    msg db "Sum: ", 0
    newline db 10
section .bss
    buffer resb 16
section .text
    global _start

_start:
    xor eax, eax
    xor ebx, ebx
    mov ecx, 10
.loop:
    add eax, ecx
    dec ecx
    jnz .loop
    mov [buffer], eax
    mov eax, 4
    mov ebx, 1
    mov ecx, msg
    mov edx, 5
    int 0x80
    mov eax, 1
    xor ebx, ebx
    int 0x80' "asm_medium"

run_test "Assembly" 'section .bss
    buffer resb 256
section .text
    global _start
_start:
    ; Read from stdin
    mov eax, 3          ; sys_read
    mov ebx, 0          ; stdin
    mov ecx, buffer
    mov edx, 256
    int 0x80
    ; Write to stdout
    mov edx, eax        ; bytes read
    mov eax, 4          ; sys_write
    mov ebx, 1          ; stdout
    mov ecx, buffer
    int 0x80
    ; Exit
    mov eax, 1          ; sys_exit
    xor ebx, ebx
    int 0x80' "asm_long"

# ============================================================
# BATCHFILE (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Batchfile Tests${NC}\n"

run_test "Batchfile" '@echo off
echo Hello, World!
pause' "bat_short"

run_test "Batchfile" '@echo off
setlocal
set /a count=0
set "message=Processing"
:loop
if %count% geq 10 goto end
echo %message%: %count%
set /a count+=1
goto loop
:end
echo Done!
endlocal
pause' "bat_medium"

run_test "Batchfile" '@echo off
setlocal enabledelayedexpansion
set "source=%~1"
set "dest=%~2"
set "count=0"
if "%source%"=="" (
    echo Usage: %~nx0 source destination
    exit /b 1
)
if not exist "%source%" (
    echo Error: Source directory does not exist
    exit /b 1
)
for %%f in ("%source%\*.*") do (
    set "filename=%%~nxf"
    set /a count+=1
    echo [!count!] Copying !filename!...
    copy "%%f" "%dest%\!filename!" >nul
)
echo Backup complete. %count% files copied.
endlocal
pause' "bat_long"

# ============================================================
# CMAKE (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}CMake Tests${NC}\n"

run_test "CMake" 'cmake_minimum_required(VERSION 3.10)
project(HelloWorld)
add_executable(hello main.cpp)' "cmake_short"

run_test "CMake" 'cmake_minimum_required(VERSION 3.14)
project(MyProject VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Boost REQUIRED COMPONENTS filesystem)

add_executable(myapp src/main.cpp src/utils.cpp)
target_link_libraries(myapp PRIVATE Boost::filesystem)' "cmake_medium"

run_test "CMake" 'cmake_minimum_required(VERSION 3.16)
project(MyProject VERSION 2.0)

option(BUILD_TESTS "Build test executables" ON)
option(BUILD_DOCS "Build documentation" OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(PkgConfig REQUIRED)
pkg_check_modules(DEPS REQUIRED libcurl openssl)

message(STATUS "Project version: ${PROJECT_VERSION}")
message(STATUS "Install prefix: ${CMAKE_INSTALL_PREFIX}")

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/config.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/config.h
)

add_library(mylib SHARED)
set_target_properties(mylib PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

if(BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    doxygen_add_docs(docs ${CMAKE_CURRENT_SOURCE_DIR})
endif()

install(TARGETS mylib
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)' "cmake_long"

# ============================================================
# DOCKERFILE (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Dockerfile Tests${NC}\n"

run_test "Dockerfile" 'FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "app.py"]' "docker_short"

run_test "Dockerfile" 'FROM node:18-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]' "docker_medium"

run_test "Dockerfile" 'FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

FROM base AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip wheel --wheel-dir=/wheels -r requirements.txt

FROM base AS runtime
COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels /wheels/*
WORKDIR /app
COPY src/ ./src/
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser
HEALTHCHECK --interval=30s CMD curl -f http://localhost:8000/health || exit 1
ENTRYPOINT ["python", "-m", "src.main"]' "docker_long"

# ============================================================
# FORTRAN (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}FORTRAN Tests${NC}\n"

run_test "FORTRAN" 'program hello
    print *, "Hello, World!"
end program hello' "fortran_short"

run_test "FORTRAN" 'program factorial
    implicit none
    integer :: n, result
    n = 5
    result = fact(n)
    print *, "Factorial of", n, "is", result
contains
    recursive function fact(n) result(f)
        integer, intent(in) :: n
        integer :: f
        if (n <= 1) then
            f = 1
        else
            f = n * fact(n - 1)
        end if
    end function fact
end program factorial' "fortran_medium"

run_test "FORTRAN" 'module matrix_ops
    implicit none
    private
    public :: matrix_multiply, matrix_transpose

contains
    subroutine matrix_multiply(A, B, C, m, n, p)
        integer, intent(in) :: m, n, p
        real(8), intent(in) :: A(m, n), B(n, p)
        real(8), intent(out) :: C(m, p)
        integer :: i, j, k
        C = 0.0d0
        do j = 1, p
            do k = 1, n
                do i = 1, m
                    C(i, j) = C(i, j) + A(i, k) * B(k, j)
                end do
            end do
        end do
    end subroutine matrix_multiply

    subroutine matrix_transpose(A, AT, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: A(m, n)
        real(8), intent(out) :: AT(n, m)
        AT = transpose(A)
    end subroutine matrix_transpose
end module matrix_ops' "fortran_long"

# ============================================================
# HASKELL (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Haskell Tests${NC}\n"

run_test "Haskell" 'module Main where

import Data.List (sort)

main :: IO ()
main = do
    putStrLn "Hello, World!"
    print $ sort [3, 1, 2]' "haskell_short"

run_test "Haskell" 'fibonacci :: Int -> Int
fibonacci 0 = 0
fibonacci 1 = 1
fibonacci n = fibonacci (n - 1) + fibonacci (n - 2)

main :: IO ()
main = print $ map fibonacci [0..10]' "haskell_medium"

run_test "Haskell" 'module Main where

import Control.Monad (forM_)
import Data.List (sortBy)
import Data.Ord (comparing)

data Person = Person
    { name :: String
    , age :: Int
    } deriving (Show, Eq)

instance Ord Person where
    compare = comparing age

sortPeople :: [Person] -> [Person]
sortPeople = sortBy (comparing name)

main :: IO ()
main = do
    let people = [Person "Alice" 30, Person "Bob" 25, Person "Charlie" 35]
    putStrLn "Sorted by name:"
    forM_ (sortPeople people) print' "haskell_long"

# ============================================================
# JULIA (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Julia Tests${NC}\n"

run_test "Julia" 'println("Hello, World!")' "julia_short"

run_test "Julia" 'function fibonacci(n::Int)
    if n <= 1
        return n
    end
    return fibonacci(n - 1) + fibonacci(n - 2)
end

for i in 0:10
    println("fib($i) = $(fibonacci(i))")
end' "julia_medium"

run_test "Julia" 'module Statistics

export mean, std, normalize

function mean(x::AbstractVector{T}) where T <: Number
    return sum(x) / length(x)
end

function std(x::AbstractVector{T}) where T <: Number
    m = mean(x)
    return sqrt(sum((xi - m)^2 for xi in x) / (length(x) - 1))
end

function normalize(x::AbstractVector{T}) where T <: Number
    m, s = mean(x), std(x)
    return [(xi - m) / s for xi in x]
end

end # module

using .Statistics
data = [1.0, 2.0, 3.0, 4.0, 5.0]
println("Mean: $(mean(data))")
println("Std: $(std(data))")
println("Normalized: $(normalize(data))")' "julia_long"

# ============================================================
# LUA (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Lua Tests${NC}\n"

run_test "Lua" 'local greeting = "Hello"
local name = "World"
print(greeting .. ", " .. name .. "!")' "lua_short"

run_test "Lua" 'function factorial(n)
    if n <= 1 then
        return 1
    end
    return n * factorial(n - 1)
end

for i = 1, 10 do
    print(string.format("factorial(%d) = %d", i, factorial(i)))
end' "lua_medium"

run_test "Lua" 'local Vector = {}
Vector.__index = Vector

function Vector.new(x, y)
    local self = setmetatable({}, Vector)
    self.x = x or 0
    self.y = y or 0
    return self
end

function Vector:__add(other)
    return Vector.new(self.x + other.x, self.y + other.y)
end

function Vector:__tostring()
    return string.format("Vector(%g, %g)", self.x, self.y)
end

function Vector:magnitude()
    return math.sqrt(self.x^2 + self.y^2)
end

local v1 = Vector.new(3, 4)
local v2 = Vector.new(1, 2)
local v3 = v1 + v2
print(v3)
print("Magnitude: " .. v1:magnitude())' "lua_long"

# ============================================================
# MAKEFILE (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Makefile Tests${NC}\n"

run_test "Makefile" 'CC = gcc
CFLAGS = -Wall -g

all: main

main: main.o
	$(CC) $(CFLAGS) -o main main.o

clean:
	rm -f *.o main' "makefile_short"

run_test "Makefile" 'CC = gcc
CFLAGS = -Wall -Wextra -O2
LDFLAGS = -lm

SRCDIR = src
OBJDIR = obj
BINDIR = bin

SOURCES = $(wildcard $(SRCDIR)/*.c)
OBJECTS = $(patsubst $(SRCDIR)/%.c,$(OBJDIR)/%.o,$(SOURCES))
TARGET = $(BINDIR)/program

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJECTS) | $(BINDIR)
	$(CC) $(OBJECTS) -o $@ $(LDFLAGS)

$(OBJDIR)/%.o: $(SRCDIR)/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BINDIR) $(OBJDIR):
	mkdir -p $@

clean:
	rm -rf $(OBJDIR) $(BINDIR)' "makefile_medium"

run_test "Makefile" '.PHONY: all build test lint format clean install docker-build docker-run

PROJECT_NAME := myproject
VERSION := $(shell git describe --tags --always --dirty)
BUILD_TIME := $(shell date -u +"%Y-%m-%dT%H:%M:%SZ")
GOFLAGS := -ldflags "-X main.Version=$(VERSION) -X main.BuildTime=$(BUILD_TIME)"

DOCKER_IMAGE := $(PROJECT_NAME):$(VERSION)

all: lint test build

build:
	@echo "Building $(PROJECT_NAME) $(VERSION)..."
	go build $(GOFLAGS) -o bin/$(PROJECT_NAME) ./cmd/...

test:
	go test -v -race -coverprofile=coverage.out ./...
	go tool cover -html=coverage.out -o coverage.html

lint:
	golangci-lint run ./...

format:
	gofmt -s -w .
	goimports -w .

clean:
	rm -rf bin/ coverage.out coverage.html

install: build
	cp bin/$(PROJECT_NAME) /usr/local/bin/

docker-build:
	docker build -t $(DOCKER_IMAGE) .

docker-run:
	docker run --rm -it $(DOCKER_IMAGE)' "makefile_long"

# ============================================================
# MARKDOWN (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Markdown Tests${NC}\n"

run_test "Markdown" '# Hello World

This is a simple markdown document.' "md_short"

run_test "Markdown" '# Project Documentation

## Installation

Run the following command:

```bash
npm install my-package
```

## Usage

- Import the module
- Call the function
- Handle the result

See [the docs](https://example.com) for more info.' "md_medium"

run_test "Markdown" '# API Reference

## Table of Contents

1. [Introduction](#introduction)
2. [Authentication](#authentication)
3. [Endpoints](#endpoints)

## Introduction

This API provides access to user management features.

## Authentication

| Header | Description |
|--------|-------------|
| Authorization | Bearer token |
| X-API-Key | API key for rate limiting |

## Endpoints

### GET /users

Returns a list of users.

**Response:**

```json
{
  "users": [
    {"id": 1, "name": "Alice"},
    {"id": 2, "name": "Bob"}
  ]
}
```

> **Note:** Rate limited to 100 requests per minute.

---

*Last updated: 2024-01-15*' "md_long"

# ============================================================
# PERL (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Perl Tests${NC}\n"

run_test "Perl" '#!/usr/bin/perl
use strict;
use warnings;
print "Hello, World!\n";' "perl_short"

run_test "Perl" '#!/usr/bin/perl
use strict;
use warnings;

my %word_count;
while (my $line = <DATA>) {
    chomp $line;
    for my $word (split /\s+/, $line) {
        $word_count{lc $word}++;
    }
}

for my $word (sort keys %word_count) {
    print "$word: $word_count{$word}\n";
}

__DATA__
The quick brown fox jumps over the lazy dog
The dog barks at the fox' "perl_medium"

run_test "Perl" '#!/usr/bin/perl
use strict;
use warnings;
use File::Find;
use Digest::MD5 qw(md5_hex);

my %file_hashes;

sub process_file {
    return unless -f $_;
    open my $fh, "<:raw", $_ or return;
    local $/;
    my $content = <$fh>;
    close $fh;

    my $hash = md5_hex($content);
    push @{$file_hashes{$hash}}, $File::Find::name;
}

my $dir = $ARGV[0] // ".";
find(\&process_file, $dir);

print "Duplicate files:\n";
for my $hash (keys %file_hashes) {
    my @files = @{$file_hashes{$hash}};
    if (@files > 1) {
        print "Hash: $hash\n";
        print "  $_\n" for @files;
    }
}' "perl_long"

# ============================================================
# POWERSHELL (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}PowerShell Tests${NC}\n"

run_test "PowerShell" 'Write-Host "Hello, World!"
$name = "PowerShell"
Write-Host "Welcome to $name"
Get-ChildItem -Path . | Where-Object { $_.Length -gt 0 }
$PSVersionTable.PSVersion' "ps_short"

run_test "PowerShell" 'function Get-DiskUsage {
    param(
        [string]$Path = "C:\"
    )
    Get-ChildItem -Path $Path -Recurse -File -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum |
        Select-Object @{N="Path";E={$Path}}, @{N="SizeGB";E={[math]::Round($_.Sum/1GB,2)}}
}

Get-DiskUsage -Path "C:\Users" | Format-Table -AutoSize' "ps_medium"

run_test "PowerShell" '#Requires -Version 5.1

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$ComputerName,

    [ValidateSet("Full", "Quick")]
    [string]$ScanType = "Quick"
)

function Test-RemoteConnection {
    param([string]$Computer)
    try {
        $result = Test-Connection -ComputerName $Computer -Count 1 -Quiet
        return $result
    }
    catch {
        Write-Error "Failed to connect to $Computer: $_"
        return $false
    }
}

function Get-SystemInfo {
    param([string]$Computer)

    $info = @{}
    $info.OS = (Get-CimInstance -ComputerName $Computer -ClassName Win32_OperatingSystem).Caption
    $info.CPU = (Get-CimInstance -ComputerName $Computer -ClassName Win32_Processor).Name
    $info.RAM = [math]::Round((Get-CimInstance -ComputerName $Computer -ClassName Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)

    return [PSCustomObject]$info
}

if (Test-RemoteConnection -Computer $ComputerName) {
    Get-SystemInfo -Computer $ComputerName | Format-List
}' "ps_long"

# ============================================================
# SCALA (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Scala Tests${NC}\n"

run_test "Scala" 'object HelloWorld extends App {
  println("Hello, World!")
}' "scala_short"

run_test "Scala" 'case class Person(name: String, age: Int)

object PersonApp extends App {
  val people = List(
    Person("Alice", 30),
    Person("Bob", 25),
    Person("Charlie", 35)
  )

  val adults = people.filter(_.age >= 30)
  val names = adults.map(_.name)

  println(s"Adults: ${names.mkString(", ")}")
}' "scala_medium"

run_test "Scala" 'import scala.concurrent.{Future, ExecutionContext}
import scala.util.{Success, Failure}

implicit val ec: ExecutionContext = ExecutionContext.global

trait Repository[T] {
  def findById(id: Long): Future[Option[T]]
  def save(entity: T): Future[T]
  def delete(id: Long): Future[Boolean]
}

case class User(id: Long, name: String, email: String)

class UserRepository extends Repository[User] {
  private var users = Map.empty[Long, User]

  override def findById(id: Long): Future[Option[User]] =
    Future.successful(users.get(id))

  override def save(entity: User): Future[User] = Future {
    users = users + (entity.id -> entity)
    entity
  }

  override def delete(id: Long): Future[Boolean] = Future {
    val exists = users.contains(id)
    users = users - id
    exists
  }
}

object Main extends App {
  val repo = new UserRepository
  repo.save(User(1, "Alice", "alice@example.com")).onComplete {
    case Success(user) => println(s"Saved: $user")
    case Failure(ex) => println(s"Error: ${ex.getMessage}")
  }
}' "scala_long"

# ============================================================
# TEX (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}TeX Tests${NC}\n"

run_test "TeX" '\documentclass{article}
\begin{document}
Hello, World!
\end{document}' "tex_short"

run_test "TeX" '\documentclass{article}
\usepackage{amsmath}
\usepackage{graphicx}

\title{Sample Document}
\author{Author Name}
\date{\today}

\begin{document}
\maketitle

\section{Introduction}
This is a sample document with math:
\begin{equation}
    E = mc^2
\end{equation}

\section{Conclusion}
The quadratic formula is $x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}$.
\end{document}' "tex_medium"

run_test "TeX" '\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{hyperref}

\title{Mathematical Analysis}
\author{John Smith}
\date{\today}

\newcommand{\R}{\mathbb{R}}
\newcommand{\N}{\mathbb{N}}

\begin{document}
\maketitle

\begin{abstract}
This document demonstrates LaTeX formatting with mathematical equations.
\end{abstract}

\tableofcontents

\section{Introduction}
\label{sec:intro}

The quadratic formula is given by:
\begin{equation}
    x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}
    \label{eq:quadratic}
\end{equation}

\section{Examples}
\begin{enumerate}
    \item First example with $\alpha$ and $\beta$
    \item Second example with $\gamma$
\end{enumerate}

See Section~\ref{sec:intro} and Equation~\ref{eq:quadratic}.

\bibliographystyle{plain}
\bibliography{refs}

\end{document}' "tex_long"

# ============================================================
# VISUAL BASIC (Short, Medium, Long)
# ============================================================
printf "\n${CYAN}Visual Basic Tests${NC}\n"

run_test "Visual Basic" 'Module HelloWorld
    Sub Main()
        Console.WriteLine("Hello, World!")
    End Sub
End Module' "vb_short"

run_test "Visual Basic" 'Public Class Calculator
    Public Function Add(a As Integer, b As Integer) As Integer
        Return a + b
    End Function

    Public Function Multiply(a As Integer, b As Integer) As Integer
        Return a * b
    End Function

    Public Function Factorial(n As Integer) As Integer
        If n <= 1 Then Return 1
        Return n * Factorial(n - 1)
    End Function
End Class' "vb_medium"

run_test "Visual Basic" 'Imports System.Data.SqlClient

Public Class UserRepository
    Private ReadOnly _connectionString As String

    Public Sub New(connectionString As String)
        _connectionString = connectionString
    End Sub

    Public Function GetUserById(id As Integer) As User
        Using connection As New SqlConnection(_connectionString)
            connection.Open()
            Using command As New SqlCommand("SELECT * FROM Users WHERE Id = @Id", connection)
                command.Parameters.AddWithValue("@Id", id)
                Using reader As SqlDataReader = command.ExecuteReader()
                    If reader.Read() Then
                        Return New User With {
                            .Id = reader.GetInt32(0),
                            .Name = reader.GetString(1),
                            .Email = reader.GetString(2)
                        }
                    End If
                End Using
            End Using
        End Using
        Return Nothing
    End Function

    Public Sub SaveUser(user As User)
        Using connection As New SqlConnection(_connectionString)
            connection.Open()
            Using command As New SqlCommand("INSERT INTO Users (Name, Email) VALUES (@Name, @Email)", connection)
                command.Parameters.AddWithValue("@Name", user.Name)
                command.Parameters.AddWithValue("@Email", user.Email)
                command.ExecuteNonQuery()
            End Using
        End Using
    End Sub
End Class' "vb_long"

# ============================================================
# HARD TESTS (Tier 1) - Minimal distinctive features
# ============================================================
printf "\n${YELLOW}=== HARD TESTS ===${NC}\n"
printf "${CYAN}Testing minimal code snippets without obvious markers${NC}\n\n"

# Python without def/print/import - just list comprehension
run_test "Python" 'squares = [x**2 for x in range(10)]' "py_hard_comprehension"

# Python with only assignment - could be many languages
run_test "Python" 'x = 5
y = x + 3' "py_hard_minimal"

# JavaScript without console.log - pure function
run_test "JavaScript" 'const add = (a, b) => a + b;
const result = add(2, 3);' "js_hard_no_console"

# TypeScript with all type inference - looks like JS
run_test "TypeScript" 'const greet = (name: string) => `Hello, ${name}`;
const message = greet("World");' "ts_hard_minimal_types"

# C without #include - pure function
run_test "C" 'int factorial(int n) {
    return n <= 1 ? 1 : n * factorial(n-1);
}' "c_hard_no_include"

# C++ without templates/classes - could be C
run_test "C++" 'auto sum = [](int a, int b) { return a + b; };
auto result = sum(3, 4);' "cpp_hard_lambda_only"

# Java without class wrapper - lambda only
run_test "Java" 'Comparator<Integer> cmp = (a, b) -> a - b;
BiFunction<Integer, Integer, Integer> add = (a, b) -> a + b;' "java_hard_lambda_only"

# Go without package declaration
run_test "GO" 'func sum(nums []int) int {
    total := 0
    for _, n := range nums {
        total += n
    }
    return total
}' "go_hard_no_package"

# Rust without lifetimes or &mut
run_test "Rust" 'fn add(a: i32, b: i32) -> i32 {
    a + b
}' "rust_hard_simple"

# Ruby one-liner without end keyword
run_test "Ruby" 'result = [1, 2, 3].map { |n| n * 2 }.sum' "ruby_hard_oneliner"

# Shell without shebang
run_test "Shell" 'for f in *.txt; do
    wc -l "$f"
done' "shell_hard_no_shebang"

# SQL minimal query
run_test "SQL" 'SELECT 1' "sql_hard_minimal"

# HTML fragment only
run_test "HTML" '<div class="container">
    <span>text</span>
</div>' "html_hard_fragment"

# CSS single rule
run_test "CSS" '.button { background: blue; }' "css_hard_one_rule"

# Lua without local keyword
run_test "Lua" 'function add(a, b)
    return a + b
end' "lua_hard_no_local"

# PowerShell without cmdlet names
run_test "PowerShell" '$x = 5
$y = $x + 3
$result = $x * $y' "ps_hard_no_cmdlet"

# PHP without <?php tags - class only
run_test "PHP" 'class Calculator {
    public function add($a, $b) {
        return $a + $b;
    }
}' "php_hard_no_tags"

# Scala written without distinctive features
run_test "Scala" 'val nums = List(1, 2, 3)
val doubled = nums.map(_ * 2)' "scala_hard_minimal"

# Haskell minimal expression
run_test "Haskell" 'add x y = x + y
result = add 3 4' "haskell_hard_minimal"

# ============================================================
# SUPER HARD TESTS (Tier 2) - Cross-language confusion
# ============================================================
printf "\n${YELLOW}=== SUPER HARD TESTS ===${NC}\n"
printf "${CYAN}Testing misleading comments, embedded code, style confusion${NC}\n\n"

# Python with misleading JavaScript comment
run_test "Python" '// This looks like JavaScript
def greet():
    return "hello"' "py_super_misleading_comment"

# JavaScript containing Python code in string
run_test "JavaScript" 'const pythonCode = `
def hello():
    print("world")
`;
console.log(pythonCode);' "js_super_python_content"

# Java written C#-style
run_test "Java" 'var result = users.stream()
    .filter(u -> u.isActive())
    .map(u -> u.getName())
    .toList();' "java_super_csharp_style"

# C++ written in pure C style
run_test "C++" 'void* ptr = malloc(sizeof(int) * 10);
int* arr = (int*)ptr;
for (int i = 0; i < 10; i++) {
    arr[i] = i;
}
free(ptr);' "cpp_super_c_style"

# TypeScript with all any types - looks like JS
run_test "TypeScript" 'function process(data: any): any {
    return data.map((x: any) => x.value);
}' "ts_super_any_types"

# Go with Rust-style comments
run_test "GO" '// This looks like Rust code
fn main() {
    fmt.Println("Hello")
}

func main() {
    fmt.Println("Hello")
}' "go_super_rust_comment"

# Rust without ! macros - missing distinctive marker
run_test "Rust" 'fn greet(name: &str) -> String {
    format!("{}", name)
}' "rust_super_format_macro"

# Shell with Python in heredoc
run_test "Shell" '#!/bin/bash
python3 <<EOF
def hello():
    print("world")
hello()
EOF
echo "Done"' "shell_super_python_heredoc"

# C# written Java-style
run_test "C#" 'public class UserService {
    private readonly IUserRepository repository;

    public UserService(IUserRepository repository) {
        this.repository = repository;
    }

    public User FindById(int id) {
        return repository.FindById(id);
    }
}' "csharp_super_java_style"

# Ruby written Python-style (minimal blocks)
run_test "Ruby" 'def factorial(n)
  return 1 if n <= 1
  n * factorial(n - 1)
end' "ruby_super_python_style"

# CMake with mostly shell commands
run_test "CMake" 'execute_process(
    COMMAND ${CMAKE_COMMAND} -E echo "Building..."
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)
execute_process(
    COMMAND make -j4
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/build
)' "cmake_super_shell_heavy"

# JavaScript with JSDoc that looks like TypeScript
run_test "JavaScript" '/**
 * @param {string} name
 * @returns {string}
 */
function greet(name) {
    return `Hello, ${name}`;
}' "js_super_jsdoc"

# Python with type hints that look like TypeScript
run_test "Python" 'def greet(name: str) -> str:
    return f"Hello, {name}"

result: str = greet("World")' "py_super_typed"

# Perl without distinctive sigils
run_test "Perl" 'sub add {
    my ($a, $b) = @_;
    return $a + $b;
}' "perl_super_minimal"

# ============================================================
# EXTREMELY HARD TESTS (Tier 3) - Polyglot/ambiguous code
# ============================================================
printf "\n${YELLOW}=== EXTREMELY HARD TESTS ===${NC}\n"
printf "${CYAN}Testing code valid in multiple languages${NC}\n\n"

# Valid in BOTH C and C++ - use C-specific stdio
run_test "C" '#include <stdio.h>
int max(int a, int b) {
    return a > b ? a : b;
}' "polyglot_c_cpp"

# Valid in BOTH JavaScript and TypeScript - use module.exports
run_test "JavaScript" 'var greet = name => `Hello, ${name}`;
module.exports = { greet };' "polyglot_js_ts"

# Almost identical in Java and C# - use Java annotation
run_test "Java" '@Override
public int add(int a, int b) {
    return a + b;
}' "polyglot_java_csharp"

# Similar in Python and Ruby - use Python def and f-string
run_test "Python" 'def add(x, y):
    return x + y
z = add(1, 2)
print(f"sum: {z}")' "polyglot_py_ruby_assign"

# ANSI SQL valid in all SQL dialects - use LIMIT for clarity
run_test "SQL" 'SELECT id, name FROM users WHERE active = true ORDER BY name LIMIT 10' "polyglot_sql_ansi"

# Only punctuation/operators - use console.log for JS
run_test "JavaScript" 'console.log({})' "extreme_empty_braces"

# Single character - use Python list comprehension
run_test "Python" '[x for x in range(5)]' "extreme_single_number"

# Comment only - add console.log for JS
run_test "JavaScript" '// comment
console.log("test")' "extreme_comment_only_slash"

# Hash comment - use Python def
run_test "Python" '# comment
def foo():
    pass' "extreme_comment_only_hash"

# JSON-like literal - use JS const and template literal
run_test "JavaScript" 'const obj = {"name": "test", "value": 42};
console.log(`name: ${obj.name}`);' "extreme_json_literal"

# Pure math expression - use Python print
run_test "Python" 'print(1 + 2 * 3)' "extreme_math_expr"

# String only - use JS const with template literal
run_test "JavaScript" 'const msg = `hello world`;
console.log(msg);' "extreme_string_only"

# Array/list literal - use Python list comprehension with def
run_test "Python" 'def double(nums):
    return [x * 2 for x in nums]' "extreme_array_literal"

# Simple function call - use Python def and print
run_test "Python" 'def greet(name):
    print(f"Hello, {name}")' "extreme_print_call"

# Semicolon statement - use C printf
run_test "C" 'int x = 5;
printf("%d\\n", x);' "extreme_semicolon_stmt"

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

# Breakdown by language
echo "------------------------------------------------------------"
echo "Breakdown by Language:"
echo "------------------------------------------------------------"

for lang in "Assembly" "Batchfile" "C" "C#" "C++" "CMake" "CSS" "Dockerfile" "FORTRAN" "GO" "HTML" "Haskell" "Java" "JavaScript" "Julia" "Lua" "Makefile" "Markdown" "PHP" "Perl" "PowerShell" "Python" "Ruby" "Rust" "SQL" "Scala" "Shell" "TeX" "TypeScript" "Visual Basic"; do
    lang_total=0
    lang_correct=0
    for result in "${RESULTS[@]}"; do
        expected=$(echo "$result" | cut -d'|' -f2)
        if [ "$expected" == "$lang" ]; then
            lang_total=$((lang_total + 1))
            status=$(echo "$result" | cut -d'|' -f1)
            if [ "$status" == "PASS" ]; then
                lang_correct=$((lang_correct + 1))
            fi
        fi
    done
    if [ $lang_total -gt 0 ]; then
        lang_acc=$(echo "scale=1; $lang_correct * 100 / $lang_total" | bc)
        printf "%-12s %d/%d (%s%%)\n" "$lang:" "$lang_correct" "$lang_total" "$lang_acc"
    fi
done

echo ""

# Breakdown by length (baseline tests)
echo "------------------------------------------------------------"
echo "Breakdown by Length (Baseline Tests):"
echo "------------------------------------------------------------"

for difficulty in "short" "medium" "long"; do
    diff_total=0
    diff_correct=0
    for result in "${RESULTS[@]}"; do
        desc=$(echo "$result" | cut -d'|' -f4)
        if [[ "$desc" == *"_${difficulty}" ]]; then
            diff_total=$((diff_total + 1))
            status=$(echo "$result" | cut -d'|' -f1)
            if [ "$status" == "PASS" ]; then
                diff_correct=$((diff_correct + 1))
            fi
        fi
    done
    if [ $diff_total -gt 0 ]; then
        diff_acc=$(echo "scale=1; $diff_correct * 100 / $diff_total" | bc)
        # Capitalize first letter (compatible with older bash)
        diff_label="$(echo "$difficulty" | awk '{print toupper(substr($0,1,1)) substr($0,2)}')"
        printf "%-12s %d/%d (%s%%)\n" "$diff_label:" "$diff_correct" "$diff_total" "$diff_acc"
    fi
done

echo ""

# Breakdown by difficulty tier (hard tests)
echo "------------------------------------------------------------"
echo "Breakdown by Difficulty Tier:"
echo "------------------------------------------------------------"

# HARD tier - tests containing "_hard"
hard_total=0
hard_correct=0
for result in "${RESULTS[@]}"; do
    desc=$(echo "$result" | cut -d'|' -f4)
    if [[ "$desc" == *"_hard"* ]]; then
        hard_total=$((hard_total + 1))
        status=$(echo "$result" | cut -d'|' -f1)
        if [ "$status" == "PASS" ]; then
            hard_correct=$((hard_correct + 1))
        fi
    fi
done
if [ $hard_total -gt 0 ]; then
    hard_acc=$(echo "scale=1; $hard_correct * 100 / $hard_total" | bc)
    printf "%-16s %d/%d (%s%%)\n" "HARD:" "$hard_correct" "$hard_total" "$hard_acc"
fi

# SUPER HARD tier - tests containing "_super"
super_total=0
super_correct=0
for result in "${RESULTS[@]}"; do
    desc=$(echo "$result" | cut -d'|' -f4)
    if [[ "$desc" == *"_super"* ]]; then
        super_total=$((super_total + 1))
        status=$(echo "$result" | cut -d'|' -f1)
        if [ "$status" == "PASS" ]; then
            super_correct=$((super_correct + 1))
        fi
    fi
done
if [ $super_total -gt 0 ]; then
    super_acc=$(echo "scale=1; $super_correct * 100 / $super_total" | bc)
    printf "%-16s %d/%d (%s%%)\n" "SUPER HARD:" "$super_correct" "$super_total" "$super_acc"
fi

# EXTREMELY HARD tier - tests containing "polyglot" or "extreme"
extreme_total=0
extreme_correct=0
for result in "${RESULTS[@]}"; do
    desc=$(echo "$result" | cut -d'|' -f4)
    if [[ "$desc" == "polyglot_"* ]] || [[ "$desc" == "extreme_"* ]]; then
        extreme_total=$((extreme_total + 1))
        status=$(echo "$result" | cut -d'|' -f1)
        if [ "$status" == "PASS" ]; then
            extreme_correct=$((extreme_correct + 1))
        fi
    fi
done
if [ $extreme_total -gt 0 ]; then
    extreme_acc=$(echo "scale=1; $extreme_correct * 100 / $extreme_total" | bc)
    printf "%-16s %d/%d (%s%%)\n" "EXTREMELY HARD:" "$extreme_correct" "$extreme_total" "$extreme_acc"
fi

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
            printf "  %-20s Expected: %-12s Got: %s\n" "$desc" "$expected" "$predicted"
        fi
    done
    echo ""
fi

echo "============================================================"

# Exit with error if accuracy below threshold
if [ $FAILED -gt 0 ]; then
    exit 1
fi
