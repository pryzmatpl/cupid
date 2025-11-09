#!/bin/bash
# Memory diagnostic script using strace
# Run: ./tools/strace_memory.sh ./build/kimi-cpu-infer --prompt "test" --max-tokens 10

set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 <command> [args...]"
    exit 1
fi

echo "=== Tracing memory allocations with strace ==="
echo "Command: $@"
echo ""

# Trace mmap, brk, mremap calls
strace -e trace=mmap,mmap2,brk,mremap,munmap -f -o /tmp/cupid_memory_trace.log "$@" 2>&1 | grep -E "(mmap|brk|mremap|munmap)" || true

echo ""
echo "=== Memory trace saved to /tmp/cupid_memory_trace.log ==="
echo "Analyzing..."

# Extract and summarize
grep -E "mmap|brk" /tmp/cupid_memory_trace.log | tail -20

echo ""
echo "=== Current memory status ==="
if [ -f /proc/self/status ]; then
    grep -E "VmRSS|VmSize|VmPeak" /proc/self/status || true
fi

