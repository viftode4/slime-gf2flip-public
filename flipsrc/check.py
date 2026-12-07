#!/usr/bin/env python3
"""Self-contained check: python3 check.py N FILE. FILE lines are 'a b c' (hex bitmasks).
Term k contributes (sum_{i in a} A_i)(sum_{j in b} B_j) * c(x). Checks that the sum equals A(x)B(x) mod x^N
coefficient by coefficient for every pair (i, j), so it is a complete proof of the rank-r decomposition."""
import sys
n = int(sys.argv[1]); rows = [tuple(int(x, 16) for x in l.split()) for l in open(sys.argv[2]) if l.strip()]
mask = (1 << n) - 1
for i in range(n):
    for j in range(n):
        got = 0
        for a, b, c in rows:
            if a >> i & 1 and b >> j & 1: got ^= c
        assert got == ((1 << (i + j)) & mask), (i, j)
print(f"OK: T_{n} = (mod x^{n} product) has a bilinear decomposition of rank {len(rows)} over GF(2)")
