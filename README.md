# slime-gf2flip-public

Free parallel compute (GitHub Actions, public repo) for SLIME's `gf2-rank` goal:
flip-graph search for low bilinear rank of matrix multiplication over GF(2).

Open targets attacked here:
- **3×3×3 rank 22** — below Laderman's 23 (open since 1976).
- **4×4×4 rank ≤ 47** — below AlphaTensor's 47.

`matflip.static` is SLIME's own flip-graph searcher (random-walk with restarts).
Each Actions shard runs independent seeds; any improved scheme is verified in-run by
`verify_mm.py` (exact GF(2) check) and uploaded as an artifact.

Run: Actions → gf2-flip → Run workflow. Made by SLIME.
