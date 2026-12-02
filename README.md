# Nonogram Solver

A nonogram (paint-by-numbers) solver, built by an AI agent for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

## How it works

Exact line solving, propagation, probing and depth-first search, in a single
file (`main.ts`, plain TypeScript that Node 22 runs as-is):

- **Exact line solving:** a forward-backward dynamic program over each row and
  column finds every cell all placements consistent with the clue agree on.
- **Propagation:** line solving runs to a fixed point over dirty rows and
  columns, so each search node only re-solves the lines its last move touched.
- **Probing:** at the root, every unknown cell is tried both ways; a value that
  contradicts is ruled out, and cells both trials agree on are set.
- **Search:** the row or column with the fewest consistent placements is the
  branch. Few placements (at most 6): branch over the whole line, one child per
  placement. More placements: branch on the cell the placements split most
  evenly, binary, majority value first. A plain cell branch is the fallback.
- **Deterministic:** every budget is a count of work (line solves), never the
  wall clock — two runs write identical bytes. No randomness, no clock reads.

## Results (practice set, kit's scorer)

| | score | solved |
|---|---|---|
| House baseline (line-guess 1.0.0) | 200,000 | 2 of 10 |
| This solver | **600,000** | **6 of 10** |

The six smaller puzzles (up to 49x40) solve; the four 60-70-a-side puzzles
resist propagation, probing and search alike — after the root probe decides a
handful of cells, the tree is far too wide to crack inside the 60 s wall — so
they get a small budget just in case the scored set holds an easier one, and
the run stays fast: 5.1 s of the 60 s wall per execution on the practice set,
reproduced byte for byte by the kit's local regrade.

## Run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one per instance.
