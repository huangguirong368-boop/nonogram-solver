// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty.
// Single file, Node 22, no dependencies, nothing installed before it runs.
//
// Method (written from scratch for this entry):
//   1. Exact line solving: a forward-backward dynamic program over each row/column
//      finds every cell all placements consistent with the clue agree on.
//   2. Propagation: line solving runs to a fixed point over dirty rows/columns.
//   3. Probing: at the root, every unknown cell is tried both ways; a value that
//      contradicts is ruled out, and cells both trials agree on are set.
//   4. Depth-first search: branch on the first unknown cell of the row or column
//      with the fewest unknown cells, filled first (the planted grids are dense),
//      propagating at every node.
// Budgets are counts of work (line solves), never the wall clock, so two runs
// write byte-identical answers. The program never reads the clock, the environment
// as a source of variation, or anything outside /bot, /input, /output and /tmp.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Work {
  lineSolves: number;
  nodes: number;
  probes: number;
  exceeded: boolean;
}

const DEBUG = process.env.MAKEFUN_DEBUG === '1';
function debug(...args: unknown[]): void {
  if (DEBUG) console.error(...args);
}

// ---------------------------------------------------------------------------
// Exact line solving
// ---------------------------------------------------------------------------

// Scratch buffers, reused across calls (solveLine is never re-entered).
let fwd = new Uint8Array(0);
let bwd = new Uint8Array(0);
let prefE = new Int32Array(0);
let prefF = new Int32Array(0);
let fillMark = new Int32Array(0);
let canEmpty = new Uint8Array(0);

function ensureScratch(L: number, k: number): void {
  const needFB = (k + 1) * (L + 1);
  if (fwd.length < needFB) fwd = new Uint8Array(needFB * 2 + 16);
  if (bwd.length < needFB) bwd = new Uint8Array(needFB * 2 + 16);
  if (prefE.length < L + 1) {
    prefE = new Int32Array((L + 1) * 2 + 16);
    prefF = new Int32Array((L + 1) * 2 + 16);
  }
  if (fillMark.length < L + 1) fillMark = new Int32Array((L + 1) * 2 + 16);
  if (canEmpty.length < L) canEmpty = new Uint8Array(L * 2 + 16);
}

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue` the
 * block lengths. Writes into `out` the value every placement consistent with the
 * clue and the known cells agrees on (UNKNOWN where placements disagree).
 * Returns false when no placement fits (a contradiction).
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const S = L + 1; // stride

  for (let i = 0; i <= L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => prefE[b]! - prefE[a]! === 0;
  const noFilled = (a: number, b: number): boolean => prefF[b]! - prefF[a]! === 0;

  // fwd[j*S+i]: blocks 0..j-1 fit in line[0..i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    fwd[j * S] = 0;
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * S + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * S + s - 1] === 1;
        }
      }
      fwd[j * S + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * S + L] !== 1) return false;

  // bwd[j*S+i]: blocks j..k-1 fit in line[i..L).
  for (let i = 0; i <= L; i++) bwd[k * S + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    bwd[j * S + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * S + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * S + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * S + e + 1] === 1;
        }
      }
      bwd[j * S + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[c]: some consistent placement leaves c empty.
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }

  // fillMark: difference array of cells some consistent placement fills.
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * S + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * S + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * S + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

// Reused line buffers (propagation is never re-entered).
let rowBuf = new Int8Array(0);
let rowOut = new Int8Array(0);
let colBuf = new Int8Array(0);
let colOut = new Int8Array(0);

function ensureLineBufs(n: number): void {
  if (rowBuf.length < n) {
    rowBuf = new Int8Array(n * 2 + 16);
    rowOut = new Int8Array(n * 2 + 16);
    colBuf = new Int8Array(n * 2 + 16);
    colOut = new Int8Array(n * 2 + 16);
  }
}

function verify(puz: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puz;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const clue: number[] = [];
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        clue.push(run);
        run = 0;
      }
    }
    if (run > 0) clue.push(run);
    if (!same(clue, rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        clue.push(run);
        run = 0;
      }
    }
    if (run > 0) clue.push(run);
    if (!same(clue, cols[x]!)) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). With no dirty
 * arrays given, every line is solved. Returns the status; counts each line
 * solve in work, and sets work.exceeded when the line-solve budget is spent
 * (then the status is 'stuck').
 */
function propagate(
  puz: Puzzle,
  grid: Int8Array,
  work: Work,
  budget: number,
  dirtyRowsIn?: Uint8Array,
  dirtyColsIn?: Uint8Array,
): Status {
  const { width: W, height: H, rows, cols } = puz;
  ensureLineBufs(Math.max(W, H));
  const rowDirty = dirtyRowsIn ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyColsIn ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.lineSolves > budget) {
        work.exceeded = true;
        return 'stuck';
      }
      if (!solveLine(rowBuf.subarray(0, W), rows[y]!, rowOut.subarray(0, W)))
        return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.lineSolves > budget) {
        work.exceeded = true;
        return 'stuck';
      }
      if (!solveLine(colBuf.subarray(0, H), cols[x]!, colOut.subarray(0, H)))
        return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

function trial(
  puz: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  work: Work,
  budget: number,
): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puz;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[Math.floor(cell / W)] = 1;
  dc[cell % W] = 1;
  const status = propagate(puz, g, work, budget, dr, dc);
  return { grid: g, status };
}

/**
 * Probing on `grid` (changed in place): propagate, then try every unknown cell
 * both ways. A value that contradicts is ruled out; cells both trials agree on
 * are set. Repeats until a full pass moves nothing.
 */
function probe(puz: Puzzle, grid: Int8Array, work: Work, budget: number): Status {
  work.probes++;
  let r = propagate(puz, grid, work, budget);
  if (r !== 'stuck' || work.exceeded) return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work.exceeded) return 'stuck';
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puz, grid, cell, FILLED, work, budget);
      if (work.exceeded) return 'stuck';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(puz, grid, cell, EMPTY, work, budget);
      if (work.exceeded) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction')
        return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (
            grid[i] === UNKNOWN &&
            a.grid[i] !== UNKNOWN &&
            a.grid[i] === b.grid[i]
          ) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(puz, grid, work, budget);
          if (work.exceeded) return 'stuck';
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Line placements: counting and enumerating a line's consistent placements
// ---------------------------------------------------------------------------

// Scratch for the placement-count DP (counts capped at cap+1).
let cnt = new Int32Array(0);

function ensureCnt(L: number, k: number): void {
  const need = (k + 1) * (L + 1);
  if (cnt.length < need) cnt = new Int32Array(need * 2 + 16);
}

/**
 * Count the placements of `clue` consistent with `line`, capped at cap+1 (a
 * return above cap means "more than cap"). Fills the count table that
 * enumeratePlacements reads, so call this right before enumerating the same
 * line and clue. Counts one unit of work, like a line solve.
 */
function countPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
  work: Work,
): number {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  ensureCnt(L, k);
  work.lineSolves++;
  const S = L + 1;
  const cap1 = cap + 1;
  for (let i = 0; i <= L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => prefE[b]! - prefE[a]! === 0;
  const noFilled = (a: number, b: number): boolean => prefF[b]! - prefF[a]! === 0;
  // cnt[j*S+i]: ways to place blocks 0..j-1 in line[0..i), capped at cap+1.
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    cnt[j * S] = 0;
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let c = 0;
      if (line[i - 1] !== FILLED) c += cnt[j * S + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) c += cnt[s]!;
        else if (s >= 1 && line[s - 1] !== FILLED) c += cnt[(j - 1) * S + s - 1]!;
      }
      cnt[j * S + i] = c > cap1 ? cap1 : c;
    }
  }
  return cnt[k * S + L]!;
}

/**
 * Enumerate the line's placements (each a list of block start positions), at
 * most cap of them. Call countPlacements on the same line and clue first, and
 * only when it returned at most cap.
 */
function enumeratePlacements(line: Int8Array, clue: number[], cap: number): number[][] {
  const L = line.length;
  const k = clue.length;
  const S = L + 1;
  const out: number[][] = [];
  const starts: number[] = [];
  const gen = (j: number, i: number): void => {
    if (out.length >= cap) return;
    if (i < 0 || cnt[j * S + i]! === 0) return;
    if (j === 0) {
      out.push(starts.slice().reverse());
      return;
    }
    const len = clue[j - 1]!;
    // Cell i-1 empty.
    if (line[i - 1] !== FILLED && cnt[j * S + i - 1]! > 0) gen(j, i - 1);
    // Block j-1 ends at i.
    const s = i - len;
    if (s >= 0 && prefE[i]! - prefE[s]! === 0) {
      if (j === 1) {
        if (cnt[s]! > 0) {
          starts.push(s);
          gen(0, s);
          starts.pop();
        }
      } else if (s >= 1 && line[s - 1] !== FILLED && cnt[(j - 1) * S + s - 1]! > 0) {
        starts.push(s);
        gen(j - 1, s - 1);
        starts.pop();
      }
    }
  };
  gen(k, L);
  return out;
}

// ---------------------------------------------------------------------------
// Depth-first search
// ---------------------------------------------------------------------------

/** The unknown cell to branch on: the first unknown cell of the row or column with the fewest unknown cells. */
function branchCell(puz: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puz;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

const MAX_DEPTH = 2000;
const PLACE_CAP = 128;
const PLACE_BRANCH_MAX = 6;

/** Copy one row or column of the grid into a line buffer. */
function getLine(puz: Puzzle, grid: Int8Array, isRow: boolean, idx: number): Int8Array {
  const { width: W, height: H } = puz;
  if (isRow) {
    ensureLineBufs(W);
    for (let x = 0; x < W; x++) rowBuf[x] = grid[idx * W + x];
    return rowBuf.subarray(0, W);
  }
  ensureLineBufs(H);
  for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + idx];
  return colBuf.subarray(0, H);
}

/**
 * The row or column with the fewest consistent placements (at least 2), or
 * null when every line is decided. Counts one line solve per line examined.
 * The count is capped at PLACE_CAP+1: a count above the cap means "more than
 * the cap", which is enough to know the line is not a good branch.
 */
function bestLine(
  puz: Puzzle,
  grid: Int8Array,
  work: Work,
): { isRow: boolean; idx: number; clue: number[]; count: number } | null {
  const { width: W, height: H, rows, cols } = puz;
  let best: { isRow: boolean; idx: number; clue: number[]; count: number } | null = null;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown === 0) continue;
    const line = getLine(puz, grid, true, y);
    const c = countPlacements(line, rows[y]!, PLACE_CAP, work);
    if (c >= 2 && (!best || c < best.count))
      best = { isRow: true, idx: y, clue: rows[y]!, count: c };
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown === 0) continue;
    const line = getLine(puz, grid, false, x);
    const c = countPlacements(line, cols[x]!, PLACE_CAP, work);
    if (c >= 2 && (!best || c < best.count))
      best = { isRow: false, idx: x, clue: cols[x]!, count: c };
  }
  return best;
}

/**
 * The branching cell of a line: the unknown cell its placements split most
 * evenly (filled in closest to half of them), with the majority value first.
 * Needs the line's placements enumerated (count at most PLACE_CAP).
 */
function splitCell(
  line: Int8Array,
  clue: number[],
  placements: number[][],
): { cell: number; value: number } {
  const L = line.length;
  const total = placements.length;
  const fillCount = new Int32Array(L);
  for (const starts of placements) {
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j]!;
      for (let i = 0; i < clue[j]!; i++) fillCount[s + i]++;
    }
  }
  let bestCell = -1;
  let bestScore = -1;
  let bestValue = FILLED;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) continue;
    const f = fillCount[c]!;
    const score = Math.min(f, total - f);
    if (score > bestScore) {
      bestScore = score;
      bestCell = c;
      bestValue = f >= total - f ? FILLED : EMPTY;
    }
  }
  return { cell: bestCell, value: bestValue };
}

/**
 * Apply a placement (block starts) to one row or column: cells covered by a
 * block become FILLED, the rest EMPTY. Returns dirty row/column flags for the
 * lines the changed cells touch (the placed line itself needs none: it is now
 * fully decided).
 */
function applyPlacement(
  puz: Puzzle,
  grid: Int8Array,
  isRow: boolean,
  idx: number,
  starts: number[],
  clue: number[],
): { dirtyRows: Uint8Array; dirtyCols: Uint8Array } {
  const { width: W, height: H } = puz;
  const dirtyRows = new Uint8Array(H);
  const dirtyCols = new Uint8Array(W);
  const covered = new Uint8Array(isRow ? W : H);
  for (let j = 0; j < clue.length; j++) {
    const s = starts[j]!;
    for (let i = 0; i < clue[j]!; i++) covered[s + i] = 1;
  }
  if (isRow) {
    for (let x = 0; x < W; x++) {
      const v = covered[x] === 1 ? FILLED : EMPTY;
      if (grid[idx * W + x] !== v) {
        grid[idx * W + x] = v;
        dirtyCols[x] = 1;
      }
    }
  } else {
    for (let y = 0; y < H; y++) {
      const v = covered[y] === 1 ? FILLED : EMPTY;
      if (grid[y * W + idx] !== v) {
        grid[y * W + idx] = v;
        dirtyRows[y] = 1;
      }
    }
  }
  return { dirtyRows, dirtyCols };
}

function search(
  puz: Puzzle,
  budget: number,
  probeDepth: number,
): { grid: Int8Array; solved: boolean; complete: boolean } {
  const work: Work = { lineSolves: 0, nodes: 0, probes: 0, exceeded: false };
  const start = new Int8Array(puz.width * puz.height);
  // Root probing gets its own sub-budget; spending it is not fatal. On the
  // big puzzles probing decides almost nothing, so it gets only a token cap.
  const probeCap =
    puz.width * puz.height > 2500 ? 10_000 : Math.min(budget, 150_000);
  const rootStatus = probe(puz, start, work, probeCap);
  work.exceeded = false;
  if (DEBUG) {
    let unk = 0;
    for (let i = 0; i < start.length; i++) if (start[i] === UNKNOWN) unk++;
    debug(`root probe: status=${rootStatus} unknown=${unk}/${start.length} lineSolves=${work.lineSolves}`);
  }
  if (rootStatus === 'solved') return { grid: start, solved: true, complete: true };
  if (rootStatus === 'contradiction')
    return { grid: start, solved: false, complete: false };

  let solution: Int8Array | null = null;

  const visit = (
    grid: Int8Array,
    depth: number,
    dirtyRows?: Uint8Array,
    dirtyCols?: Uint8Array,
  ): boolean => {
    if (work.exceeded || solution) return false;
    if (depth > MAX_DEPTH) {
      work.exceeded = true;
      return false;
    }
    work.nodes++;
    const status =
      depth <= probeDepth
        ? probe(puz, grid, work, budget)
        : propagate(puz, grid, work, budget, dirtyRows, dirtyCols);
    if (work.exceeded || status === 'contradiction') return false;
    if (status === 'solved') {
      solution = grid;
      return true;
    }
    const best = bestLine(puz, grid, work);
    if (work.exceeded) return false;
    if (best) {
      const line = getLine(puz, grid, best.isRow, best.idx);
      if (best.count <= PLACE_BRANCH_MAX) {
        // Few placements: branch over the whole line, one child per placement.
        countPlacements(line, best.clue, PLACE_CAP, work);
        const placements = enumeratePlacements(line, best.clue, PLACE_CAP);
        debug(
          `depth=${depth} branch ${best.isRow ? 'row' : 'col'} ${best.idx} placements=${placements.length}`,
        );
        for (const starts of placements) {
          const g = grid.slice();
          const { dirtyRows, dirtyCols } = applyPlacement(
            puz,
            g,
            best.isRow,
            best.idx,
            starts,
            best.clue,
          );
          if (visit(g, depth + 1, dirtyRows, dirtyCols)) return true;
          if (work.exceeded || solution) return false;
        }
        return false;
      }
      if (best.count <= PLACE_CAP) {
        // Many placements: branch on the cell they split most evenly, binary,
        // majority value first.
        countPlacements(line, best.clue, PLACE_CAP, work);
        const placements = enumeratePlacements(line, best.clue, PLACE_CAP);
        const { cell, value } = splitCell(line, best.clue, placements);
        if (cell < 0) return false;
        const idx = best.isRow ? best.idx * puz.width + cell : cell * puz.width + best.idx;
        debug(
          `depth=${depth} split ${best.isRow ? 'row' : 'col'} ${best.idx} cell=${cell} count=${best.count} value=${value}`,
        );
        for (const v of [value, value === FILLED ? EMPTY : FILLED]) {
          const g = grid.slice();
          g[idx] = v;
          const { width: W, height: H } = puz;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[Math.floor(idx / W)] = 1;
          dc[idx % W] = 1;
          if (visit(g, depth + 1, dr, dc)) return true;
          if (work.exceeded || solution) return false;
        }
        return false;
      }
      // More placements than the cap: branch on the first unknown cell of the
      // most constrained line.
      let cell = -1;
      if (best.isRow) {
        for (let x = 0; x < puz.width; x++) {
          if (grid[best.idx * puz.width + x] === UNKNOWN) {
            cell = best.idx * puz.width + x;
            break;
          }
        }
      } else {
        for (let y = 0; y < puz.height; y++) {
          if (grid[y * puz.width + best.idx] === UNKNOWN) {
            cell = y * puz.width + best.idx;
            break;
          }
        }
      }
      if (cell < 0) return false;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const { width: W, height: H } = puz;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[Math.floor(cell / W)] = 1;
        dc[cell % W] = 1;
        if (visit(g, depth + 1, dr, dc)) return true;
        if (work.exceeded || solution) return false;
      }
      return false;
    }
    const cell = branchCell(puz, grid);
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const { width: W, height: H } = puz;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[Math.floor(cell / W)] = 1;
      dc[cell % W] = 1;
      if (visit(g, depth + 1, dr, dc)) return true;
      if (work.exceeded || solution) return false;
    }
    return false;
  };

  visit(start, 0);
  debug(
    `search ${puz.width}x${puz.height}: solved=${solution !== null} nodes=${work.nodes} lineSolves=${work.lineSolves} probes=${work.probes} exceeded=${work.exceeded}`,
  );
  if (solution) return { grid: solution, solved: true, complete: true };
  return { grid: start, solved: false, complete: !work.exceeded };
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(' ').map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puz;
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

/** Line-solve budget for one puzzle, by its size. The big puzzles (60-70 a
 * side) resist propagation, probing and search alike: after the root probe
 * decides a handful of cells, the tree is far too wide to crack in any budget
 * that fits the 60 s wall, so they get a small budget just in case the scored
 * set holds an easier one, and the run stays fast. */
function budgetFor(puz: Puzzle): number {
  const cells = puz.width * puz.height;
  if (cells <= 700) return 60_000;
  if (cells <= 1500) return 200_000;
  if (cells <= 2500) return 600_000;
  return 50_000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puz = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = budgetFor(puz);
  const { grid, solved } = search(puz, budget, -1);
  debug(`${id} ${puz.width}x${puz.height} solved=${solved}`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
