// Nonogram solver: exact automaton-DP line solving with queue propagation,
// belief-propagation guided batch decisions, probing with closure reasons,
// and CDCL search (1-UIP clause learning, VSIDS activity, Luby restarts).
// Work is budgeted by counting line-solve units, never by the clock, so two
// runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budget, in line-solve units, shared across the set.
const TOTAL_BUDGET = 1000000;
let used = 0;
let budget = TOTAL_BUDGET;
class OutOfBudget extends Error {}
function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

// Automaton for one clue list. States: A_j (j = 0..k) means "block j is next,
// previous cell empty or start"; B_{j,t} means "inside block j, t cells placed".
// A_j -0-> A_j, A_j -1-> B_{j,1}; B_{j,t} -1-> B_{j,t+1} (t < len),
// B_{j,len} -0-> A_{j+1}. Accept: A_k, or B_{k-1,len} at the edge.
function buildAuto(blocks) {
  const k = blocks.length;
  const idB = [];
  let S = k + 1;
  for (let j = 0; j < k; j++) { idB.push(S); S += blocks[j]; }
  const n0 = new Int32Array(S).fill(-1);
  const n1 = new Int32Array(S).fill(-1);
  const acc = new Uint8Array(S);
  for (let j = 0; j <= k; j++) { n0[j] = j; if (j < k) n1[j] = idB[j]; }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t <= blocks[j]; t++) {
      const s = idB[j] + t - 1;
      if (t < blocks[j]) n1[s] = s + 1; else n0[s] = j + 1;
    }
  }
  acc[k] = 1;
  if (k > 0) acc[idB[k - 1] + blocks[k - 1] - 1] = 1;
  return { S, n0, n1, acc };
}

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/).map(s => s.trim()).filter(s => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = s => s.split(/\s+/).map(Number).filter(x => x > 0);
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(clue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(clue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function makeSolver(p) {
  const { W, H } = p;
  const rowAuto = p.rowClues.map(buildAuto);
  const colAuto = p.colClues.map(buildAuto);
  const maxN = Math.max(W, H);
  let maxS = 1;
  for (const a of rowAuto.concat(colAuto)) if (a.S > maxS) maxS = a.S;
  const act = new Int32Array((maxN + 1) * maxS);
  const actCnt = new Int32Array(maxN + 1);
  const seen = new Int32Array(maxS);
  const bwd = new Uint8Array((maxN + 1) * maxS);
  const F = new Float64Array((maxN + 1) * maxS);
  const B = new Float64Array((maxN + 1) * maxS);
  const vals = new Int8Array(maxN);
  const out = new Int8Array(maxN);
  const NL = H + W;
  const inq = new Uint8Array(NL);
  const queue = new Int32Array(NL);
  // Marginal cache: per line, log placement count and per-cell P(filled).
  const rowLogZ = new Float64Array(H).fill(0);
  const colLogZ = new Float64Array(W).fill(0);
  const rowP = Array.from({ length: H }, () => new Float64Array(W));
  const colP = Array.from({ length: W }, () => new Float64Array(H));
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  // Trail state for CDCL search.
  const g = new Int8Array(W * H).fill(-1);
  const trail = new Int32Array(W * H);
  let trailLen = 0;
  const levelOf = new Int32Array(W * H).fill(-1);
  const reasonAnts = new Array(W * H).fill(null);
  let curLevel = 0;

  // Deterministic PRNG for decision jitter across restarts/phases.
  let rngState = 1, attemptNo = 0;
  function rnd() {
    rngState |= 0; rngState = rngState + 0x6D2B79F5 | 0;
    let t = Math.imul(rngState ^ rngState >>> 15, 1 | rngState);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }
  function setAttempt(a, seedBase) {
    attemptNo = a;
    rngState = (seedBase + a * 99991 + 12345) | 0;
  }

  // Forward reachable-state pass shared by the exact solver and the counter.
  function forward(auto, n) {
    const { S, n0, n1, acc } = auto;
    seen.fill(0, 0, S);
    act[0] = 0; actCnt[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = vals[i], base = i * S, nb = (i + 1) * S, stamp = i + 2;
      let cnt = 0;
      const c = actCnt[i];
      for (let a = 0; a < c; a++) {
        const s = act[base + a];
        if (v !== 1) { const t = n0[s]; if (t >= 0 && seen[t] !== stamp) { seen[t] = stamp; act[nb + cnt++] = t; } }
        if (v !== 0) { const t = n1[s]; if (t >= 0 && seen[t] !== stamp) { seen[t] = stamp; act[nb + cnt++] = t; } }
      }
      actCnt[i + 1] = cnt;
      if (cnt === 0) return false;
    }
    const lb = n * S;
    for (let a = 0; a < actCnt[n]; a++) if (acc[act[lb + a]]) return true;
    return false;
  }

  // Exact line solver over vals[0..n): out[i] = value forced in every valid
  // placement, -1 when both occur. False on contradiction.
  function solveLine(auto, n) {
    used++;
    if (used > budget) throw new OutOfBudget();
    if (!forward(auto, n)) return false;
    const { S, n0, n1, acc } = auto;
    let unknowns = 0;
    for (let i = 0; i < n; i++) if (vals[i] === -1) unknowns++;
    if (unknowns === 0) { for (let i = 0; i < n; i++) out[i] = vals[i]; return true; }
    const lb = n * S;
    for (let a = 0; a < actCnt[n]; a++) { const s = act[lb + a]; bwd[lb + s] = acc[s]; }
    for (let i = n - 1; i >= 0; i--) {
      const v = vals[i], base = i * S, nb = (i + 1) * S;
      let can0 = 0, can1 = 0;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a];
        let good = 0;
        const t0 = n0[s], t1 = n1[s];
        if (v !== 1 && t0 >= 0 && bwd[nb + t0]) { good = 1; can0 = 1; }
        if (v !== 0 && t1 >= 0 && bwd[nb + t1]) { good = 1; can1 = 1; }
        bwd[base + s] = good;
      }
      if (v === -1) {
        if (!can0 && !can1) return false;
        out[i] = can0 && can1 ? -1 : can1 ? 1 : 0;
      } else out[i] = v;
    }
    return true;
  }

  // Counting pass over vals[0..n): log placement count and per-cell P(filled)
  // under uniform placements. Assumes the line is feasible.
  function countLine(auto, n, pOut) {
    used += 2;
    if (used > budget) throw new OutOfBudget();
    forward(auto, n);
    const { S, n0, n1, acc } = auto;
    F[0] = 1;
    let logZ = 0;
    for (let i = 0; i < n; i++) {
      const v = vals[i], base = i * S, nb = (i + 1) * S;
      for (let a = 0; a < actCnt[i + 1]; a++) F[nb + act[nb + a]] = 0;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a], f = F[base + s];
        if (f === 0) continue;
        if (v !== 1) { const t = n0[s]; if (t >= 0) F[nb + t] += f; }
        if (v !== 0) { const t = n1[s]; if (t >= 0) F[nb + t] += f; }
      }
      let sum = 0;
      for (let a = 0; a < actCnt[i + 1]; a++) sum += F[nb + act[nb + a]];
      if (sum > 0) {
        logZ += Math.log(sum);
        const inv = 1 / sum;
        for (let a = 0; a < actCnt[i + 1]; a++) F[nb + act[nb + a]] *= inv;
      }
    }
    const lb = n * S;
    let accMass = 0;
    for (let a = 0; a < actCnt[n]; a++) { const s = act[lb + a]; if (acc[s]) accMass += F[lb + s]; }
    logZ += Math.log(accMass);
    for (let a = 0; a < actCnt[n]; a++) { const s = act[lb + a]; B[lb + s] = acc[s] ? 1 : 0; }
    for (let i = n - 1; i >= 0; i--) {
      const v = vals[i], base = i * S, nb = (i + 1) * S;
      let sum = 0;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a];
        let b = 0;
        if (v !== 1) { const t = n0[s]; if (t >= 0) b += B[nb + t]; }
        if (v !== 0) { const t = n1[s]; if (t >= 0) b += B[nb + t]; }
        B[base + s] = b; sum += b;
      }
      if (sum > 0) { const inv = 1 / sum; for (let a = 0; a < actCnt[i]; a++) B[base + act[base + a]] *= inv; }
    }
    for (let i = 0; i < n; i++) {
      if (vals[i] !== -1) { pOut[i] = vals[i]; continue; }
      const base = i * S, nb = (i + 1) * S;
      let w0 = 0, w1 = 0;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a], f = F[base + s];
        if (f === 0) continue;
        const t0 = n0[s]; if (t0 >= 0) w0 += f * B[nb + t0];
        const t1 = n1[s]; if (t1 >= 0) w1 += f * B[nb + t1];
      }
      const tot = w0 + w1;
      pOut[i] = tot > 0 ? w1 / tot : 0.5;
    }
    return logZ;
  }

  // Weighted counting pass for belief propagation: mw[i] is the incoming
  // P(cell i filled) message from the crossing line. Writes this line's
  // outgoing message per cell into msgOut.
  function countWeighted(auto, n, mw, msgOut) {
    used += 2;
    if (used > budget) throw new OutOfBudget();
    forward(auto, n);
    const { S, n0, n1, acc } = auto;
    F[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = vals[i], base = i * S, nb = (i + 1) * S;
      for (let a = 0; a < actCnt[i + 1]; a++) F[nb + act[nb + a]] = 0;
      const w1 = v === 1 ? 1 : v === 0 ? 0 : mw[i];
      const w0 = 1 - w1;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a], f = F[base + s];
        if (f === 0) continue;
        if (w0 > 0) { const t = n0[s]; if (t >= 0) F[nb + t] += f * w0; }
        if (w1 > 0) { const t = n1[s]; if (t >= 0) F[nb + t] += f * w1; }
      }
      let sum = 0;
      for (let a = 0; a < actCnt[i + 1]; a++) sum += F[nb + act[nb + a]];
      if (sum > 0) {
        const inv = 1 / sum;
        for (let a = 0; a < actCnt[i + 1]; a++) F[nb + act[nb + a]] *= inv;
      }
    }
    const lb = n * S;
    for (let a = 0; a < actCnt[n]; a++) { const s = act[lb + a]; B[lb + s] = acc[s] ? 1 : 0; }
    for (let i = n - 1; i >= 0; i--) {
      const v = vals[i], base = i * S, nb = (i + 1) * S;
      const w1 = v === 1 ? 1 : v === 0 ? 0 : mw[i];
      const w0 = 1 - w1;
      let sum = 0;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a];
        let b = 0;
        if (w0 > 0) { const t = n0[s]; if (t >= 0) b += w0 * B[nb + t]; }
        if (w1 > 0) { const t = n1[s]; if (t >= 0) b += w1 * B[nb + t]; }
        B[base + s] = b; sum += b;
      }
      if (sum > 0) { const inv = 1 / sum; for (let a = 0; a < actCnt[i]; a++) B[base + act[base + a]] *= inv; }
    }
    for (let i = 0; i < n; i++) {
      if (vals[i] !== -1) { msgOut[i] = vals[i]; continue; }
      const base = i * S, nb = (i + 1) * S;
      let w0 = 0, w1 = 0;
      for (let a = 0; a < actCnt[i]; a++) {
        const s = act[base + a], f = F[base + s];
        if (f === 0) continue;
        const t0 = n0[s]; if (t0 >= 0) w0 += f * B[nb + t0];
        const t1 = n1[s]; if (t1 >= 0) w1 += f * B[nb + t1];
      }
      const tot = w0 + w1;
      msgOut[i] = tot > 0 ? w1 / tot : 0.5;
    }
  }

  // Belief-propagation messages: mr/mc hold P(filled) messages from each
  // cell's row/column factor. Heuristic only.
  const mr = new Float64Array(W * H).fill(0.5);
  const mc = new Float64Array(W * H).fill(0.5);
  const mw = new Float64Array(maxN);
  const msgOut = new Float64Array(maxN);
  const rowBP = new Uint8Array(H);
  const colBP = new Uint8Array(W);
  const bpRowDirty = new Uint8Array(H);
  const bpColDirty = new Uint8Array(W);
  let bpFull = 1;
  function resetMessages() { mr.fill(0.5); mc.fill(0.5); bpFull = 1; }
  function runBP() {
    if (bpFull) { rowBP.fill(1); colBP.fill(1); bpFull = 0; }
    else {
      for (let r = 0; r < H; r++) if (bpRowDirty[r]) rowBP[r] = 1;
      for (let c = 0; c < W; c++) if (bpColDirty[c]) colBP[c] = 1;
    }
    bpRowDirty.fill(0); bpColDirty.fill(0);
    for (let round = 0; round < 25; round++) {
      let any = false;
      for (let r = 0; r < H; r++) {
        if (!rowBP[r]) continue;
        rowBP[r] = 0; any = true;
        loadLine(g, r);
        for (let c = 0; c < W; c++) mw[c] = mc[r * W + c];
        countWeighted(rowAuto[r], W, mw, msgOut);
        for (let c = 0; c < W; c++) {
          const idx = r * W + c;
          if (g[idx] !== -1) { mr[idx] = g[idx]; continue; }
          const nv = mr[idx] * 0.3 + msgOut[c] * 0.7;
          if (Math.abs(nv - mr[idx]) > 0.0001) colBP[c] = 1;
          mr[idx] = nv;
        }
      }
      for (let c = 0; c < W; c++) {
        if (!colBP[c]) continue;
        colBP[c] = 0; any = true;
        loadLine(g, H + c);
        for (let r = 0; r < H; r++) mw[r] = mr[r * W + c];
        countWeighted(colAuto[c], H, mw, msgOut);
        for (let r = 0; r < H; r++) {
          const idx = r * W + c;
          if (g[idx] !== -1) { mc[idx] = g[idx]; continue; }
          const nv = mc[idx] * 0.3 + msgOut[r] * 0.7;
          if (Math.abs(nv - mc[idx]) > 0.0001) rowBP[r] = 1;
          mc[idx] = nv;
        }
      }
      if (!any) break;
    }
  }
  function belief(idx) {
    const a = mr[idx] * mc[idx], b = (1 - mr[idx]) * (1 - mc[idx]);
    const t = a + b;
    return t > 0 ? a / t : 0.5;
  }

  function loadLine(grid, L) {
    if (L < H) { for (let c = 0; c < W; c++) vals[c] = grid[L * W + c]; return W; }
    const c = L - H;
    for (let r = 0; r < H; r++) vals[r] = grid[r * W + c];
    return H;
  }
  function lineCell(L, i) { return L < H ? L * W + i : i * W + (L - H); }
  function markDirty(idx) {
    rowDirty[(idx / W) | 0] = 1;
    colDirty[idx % W] = 1;
    bpRowDirty[(idx / W) | 0] = 1;
    bpColDirty[idx % W] = 1;
  }
  function seedOf(idx) { const r = (idx / W) | 0, c = idx % W; return [r, H + c]; }

  const trailPos = new Int32Array(W * H).fill(-1);
  const phase = new Int8Array(W * H);
  function assign(idx, val, ants) {
    g[idx] = val;
    levelOf[idx] = curLevel;
    reasonAnts[idx] = ants;
    trailPos[idx] = trailLen;
    trail[trailLen++] = idx;
    markDirty(idx);
  }
  function undo(mark) {
    while (trailLen > mark) {
      const idx = trail[--trailLen];
      phase[idx] = g[idx];
      g[idx] = -1;
      levelOf[idx] = -1;
      reasonAnts[idx] = null;
      markDirty(idx);
    }
  }

  // Learned-clause database with two watched literals per clause. A literal
  // is encoded idx*2+need; a clause is the disjunction of its literals
  // (g[idx] === need), i.e. the negation of a forbidden assignment set.
  const clauses = [];
  const watchers = Array.from({ length: W * H * 2 }, () => []);
  const vsids = new Float64Array(W * H);
  let actInc = 1;
  let clausePtr = 0;
  let watchVisits = 0;
  function litIdx(l) { return l >> 1; }
  function litNeed(l) { return l & 1; }
  function litState(l) { const v = g[litIdx(l)]; return v === -1 ? 0 : v === litNeed(l) ? 1 : -1; }
  function addClause(lits) {
    const id = clauses.length;
    const lv = new Set();
    for (const l of lits) lv.add(levelOf[litIdx(l)]);
    clauses.push({ lits, w0: 0, w1: 1, lbd: lv.size });
    watchers[lits[0]].push(id);
    watchers[lits[1]].push(id);
    return id;
  }
  // Periodically drop the weakest half of learned clauses (highest LBD,
  // then longest), rebuilding watcher lists. Deterministic.
  function reduceClauses() {
    if (clauses.length < 4000) return;
    const order = clauses.map((c, i) => i).sort((a, b) =>
      clauses[b].lbd - clauses[a].lbd || clauses[b].lits.length - clauses[a].lits.length || b - a);
    const drop = new Set(order.slice(0, Math.floor(clauses.length / 2)));
    const kept = [];
    for (let i = 0; i < clauses.length; i++) if (!drop.has(i)) kept.push(clauses[i]);
    clauses.length = 0;
    clauses.push(...kept);
    for (const w of watchers) w.length = 0;
    for (let i = 0; i < clauses.length; i++) {
      watchers[clauses[i].lits[clauses[i].w0]].push(i);
      watchers[clauses[i].lits[clauses[i].w1]].push(i);
    }
  }
  // Propagate learned clauses over trail assignments from clausePtr.
  // Returns a conflict clause id, or -1. Unit assignments collect their
  // cells' lines into seedLines.
  function propagateClauses(seedLines) {
    while (clausePtr < trailLen) {
      const idx = trail[clausePtr++];
      const falseLit = idx * 2 + (1 - g[idx]);
      const ws = watchers[falseLit];
      let keep = 0;
      for (let wi = 0; wi < ws.length; wi++) {
        if ((++watchVisits & 63) === 0) { used++; if (used > budget) throw new OutOfBudget(); }
        const cid = ws[wi];
        const cl = clauses[cid];
        if (cl.lits[cl.w0] === falseLit) { const t = cl.w0; cl.w0 = cl.w1; cl.w1 = t; }
        const other = cl.lits[cl.w0];
        if (litState(other) === 1) { ws[keep++] = cid; continue; }
        let moved = false;
        for (let k = 0; k < cl.lits.length; k++) {
          if (k === cl.w0 || k === cl.w1) continue;
          if (litState(cl.lits[k]) !== -1) {
            cl.w1 = k;
            watchers[cl.lits[k]].push(cid);
            moved = true;
            break;
          }
        }
        if (moved) continue;
        ws[keep++] = cid;
        if (litState(other) === -1) {
          while (++wi < ws.length) ws[keep++] = ws[wi];
          ws.length = keep;
          return cid;
        }
        const ants = [];
        for (let k = 0; k < cl.lits.length; k++) if (k !== cl.w0) ants.push(litIdx(cl.lits[k]));
        assign(litIdx(other), litNeed(other), ants);
        seedLines.push(...seedOf(litIdx(other)));
      }
      ws.length = keep;
    }
    return -1;
  }
  // Line propagation and clause propagation to a joint fixpoint. Returns
  // {line} or {clause} on conflict, else null.
  function propagateAll(seed) {
    let seeds = seed;
    while (true) {
      const cl = propagateTrail(seeds);
      if (cl >= 0) return { line: cl };
      const seedLines = [];
      const cc = propagateClauses(seedLines);
      if (cc >= 0) return { clause: cc };
      if (!seedLines.length) return null;
      seeds = seedLines;
    }
  }
  // 1-UIP conflict analysis: resolve the conflict clause with reason
  // clauses until one current-level literal remains.
  function analyze(conflictLits) {
    const byIdx = new Map();
    for (const l of conflictLits) byIdx.set(litIdx(l), l);
    while (true) {
      let curCount = 0, pick = -1, pickPos = -1;
      for (const l of byIdx.values()) {
        const idx = litIdx(l);
        if (levelOf[idx] === curLevel) {
          curCount++;
          if (trailPos[idx] > pickPos) { pickPos = trailPos[idx]; pick = idx; }
        }
      }
      if (curCount <= 1 || pick === -1) break;
      byIdx.delete(pick);
      const ants = reasonAnts[pick];
      if (ants) for (const a of ants) byIdx.set(a, a * 2 + (1 - g[a]));
    }
    return [...byIdx.values()];
  }

  // Propagate the trail grid from seeded lines (all when seed is null).
  // Returns the conflict line, or -1. Forced cells record the line's
  // assigned cells as antecedents.
  function propagateTrail(seed) {
    let qh = 0, qt = 0;
    const push = L => { if (!inq[L]) { inq[L] = 1; queue[qt++ % NL] = L; } };
    if (seed === null) { for (let L = 0; L < NL; L++) push(L); }
    else for (const L of seed) push(L);
    while (qh < qt) {
      const L = queue[qh++ % NL]; inq[L] = 0;
      const n = loadLine(g, L);
      const auto = L < H ? rowAuto[L] : colAuto[L - H];
      if (!solveLine(auto, n)) { inq.fill(0); return L; }
      let ants = null;
      for (let i = 0; i < n; i++) {
        if (vals[i] === -1 && out[i] !== -1) {
          if (!ants) {
            ants = [];
            for (let j = 0; j < n; j++) if (vals[j] !== -1) ants.push(lineCell(L, j));
          }
          const idx = lineCell(L, i);
          assign(idx, out[i], ants);
          push(L < H ? H + i : i);
        }
      }
    }
    return -1;
  }

  // Propagation on a probe-branch copy, recording branch-local reasons.
  // Returns the conflict line, or -1.
  function propagateCopy(g2, seed, reasons, changed) {
    let qh = 0, qt = 0;
    const push = L => { if (!inq[L]) { inq[L] = 1; queue[qt++ % NL] = L; } };
    for (const L of seed) push(L);
    while (qh < qt) {
      const L = queue[qh++ % NL]; inq[L] = 0;
      const n = loadLine(g2, L);
      const auto = L < H ? rowAuto[L] : colAuto[L - H];
      if (!solveLine(auto, n)) { inq.fill(0); return L; }
      let ants = null;
      for (let i = 0; i < n; i++) {
        if (vals[i] === -1 && out[i] !== -1) {
          if (!ants) {
            ants = [];
            for (let j = 0; j < n; j++) if (vals[j] !== -1) ants.push(lineCell(L, j));
          }
          const idx = lineCell(L, i);
          g2[idx] = out[i];
          reasons.set(idx, ants);
          changed.push(idx);
          push(L < H ? H + i : i);
        }
      }
    }
    return -1;
  }

  // Expand branch cells through branch reasons to cells assigned in the main
  // grid (the probed cell x excluded): sound antecedents for a probing
  // deduction. Memoized per branch in assignment order.
  function branchClosures(reasons, changed, x) {
    const cache = new Map();
    for (const idx of changed) {
      used++;
      if (used > budget) throw new OutOfBudget();
      const set = new Set();
      const ants = reasons.get(idx);
      if (ants) for (const a of ants) {
        if (a === x) continue;
        if (g[a] !== -1) set.add(a);
        else {
          const sub = cache.get(a);
          if (sub) for (const s of sub) set.add(s);
        }
      }
      cache.set(idx, [...set]);
    }
    return cache;
  }
  function closureOfCells(cells, cache, x) {
    const set = new Set();
    for (const c of cells) {
      if (c === x) continue;
      if (g[c] !== -1) set.add(c);
      else {
        const sub = cache.get(c);
        if (sub) for (const s of sub) set.add(s);
      }
    }
    return [...set];
  }
  function assignedInLine(grid, L) {
    const n = L < H ? W : H;
    const cells = [];
    for (let i = 0; i < n; i++) { const idx = lineCell(L, i); if (grid[idx] !== -1) cells.push(idx); }
    return cells;
  }

  // Probing over candidate cells (queue-based). Deductions are assigned on
  // the trail with branch-closure antecedents. Returns a conflict line or -1.
  const probeInq = new Uint8Array(W * H);
  function probeTrail(seedCells, expand) {
    const queueP = [];
    const enqueue = idx => { if (g[idx] === -1 && !probeInq[idx]) { probeInq[idx] = 1; queueP.push(idx); } };
    const enqueueCross = idx => {
      if (!expand) return;
      const r = (idx / W) | 0, c = idx % W;
      for (let cc = 0; cc < W; cc++) enqueue(r * W + cc);
      for (let rr = 0; rr < H; rr++) enqueue(rr * W + c);
    };
    for (const idx of seedCells) enqueue(idx);
    let qh = 0;
    while (qh < queueP.length) {
      const x = queueP[qh++];
      probeInq[x] = 0;
      if (g[x] !== -1) continue;
      const branches = [];
      let forced = -1, forcedAnts = null;
      for (const v of [1, 0]) {
        const g2 = g.slice();
        g2[x] = v;
        const reasons = new Map();
        const changed = [];
        const cl = propagateCopy(g2, seedOf(x), reasons, changed);
        if (cl >= 0) {
          forced = 1 - v;
          forcedAnts = closureOfCells(assignedInLine(g2, cl), branchClosures(reasons, changed, x), x);
          break;
        }
        branches.push({ g2, reasons, changed });
      }
      if (forced !== -1) {
        assign(x, forced, forcedAnts);
        const mark = trailLen;
        const cl = propagateTrail(seedOf(x));
        if (cl >= 0) { probeInq.fill(0); return cl; }
        enqueueCross(x);
        for (let t = mark; t < trailLen; t++) enqueueCross(trail[t]);
        continue;
      }
      const [a, b] = branches;
      const cacheA = branchClosures(a.reasons, a.changed, x);
      const cacheB = branchClosures(b.reasons, b.changed, x);
      const seeds = [];
      const applied = [];
      for (const idx of a.changed) {
        if (g[idx] === -1 && b.g2[idx] === a.g2[idx]) {
          const ants = [...new Set([
            ...(cacheA.get(idx) || []),
            ...(cacheB.get(idx) || []),
          ])];
          assign(idx, a.g2[idx], ants);
          seeds.push(...seedOf(idx));
          applied.push(idx);
        }
      }
      if (seeds.length) {
        const mark = trailLen;
        const cl = propagateTrail(seeds);
        if (cl >= 0) { probeInq.fill(0); return cl; }
        for (const idx of applied) enqueueCross(idx);
        for (let t = mark; t < trailLen; t++) enqueueCross(trail[t]);
      }
    }
    return -1;
  }

  function tightCells(maxUnk) {
    const ru = new Int32Array(H), cu = new Int32Array(W);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (g[r * W + c] === -1) { ru[r]++; cu[c]++; }
    const cells = [];
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const r = (i / W) | 0, c = i % W;
      if (Math.min(ru[r], cu[c]) <= maxUnk) cells.push(i);
    }
    return cells;
  }

  function refreshMarginals() {
    for (let r = 0; r < H; r++) if (rowDirty[r]) {
      loadLine(g, r);
      rowLogZ[r] = countLine(rowAuto[r], W, rowP[r]);
      rowDirty[r] = 0;
    }
    for (let c = 0; c < W; c++) if (colDirty[c]) {
      loadLine(g, H + c);
      colLogZ[c] = countLine(colAuto[c], H, colP[c]);
      colDirty[c] = 0;
    }
  }

  function combinedP(idx) {
    const r = (idx / W) | 0, c = idx % W;
    const pr = rowP[r][c], pc = colP[c][r];
    const a = pr * pc, b = (1 - pr) * (1 - pc);
    const t = a + b;
    return t > 0 ? a / t : 0.5;
  }

  // CDCL decision: activity (VSIDS-style) combined with BP belief in the
  // loose phase and exact marginals in the endgame; saved phase breaks
  // near-ties in value choice.
  let decisionsSinceBP = 999;
  let probeMark = 0;
  // Returns a batch of [cell, value] decisions for one level: confident
  // cells together in the loose phase, a single cell in the endgame.
  function decide() {
    let unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
    const scored = [];
    if (unk > 500) {
      if (decisionsSinceBP >= 20) { runBP(); decisionsSinceBP = 0; }
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== -1) continue;
        const b = belief(i);
        let score = vsids[i] + 10 * Math.abs(b - 0.5);
        if (attemptNo > 0) score *= 0.9 + 0.2 * rnd();
        scored.push([score, i, Math.abs(b - 0.5) < 0.05 ? phase[i] : b >= 0.5 ? 1 : 0, Math.abs(b - 0.5)]);
      }
      decisionsSinceBP++;
      scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const batch = [];
      for (const s of scored) {
        if (batch.length && (s[3] <= 0.49 || batch.length >= 32)) break;
        batch.push([s[1], s[2]]);
      }
      return batch;
    }
    refreshMarginals();
    let best = -1, bestScore = -1, bestVal = 0;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const p = combinedP(i);
      let score = vsids[i] + 10 * Math.abs(p - 0.5);
      if (attemptNo > 0) score *= 0.9 + 0.2 * rnd();
      if (score > bestScore) {
        bestScore = score; best = i;
        bestVal = Math.abs(p - 0.5) < 0.05 ? phase[i] : p >= 0.5 ? 1 : 0;
      }
    }
    return best === -1 ? [] : [[best, bestVal]];
  }

  function search() {
    const levelMark = [0];
    curLevel = 0;
    resetMessages();
    let conflict = propagateAll(null);
    if (conflict) return null;
    let pcl = probeTrail(tightCells(24), false);
    if (pcl >= 0) return null;
    conflict = propagateAll([]);
    if (conflict) return null;
    probeMark = trailLen;
    let conflicts = 0, restartIdx = 0, conflictsAtRestart = 0, decisions = 0, lastProbeDec = -999;
    while (true) {
      let unk = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
      if (unk === 0) return g.slice();
      if (conflict) {
        if (curLevel === 0) return null;
        conflicts++;
        const conflictLits = conflict.line !== undefined
          ? assignedInLine(g, conflict.line).map(a => a * 2 + (1 - g[a]))
          : clauses[conflict.clause].lits.slice();
        const learned = analyze(conflictLits);
        for (const l of learned) vsids[litIdx(l)] += actInc;
        actInc *= 1.02;
        let uip = -1, backLevel = 0;
        for (const l of learned) {
          const lv = levelOf[litIdx(l)];
          if (lv === curLevel) uip = l;
          else if (lv > backLevel) backLevel = lv;
        }
        // Watch the UIP literal and the highest-level other literal.
        learned.sort((a, b) => (a === uip ? -1 : b === uip ? 1 : levelOf[litIdx(b)] - levelOf[litIdx(a)]));
        if (learned.length > 1) addClause(learned);
        if (conflicts % 500 === 0) reduceClauses();
        undo(levelMark[backLevel + 1] !== undefined ? levelMark[backLevel + 1] : trailLen);
        levelMark.length = backLevel + 1;
        curLevel = backLevel;
        clausePtr = levelMark[backLevel];
        const ants = learned.filter(l => l !== uip).map(l => litIdx(l));
        assign(litIdx(uip), litNeed(uip), ants);
        conflict = propagateAll(seedOf(litIdx(uip)));
        if (conflicts - conflictsAtRestart >= 100 * luby(restartIdx + 1)) {
          restartIdx++;
          conflictsAtRestart = conflicts;
          undo(levelMark[1] !== undefined ? levelMark[1] : trailLen);
          levelMark.length = 1;
          curLevel = 0;
          clausePtr = 0;
          resetMessages();
          decisionsSinceBP = 999;
          conflict = propagateAll([]);
          if (conflict) return null;
        }
        continue;
      }
      if (unk > 500 && decisions - lastProbeDec >= 20) {
        lastProbeDec = decisions;
        pcl = probeTrail(tightCells(16), false);
        if (pcl >= 0) { conflict = { line: pcl }; continue; }
        conflict = propagateAll([]);
        continue;
      }
      if (unk <= 500 && probeMark < trailLen) {
        const seed = tightCells(24);
        for (let t = probeMark; t < trailLen; t++) {
          const idx = trail[t], r = (idx / W) | 0, c = idx % W;
          for (let cc = 0; cc < W; cc++) if (g[r * W + cc] === -1) seed.push(r * W + cc);
          for (let rr = 0; rr < H; rr++) if (g[rr * W + c] === -1) seed.push(rr * W + c);
        }
        pcl = probeTrail(seed, true);
        probeMark = trailLen;
        if (pcl >= 0) { conflict = { line: pcl }; continue; }
        conflict = propagateAll([]);
        continue;
      }
      const batch = decide();
      if (!batch.length) return g.slice();
      // Probe each batch cell first: a contradiction under one value turns
      // the decision into an implication with a closure reason.
      let probed = false;
      const seeds = [];
      for (const [cell, val] of batch.slice(0, 4)) {
        if (g[cell] !== -1) continue;
        const branches = [];
        let forced = -1, forcedAnts = null;
        for (const v of [val, 1 - val]) {
          const g2 = g.slice();
          g2[cell] = v;
          const reasons = new Map();
          const changed = [];
          const cl = propagateCopy(g2, seedOf(cell), reasons, changed);
          if (cl >= 0) {
            forced = 1 - v;
            forcedAnts = closureOfCells(assignedInLine(g2, cl), branchClosures(reasons, changed, cell), cell);
            break;
          }
          branches.push({ g2, reasons, changed });
        }
        if (forced !== -1) {
          assign(cell, forced, forcedAnts);
          seeds.push(...seedOf(cell));
          probed = true;
        } else {
          const [a, b] = branches;
          const cacheA = branchClosures(a.reasons, a.changed, cell);
          const cacheB = branchClosures(b.reasons, b.changed, cell);
          for (const idx of a.changed) {
            if (g[idx] === -1 && b.g2[idx] === a.g2[idx]) {
              const ants = [...new Set([
                ...(cacheA.get(idx) || []),
                ...(cacheB.get(idx) || []),
              ])];
              assign(idx, a.g2[idx], ants);
              seeds.push(...seedOf(idx));
              probed = true;
            }
          }
        }
      }
      if (probed) { conflict = propagateAll(seeds); continue; }
      decisions++;
      conflict = null;
      for (const [cell, val] of batch) {
        if (g[cell] !== -1) continue;
        curLevel++;
        levelMark[curLevel] = trailLen;
        assign(cell, val, null);
        conflict = propagateAll(seedOf(cell));
        if (conflict) break;
      }
    }
  }

  return { search, setAttempt, grid: () => g.slice(), propagateRoot: () => propagateTrail(null) };
}

function solvePuzzle(p, cap, salt) {
  const { W, H } = p;
  const deadline = used + cap;
  const g0 = new Int8Array(W * H).fill(-1);
  let fallback = g0.slice();
  budget = deadline;
  const rootSolver = makeSolver(p);
  try {
    if (rootSolver.propagateRoot() >= 0) return fallback;
    fallback = rootSolver.grid();
  } catch (e) {
    if (e instanceof OutOfBudget) return fallback;
    throw e;
  }
  // One CDCL search with internal Luby restarts over the full budget.
  budget = deadline;
  const solver = makeSolver(p);
  solver.setAttempt(1, W * 1000 + H + (salt || 0) * 7919);
  try {
    const r = solver.search();
    if (r) return r;
  } catch (e) {
    if (!(e instanceof OutOfBudget)) throw e;
  }
  return fallback;
}

function gridText(g, W, H) {
  const rows = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += g[r * W + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const ids = readdirSync(IN).sort();
const puzzles = ids.map(id => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
const results = new Map();
// Budget shares weighted by area^1.5 (larger puzzles are harder). The
// first phase spends half the budget; later phases split the leftover
// among still-unsolved puzzles with a fresh search seed, so one hard
// puzzle cannot starve the rest.
const weight = p => Math.pow(p.W * p.H, 1.5);
let pending = puzzles.slice();
for (let phase = 0; phase < 4 && pending.length; phase++) {
  const remaining = TOTAL_BUDGET - used;
  if (remaining <= 0) break;
  const phaseBudget = phase === 0 ? Math.floor(remaining / 2) : remaining;
  const wsum = pending.reduce((a, x) => a + weight(x.p), 0);
  const still = [];
  for (const { id, p } of pending) {
    const cap = Math.max(1, Math.floor((phaseBudget * weight(p)) / Math.max(1, wsum)));
    const g = solvePuzzle(p, Math.min(cap, TOTAL_BUDGET - used), phase);
    let unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
    const prev = results.get(id);
    if (!prev || unk === 0) results.set(id, g);
    else {
      let pu = 0;
      for (let i = 0; i < prev.length; i++) if (prev[i] === -1) pu++;
      if (unk < pu) results.set(id, g);
    }
    if (unk > 0) still.push({ id, p });
  }
  pending = still;
}
for (const { id, p } of puzzles) {
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(results.get(id), p.W, p.H));
}
