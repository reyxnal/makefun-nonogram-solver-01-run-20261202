import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const TOTAL_BUDGET = 2000000;
let used = 0;
let budget = TOTAL_BUDGET;
class OutOfBudget extends Error {}
function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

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
  const g = new Int8Array(W * H).fill(-1);
  const trail = new Int32Array(W * H);
  let trailLen = 0;
  const levelOf = new Int32Array(W * H).fill(-1);
  const reasonAnts = new Array(W * H).fill(null);
  let curLevel = 0;

  let rngState = 1, attemptNo = 0, attemptSalt = 0;
  function rnd() {
    rngState |= 0; rngState = rngState + 0x6D2B79F5 | 0;
    let t = Math.imul(rngState ^ rngState >>> 15, 1 | rngState);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }
  function setAttempt(a, seedBase, salt) {
    attemptNo = a;
    attemptSalt = salt || 0;
    rngState = (seedBase + a * 99991 + 12345) | 0;
  }

  function forwardInto(auto, n, actArr, actCntArr) {
    const { S, n0, n1, acc } = auto;
    seen.fill(0, 0, S);
    actArr[0] = 0; actCntArr[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = vals[i], base = i * S, nb = (i + 1) * S, stamp = i + 2;
      let cnt = 0;
      const c = actCntArr[i];
      for (let a = 0; a < c; a++) {
        const s = actArr[base + a];
        if (v !== 1) { const t = n0[s]; if (t >= 0 && seen[t] !== stamp) { seen[t] = stamp; actArr[nb + cnt++] = t; } }
        if (v !== 0) { const t = n1[s]; if (t >= 0 && seen[t] !== stamp) { seen[t] = stamp; actArr[nb + cnt++] = t; } }
      }
      actCntArr[i + 1] = cnt;
      if (cnt === 0) return false;
    }
    const lb = n * S;
    for (let a = 0; a < actCntArr[n]; a++) if (acc[actArr[lb + a]]) return true;
    return false;
  }
  function forward(auto, n) { return forwardInto(auto, n, act, actCnt); }
  const lineVer = new Int32Array(NL);
  const actCache = Array.from({ length: NL }, () => ({ act: new Int32Array((maxN + 1) * maxS), actCnt: new Int32Array(maxN + 1), ver: -1 }));
  function lineAct(auto, n, L) {
    const c = actCache[L];
    if (c.ver !== lineVer[L]) { forwardInto(auto, n, c.act, c.actCnt); c.ver = lineVer[L]; }
    return c;
  }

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

  function countWeighted(auto, n, mw, msgOut, L) {
    used += 2;
    if (used > budget) throw new OutOfBudget();
    const ca = lineAct(auto, n, L);
    const act = ca.act, actCnt = ca.actCnt;
    const S = auto.S, n0 = auto.n0, n1 = auto.n1, acc = auto.acc;
    const Fv = F, Bv = B, vv = vals;
    Fv[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = vv[i], base = i * S, nb = base + S;
      const ci1 = actCnt[i + 1];
      for (let a = 0; a < ci1; a++) Fv[nb + act[nb + a]] = 0;
      const w1 = v === 1 ? 1 : v === 0 ? 0 : mw[i];
      const w0 = 1 - w1;
      const has0 = w0 > 0, has1 = w1 > 0;
      let sum = 0;
      const ci = actCnt[i];
      for (let a = 0; a < ci; a++) {
        const s = act[base + a], f = Fv[base + s];
        if (has0) { const t = n0[s]; if (t >= 0) { const add = f * w0; Fv[nb + t] += add; sum += add; } }
        if (has1) { const t = n1[s]; if (t >= 0) { const add = f * w1; Fv[nb + t] += add; sum += add; } }
      }
      if (sum > 0 && (sum < 1e-100 || (i & 15) === 15)) {
        const inv = 1 / sum;
        for (let a = 0; a < ci1; a++) Fv[nb + act[nb + a]] *= inv;
      }
    }
    const lb = n * S;
    const cn = actCnt[n];
    for (let a = 0; a < cn; a++) { const s = act[lb + a]; Bv[lb + s] = acc[s] ? 1 : 0; }
    for (let i = n - 1; i >= 0; i--) {
      const v = vv[i], base = i * S, nb = base + S;
      const w1 = v === 1 ? 1 : v === 0 ? 0 : mw[i];
      const w0 = 1 - w1;
      const has0 = w0 > 0, has1 = w1 > 0;
      let sum = 0, mw0 = 0, mw1 = 0;
      const ci = actCnt[i];
      for (let a = 0; a < ci; a++) {
        const s = act[base + a];
        let b = 0;
        const t0 = n0[s], t1 = n1[s];
        if (has0 && t0 >= 0) b += w0 * Bv[nb + t0];
        if (has1 && t1 >= 0) b += w1 * Bv[nb + t1];
        Bv[base + s] = b; sum += b;
        if (v === -1) {
          const f = Fv[base + s];
          if (t0 >= 0) mw0 += f * Bv[nb + t0];
          if (t1 >= 0) mw1 += f * Bv[nb + t1];
        }
      }
      if (sum > 0 && (sum < 1e-100 || (i & 15) === 0)) { const inv = 1 / sum; for (let a = 0; a < ci; a++) Bv[base + act[base + a]] *= inv; }
      if (v !== -1) msgOut[i] = v;
      else { const tot = mw0 + mw1; msgOut[i] = tot > 0 ? mw1 / tot : 0.5; }
    }
  }

  const mr = new Float64Array(W * H).fill(0.5);
  const mc = new Float64Array(W * H).fill(0.5);
  const mw = new Float64Array(maxN);
  const msgOut = new Float64Array(maxN);
  const rowBP = new Uint8Array(H);
  const colBP = new Uint8Array(W);
  const bpRowDirty = new Uint8Array(H);
  const bpColDirty = new Uint8Array(W);
  let bpFull = 1;
  function resetMessages(jitterAmp) {
    if (jitterAmp > 0) {
      for (let i = 0; i < mr.length; i++) { mr[i] = 0.5 + (rnd() - 0.5) * jitterAmp; mc[i] = 0.5 + (rnd() - 0.5) * jitterAmp; }
    } else { mr.fill(0.5); mc.fill(0.5); }
    bpFull = 1;
  }
  function runBP(rounds, mark, damp, tol) {
    rounds = rounds || 8; mark = mark || 0.01; damp = damp === undefined ? 0.5 : damp; tol = tol || 0.01;
    if (bpFull) { rowBP.fill(1); colBP.fill(1); bpFull = 0; }
    else {
      for (let r = 0; r < H; r++) if (bpRowDirty[r]) rowBP[r] = 1;
      for (let c = 0; c < W; c++) if (bpColDirty[c]) colBP[c] = 1;
    }
    bpRowDirty.fill(0); bpColDirty.fill(0);
    for (let round = 0; round < rounds; round++) {
      let any = false, maxChange = 0;
      for (let r = 0; r < H; r++) {
        if (!rowBP[r]) continue;
        rowBP[r] = 0; any = true;
        loadLine(g, r);
        for (let c = 0; c < W; c++) mw[c] = mc[r * W + c];
        countWeighted(rowAuto[r], W, mw, msgOut, r);
        for (let c = 0; c < W; c++) {
          const idx = r * W + c;
          if (g[idx] !== -1) { mr[idx] = g[idx]; continue; }
          const nv = mr[idx] * damp + msgOut[c] * (1 - damp);
          const chg = Math.abs(nv - mr[idx]); if (chg > maxChange) maxChange = chg; if (chg > mark) colBP[c] = 1;
          mr[idx] = nv;
        }
      }
      for (let c = 0; c < W; c++) {
        if (!colBP[c]) continue;
        colBP[c] = 0; any = true;
        loadLine(g, H + c);
        for (let r = 0; r < H; r++) mw[r] = mr[r * W + c];
        countWeighted(colAuto[c], H, mw, msgOut, H + c);
        for (let r = 0; r < H; r++) {
          const idx = r * W + c;
          if (g[idx] !== -1) { mc[idx] = g[idx]; continue; }
          const nv = mc[idx] * damp + msgOut[r] * (1 - damp);
          const chg = Math.abs(nv - mc[idx]); if (chg > maxChange) maxChange = chg; if (chg > mark) rowBP[r] = 1;
          mc[idx] = nv;
        }
      }
      if (!any || maxChange < tol) break;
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
    bpRowDirty[(idx / W) | 0] = 1;
    bpColDirty[idx % W] = 1;
    lineVer[(idx / W) | 0]++;
    lineVer[H + (idx % W)]++;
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
    if (probeMark > mark) probeMark = mark;
    while (trailLen > mark) {
      const idx = trail[--trailLen];
      phase[idx] = g[idx];
      g[idx] = -1;
      levelOf[idx] = -1;
      reasonAnts[idx] = null;
      markDirty(idx);
    }
  }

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
  const minSeen = new Int32Array(W * H);
  const minVisited = new Int32Array(W * H);
  const minMemo = new Int8Array(W * H);
  const minMemoStamp = new Int32Array(W * H);
  let minStamp = 0;
  function minimizeLearned(learned, uip) {
    if (learned.length <= 2) return learned;
    minStamp++;
    const stamp = minStamp;
    for (const l of learned) minSeen[litIdx(l)] = stamp;
    function redundant(idx) {
      minStamp++;
      const vstamp = minStamp;
      const stack = [idx];
      let visits = 0;
      while (stack.length) {
        const x = stack.pop();
        if (minVisited[x] === vstamp) continue;
        minVisited[x] = vstamp;
        if ((++visits & 31) === 0) { used++; if (used > budget) throw new OutOfBudget(); }
        if (minMemoStamp[x] === stamp) { if (!minMemo[x]) return false; continue; }
        if (minSeen[x] === stamp || levelOf[x] === 0) continue;
        const ants = reasonAnts[x];
        if (!ants) return false;
        for (const a of ants) stack.push(a);
      }
      return true;
    }
    const out = [];
    for (const l of learned) {
      if (l === uip) { out.push(l); continue; }
      const idx = litIdx(l);
      minSeen[idx] = 0;
      const r = redundant(idx);
      minMemoStamp[idx] = stamp; minMemo[idx] = r ? 1 : 0;
      if (r) continue;
      minSeen[idx] = stamp;
      out.push(l);
    }
    return out;
  }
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
          reasons.list.push(ants);
          changed.push(idx);
          push(L < H ? H + i : i);
        }
      }
    }
    return -1;
  }

  const closureMark = new Int32Array(W * H);
  const closurePos = new Int32Array(W * H);
  const closurePosStamp = new Int32Array(W * H);
  let closureStamp = 0;
  function branchClosures(reasons, changed, x) {
    closureStamp++;
    const stamp = closureStamp;
    for (let ci = 0; ci < changed.length; ci++) { closurePos[changed[ci]] = ci; closurePosStamp[changed[ci]] = stamp; }
    const cache = new Array(changed.length);
    for (let ci = 0; ci < changed.length; ci++) {
      const idx = changed[ci];
      used++;
      if (used > budget) throw new OutOfBudget();
      closureStamp++;
      const list = [];
      const ants = reasons.list[ci];
      if (ants) for (const a of ants) {
        if (a === x) continue;
        if (g[a] !== -1) { if (closureMark[a] !== closureStamp) { closureMark[a] = closureStamp; list.push(a); } }
        else if (closurePosStamp[a] === stamp) {
          const sub = cache[closurePos[a]];
          if (sub) for (const s of sub) if (closureMark[s] !== closureStamp) { closureMark[s] = closureStamp; list.push(s); }
        }
      }
      cache[ci] = list;
    }
    return { cache, stamp };
  }
  function closureList(cc, idx) {
    return closurePosStamp[idx] === cc.stamp ? cc.cache[closurePos[idx]] : null;
  }
  function closureOfCells(cells, cc, x) {
    closureStamp++;
    const list = [];
    for (const c of cells) {
      if (c === x) continue;
      if (g[c] !== -1) { if (closureMark[c] !== closureStamp) { closureMark[c] = closureStamp; list.push(c); } }
      else if (closurePosStamp[c] === cc.stamp) {
        const sub = cc.cache[closurePos[c]];
        if (sub) for (const s of sub) if (closureMark[s] !== closureStamp) { closureMark[s] = closureStamp; list.push(s); }
      }
    }
    return list;
  }
  function unionAnts(a, b) {
    closureStamp++;
    const list = [];
    if (a) for (const s of a) if (closureMark[s] !== closureStamp) { closureMark[s] = closureStamp; list.push(s); }
    if (b) for (const s of b) if (closureMark[s] !== closureStamp) { closureMark[s] = closureStamp; list.push(s); }
    return list;
  }
  function assignedInLine(grid, L) {
    const n = L < H ? W : H;
    const cells = [];
    for (let i = 0; i < n; i++) { const idx = lineCell(L, i); if (grid[idx] !== -1) cells.push(idx); }
    return cells;
  }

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
        const reasons = { list: [] };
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
      const aLists = a.changed.map(idx => closureList(cacheA, idx));
      const cacheB = branchClosures(b.reasons, b.changed, x);
      const seeds = [];
      const applied = [];
      for (let ci = 0; ci < a.changed.length; ci++) {
        const idx = a.changed[ci];
        if (g[idx] === -1 && b.g2[idx] === a.g2[idx]) {
          const ants = unionAnts(aLists[ci], closureList(cacheB, idx));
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

  let decisionsSinceBP = 999;
  let probeMark = 0;
  let lastMaxBias = 0;
  function decide() {
    let unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
    const scored = [];
    if (unk > 1400) {
      if (decisionsSinceBP >= 2) { runBP(); decisionsSinceBP = 0; }
      lastMaxBias = 0;
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== -1) continue;
        const b = belief(i);
        const bias = Math.abs(b - 0.5);
        if (bias > lastMaxBias) lastMaxBias = bias;
        let score = vsids[i] + 10 * bias;
        if (attemptNo > 0) score *= 0.9 + 0.2 * rnd();
        scored.push([score, i, bias < 0.05 ? phase[i] : b >= 0.5 ? 1 : 0, bias]);
      }
      decisionsSinceBP++;
      scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const batch = [];
      for (const s of scored) {
        if (batch.length && (s[3] < 0.499 || batch.length >= 4)) break;
        batch.push([s[1], s[2]]);
      }
      return batch;
    }
    runBP(30, 0.002, 0.4, 0.002);
    const ru = new Int32Array(H), cu = new Int32Array(W);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (g[r * W + c] === -1) { ru[r]++; cu[c]++; }
    let best = -1, bestScore = -1, bestVal = 0;
    lastMaxBias = 0;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const p = belief(i);
      if (Math.abs(p - 0.5) > lastMaxBias) lastMaxBias = Math.abs(p - 0.5);
      let score = vsids[i] + 10 * Math.abs(p - 0.5) + 24 / (1 + Math.min(ru[(i / W) | 0], cu[i % W]));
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
    resetMessages(attemptSalt > 0 ? 0.2 : 0);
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
        const learnedRaw = analyze(conflictLits);
        for (const l of learnedRaw) vsids[litIdx(l)] += actInc;
        actInc *= 1.02;
        let uip = -1;
        for (const l of learnedRaw) if (levelOf[litIdx(l)] === curLevel) uip = l;
        const learned = minimizeLearned(learnedRaw, uip);
        let backLevel = 0;
        for (const l of learned) {
          const lv = levelOf[litIdx(l)];
          if (lv !== curLevel && lv > backLevel) backLevel = lv;
        }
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
        if (conflicts - conflictsAtRestart >= 1000000000 * luby(restartIdx + 1)) {
          restartIdx++;
          conflictsAtRestart = conflicts;
          undo(levelMark[1] !== undefined ? levelMark[1] : trailLen);
          levelMark.length = 1;
          curLevel = 0;
          clausePtr = 0;
          resetMessages(Math.min(0.3, 0.05 * restartIdx));
          decisionsSinceBP = 999;
          conflict = propagateAll([]);
          if (conflict) return null;
        }
        continue;
      }
      if (unk > 1400 && decisions - lastProbeDec >= 20) {
        lastProbeDec = decisions;
        pcl = probeTrail(tightCells(16), false);
        if (pcl >= 0) { conflict = { line: pcl }; continue; }
        conflict = propagateAll([]);
        continue;
      }
      if (unk <= 2000 && trailLen - probeMark >= 30) {
        const before = trailLen;
        pcl = probeTrail(tightCells(999), false);
        probeMark = trailLen;
        if (pcl >= 0) { conflict = { line: pcl }; continue; }
        conflict = propagateAll([]);
        if (conflict) continue;
        if (trailLen > before) continue;
      }
      const batch = decide();
      if (!batch.length) return g.slice();
      let probed = false;
      const seeds = [];
      for (const [cell, val] of lastMaxBias >= 0.499 ? [] : batch.slice(0, 4)) {
        if (g[cell] !== -1) continue;
        const branches = [];
        let forced = -1, forcedAnts = null;
        for (const v of [val, 1 - val]) {
          const g2 = g.slice();
          g2[cell] = v;
          const reasons = { list: [] };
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
          const aLists = a.changed.map(idx => closureList(cacheA, idx));
          const cacheB = branchClosures(b.reasons, b.changed, cell);
          for (let ci = 0; ci < a.changed.length; ci++) {
            const idx = a.changed[ci];
            if (g[idx] === -1 && b.g2[idx] === a.g2[idx]) {
              const ants = unionAnts(aLists[ci], closureList(cacheB, idx));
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

  function searchBP(accurate) {
    curLevel = 0;
    resetMessages(0.2);
    if (propagateTrail(null) >= 0) return null;
    if (probeTrail(tightCells(24), false) >= 0) return null;
    const frames = [];
    let framesSinceProbe = 0;
    function backtrack() {
      while (frames.length) {
        const f = frames[frames.length - 1];
        undo(f.mark);
        if (!f.flipped) {
          f.flipped = true;
          assign(f.cell, 1 - f.val, null);
          if (propagateTrail(seedOf(f.cell)) < 0) return true;
        } else frames.pop();
      }
      return false;
    }
    while (true) {
      let unk = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
      if (unk === 0) return g.slice();
      if (accurate) runBP(16, 0.002, 0.4, 0.002); else if (unk <= 1400) runBP(30, 0.002, 0.4, 0.002); else runBP();
      let maxBias = 0, maxCell = -1, maxVal = 0;
      const cands = [];
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== -1) continue;
        const b = belief(i);
        const bias = Math.abs(b - 0.5);
        if (maxCell === -1 || bias > maxBias) { maxBias = bias; maxCell = i; maxVal = b >= 0.5 ? 1 : 0; }
        if (bias >= 0.499) cands.push([bias, i, b >= 0.5 ? 1 : 0]);
      }
      cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      if (unk <= 2000 && framesSinceProbe >= 10 || (!cands.length && framesSinceProbe >= 40)) {
        const before = trailLen;
        const pcl = probeTrail(tightCells(999), false);
        framesSinceProbe = 0;
        if (pcl >= 0) { if (!backtrack()) return null; continue; }
        if (trailLen > before) continue;
      }
      const batch = cands.length ? cands.slice(0, accurate || unk <= 1400 ? 1 : 4) : [[maxBias, maxCell, maxVal]];
      let conflicted = false;
      for (const [, cell, val] of batch) {
        if (g[cell] !== -1) continue;
        frames.push({ cell, val, mark: trailLen, flipped: false });
        framesSinceProbe++;
        assign(cell, val, null);
        if (propagateTrail(seedOf(cell)) >= 0) { conflicted = true; break; }
      }
      if (conflicted && !backtrack()) return null;
    }
  }

  return { search, searchBP, setAttempt, grid: () => g.slice(), propagateRoot: () => propagateTrail(null) };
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
  budget = deadline;
  const solver = makeSolver(p);
  solver.setAttempt(1, W * 1000 + H + (salt || 0) * 7919, salt || 0);
  try {
    const r = (salt || 0) === 2 ? solver.searchBP(true) : ((salt || 0) === 1 || ((salt || 0) === 0 && W * H <= 2600)) ? solver.searchBP(false) : solver.search();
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
const weight = p => Math.pow(p.W * p.H, 1.5);
let pending = puzzles.slice();
const cumFrac = [0.5, 0.62, 0.92, 1.0];
for (let phase = 0; phase < 4 && pending.length; phase++) {
  const remaining = TOTAL_BUDGET - used;
  if (remaining <= 0) break;
  const phaseBudget = Math.min(remaining, Math.max(1, Math.floor(TOTAL_BUDGET * cumFrac[phase]) - used));
  if (phase > 0) {
    const unkOf = id => { const g = results.get(id); let u = 0; if (g) for (let i = 0; i < g.length; i++) if (g[i] === -1) u++; return u; };
    pending.sort((a, b) => unkOf(a.id) - unkOf(b.id));
  }
  if (phase === 0) pending.sort((a, b) => { const ta = a.p.W * a.p.H > 2600 ? 1 : 0, tb = b.p.W * b.p.H > 2600 ? 1 : 0; return ta - tb || (ta ? weight(b.p) - weight(a.p) : weight(a.p) - weight(b.p)); });
  const roundCapMax = [360000, 400000, 600000, 800000][phase];
  const roundStart = used;
  const still = [];
  const share = Math.max(1, Math.floor(phaseBudget / pending.length));
  for (let pi = 0; pi < pending.length; pi++) {
    const { id, p } = pending[pi];
    const reserve = phase < 2 ? share * (pending.length - pi - 1) : 0;
    const cap = Math.min(roundCapMax, Math.max(1, phaseBudget - (used - roundStart) - reserve));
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
