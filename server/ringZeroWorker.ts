/**
 * Gerçek Ring All-Reduce (Scatter-Reduce + All-Gather) & ZeRO-Stage-2 Optimizasyon İşçisi
 *
 * Her işçi Node.js MessagePort halkası üzerinden yalnızca komşu işçiye parçalı
 * tampon gönderir. Scatter-Reduce sonunda her işçi yalnızca kendi 1/W diliminin
 * (ZeRO-2) AdamW momentlarını (mShard, vShard) tutar ve günceller; ardından
 * All-Gather halkasıyla güncellenmiş ağırlıkları paylaşır.
 */

import { parentPort, type MessagePort } from 'node:worker_threads';
import {
  collectWeightGradPairs,
  computeSequenceLossAndGrad,
  createZeroGrads,
  initWeights,
  transformerBackwardFromLogitGrad,
  transformerForward,
  transformerForwardAndBackwardCheckpointed,
  type ModelWeights,
  type TransformerConfig,
} from './transformerEngine.ts';

export interface RingWorkerInitMessage {
  type: 'init';
  rank: number;
  worldSize: number;
  nextPort: MessagePort | null;
  prevPort: MessagePort | null;
}

export interface RingWorkerStepMessage {
  type: 'step';
  jobId: number;
  cfg: TransformerConfig;
  vocabSize: number;
  flatWeights: Float64Array;
  shardIds: number[][];
  lr: number;
  weightDecay: number;
  stepNum: number;
  gradientCheckpointing: boolean;
}

export interface RingWorkerStepResult {
  type: 'result';
  jobId: number;
  rank: number;
  shardLoss: number;
  activeTokens: number;
  ringBytesSent: number;
  zero2OptimizerBytes: number;
  updatedFlatWeights?: Float64Array;
  computeMs: number;
  ringCommMs: number;
  error?: string;
}

interface RingChunkMsg {
  phase: 'sr' | 'ag';
  jobId: number;
  round: number;
  chunkIdx: number;
  buf: Float64Array;
}

let rank = 0;
let worldSize = 1;
let nextPort: MessagePort | null = null;
let prevPort: MessagePort | null = null;

let cachedKey = '';
let wWeights: ModelWeights | null = null;
let wGrads: ModelWeights | null = null;
let flatGradBuf: Float64Array | null = null;
let zero2M: Float64Array | null = null;
let zero2V: Float64Array | null = null;
let workerAdamStep = 0;

const incomingInbox = new Map<string, Float64Array>();
const incomingWaiters = new Map<string, (buf: Float64Array) => void>();

function attachPrevListener(port: MessagePort): void {
  port.on('message', (msg: RingChunkMsg) => {
    const key = `${msg.jobId}:${msg.phase}:${msg.round}:${msg.chunkIdx}`;
    const waiter = incomingWaiters.get(key);
    if (waiter) {
      incomingWaiters.delete(key);
      waiter(msg.buf);
    } else {
      incomingInbox.set(key, msg.buf);
    }
  });
}

function waitForRingChunk(jobId: number, phase: 'sr' | 'ag', round: number, chunkIdx: number): Promise<Float64Array> {
  const key = `${jobId}:${phase}:${round}:${chunkIdx}`;
  const existing = incomingInbox.get(key);
  if (existing) {
    incomingInbox.delete(key);
    return Promise.resolve(existing);
  }
  return new Promise<Float64Array>((resolve) => {
    incomingWaiters.set(key, resolve);
  });
}

function computeChunkBounds(totalLen: number, p: number): Array<{ start: number; end: number }> {
  const bounds: Array<{ start: number; end: number }> = [];
  const base = Math.floor(totalLen / p);
  const rem = totalLen % p;
  let off = 0;
  for (let i = 0; i < p; i++) {
    const len = base + (i < rem ? 1 : 0);
    bounds.push({ start: off, end: off + len });
    off += len;
  }
  return bounds;
}

function ensureWorkerState(cfg: TransformerConfig, vocabSize: number, totalLen: number, ownerLen: number): void {
  const key = `${cfg.dModel}:${cfg.nHeads}:${cfg.nKvHeads}:${cfg.nLayers}:${cfg.dFF}:${vocabSize}:${totalLen}:${ownerLen}`;
  if (cachedKey === key && wWeights && wGrads && flatGradBuf && zero2M && zero2V) {
    return;
  }
  wWeights = initWeights(cfg, vocabSize, 1);
  wGrads = createZeroGrads(wWeights);
  flatGradBuf = new Float64Array(totalLen);
  // ZeRO-Stage-2: her işçi YALNIZCA toplam optimize edici durumlarının 1/W kadarını tutar!
  zero2M = new Float64Array(ownerLen);
  zero2V = new Float64Array(ownerLen);
  workerAdamStep = 0;
  cachedKey = key;
}

if (parentPort) {
  parentPort.on('message', async (msg: RingWorkerInitMessage | RingWorkerStepMessage) => {
    if (msg.type === 'init') {
      rank = msg.rank;
      worldSize = msg.worldSize;
      nextPort = msg.nextPort;
      prevPort = msg.prevPort;
      if (prevPort) attachPrevListener(prevPort);
      parentPort!.postMessage({ type: 'ready', rank });
      return;
    }

    const tCompute0 = performance.now();
    try {
      const totalLen = msg.flatWeights.length;
      const bounds = computeChunkBounds(totalLen, worldSize);
      const ownerChunkIdx = (rank + 1) % worldSize;
      const ownerBound = bounds[ownerChunkIdx];
      const ownerLen = ownerBound.end - ownerBound.start;

      ensureWorkerState(msg.cfg, msg.vocabSize, totalLen, ownerLen);
      const weights = wWeights!;
      const grads = wGrads!;
      const flatGrad = flatGradBuf!;
      const mShard = zero2M!;
      const vShard = zero2V!;

      // Ağırlıkları yükle ve yerel gradyanları sıfırla
      const pairs = collectWeightGradPairs(weights, grads);
      let off = 0;
      for (const p of pairs) {
        p.data.set(msg.flatWeights.subarray(off, off + p.data.length));
        p.grad.fill(0);
        off += p.data.length;
      }

      const seqCount = msg.shardIds.length;
      const scale = seqCount > 0 ? 1 / seqCount : 1;
      let shardLoss = 0;
      let activeTokens = 0;

      for (const ids of msg.shardIds) {
        if (ids.length < 2) continue;
        if (msg.gradientCheckpointing) {
          const out = transformerForwardAndBackwardCheckpointed(
            msg.cfg,
            weights,
            grads,
            ids,
            msg.vocabSize,
            0,
            scale
          );
          shardLoss += out.loss * scale;
          activeTokens += out.activePositions;
        } else {
          const cache = transformerForward(msg.cfg, weights, ids, msg.vocabSize);
          const { loss, dLogits, activePositions } = computeSequenceLossAndGrad(
            cache,
            msg.vocabSize,
            0,
            scale
          );
          transformerBackwardFromLogitGrad(msg.cfg, weights, grads, cache, dLogits, msg.vocabSize);
          shardLoss += loss * scale;
          activeTokens += activePositions;
        }
      }

      // Gradyanları düz vektöre kopyala
      let gOff = 0;
      for (const p of pairs) {
        flatGrad.set(p.grad, gOff);
        gOff += p.grad.length;
      }
      const computeMs = performance.now() - tCompute0;

      // Faz 1: Ring Scatter-Reduce (W - 1 tur)
      const tRing0 = performance.now();
      let ringBytesSent = 0;
      if (worldSize > 1 && nextPort && prevPort) {
        for (let r = 0; r < worldSize - 1; r++) {
          const sendChunk = (rank - r + worldSize) % worldSize;
          const recvChunk = (rank - r - 1 + worldSize) % worldSize;
          const sb = bounds[sendChunk];
          const sendCopy = new Float64Array(flatGrad.subarray(sb.start, sb.end));
          ringBytesSent += sendCopy.byteLength;

          const recvPromise = waitForRingChunk(msg.jobId, 'sr', r, recvChunk);
          nextPort.postMessage(
            { phase: 'sr', jobId: msg.jobId, round: r, chunkIdx: sendChunk, buf: sendCopy } satisfies RingChunkMsg,
            [sendCopy.buffer]
          );
          const incoming = await recvPromise;
          const rb = bounds[recvChunk];
          for (let i = 0; i < incoming.length; i++) {
            flatGrad[rb.start + i] += incoming[i];
          }
        }
      }

      // Faz 2: ZeRO-Stage-2 Parçalı AdamW (her işçi yalnızca kendi ownerBound 1/W dilimini günceller!)
      const invWorld = 1 / worldSize;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      workerAdamStep += 1;
      const bc1 = 1 - Math.pow(beta1, workerAdamStep);
      const bc2 = 1 - Math.pow(beta2, workerAdamStep);
      const updatedWeights = new Float64Array(msg.flatWeights);

      let ownerNormSq = 0;
      for (let i = 0; i < ownerLen; i++) {
        const g = flatGrad[ownerBound.start + i] * invWorld;
        ownerNormSq += g * g;
      }
      const shardMaxNorm = 1.0 / Math.sqrt(Math.max(1, worldSize));
      const ownerNorm = Math.sqrt(ownerNormSq);
      const clipScale = ownerNorm > shardMaxNorm ? shardMaxNorm / ownerNorm : 1.0;

      for (let i = 0; i < ownerLen; i++) {
        const gIdx = ownerBound.start + i;
        const gVal = flatGrad[gIdx] * invWorld * clipScale;
        mShard[i] = beta1 * mShard[i] + (1 - beta1) * gVal;
        vShard[i] = beta2 * vShard[i] + (1 - beta2) * gVal * gVal;
        const mHat = mShard[i] / bc1;
        const vHat = vShard[i] / bc2;
        const wOld = updatedWeights[gIdx];
        updatedWeights[gIdx] =
          wOld * (1 - msg.lr * msg.weightDecay) - msg.lr * (mHat / (Math.sqrt(vHat) + eps));
      }

      // Faz 3: Ring All-Gather (W - 1 tur): güncellenmiş ağırlık dilimleri tüm işçilere yayılır
      if (worldSize > 1 && nextPort && prevPort) {
        for (let r = 0; r < worldSize - 1; r++) {
          const sendChunk = (ownerChunkIdx - r + worldSize) % worldSize;
          const recvChunk = (ownerChunkIdx - r - 1 + worldSize) % worldSize;
          const sb = bounds[sendChunk];
          const sendCopy = new Float64Array(updatedWeights.subarray(sb.start, sb.end));
          ringBytesSent += sendCopy.byteLength;

          const recvPromise = waitForRingChunk(msg.jobId, 'ag', r, recvChunk);
          nextPort.postMessage(
            { phase: 'ag', jobId: msg.jobId, round: r, chunkIdx: sendChunk, buf: sendCopy } satisfies RingChunkMsg,
            [sendCopy.buffer]
          );
          const incoming = await recvPromise;
          const rb = bounds[recvChunk];
          updatedWeights.set(incoming, rb.start);
        }
      }
      const ringCommMs = performance.now() - tRing0;

      const reply: RingWorkerStepResult = {
        type: 'result',
        jobId: msg.jobId,
        rank,
        shardLoss,
        activeTokens,
        ringBytesSent,
        zero2OptimizerBytes: mShard.byteLength + vShard.byteLength,
        updatedFlatWeights: rank === 0 ? updatedWeights : undefined,
        computeMs,
        ringCommMs,
      };
      if (rank === 0) {
        parentPort!.postMessage(reply, [updatedWeights.buffer]);
      } else {
        parentPort!.postMessage(reply);
      }
    } catch (err) {
      parentPort!.postMessage({
        type: 'result',
        jobId: msg.jobId,
        rank,
        shardLoss: 0,
        activeTokens: 0,
        ringBytesSent: 0,
        zero2OptimizerBytes: 0,
        computeMs: 0,
        ringCommMs: 0,
        error: err instanceof Error ? err.message : String(err),
      } satisfies RingWorkerStepResult);
    }
  });
}
