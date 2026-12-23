/**
 * Node.js worker_threads Data-Parallel GPT Eğitim İşçisi
 *
 * Ana koordinatörden güncel düzleştirilmiş ağırlıkları (Float64Array) ve kendi
 * veri parçasını (shard) alır; gerçek ileri + analitik geri yayılım (isteğe bağlı
 * Activation Checkpointing ile) çalıştırır ve gradyan vektörünü zero-copy
 * transferable buffer olarak geri döndürür.
 */

import { parentPort } from 'node:worker_threads';
import {
  collectParamRefs,
  computeSequenceLossAndGrad,
  createZeroGrads,
  initWeights,
  transformerBackwardFromLogitGrad,
  transformerForward,
  transformerForwardAndBackwardCheckpointed,
  type ModelWeights,
  type TransformerConfig,
} from './transformerEngine.ts';

export interface WorkerTaskMessage {
  jobId: number;
  cfg: TransformerConfig;
  vocabSize: number;
  flatWeights: Float64Array;
  shardIds: number[][];
  gradientCheckpointing: boolean;
}

export interface WorkerResultMessage {
  jobId: number;
  flatGrads?: Float64Array;
  shardLoss: number;
  activeTokens: number;
  seqCount: number;
  computeMs: number;
  error?: string;
}

let cachedKey = '';
let workerWeights: ModelWeights | null = null;
let workerGrads: ModelWeights | null = null;
let workerZeroM: ModelWeights | null = null;
let workerZeroV: ModelWeights | null = null;

function ensureBuffers(cfg: TransformerConfig, vocabSize: number): void {
  const key = `${cfg.dModel}:${cfg.nHeads}:${cfg.headDim}:${cfg.nLayers}:${cfg.dFF}:${cfg.maxSeqLen}:${vocabSize}`;
  if (cachedKey === key && workerWeights && workerGrads && workerZeroM && workerZeroV) {
    return;
  }
  workerWeights = initWeights(cfg, vocabSize, 1);
  workerGrads = createZeroGrads(workerWeights);
  workerZeroM = createZeroGrads(workerWeights);
  workerZeroV = createZeroGrads(workerWeights);
  cachedKey = key;
}

function loadFlatIntoWeights(flat: Float64Array, target: ModelWeights): void {
  const refs = collectParamRefs(target, workerGrads!, workerZeroM!, workerZeroV!);
  let off = 0;
  for (const r of refs) {
    r.data.set(flat.subarray(off, off + r.data.length));
    off += r.data.length;
  }
}

function zeroAndFlattenGrads(grads: ModelWeights, outLen: number): Float64Array<ArrayBuffer> {
  const refs = collectParamRefs(workerWeights!, grads, workerZeroM!, workerZeroV!);
  const flat = new Float64Array(outLen);
  let off = 0;
  for (const r of refs) {
    flat.set(r.grad, off);
    r.grad.fill(0);
    off += r.grad.length;
  }
  return flat;
}

if (parentPort) {
  parentPort.on('message', (msg: WorkerTaskMessage) => {
    const t0 = performance.now();
    try {
      ensureBuffers(msg.cfg, msg.vocabSize);
      const weights = workerWeights!;
      const grads = workerGrads!;

      // Eski gradyanları temizle ve güncel model ağırlıklarını yükle
      const refs = collectParamRefs(weights, grads, workerZeroM!, workerZeroV!);
      for (const r of refs) r.grad.fill(0);
      loadFlatIntoWeights(msg.flatWeights, weights);

      const seqCount = msg.shardIds.length;
      if (seqCount === 0) {
        const emptyGrads = new Float64Array(msg.flatWeights.length);
        const reply: WorkerResultMessage = {
          jobId: msg.jobId,
          flatGrads: emptyGrads,
          shardLoss: 0,
          activeTokens: 0,
          seqCount: 0,
          computeMs: performance.now() - t0,
        };
        parentPort!.postMessage(reply, [emptyGrads.buffer]);
        return;
      }

      const invCount = 1 / seqCount;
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
            invCount
          );
          shardLoss += out.loss * invCount;
          activeTokens += out.activePositions;
        } else {
          const cache = transformerForward(msg.cfg, weights, ids, msg.vocabSize);
          const { loss, dLogits, activePositions } = computeSequenceLossAndGrad(
            cache,
            msg.vocabSize,
            0,
            invCount
          );
          transformerBackwardFromLogitGrad(msg.cfg, weights, grads, cache, dLogits, msg.vocabSize);
          shardLoss += loss * invCount;
          activeTokens += activePositions;
        }
      }

      const flatGrads = zeroAndFlattenGrads(grads, msg.flatWeights.length);
      const computeMs = performance.now() - t0;
      const reply: WorkerResultMessage = {
        jobId: msg.jobId,
        flatGrads,
        shardLoss,
        activeTokens,
        seqCount,
        computeMs,
      };
      parentPort!.postMessage(reply, [flatGrads.buffer]);
    } catch (err) {
      const reply: WorkerResultMessage = {
        jobId: msg.jobId,
        shardLoss: 0,
        activeTokens: 0,
        seqCount: 0,
        computeMs: performance.now() - t0,
        error: err instanceof Error ? err.message : String(err),
      };
      parentPort!.postMessage(reply);
    }
  });
}
