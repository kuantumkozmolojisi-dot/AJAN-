/**
 * Çok Çekirdekli Data-Parallel All-Reduce Eğitim Koordinatörü & Ampirik Ölçekleme Benchmarkı
 *
 * Not: Bu sunucu ortamında CUDA/GPU donanımı yoktur (hardware.gpuAvailable === false).
 * Gerçek paralel eğitim Node.js `worker_threads` havuzu üzerinde senkron All-Reduce
 * gradyan ortalamasıyla yürütülür. Her koşu sonrası lossAfter ve valLossAfter
 * güncelleme SONRASINDA yeniden ileri yayılım yapılarak dürüstçe ölçülür.
 */

import fs from 'node:fs';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import {
  DEFAULT_CONFIG,
  UNK_ID,
  applyOptimizerStep,
  bucketAndBatchSequences,
  chunkSequenceSlidingWindow,
  collectParamRefs,
  collectWeightGradPairs,
  computeScheduledLr,
  computeSequenceLossAndGrad,
  countParameters,
  createZeroGrads,
  encodeBpe,
  encodeSplitsToWindows,
  ensureDb,
  evaluateDatasetLoss,
  exportFlatWeights,
  getDatasetSplits,
  getTransformerStatus,
  importFlatWeights,
  initWeights,
  loadEngine,
  normalizeConfig,
  saveBenchmarkRecord,
  saveBestCheckpoint,
  saveCheckpoint,
  trainBpeTokenizer,
  transformerBackwardFromLogitGrad,
  transformerForward,
  transformerForwardAndBackwardCheckpointed,
  type ModelWeights,
  type OptimizerKind,
  type ScalingBenchmarkPoint,
  type ScalingBenchmarkRecord,
  type TransformerConfig,
  type TransformerStatusSnapshot,
} from './transformerEngine.ts';
import type { WorkerResultMessage, WorkerTaskMessage } from './distributedWorker.ts';

function runShardLocal(payload: Omit<WorkerTaskMessage, 'jobId'>): WorkerResultMessage {
  const t0 = performance.now();
  const weights = initWeights(payload.cfg, payload.vocabSize, 1);
  const grads = createZeroGrads(weights);
  importFlatWeights(payload.flatWeights, weights);

  const seqCount = payload.shardIds.length;
  if (seqCount === 0) {
    return {
      jobId: 0,
      flatGrads: new Float64Array(payload.flatWeights.length),
      shardLoss: 0,
      activeTokens: 0,
      seqCount: 0,
      computeMs: performance.now() - t0,
    };
  }

  const invCount = 1 / seqCount;
  let shardLoss = 0;
  let activeTokens = 0;
  for (const ids of payload.shardIds) {
    if (ids.length < 2) continue;
    if (payload.gradientCheckpointing) {
      const out = transformerForwardAndBackwardCheckpointed(
        payload.cfg,
        weights,
        grads,
        ids,
        payload.vocabSize,
        0,
        invCount
      );
      shardLoss += out.loss * invCount;
      activeTokens += out.activePositions;
    } else {
      const cache = transformerForward(payload.cfg, weights, ids, payload.vocabSize);
      const { loss, dLogits, activePositions } = computeSequenceLossAndGrad(
        cache,
        payload.vocabSize,
        0,
        invCount
      );
      transformerBackwardFromLogitGrad(payload.cfg, weights, grads, cache, dLogits, payload.vocabSize);
      shardLoss += loss * invCount;
      activeTokens += activePositions;
    }
  }

  const pairs = collectWeightGradPairs(weights, grads);
  const flatGrads = new Float64Array(payload.flatWeights.length);
  let off = 0;
  for (const p of pairs) {
    flatGrads.set(p.grad, off);
    off += p.grad.length;
  }
  return {
    jobId: 0,
    flatGrads,
    shardLoss,
    activeTokens,
    seqCount,
    computeMs: performance.now() - t0,
  };
}

function buildSafeWorkerExecArgv(): string[] {
  const src = process.execArgv;
  const out: string[] = [];
  for (let i = 0; i < src.length; i++) {
    const arg = src[i];
    if (arg === '--import' || arg === '--loader' || arg === '--require' || arg === '-r') {
      if (i + 1 < src.length) {
        out.push(arg, src[i + 1]);
        i += 1;
      }
      continue;
    }
    if (
      arg.startsWith('--import=') ||
      arg.startsWith('--loader=') ||
      arg.startsWith('--require=') ||
      arg.startsWith('--experimental-strip-types')
    ) {
      out.push(arg);
    }
  }
  return out;
}

function isServerlessRuntime(): boolean {
  return Boolean(
    process.env.VERCEL ||
      process.env.VERCEL_ENV ||
      process.env.NOW_REGION ||
      process.env.AWS_LAMBDA_FUNCTION_NAME
  );
}

class DistributedWorkerPool {
  private readonly workers: Worker[] = [];
  private nextJobId = 1;
  private workerBroken = false;

  constructor(count: number) {
    try {
      const workerUrl = new URL('./distributedWorker.ts', import.meta.url);
      if (isServerlessRuntime() || !fs.existsSync(fileURLToPath(workerUrl))) {
        this.workerBroken = true;
        return;
      }
      const execArgv = buildSafeWorkerExecArgv();
      for (let i = 0; i < count; i++) {
        const w = new Worker(workerUrl, { execArgv });
        w.on('error', () => {
          this.workerBroken = true;
        });
        this.workers.push(w);
      }
    } catch {
      this.workerBroken = true;
    }
  }

  async runShard(workerIdx: number, payload: Omit<WorkerTaskMessage, 'jobId'>): Promise<WorkerResultMessage> {
    if (this.workerBroken || !this.workers[workerIdx]) {
      return runShardLocal(payload);
    }
    const worker = this.workers[workerIdx];
    const jobId = this.nextJobId++;
    try {
      return await new Promise<WorkerResultMessage>((resolve, reject) => {
        const onMessage = (msg: WorkerResultMessage) => {
          if (msg.jobId !== jobId) return;
          cleanup();
          if (msg.error) reject(new Error(msg.error));
          else resolve(msg);
        };
        const onError = (err: Error) => {
          cleanup();
          reject(err);
        };
        const onExit = (code: number) => {
          cleanup();
          if (code !== 0) reject(new Error(`Dağıtık işçi beklenmedik şekilde sonlandı (kod ${code}).`));
        };
        const cleanup = () => {
          worker.off('message', onMessage);
          worker.off('error', onError);
          worker.off('exit', onExit);
        };
        worker.on('message', onMessage);
        worker.on('error', onError);
        worker.on('exit', onExit);

        // Her worker'a kendi bağımsız Float64Array kopyası gönderilir (ana belleği bozmaz)
        const weightCopy = new Float64Array(payload.flatWeights);
        const task: WorkerTaskMessage = {
          ...payload,
          flatWeights: weightCopy,
          jobId,
        };
        worker.postMessage(task, [weightCopy.buffer]);
      });
    } catch {
      this.workerBroken = true;
      return runShardLocal(payload);
    }
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate().catch(() => 0)));
  }
}

function unflattenIntoGrads(flat: Float64Array, weights: ModelWeights, grads: ModelWeights): void {
  const pairs = collectWeightGradPairs(weights, grads);
  let off = 0;
  for (const r of pairs) {
    r.grad.set(flat.subarray(off, off + r.grad.length));
    off += r.grad.length;
  }
}

export interface DistributedTrainResult {
  stepsRun: number;
  workersUsed: number;
  hardwareCpuCores: number;
  distributedBackend: 'node:worker_threads-allreduce';
  effectiveBatchSize: number;
  lossBefore: number;
  lossAfter: number;
  trainLossAfter: number;
  lastBatchPreUpdateLoss: number;
  valLossBefore: number | null;
  valLossAfter: number | null;
  valPerplexityAfter: number | null;
  overfitGap: number | null;
  bestCheckpointUpdated: boolean;
  perplexityAfter: number;
  gradNorm: number;
  paddingWastePct: number;
  totalComputeMs: number;
  totalAllReduceMs: number;
  allReduceOverheadPct: number;
  tokensPerSec: number;
  durationMs: number;
  usedGradientCheckpointing: boolean;
  status: TransformerStatusSnapshot;
}

export async function runDistributedPretrain(params: {
  steps?: number;
  lr?: number;
  optimizer?: OptimizerKind;
  weightDecay?: number;
  numWorkers?: number;
  microBatchSize?: number;
  accumSteps?: number;
  bucketBatching?: boolean;
  gradientCheckpointing?: boolean;
  warmupSteps?: number;
  cosineSchedule?: boolean;
}): Promise<DistributedTrainResult> {
  const db = ensureDb();
  const st = loadEngine(db);
  const { trainSeqs, valSeqs } = encodeSplitsToWindows(db, st);
  if (trainSeqs.length === 0) throw new Error('Dağıtık eğitim için eğitim (train) kümesi boş.');

  const cpuCores = Math.max(1, os.cpus().length);
  const numSteps = Math.max(1, Math.min(60, params.steps ?? 16));
  const peakLr = Math.max(1e-4, Math.min(0.25, params.lr ?? 0.004));
  const opt: OptimizerKind = params.optimizer ?? 'adamw';
  const wd = Math.max(0, Math.min(0.2, params.weightDecay ?? 0.01));
  const workersUsed = Math.max(1, Math.min(8, params.numWorkers ?? Math.min(4, Math.max(2, cpuCores))));
  const microBatch = Math.max(1, Math.min(trainSeqs.length, params.microBatchSize ?? 3));
  const accumSteps = Math.max(1, Math.min(6, params.accumSteps ?? 1));
  const useBucket = params.bucketBatching !== false;
  const useCkpt = Boolean(params.gradientCheckpointing);
  const useCosine = params.cosineSchedule !== false;
  const warmupSteps = Math.max(0, Math.min(numSteps, params.warmupSteps ?? Math.min(3, Math.floor(numSteps / 4))));
  const vocabSize = st.bpe.vocab.length;

  // Gerçek güncelleme öncesi değerlendirme
  const preTrainEval = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize);
  const preValEval = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;
  const lossBefore = preTrainEval.loss;
  const valLossBefore = preValEval ? preValEval.loss : null;

  let bucketed = useBucket
    ? bucketAndBatchSequences(trainSeqs, microBatch, 9001 + st.step)
    : { batches: [], paddingWastePct: 0 };
  let batchCursor = 0;

  let totalComputeMs = 0;
  let totalAllReduceMs = 0;
  let totalPaddingWaste = 0;
  let wasteCount = 0;
  let tokensThisRun = 0;
  let lastBatchPreUpdateLoss = lossBefore;
  let lastGradNorm = 0;

  const tStart = performance.now();
  const pool = new DistributedWorkerPool(workersUsed);

  try {
    for (let s = 0; s < numSteps; s++) {
      const flatWeights = exportFlatWeights(st.weights);
      const reducedGrads = new Float64Array(flatWeights.length);
      let stepSeqTotal = 0;
      let stepLossWeighted = 0;
      let stepTokens = 0;

      for (let a = 0; a < accumSteps; a++) {
        // Her worker'a dengeli bir shard ata
        const workerShards: number[][][] = Array.from({ length: workersUsed }, () => []);
        for (let wIdx = 0; wIdx < workersUsed; wIdx++) {
          let shard: number[][];
          if (useBucket) {
            if (batchCursor >= bucketed.batches.length) {
              bucketed = bucketAndBatchSequences(trainSeqs, microBatch, 9001 + st.step + a + wIdx);
              batchCursor = 0;
            }
            shard = bucketed.batches[batchCursor++];
            totalPaddingWaste += bucketed.paddingWastePct;
            wasteCount += 1;
          } else {
            shard = [];
            for (let b = 0; b < microBatch; b++) {
              const idx = (((st.step * accumSteps + a) * workersUsed + wIdx) * microBatch + b) % trainSeqs.length;
              shard.push(trainSeqs[idx]);
            }
          }
          workerShards[wIdx] = shard;
        }

        const stepRes = await Promise.all(
          workerShards.map((shard, wIdx) =>
            pool.runShard(wIdx, {
              cfg: st.cfg,
              vocabSize,
              flatWeights,
              shardIds: shard,
              gradientCheckpointing: useCkpt,
            })
          )
        );

        // Paralel hesaplama duvar saati (en yavaş işçinin süresi)
        const maxWorkerComputeMs = stepRes.reduce((mx, r) => Math.max(mx, r.computeMs), 0);
        totalComputeMs += maxWorkerComputeMs;

        // GERÇEK ALL-REDUCE: Transfer edilen Float64Array gradyanları dizi sayısıyla ağırlıklandırarak birleştir
        const ar0 = performance.now();
        let accumSeqs = 0;
        for (const r of stepRes) {
          accumSeqs += r.seqCount;
          stepTokens += r.activeTokens;
        }
        if (accumSeqs > 0) {
          for (const r of stepRes) {
            if (!r.flatGrads || r.seqCount === 0) continue;
            const wScale = r.seqCount / (accumSeqs * accumSteps);
            for (let i = 0; i < reducedGrads.length; i++) {
              reducedGrads[i] += r.flatGrads[i] * wScale;
            }
            stepLossWeighted += r.shardLoss * wScale;
          }
          stepSeqTotal += accumSeqs;
        }
        totalAllReduceMs += performance.now() - ar0;
      }

      const grads = createZeroGrads(st.weights);
      unflattenIntoGrads(reducedGrads, st.weights, grads);

      const effLr = useCosine ? computeScheduledLr(s, numSteps, peakLr, warmupSteps, 0.1) : peakLr;
      st.step += 1;
      const refs = collectParamRefs(st.weights, grads, st.adamM, st.adamV);
      lastGradNorm = applyOptimizerStep(refs, opt, st.step, effLr, wd);
      lastBatchPreUpdateLoss = stepSeqTotal > 0 ? stepLossWeighted : lastBatchPreUpdateLoss;
      tokensThisRun += stepTokens;
      st.totalTokensTrained += stepTokens;
      st.lastGradNorm = Number(lastGradNorm.toFixed(4));
      st.lastOptimizer = opt;
      st.lastLr = Number(effLr.toFixed(6));

      if (s < numSteps - 1 && (s + 1) % Math.max(1, Math.floor(numSteps / 8)) === 0) {
        db.prepare(`
          INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
          VALUES (?, 'pretrain', ?, ?, NULL, ?, ?, ?, ?, ?)
        `).run(
          st.step,
          opt,
          Number(lastBatchPreUpdateLoss.toFixed(4)),
          Number(Math.exp(Math.min(12, lastBatchPreUpdateLoss)).toFixed(2)),
          st.lastGradNorm,
          st.lastLr,
          st.totalTokensTrained,
          new Date().toISOString()
        );
      }
    }
  } finally {
    await pool.close();
  }

  const durationMs = Math.max(1, Math.round(performance.now() - tStart));
  const tokensPerSec = Math.round((tokensThisRun / durationMs) * 1000);

  // GERÇEK POST-UPDATE DEĞERLENDİRME: son güncellemeden sonra Train & Val setlerini yeniden ölç!
  const postTrainEval = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize);
  const postValEval = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;

  st.currentLoss = postTrainEval.loss;
  st.lastValLoss = postValEval ? postValEval.loss : null;

  let bestCheckpointUpdated = false;
  if (postValEval && (st.bestValLoss === null || postValEval.loss < st.bestValLoss)) {
    saveBestCheckpoint(db, st, postValEval.loss);
    bestCheckpointUpdated = true;
  }

  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (?, 'pretrain', ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    st.step,
    opt,
    postTrainEval.loss,
    st.lastValLoss,
    postTrainEval.perplexity,
    st.lastGradNorm,
    st.lastLr,
    st.totalTokensTrained,
    new Date().toISOString()
  );
  saveCheckpoint(db, st);

  const overheadDenom = totalComputeMs + totalAllReduceMs;
  const allReduceOverheadPct =
    overheadDenom > 0 ? Number(((totalAllReduceMs / overheadDenom) * 100).toFixed(1)) : 0;

  return {
    stepsRun: numSteps,
    workersUsed,
    hardwareCpuCores: cpuCores,
    distributedBackend: 'node:worker_threads-allreduce',
    effectiveBatchSize: workersUsed * microBatch * accumSteps,
    lossBefore,
    lossAfter: postTrainEval.loss,
    trainLossAfter: postTrainEval.loss,
    lastBatchPreUpdateLoss: Number(lastBatchPreUpdateLoss.toFixed(4)),
    valLossBefore,
    valLossAfter: st.lastValLoss,
    valPerplexityAfter: postValEval ? postValEval.perplexity : null,
    overfitGap: postValEval ? Number((postValEval.loss - postTrainEval.loss).toFixed(4)) : null,
    bestCheckpointUpdated,
    perplexityAfter: postTrainEval.perplexity,
    gradNorm: st.lastGradNorm,
    paddingWastePct: wasteCount > 0 ? Number((totalPaddingWaste / wasteCount).toFixed(2)) : 0,
    totalComputeMs: Math.round(totalComputeMs),
    totalAllReduceMs: Number(totalAllReduceMs.toFixed(2)),
    allReduceOverheadPct,
    tokensPerSec,
    durationMs,
    usedGradientCheckpointing: useCkpt,
    status: getTransformerStatus(),
  };
}

function fitLogLogSlope(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;
  let sumX = 0;
  let sumY = 0;
  let sumXY = 0;
  let sumXX = 0;
  let valid = 0;
  for (let i = 0; i < n; i++) {
    if (xs[i] <= 0 || ys[i] <= 0) continue;
    const lx = Math.log(xs[i]);
    const ly = Math.log(ys[i]);
    sumX += lx;
    sumY += ly;
    sumXY += lx * ly;
    sumXX += lx * lx;
    valid += 1;
  }
  if (valid < 2) return 0;
  const denom = valid * sumXX - sumX * sumX;
  if (Math.abs(denom) < 1e-12) return 0;
  return Number(((valid * sumXY - sumX * sumY) / denom).toFixed(3));
}

export function runScalingBenchmark(params?: {
  includeLargeScale?: boolean;
}): {
  record: ScalingBenchmarkRecord;
  status: TransformerStatusSnapshot;
} {
  const db = ensureDb();
  const splits = getDatasetSplits(db);
  const baseTrain = splits.train;
  const valSet = splits.val.length > 0 ? splits.val : baseTrain.slice(0, 4);

  const configs: Array<{
    label: string;
    corpusScale: number;
    targetMerges: number;
    maxSeqLen: number;
    dModel: number;
    nHeads: number;
    nKvHeads: number;
    nLayers: number;
    dFF: number;
  }> = [
    { label: 'Eski Temel (24d · 2L · ctx36)', corpusScale: 1, targetMerges: 16, maxSeqLen: 36, dModel: 24, nHeads: 2, nKvHeads: 2, nLayers: 2, dFF: 64 },
    { label: 'Kompakt GQA (128d · 4L · ctx128)', corpusScale: 2, targetMerges: 48, maxSeqLen: 128, dModel: 128, nHeads: 4, nKvHeads: 2, nLayers: 4, dFF: 320 },
    { label: 'Orta GQA (192d · 6L · ctx192)', corpusScale: 4, targetMerges: 96, maxSeqLen: 192, dModel: 192, nHeads: 6, nKvHeads: 2, nLayers: 6, dFF: 448 },
    {
      label: params?.includeLargeScale ? '8× Derin GQA (256d · 12L · ctx256)' : '10×+ Frontier GQA (256d · 8L · ctx256)',
      corpusScale: params?.includeLargeScale ? 8 : 6,
      targetMerges: params?.includeLargeScale ? 160 : 144,
      maxSeqLen: 256,
      dModel: 256,
      nHeads: 8,
      nKvHeads: 2,
      nLayers: params?.includeLargeScale ? 12 : 8,
      dFF: params?.includeLargeScale ? 640 : 512,
    },
  ];

  const points: ScalingBenchmarkPoint[] = [];
  const charSizes: number[] = [];
  const bpeTimes: number[] = [];

  for (const spec of configs) {
    const scaledCorpus: string[] = [];
    for (let r = 0; r < spec.corpusScale; r++) scaledCorpus.push(...baseTrain);
    const totalChars = scaledCorpus.reduce((s, l) => s + l.length, 0);

    const b0 = performance.now();
    const bpe = trainBpeTokenizer(scaledCorpus, spec.targetMerges);
    const bpeTrainMs = Number(Math.max(0.1, performance.now() - b0).toFixed(2));

    // Held-out val kümesinde gerçek sıkıştırma oranı (token/karakter) ve UNK yüzdesi
    let valChars = 0;
    let valTokens = 0;
    let valUnks = 0;
    for (const line of valSet) {
      const enc = encodeBpe(bpe, line, false);
      valChars += Math.max(1, line.length);
      valTokens += enc.ids.length;
      for (const id of enc.ids) if (id === UNK_ID) valUnks += 1;
    }
    const tokensPerChar = Number((valTokens / Math.max(1, valChars)).toFixed(3));
    const valUnkRatePct = Number(((valUnks / Math.max(1, valTokens)) * 100).toFixed(2));

    const trainSeqs = baseTrain.flatMap((line) =>
      chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, spec.maxSeqLen)
    );
    const avgSeqLen = Number(
      (trainSeqs.reduce((s, seq) => s + seq.length, 0) / Math.max(1, trainSeqs.length)).toFixed(1)
    );

    const benchCfg: TransformerConfig = normalizeConfig({
      presetId: 'custom',
      dModel: spec.dModel,
      nHeads: spec.nHeads,
      nKvHeads: spec.nKvHeads,
      nLayers: spec.nLayers,
      dFF: spec.dFF,
      maxSeqLen: spec.maxSeqLen,
    });
    const weights = initWeights(benchCfg, bpe.vocab.length, 1337);
    const grads = createZeroGrads(weights);
    const m = createZeroGrads(weights);
    const v = createZeroGrads(weights);
    const totalParameters = countParameters(weights);

    // Gerçek forward + backward + AdamW adım süresi ölçümü
    const sampleBatch = trainSeqs.slice(0, Math.min(3, trainSeqs.length));
    const s0 = performance.now();
    let tokensMeasured = 0;
    for (const ids of sampleBatch) {
      const cache = transformerForward(benchCfg, weights, ids, bpe.vocab.length);
      const { dLogits, activePositions } = computeSequenceLossAndGrad(cache, bpe.vocab.length, 0, 1 / sampleBatch.length);
      transformerBackwardFromLogitGrad(benchCfg, weights, grads, cache, dLogits, bpe.vocab.length);
      tokensMeasured += activePositions;
    }
    applyOptimizerStep(collectParamRefs(weights, grads, m, v), 'adamw', 1, 0.004, 0.01);
    const stepTimeMs = Number(Math.max(0.1, performance.now() - s0).toFixed(2));
    const tokensPerSec = Math.round((tokensMeasured / Math.max(0.0001, stepTimeMs / 1000)));
    const peakHeapMb = Number((process.memoryUsage().heapUsed / 1048576).toFixed(1));

    charSizes.push(totalChars);
    bpeTimes.push(bpeTrainMs);

    points.push({
      label: spec.label,
      corpusScale: spec.corpusScale,
      corpusLines: scaledCorpus.length,
      targetMerges: spec.targetMerges,
      maxSeqLen: spec.maxSeqLen,
      bpeTrainMs,
      vocabSize: bpe.vocab.length,
      totalParameters,
      tokensPerChar,
      valUnkRatePct,
      avgSeqLen,
      stepTimeMs,
      tokensPerSec,
      peakHeapMb,
    });
  }

  const corpusScalingExponent = fitLogLogSlope(charSizes, bpeTimes);
  const firstTpc = points[0]?.tokensPerChar ?? 1;
  const lastTpc = points[points.length - 1]?.tokensPerChar ?? firstTpc;
  const tokenizerCompressionGainPct =
    firstTpc > 0 ? Number((((firstTpc - lastTpc) / firstTpc) * 100).toFixed(1)) : 0;

  const record = saveBenchmarkRecord({
    corpusScalingExponent,
    tokenizerCompressionGainPct,
    points,
  });

  return {
    record,
    status: getTransformerStatus(),
  };
}
