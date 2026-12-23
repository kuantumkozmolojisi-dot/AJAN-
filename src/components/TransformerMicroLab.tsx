import { useMemo, useState } from 'react';
import { Calculator, Play, RotateCcw } from 'lucide-react';

function relu(x: number): number {
  return x > 0 ? x : 0;
}

function gelu(x: number): number {
  const c = Math.sqrt(2 / Math.PI);
  return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
}

function softmaxVec(logits: number[]): number[] {
  const m = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function matMul2x2(A: number[][], B: number[][]): number[][] {
  return [
    [
      A[0][0] * B[0][0] + A[0][1] * B[1][0],
      A[0][0] * B[0][1] + A[0][1] * B[1][1],
    ],
    [
      A[1][0] * B[0][0] + A[1][1] * B[1][0],
      A[1][0] * B[0][1] + A[1][1] * B[1][1],
    ],
  ];
}

export function TransformerMicroLab() {
  // 1) Tek ağırlıklı sinir ağı: y_hat = w * x + b, L = (y_hat - y)^2
  const [swX, setSwX] = useState(2);
  const [swY, setSwY] = useState(10);
  const [swW, setSwW] = useState(1.5);
  const [swB, setSwB] = useState(1.0);
  const [swLr, setSwLr] = useState(0.08);
  const [swHistory, setSwHistory] = useState<Array<{ step: number; w: number; b: number; yHat: number; loss: number; dLdw: number }>>([]);

  const singleStepStats = useMemo(() => {
    const yHat = swW * swX + swB;
    const err = yHat - swY;
    const loss = err * err;
    const dLdyHat = 2 * err;
    const dLdw = dLdyHat * swX;
    const dLdb = dLdyHat * 1;
    const wNew = swW - swLr * dLdw;
    const bNew = swB - swLr * dLdb;
    const yHatNew = wNew * swX + bNew;
    const lossNew = (yHatNew - swY) * (yHatNew - swY);
    return { yHat, err, loss, dLdyHat, dLdw, dLdb, wNew, bNew, yHatNew, lossNew };
  }, [swW, swB, swX, swY, swLr]);

  const applySingleNeuronStep = () => {
    setSwHistory((prev) => [
      ...prev.slice(-9),
      {
        step: prev.length + 1,
        w: Number(swW.toFixed(4)),
        b: Number(swB.toFixed(4)),
        yHat: Number(singleStepStats.yHat.toFixed(4)),
        loss: Number(singleStepStats.loss.toFixed(4)),
        dLdw: Number(singleStepStats.dLdw.toFixed(4)),
      },
    ]);
    setSwW(Number(singleStepStats.wNew.toFixed(6)));
    setSwB(Number(singleStepStats.bNew.toFixed(6)));
  };

  // 2) Matris çarpımı ve zincir kuralı
  const [matA00, setMatA00] = useState(2);
  const [matA01, setMatA01] = useState(3);
  const [matA10, setMatA10] = useState(1);
  const [matA11, setMatA11] = useState(4);
  const [matB00, setMatB00] = useState(5);
  const [matB01, setMatB01] = useState(2);
  const [matB10, setMatB10] = useState(0);
  const [matB11, setMatB11] = useState(3);

  const matC = useMemo(
    () =>
      matMul2x2(
        [
          [matA00, matA01],
          [matA10, matA11],
        ],
        [
          [matB00, matB01],
          [matB10, matB11],
        ]
      ),
    [matA00, matA01, matA10, matA11, matB00, matB01, matB10, matB11]
  );

  // 3) 2-Katmanlı MLP (ReLU vs GELU)
  const [mlpX1, setMlpX1] = useState(1.2);
  const [mlpX2, setMlpX2] = useState(-0.7);
  const [mlpAct, setMlpAct] = useState<'gelu' | 'relu'>('gelu');
  const mlpCalc = useMemo(() => {
    const W1 = [
      [0.8, -0.5],
      [0.4, 0.9],
    ];
    const b1 = [0.1, -0.2];
    const W2 = [1.1, -0.6];
    const b2 = 0.05;
    const z1 = [
      W1[0][0] * mlpX1 + W1[0][1] * mlpX2 + b1[0],
      W1[1][0] * mlpX1 + W1[1][1] * mlpX2 + b1[1],
    ];
    const fn = mlpAct === 'gelu' ? gelu : relu;
    const a1 = [fn(z1[0]), fn(z1[1])];
    const y = W2[0] * a1[0] + W2[1] * a1[1] + b2;
    return { W1, b1, W2, b2, z1, a1, y };
  }, [mlpX1, mlpX2, mlpAct]);

  // 4) 3x3 Scaled Dot-Product Attention: Softmax(QK^T / sqrt(d_k)) V
  const [attnCausal, setAttnCausal] = useState(true);
  const attnCalc = useMemo(() => {
    const labels = ['Türkiye', 'başkenti', 'Ankara'];
    const Q = [
      [1.0, 0.2],
      [0.4, 1.1],
      [0.9, 0.8],
    ];
    const K = [
      [1.0, 0.1],
      [0.3, 1.2],
      [0.8, 0.9],
    ];
    const V = [
      [1.0, 0.0],
      [0.2, 0.9],
      [0.5, 0.6],
    ];
    const dk = 2;
    const scale = Math.sqrt(dk);
    const raw: number[][] = [];
    const weights: number[][] = [];
    const out: number[][] = [];
    for (let i = 0; i < 3; i++) {
      const rowRaw: number[] = [];
      for (let j = 0; j < 3; j++) {
        rowRaw.push((Q[i][0] * K[j][0] + Q[i][1] * K[j][1]) / scale);
      }
      raw.push(rowRaw);
      const masked = rowRaw.map((val, j) => (attnCausal && j > i ? -1e9 : val));
      const p = softmaxVec(masked).map((v, j) => (attnCausal && j > i ? 0 : v));
      weights.push(p);
      out.push([
        p[0] * V[0][0] + p[1] * V[1][0] + p[2] * V[2][0],
        p[0] * V[0][1] + p[1] * V[1][1] + p[2] * V[2][1],
      ]);
    }
    return { labels, Q, K, V, scale, raw, weights, out };
  }, [attnCausal]);

  // 5) Adam vs AdamW tek adım hesaplayıcı
  const [optW, setOptW] = useState(0.5);
  const [optG, setOptG] = useState(0.8);
  const [optLr, setOptLr] = useState(0.01);
  const [optWd, setOptWd] = useState(0.05);
  const [optT, setOptT] = useState(1);
  const [optM, setOptM] = useState(0);
  const [optV, setOptV] = useState(0);

  const adamCalc = useMemo(() => {
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    // AdamW (decoupled weight decay)
    const mW = beta1 * optM + (1 - beta1) * optG;
    const vW = beta2 * optV + (1 - beta2) * optG * optG;
    const mHatW = mW / (1 - Math.pow(beta1, optT));
    const vHatW = vW / (1 - Math.pow(beta2, optT));
    const wAdamW = optW * (1 - optLr * optWd) - optLr * (mHatW / (Math.sqrt(vHatW) + eps));

    // Klasik Adam (L2 gradyana eklenir)
    const gL2 = optG + optWd * optW;
    const mA = beta1 * optM + (1 - beta1) * gL2;
    const vA = beta2 * optV + (1 - beta2) * gL2 * gL2;
    const mHatA = mA / (1 - Math.pow(beta1, optT));
    const vHatA = vA / (1 - Math.pow(beta2, optT));
    const wAdam = optW - optLr * (mHatA / (Math.sqrt(vHatA) + eps));

    return { mW, vW, mHatW, vHatW, wAdamW, gL2, wAdam, wSgd: optW - optLr * optG };
  }, [optW, optG, optLr, optWd, optT, optM, optV]);

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
            <Calculator className="h-4 w-4 text-[#1D4ED8]" />
            <span>1. Tek Ağırlıklı Sinir Ağı ve Gradyan İnişi (Bölüm 4)</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={applySingleNeuronStep}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF]"
            >
              <Play className="h-3.5 w-3.5" />
              <span>1 Güncelleme Adımı Uygula</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setSwW(1.5);
                setSwB(1.0);
                setSwLr(0.08);
                setSwHistory([]);
              }}
              className="inline-flex items-center gap-1 rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Sıfırla</span>
            </button>
          </div>
        </div>
        <p className="mt-1 text-xs text-[#64748B]">
          Formül: <code>ŷ = w·x + b</code>, Kayıp: <code>L = (ŷ − y)²</code>, Türevler:{' '}
          <code>∂L/∂w = 2(ŷ − y)·x</code>, <code>w_yeni = w_eski − η · ∂L/∂w</code>.
        </p>

        <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-5">
          {[
            { label: 'Girdi (x)', val: swX, set: setSwX, step: 0.5 },
            { label: 'Hedef (y)', val: swY, set: setSwY, step: 0.5 },
            { label: 'Ağırlık (w)', val: swW, set: setSwW, step: 0.1 },
            { label: 'Sapma (b)', val: swB, set: setSwB, step: 0.1 },
            { label: 'Öğrenme oranı (η)', val: swLr, set: setSwLr, step: 0.01 },
          ].map((item) => (
            <label key={item.label} className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">{item.label}</span>
              <input
                type="number"
                step={item.step}
                value={item.val}
                onChange={(e) => item.set(Number(e.target.value) || 0)}
                className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums text-[#111827]"
              />
            </label>
          ))}
        </div>

        <div className="mt-3 grid grid-cols-1 gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-xs tabular-nums sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <span className="text-[#64748B]">1. Forward Pass:</span>{' '}
            <strong className="text-[#111827]">ŷ = {singleStepStats.yHat.toFixed(4)}</strong>
          </div>
          <div>
            <span className="text-[#64748B]">2. Hata / Kayıp:</span>{' '}
            <strong className="text-[#D97706]">L = {singleStepStats.loss.toFixed(4)}</strong>
          </div>
          <div>
            <span className="text-[#64748B]">3. Zincir Kuralı ∂L/∂w:</span>{' '}
            <strong className="text-[#1D4ED8]">{singleStepStats.dLdw.toFixed(4)}</strong>
          </div>
          <div>
            <span className="text-[#64748B]">4. Yeni Kayıp:</span>{' '}
            <strong className={singleStepStats.lossNew < singleStepStats.loss ? 'text-[#15803D]' : 'text-[#991B1B]'}>
              {singleStepStats.loss.toFixed(4)} → {singleStepStats.lossNew.toFixed(4)}
            </strong>
          </div>
        </div>

        {swHistory.length > 0 && (
          <div className="mt-3 overflow-x-auto rounded-md border border-[#E2E5EA]">
            <table className="w-full text-left font-mono text-[11px] tabular-nums">
              <thead className="bg-[#F8FAFC] text-[#64748B]">
                <tr>
                  <th className="px-2.5 py-1.5">Adım</th>
                  <th className="px-2.5 py-1.5">w</th>
                  <th className="px-2.5 py-1.5">b</th>
                  <th className="px-2.5 py-1.5">ŷ</th>
                  <th className="px-2.5 py-1.5">∂L/∂w</th>
                  <th className="px-2.5 py-1.5">L (Kayıp)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E5EA]">
                {swHistory.map((h) => (
                  <tr key={h.step}>
                    <td className="px-2.5 py-1 text-[#111827]">#{h.step}</td>
                    <td className="px-2.5 py-1">{h.w.toFixed(4)}</td>
                    <td className="px-2.5 py-1">{h.b.toFixed(4)}</td>
                    <td className="px-2.5 py-1">{h.yHat.toFixed(4)}</td>
                    <td className="px-2.5 py-1 text-[#1D4ED8]">{h.dLdw.toFixed(4)}</td>
                    <td className="px-2.5 py-1 text-[#15803D]">{h.loss.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* 2) 2x2 Matris Çarpımı */}
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
          <h3 className="text-sm font-semibold text-[#111827]">
            2. 2×2 Matris Çarpımı (Bölüm 1)
          </h3>
          <p className="mt-0.5 text-xs text-[#64748B]">
            Sinir ağlarında her katman <code>C = A · B</code> dönüşümüdür; her eleman satır-sütun iç çarpımıdır.
          </p>
          <div className="mt-3 flex flex-wrap items-center gap-3 font-mono text-xs tabular-nums">
            <div className="grid grid-cols-2 gap-1.5 rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2">
              <input type="number" value={matA00} onChange={(e) => setMatA00(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
              <input type="number" value={matA01} onChange={(e) => setMatA01(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
              <input type="number" value={matA10} onChange={(e) => setMatA10(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
              <input type="number" value={matA11} onChange={(e) => setMatA11(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
            </div>
            <span className="font-bold text-[#475569]">×</span>
            <div className="grid grid-cols-2 gap-1.5 rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2">
              <input type="number" value={matB00} onChange={(e) => setMatB00(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
              <input type="number" value={matB01} onChange={(e) => setMatB01(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
              <input type="number" value={matB10} onChange={(e) => setMatB10(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
              <input type="number" value={matB11} onChange={(e) => setMatB11(Number(e.target.value) || 0)} className="w-12 rounded border border-[#CBD5E1] px-1 py-0.5 text-center" />
            </div>
            <span className="font-bold text-[#475569]">=</span>
            <div className="grid grid-cols-2 gap-1.5 rounded border border-[#DBEAFE] bg-[#EFF6FF] p-2 font-bold text-[#1E3A8A]">
              <span className="w-12 py-0.5 text-center">{matC[0][0].toFixed(1)}</span>
              <span className="w-12 py-0.5 text-center">{matC[0][1].toFixed(1)}</span>
              <span className="w-12 py-0.5 text-center">{matC[1][0].toFixed(1)}</span>
              <span className="w-12 py-0.5 text-center">{matC[1][1].toFixed(1)}</span>
            </div>
          </div>
          <div className="mt-2 font-mono text-[11px] text-[#475569]">
            C[0,0] = ({matA00}×{matB00}) + ({matA01}×{matB10}) = {matC[0][0].toFixed(2)} ·
            C[0,1] = ({matA00}×{matB01}) + ({matA01}×{matB11}) = {matC[0][1].toFixed(2)}
          </div>
        </div>

        {/* 3) 2-Katmanlı MLP (ReLU vs GELU) */}
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[#111827]">
              3. Çok Katmanlı MLP: ReLU vs GELU (Bölüm 3)
            </h3>
            <div className="inline-flex rounded border border-[#CBD5E1] text-[11px] font-semibold">
              <button
                type="button"
                onClick={() => setMlpAct('gelu')}
                className={`px-2 py-0.5 ${mlpAct === 'gelu' ? 'bg-[#1D4ED8] text-white' : 'bg-white text-[#475569]'}`}
              >
                GELU
              </button>
              <button
                type="button"
                onClick={() => setMlpAct('relu')}
                className={`px-2 py-0.5 ${mlpAct === 'relu' ? 'bg-[#1D4ED8] text-white' : 'bg-white text-[#475569]'}`}
              >
                ReLU
              </button>
            </div>
          </div>
          <div className="mt-3 flex flex-wrap gap-3 text-xs">
            <label className="flex items-center gap-1.5 text-[#475569]">
              <span>x₁:</span>
              <input type="number" step={0.1} value={mlpX1} onChange={(e) => setMlpX1(Number(e.target.value) || 0)} className="w-16 rounded border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-xs tabular-nums" />
            </label>
            <label className="flex items-center gap-1.5 text-[#475569]">
              <span>x₂:</span>
              <input type="number" step={0.1} value={mlpX2} onChange={(e) => setMlpX2(Number(e.target.value) || 0)} className="w-16 rounded border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-xs tabular-nums" />
            </label>
          </div>
          <div className="mt-3 space-y-1.5 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-2.5 font-mono text-[11px] tabular-nums text-[#334155]">
            <div>z₁ = [{mlpCalc.z1[0].toFixed(4)}, {mlpCalc.z1[1].toFixed(4)}] (doğrusal toplam W₁x + b₁)</div>
            <div>a₁ = {mlpAct.toUpperCase()}(z₁) = [{mlpCalc.a1[0].toFixed(4)}, {mlpCalc.a1[1].toFixed(4)}] (doğrusal olmayan aktivasyon)</div>
            <div className="font-bold text-[#1D4ED8]">
              ŷ = 1.1·({mlpCalc.a1[0].toFixed(3)}) + (-0.6)·({mlpCalc.a1[1].toFixed(3)}) + 0.05 = {mlpCalc.y.toFixed(4)}
            </div>
          </div>
        </div>
      </div>

      {/* 4) 3x3 Attention Hesaplayıcı */}
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#111827]">
              4. Scaled Dot-Product Attention: Softmax(QKᵀ / √dₖ) V (Bölüm 6)
            </h3>
            <p className="text-xs text-[#64748B]">
              dₖ = 2 (√dₖ = {attnCalc.scale.toFixed(4)}). Causal mask açıkken üst üçgen -∞ ile kapatılır.
            </p>
          </div>
          <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-[#374151]">
            <input
              type="checkbox"
              checked={attnCausal}
              onChange={(e) => setAttnCausal(e.target.checked)}
              className="rounded border-[#CBD5E1]"
            />
            <span>Causal Mask Aktif</span>
          </label>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2.5">
            <div className="mb-1.5 text-[11px] font-semibold text-[#475569]">Ham Skorlar (QKᵀ / √2)</div>
            <table className="w-full font-mono text-[11px] tabular-nums">
              <thead>
                <tr className="text-[#64748B]">
                  <th className="py-1 text-left">Q \ K</th>
                  {attnCalc.labels.map((l) => (
                    <th key={l} className="py-1 text-right">{l}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {attnCalc.raw.map((row, i) => (
                  <tr key={i}>
                    <td className="py-1 text-[#475569]">{attnCalc.labels[i]}</td>
                    {row.map((val, j) => (
                      <td key={j} className="py-1 text-right">
                        {attnCausal && j > i ? <span className="text-[#94A3B8]">-∞</span> : val.toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2.5">
            <div className="mb-1.5 text-[11px] font-semibold text-[#475569]">Softmax Dikkat Ağırlıkları</div>
            <table className="w-full font-mono text-[11px] tabular-nums">
              <thead>
                <tr className="text-[#64748B]">
                  <th className="py-1 text-left">Satır</th>
                  {attnCalc.labels.map((l) => (
                    <th key={l} className="py-1 text-right">{l}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {attnCalc.weights.map((row, i) => (
                  <tr key={i}>
                    <td className="py-1 text-[#475569]">{attnCalc.labels[i]}</td>
                    {row.map((val, j) => (
                      <td
                        key={j}
                        className="py-1 text-right font-semibold"
                        style={{
                          backgroundColor: `rgba(29, 78, 216, ${Math.min(0.45, val * 0.45)})`,
                        }}
                      >
                        {val.toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2.5">
            <div className="mb-1.5 text-[11px] font-semibold text-[#475569]">Nihai Attention Çıktısı (W · V)</div>
            <table className="w-full font-mono text-[11px] tabular-nums">
              <thead>
                <tr className="text-[#64748B]">
                  <th className="py-1 text-left">Token</th>
                  <th className="py-1 text-right">Boyut 0</th>
                  <th className="py-1 text-right">Boyut 1</th>
                </tr>
              </thead>
              <tbody>
                {attnCalc.out.map((row, i) => (
                  <tr key={i}>
                    <td className="py-1 text-[#475569]">{attnCalc.labels[i]}</td>
                    <td className="py-1 text-right text-[#15803D]">{row[0].toFixed(4)}</td>
                    <td className="py-1 text-right text-[#15803D]">{row[1].toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 5) Adam vs AdamW Karşılaştırma */}
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <h3 className="text-sm font-semibold text-[#111827]">
          5. SGD vs Adam vs AdamW Tek Adım Hesaplayıcı (Bölüm 7)
        </h3>
        <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-7">
          {[
            { label: 'w', val: optW, set: setOptW, step: 0.1 },
            { label: 'g = ∂L/∂w', val: optG, set: setOptG, step: 0.1 },
            { label: 'lr (η)', val: optLr, set: setOptLr, step: 0.005 },
            { label: 'weight decay (λ)', val: optWd, set: setOptWd, step: 0.01 },
            { label: 'adım (t)', val: optT, set: (v: number) => setOptT(Math.max(1, Math.round(v))), step: 1 },
            { label: 'm_eski', val: optM, set: setOptM, step: 0.05 },
            { label: 'v_eski', val: optV, set: setOptV, step: 0.05 },
          ].map((f) => (
            <label key={f.label} className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">{f.label}</span>
              <input
                type="number"
                step={f.step}
                value={f.val}
                onChange={(e) => f.set(Number(e.target.value) || 0)}
                className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
              />
            </label>
          ))}
        </div>
        <div className="mt-3 grid grid-cols-1 gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-xs tabular-nums sm:grid-cols-3">
          <div>
            <div className="text-[10px] text-[#64748B]">SGD: w − η·g</div>
            <div className="font-bold text-[#111827]">{adamCalc.wSgd.toFixed(6)}</div>
          </div>
          <div>
            <div className="text-[10px] text-[#64748B]">Klasik Adam (L2 gradyana ekli)</div>
            <div className="font-bold text-[#D97706]">{adamCalc.wAdam.toFixed(6)}</div>
          </div>
          <div>
            <div className="text-[10px] text-[#64748B]">AdamW (Ayrılmış weight decay)</div>
            <div className="font-bold text-[#1D4ED8]">{adamCalc.wAdamW.toFixed(6)}</div>
          </div>
        </div>
      </div>
    </div>
  );
}
