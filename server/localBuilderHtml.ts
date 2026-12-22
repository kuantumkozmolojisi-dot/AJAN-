/**
 * Yerel İnşa Motoru — Güvenli HTML / CSS / JS Uygulama Sentezleyicileri
 *
 * Üretilen tüm web uygulamaları:
 * - Tek dosyada çalışır, harici CDN/ağ bağımlılığı gerektirmez (sandbox iframe içinde anında açılır).
 * - Kullanıcı girdisini `innerHTML` yerine `textContent` / güvenli DOM oluşturma ile yazar (XSS yok).
 * - `eval()` veya `new Function()` kullanmaz.
 * - Açık veya koyu tema (`darkTheme`) ve isteğe bağlı arama, silme, düzenleme, localStorage, CSV dışa aktarımı destekler.
 */

export interface HtmlBuildOptions {
  title: string;
  entities: string[];
  features: Set<string>;
  darkTheme: boolean;
  timerMinutes?: number;
  vatRate?: number;
  discountRate?: number;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function baseCss(darkTheme: boolean): string {
  const vars = darkTheme
    ? `--bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f8fafc; --muted: #94a3b8; --accent: #3b82f6; --accent-hover: #2563eb; --danger: #f87171; --ok: #4ade80; --input: #0b1220;`
    : `--bg: #f5f6f8; --card: #ffffff; --border: #e2e5ea; --text: #111827; --muted: #64748b; --accent: #1d4ed8; --accent-hover: #1e40af; --danger: #b91c1c; --ok: #15803d; --input: #ffffff;`;

  return `:root { ${vars} }
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px 16px; }
.wrap { max-width: 780px; margin: 0 auto; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 16px; }
h1 { margin: 0 0 6px; font-size: 22px; }
.sub { margin: 0 0 16px; color: var(--muted); font-size: 13px; }
.row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
input, select, textarea { width: 100%; background: var(--input); color: var(--text); border: 1px solid var(--border); border-radius: 9px; padding: 9px 12px; font-size: 14px; }
input:focus, select:focus, textarea:focus { outline: 2px solid var(--accent); outline-offset: -1px; }
button { background: var(--accent); color: #fff; border: 0; border-radius: 9px; padding: 9px 14px; font-size: 13px; font-weight: 600; cursor: pointer; white-space: nowrap; }
button:hover { background: var(--accent-hover); }
button.ghost { background: transparent; color: var(--text); border: 1px solid var(--border); }
button.danger { background: transparent; color: var(--danger); border: 1px solid var(--border); padding: 6px 10px; font-size: 12px; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 14px; }
.stat { border: 1px solid var(--border); border-radius: 10px; padding: 12px; background: var(--card); }
.stat-label { font-size: 11px; color: var(--muted); }
.stat-val { font-size: 20px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
ul.list { list-style: none; padding: 0; margin: 12px 0 0; }
li.item { display: flex; justify-content: space-between; align-items: center; gap: 12px; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin-bottom: 8px; }
li.item.done .title { text-decoration: line-through; color: var(--muted); }
.meta { font-size: 12px; color: var(--muted); margin-top: 2px; }
.msg { font-size: 13px; margin-top: 10px; }
.msg.err { color: var(--danger); }
.msg.ok { color: var(--ok); }
.empty { text-align: center; color: var(--muted); padding: 20px; font-size: 13px; }
.timer-display { font-size: 56px; font-weight: 800; text-align: center; letter-spacing: 0.04em; font-variant-numeric: tabular-nums; margin: 18px 0; }
.calc-screen { background: var(--input); border: 1px solid var(--border); border-radius: 10px; padding: 14px; text-align: right; font-family: ui-monospace, monospace; font-size: 28px; margin-bottom: 12px; min-height: 58px; overflow-x: auto; }
.calc-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
.calc-grid button { padding: 14px; font-size: 16px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-size: 12px; font-weight: 600; }`;
}

function wrapHtml(title: string, darkTheme: boolean, bodyHtml: string, scriptJs: string): string {
  return `<!doctype html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(title)}</title>
  <style>
${baseCss(darkTheme)}
  </style>
</head>
<body data-theme="${darkTheme ? 'dark' : 'light'}">
  <div class="wrap">
${bodyHtml}
  </div>
  <script>
${scriptJs}
  </script>
</body>
</html>`;
}

export function buildTodoAppHtml(opts: HtmlBuildOptions): string {
  const hasSearch = opts.features.has('search');
  const hasCsv = opts.features.has('exportCsv');
  const hasStorage = opts.features.has('storage') || true;

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Görev ekleyin, tamamlayın, filtreleyin ve düzenli takip edin.</p>
      <form id="todoForm" class="row">
        <input id="todoInput" type="text" placeholder="Yeni görev yazın..." required style="flex:1; min-width:180px" />
        <select id="prioritySelect" style="width:130px">
          <option value="Normal">Normal</option>
          <option value="Yüksek">Yüksek</option>
          <option value="Düşük">Düşük</option>
        </select>
        <button type="submit">Ekle</button>
      </form>
      <div class="stats" style="margin-top:14px; margin-bottom:0">
        <div class="stat"><div class="stat-label">Toplam</div><div id="statTotal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Aktif</div><div id="statActive" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Tamamlanan</div><div id="statDone" class="stat-val">0</div></div>
      </div>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <div class="row">
          <button type="button" class="ghost filter-btn" data-filter="all">Tümü</button>
          <button type="button" class="ghost filter-btn" data-filter="active">Aktif</button>
          <button type="button" class="ghost filter-btn" data-filter="done">Tamamlanan</button>
        </div>
        <div class="row">
          ${hasSearch ? '<input id="searchInput" type="search" placeholder="Görevlerde ara..." style="width:190px" />' : ''}
          ${hasCsv ? '<button type="button" id="csvBtn" class="ghost">CSV İndir</button>' : ''}
        </div>
      </div>
      <ul id="todoList" class="list"></ul>
    </div>`;

  const script = `const STORAGE_KEY = "yerel_gorevler_v1";
let currentFilter = "all";
let items = [];
${hasStorage ? `try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) items = JSON.parse(saved);
} catch (err) {
  items = [];
}` : ''}

function save() {
  ${hasStorage ? `try { localStorage.setItem(STORAGE_KEY, JSON.stringify(items)); } catch (err) { console.warn("Yerel depolama kullanılamıyor:", err); }` : ''}
}

function render() {
  const totalEl = document.getElementById("statTotal");
  const activeEl = document.getElementById("statActive");
  const doneEl = document.getElementById("statDone");
  const listEl = document.getElementById("todoList");
  const searchEl = document.getElementById("searchInput");
  const query = searchEl ? searchEl.value.trim().toLocaleLowerCase("tr-TR") : "";

  const doneCount = items.filter((t) => t.done).length;
  totalEl.textContent = String(items.length);
  activeEl.textContent = String(items.length - doneCount);
  doneEl.textContent = String(doneCount);

  const visible = items.filter((t) => {
    if (currentFilter === "active" && t.done) return false;
    if (currentFilter === "done" && !t.done) return false;
    if (query && !t.text.toLocaleLowerCase("tr-TR").includes(query)) return false;
    return true;
  });

  listEl.replaceChildren();
  if (visible.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Gösterilecek görev bulunmuyor.";
    listEl.appendChild(empty);
    return;
  }

  for (const t of visible) {
    const li = document.createElement("li");
    li.className = t.done ? "item done" : "item";

    const left = document.createElement("div");
    left.style.display = "flex";
    left.style.alignItems = "center";
    left.style.gap = "10px";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = t.done;
    cb.style.width = "16px";
    cb.addEventListener("change", () => {
      t.done = cb.checked;
      save();
      render();
    });

    const textWrap = document.createElement("div");
    const titleSpan = document.createElement("div");
    titleSpan.className = "title";
    titleSpan.textContent = t.text;
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = "Öncelik: " + t.priority;
    textWrap.appendChild(titleSpan);
    textWrap.appendChild(meta);

    left.appendChild(cb);
    left.appendChild(textWrap);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger";
    delBtn.textContent = "Sil";
    delBtn.addEventListener("click", () => {
      items = items.filter((x) => x.id !== t.id);
      save();
      render();
    });

    li.appendChild(left);
    li.appendChild(delBtn);
    listEl.appendChild(li);
  }
}

document.getElementById("todoForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = document.getElementById("todoInput");
  const prio = document.getElementById("prioritySelect");
  const text = input.value.trim();
  if (!text) return;
  items.unshift({ id: Date.now(), text, priority: prio.value, done: false });
  input.value = "";
  save();
  render();
});

for (const btn of document.querySelectorAll(".filter-btn")) {
  btn.addEventListener("click", () => {
    currentFilter = btn.getAttribute("data-filter") || "all";
    render();
  });
}

${hasSearch ? `document.getElementById("searchInput").addEventListener("input", render);` : ''}
${hasCsv ? `document.getElementById("csvBtn").addEventListener("click", () => {
  const rows = ["Gorev,Oncelik,Durum"].concat(items.map((t) => '"' + t.text.replace(/"/g, '""') + '",' + t.priority + ',' + (t.done ? "Tamamlandi" : "Aktif")));
  const blob = new Blob([rows.join("\\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "gorevler.csv";
  a.click();
});` : ''}
render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildBudgetAppHtml(opts: HtmlBuildOptions): string {
  const hasSearch = opts.features.has('search');
  const hasCsv = opts.features.has('exportCsv');

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Gelir ve giderlerinizi kaydedin; net bakiye otomatik hesaplanır.</p>
      <div class="stats">
        <div class="stat"><div class="stat-label">Toplam Gelir</div><div id="sumIncome" class="stat-val" style="color:var(--ok)">0 TL</div></div>
        <div class="stat"><div class="stat-label">Toplam Gider</div><div id="sumExpense" class="stat-val" style="color:var(--danger)">0 TL</div></div>
        <div class="stat"><div class="stat-label">Net Bakiye</div><div id="sumBalance" class="stat-val">0 TL</div></div>
      </div>
      <form id="budgetForm" class="grid">
        <input id="descInput" type="text" placeholder="Açıklama (ör. Market)" required />
        <input id="amountInput" type="number" step="0.01" min="0.01" placeholder="Tutar (TL)" required />
        <select id="typeInput">
          <option value="expense">Gider</option>
          <option value="income">Gelir</option>
        </select>
        <input id="catInput" type="text" placeholder="Kategori (ör. Gıda)" value="Genel" />
        <button type="submit">Kaydet</button>
      </form>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <strong>İşlem Geçmişi</strong>
        <div class="row">
          ${hasSearch ? '<input id="searchInput" type="search" placeholder="İşlemlerde ara..." style="width:190px" />' : ''}
          ${hasCsv ? '<button type="button" id="csvBtn" class="ghost">CSV İndir</button>' : ''}
        </div>
      </div>
      <ul id="txList" class="list"></ul>
    </div>`;

  const script = `const STORAGE_KEY = "yerel_butce_v1";
let records = [];
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) records = JSON.parse(raw);
} catch (err) {
  records = [];
}

function fmt(n) {
  return Number(n).toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + " TL";
}

function save() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(records)); } catch (err) { console.warn("Yerel depolama kullanılamıyor:", err); }
}

function render() {
  const income = records.filter((r) => r.type === "income").reduce((a, b) => a + b.amount, 0);
  const expense = records.filter((r) => r.type === "expense").reduce((a, b) => a + b.amount, 0);
  document.getElementById("sumIncome").textContent = fmt(income);
  document.getElementById("sumExpense").textContent = fmt(expense);
  document.getElementById("sumBalance").textContent = fmt(income - expense);

  const searchEl = document.getElementById("searchInput");
  const q = searchEl ? searchEl.value.trim().toLocaleLowerCase("tr-TR") : "";
  const list = document.getElementById("txList");
  list.replaceChildren();

  const filtered = records.filter((r) => !q || r.desc.toLocaleLowerCase("tr-TR").includes(q) || r.cat.toLocaleLowerCase("tr-TR").includes(q));
  if (filtered.length === 0) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "Henüz kayıt bulunmuyor.";
    list.appendChild(li);
    return;
  }

  for (const r of filtered) {
    const li = document.createElement("li");
    li.className = "item";
    const info = document.createElement("div");
    const t = document.createElement("div");
    t.textContent = r.desc;
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = r.cat + " · " + (r.type === "income" ? "Gelir" : "Gider");
    info.appendChild(t);
    info.appendChild(m);

    const right = document.createElement("div");
    right.className = "row";
    const amt = document.createElement("strong");
    amt.style.color = r.type === "income" ? "var(--ok)" : "var(--danger)";
    amt.textContent = (r.type === "income" ? "+" : "-") + fmt(r.amount);
    const del = document.createElement("button");
    del.type = "button";
    del.className = "danger";
    del.textContent = "Sil";
    del.addEventListener("click", () => {
      records = records.filter((x) => x.id !== r.id);
      save();
      render();
    });
    right.appendChild(amt);
    right.appendChild(del);

    li.appendChild(info);
    li.appendChild(right);
    list.appendChild(li);
  }
}

document.getElementById("budgetForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const desc = document.getElementById("descInput").value.trim();
  const amount = Number(document.getElementById("amountInput").value);
  const type = document.getElementById("typeInput").value;
  const cat = document.getElementById("catInput").value.trim() || "Genel";
  if (!desc || !Number.isFinite(amount) || amount <= 0) return;
  records.unshift({ id: Date.now(), desc, amount, type, cat });
  e.target.reset();
  document.getElementById("catInput").value = "Genel";
  save();
  render();
});

${hasSearch ? `document.getElementById("searchInput").addEventListener("input", render);` : ''}
${hasCsv ? `document.getElementById("csvBtn").addEventListener("click", () => {
  const rows = ["Aciklama,Kategori,Tur,Tutar"].concat(records.map((r) => '"' + r.desc.replace(/"/g, '""') + '","' + r.cat.replace(/"/g, '""') + '",' + r.type + ',' + r.amount));
  const blob = new Blob([rows.join("\\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "butce.csv";
  a.click();
});` : ''}
render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildTimerAppHtml(opts: HtmlBuildOptions): string {
  const minutes = opts.timerMinutes && opts.timerMinutes > 0 && opts.timerMinutes <= 180 ? opts.timerMinutes : 25;

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Başlat, duraklat, sıfırla ve tamamlanan oturumları izle.</p>
      <div class="row" style="justify-content:center; margin-top:12px">
        <button type="button" class="ghost mode-btn" data-min="${minutes}">Odak (${minutes} dk)</button>
        <button type="button" class="ghost mode-btn" data-min="5">Kısa Mola (5 dk)</button>
        <button type="button" class="ghost mode-btn" data-min="15">Uzun Mola (15 dk)</button>
      </div>
      <div id="clock" class="timer-display">${String(minutes).padStart(2, '0')}:00</div>
      <div class="row" style="justify-content:center">
        <button type="button" id="startBtn">Başlat</button>
        <button type="button" id="pauseBtn" class="ghost">Duraklat</button>
        <button type="button" id="resetBtn" class="ghost">Sıfırla</button>
      </div>
      <p id="statusMsg" class="msg" style="text-align:center">Hazır · Tamamlanan oturum: <strong id="sessions">0</strong></p>
    </div>`;

  const script = `let baseSeconds = ${minutes * 60};
let remaining = baseSeconds;
let timerId = null;
let sessions = 0;

function formatClock(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}

function updateDisplay() {
  document.getElementById("clock").textContent = formatClock(remaining);
  document.getElementById("sessions").textContent = String(sessions);
}

function stopTimer() {
  if (timerId !== null) {
    clearInterval(timerId);
    timerId = null;
  }
}

document.getElementById("startBtn").addEventListener("click", () => {
  if (timerId !== null) return;
  timerId = setInterval(() => {
    if (remaining > 0) {
      remaining -= 1;
      updateDisplay();
    } else {
      stopTimer();
      sessions += 1;
      updateDisplay();
      document.getElementById("statusMsg").textContent = "Süre tamamlandı! Tamamlanan oturum: " + sessions;
    }
  }, 1000);
});

document.getElementById("pauseBtn").addEventListener("click", stopTimer);
document.getElementById("resetBtn").addEventListener("click", () => {
  stopTimer();
  remaining = baseSeconds;
  updateDisplay();
});

for (const btn of document.querySelectorAll(".mode-btn")) {
  btn.addEventListener("click", () => {
    stopTimer();
    const min = Number(btn.getAttribute("data-min")) || ${minutes};
    baseSeconds = min * 60;
    remaining = baseSeconds;
    updateDisplay();
  });
}

updateDisplay();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildCalculatorAppHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Güvenli işlem motoru (eval içermez), klavye desteği ve işlem geçmişi.</p>
      <div id="screen" class="calc-screen">0</div>
      <div class="calc-grid">
        <button type="button" class="ghost" data-act="clear">C</button>
        <button type="button" class="ghost" data-act="back">←</button>
        <button type="button" class="ghost" data-op="%">%</button>
        <button type="button" class="ghost" data-op="/">÷</button>
        <button type="button" class="ghost" data-num="7">7</button>
        <button type="button" class="ghost" data-num="8">8</button>
        <button type="button" class="ghost" data-num="9">9</button>
        <button type="button" class="ghost" data-op="*">×</button>
        <button type="button" class="ghost" data-num="4">4</button>
        <button type="button" class="ghost" data-num="5">5</button>
        <button type="button" class="ghost" data-num="6">6</button>
        <button type="button" class="ghost" data-op="-">−</button>
        <button type="button" class="ghost" data-num="1">1</button>
        <button type="button" class="ghost" data-num="2">2</button>
        <button type="button" class="ghost" data-num="3">3</button>
        <button type="button" class="ghost" data-op="+">+</button>
        <button type="button" class="ghost" data-num="0" style="grid-column:span 2">0</button>
        <button type="button" class="ghost" data-num=".">.</button>
        <button type="button" data-act="eq">=</button>
      </div>
    </div>
    <div class="card">
      <strong>Son İşlemler</strong>
      <ul id="history" class="list"></ul>
    </div>`;

  const script = `let current = "0";
let firstOperand = null;
let operator = null;
let waitingSecond = false;
const historyItems = [];

function renderScreen() {
  document.getElementById("screen").textContent = current;
}

function renderHistory() {
  const ul = document.getElementById("history");
  ul.replaceChildren();
  for (const h of historyItems.slice(0, 6)) {
    const li = document.createElement("li");
    li.className = "item";
    li.textContent = h;
    ul.appendChild(li);
  }
}

function compute(a, op, b) {
  if (op === "+") return a + b;
  if (op === "-") return a - b;
  if (op === "*") return a * b;
  if (op === "/") return b === 0 ? NaN : a / b;
  if (op === "%") return b === 0 ? NaN : a % b;
  return b;
}

function inputDigit(d) {
  if (waitingSecond) {
    current = d === "." ? "0." : d;
    waitingSecond = false;
  } else if (d === "." && current.includes(".")) {
    return;
  } else {
    current = current === "0" && d !== "." ? d : current + d;
  }
  renderScreen();
}

function applyOp(nextOp) {
  const val = Number(current);
  if (firstOperand === null) {
    firstOperand = val;
  } else if (operator && !waitingSecond) {
    const res = compute(firstOperand, operator, val);
    if (!Number.isFinite(res)) {
      current = "Hata";
      firstOperand = null;
      operator = null;
      waitingSecond = true;
      renderScreen();
      return;
    }
    const clean = Number(res.toFixed(8));
    historyItems.unshift(firstOperand + " " + operator + " " + val + " = " + clean);
    renderHistory();
    firstOperand = clean;
    current = String(clean);
  }
  operator = nextOp;
  waitingSecond = true;
  renderScreen();
}

document.addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  if (btn.dataset.num) inputDigit(btn.dataset.num);
  else if (btn.dataset.op) applyOp(btn.dataset.op);
  else if (btn.dataset.act === "eq" && operator && firstOperand !== null) {
    applyOp(null);
    operator = null;
    firstOperand = null;
  } else if (btn.dataset.act === "clear") {
    current = "0";
    firstOperand = null;
    operator = null;
    waitingSecond = false;
    renderScreen();
  } else if (btn.dataset.act === "back") {
    current = current.length > 1 ? current.slice(0, -1) : "0";
    renderScreen();
  }
});

renderScreen();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildNotesAppHtml(opts: HtmlBuildOptions): string {
  const hasCsv = opts.features.has('exportCsv');
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Notlarınızı ekleyin, arayın ve tarayıcıda saklayın.</p>
      <form id="noteForm" style="display:grid; gap:10px">
        <input id="noteTitle" type="text" placeholder="Not başlığı..." required />
        <textarea id="noteBody" rows="3" placeholder="Not içeriğini yazın..." required></textarea>
        <div class="row">
          <button type="submit">Notu Kaydet</button>
          ${hasCsv ? '<button type="button" id="csvBtn" class="ghost">CSV İndir</button>' : ''}
        </div>
      </form>
    </div>
    <div class="card">
      <input id="searchInput" type="search" placeholder="Notlarda ara..." />
      <ul id="noteList" class="list"></ul>
    </div>`;

  const script = `const STORAGE_KEY = "yerel_notlar_v1";
let notes = [];
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) notes = JSON.parse(raw);
} catch (err) {
  notes = [];
}

function save() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(notes)); } catch (err) { console.warn("Yerel depolama kullanılamıyor:", err); }
}

function render() {
  const q = document.getElementById("searchInput").value.trim().toLocaleLowerCase("tr-TR");
  const ul = document.getElementById("noteList");
  ul.replaceChildren();
  const list = notes.filter((n) => !q || n.title.toLocaleLowerCase("tr-TR").includes(q) || n.body.toLocaleLowerCase("tr-TR").includes(q));
  if (list.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Kayıtlı not bulunmuyor.";
    ul.appendChild(empty);
    return;
  }
  for (const n of list) {
    const li = document.createElement("li");
    li.className = "item";
    const info = document.createElement("div");
    const t = document.createElement("strong");
    t.textContent = n.title;
    const b = document.createElement("div");
    b.className = "meta";
    b.textContent = n.body;
    info.appendChild(t);
    info.appendChild(b);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "danger";
    del.textContent = "Sil";
    del.addEventListener("click", () => {
      notes = notes.filter((x) => x.id !== n.id);
      save();
      render();
    });
    li.appendChild(info);
    li.appendChild(del);
    ul.appendChild(li);
  }
}

document.getElementById("noteForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const title = document.getElementById("noteTitle").value.trim();
  const body = document.getElementById("noteBody").value.trim();
  if (!title || !body) return;
  notes.unshift({ id: Date.now(), title, body });
  e.target.reset();
  save();
  render();
});

document.getElementById("searchInput").addEventListener("input", render);
${hasCsv ? `document.getElementById("csvBtn").addEventListener("click", () => {
  const rows = ["Baslik,Icerik"].concat(notes.map((n) => '"' + n.title.replace(/"/g, '""') + '","' + n.body.replace(/"/g, '""') + '"'));
  const blob = new Blob([rows.join("\\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "notlar.csv";
  a.click();
});` : ''}
render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildCustomCrudAppHtml(opts: HtmlBuildOptions): string {
  const fields = opts.entities.length > 0 ? opts.entities.slice(0, 6) : ['Ad', 'Kategori', 'Not'];
  const fieldDefs = fields.map((label, idx) => {
    const key = `f${idx}`;
    const lower = label.toLocaleLowerCase('tr-TR');
    const isStatus = /durum|statü|statu|aşama|asama/.test(lower);
    const isPriority = /öncelik|oncelik|seviye|derece/.test(lower);
    const inputType = isStatus
      ? 'select'
      : isPriority
      ? 'select'
      : /mail|posta/.test(lower)
      ? 'email'
      : /şifre|sifre|parola|password/.test(lower)
      ? 'password'
      : /yaş|yas|fiyat|tutar|adet|miktar|stok|puan|sayı|sayi|numara|sayfa|maaş|maas|kalori|süre|sure|km|mesafe|bakiye|ücret|ucret|kapasite/.test(lower)
      ? 'number'
      : /tarih|date|vade|randevu/.test(lower)
      ? 'date'
      : 'text';
    const options = isStatus
      ? ['Aktif', 'Beklemede', 'Tamamlandı']
      : isPriority
      ? ['Normal', 'Yüksek', 'Düşük']
      : [];
    return { key, label, inputType, options };
  });

  const firstNumField = fieldDefs.find((f) => f.inputType === 'number') ?? null;
  const breakdownField =
    fieldDefs.find((f) => f.inputType === 'select') ??
    fieldDefs.find((f, i) => i > 0 && f.inputType === 'text') ??
    null;

  const hasSearch = opts.features.has('search') || fields.length >= 2;
  const hasCsv = opts.features.has('exportCsv');
  const hasJson = opts.features.has('exportJson') || hasCsv || true;
  const showBreakdown = Boolean(breakdownField) || opts.features.has('stats');

  const inputsHtml = fieldDefs
    .map((f) => {
      if (f.inputType === 'select') {
        const optsHtml = f.options
          .map((opt) => `<option value="${escapeHtml(opt)}">${escapeHtml(opt)}</option>`)
          .join('');
        return `        <select id="${f.key}" aria-label="${escapeHtml(f.label)}">${optsHtml}</select>`;
      }
      return `        <input id="${f.key}" type="${f.inputType}" ${f.inputType === 'number' ? 'step="any" ' : ''}placeholder="${escapeHtml(f.label)}" required />`;
    })
    .join('\n');

  const headersHtml =
    fieldDefs
      .map(
        (f) =>
          `<th><button type="button" class="ghost sort-btn" data-key="${f.key}" style="padding:3px 7px;font-size:12px">${escapeHtml(f.label)} ↕</button></th>`
      )
      .join('') + '<th>İşlem</th>';

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Kayıt ekleme, düzenleme, sıralama, arama, özet metrikler ve CSV/JSON dışa aktarım paneli.</p>
      <div class="stats">
        <div class="stat"><div class="stat-label">Toplam Kayıt</div><div id="countTotal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Alan Sayısı</div><div class="stat-val">${fieldDefs.length}</div></div>
        ${firstNumField ? `<div class="stat"><div class="stat-label">Toplam (${escapeHtml(firstNumField.label)})</div><div id="numSumVal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Ortalama (${escapeHtml(firstNumField.label)})</div><div id="numAvgVal" class="stat-val">0</div></div>` : ''}
      </div>
      <form id="crudForm" class="grid">
${inputsHtml}
        <button id="submitBtn" type="submit">Kayıt Ekle</button>
        <button id="cancelEditBtn" type="button" class="ghost" style="display:none">İptal</button>
      </form>
      <div id="formMsg" class="msg"></div>
    </div>
    ${showBreakdown && breakdownField ? `<div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:10px">
        <strong>${escapeHtml(breakdownField.label)} Dağılımı</strong>
        <span class="meta">Canlı özet</span>
      </div>
      <div id="breakdownBars" style="display:grid; gap:8px"></div>
    </div>` : ''}
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <strong>Kayıtlar</strong>
        <div class="row">
          ${hasSearch ? '<input id="searchInput" type="search" placeholder="Kayıtlarda ara..." style="width:190px" />' : ''}
          ${hasCsv ? '<button type="button" id="csvBtn" class="ghost">CSV İndir</button>' : ''}
          ${hasJson ? '<button type="button" id="jsonBtn" class="ghost">JSON İndir</button>' : ''}
        </div>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr>${headersHtml}</tr></thead>
          <tbody id="tableBody"></tbody>
        </table>
      </div>
    </div>`;

  const script = `const FIELDS = ${JSON.stringify(fieldDefs)};
const NUM_FIELD_KEY = ${JSON.stringify(firstNumField ? firstNumField.key : null)};
const BREAKDOWN_KEY = ${JSON.stringify(showBreakdown && breakdownField ? breakdownField.key : null)};
const STORAGE_KEY = "yerel_panel_${fieldDefs.map((f) => f.key).join('_')}_v1";
let rows = [];
let editingId = null;
let sortKey = "";
let sortAsc = true;
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) rows = JSON.parse(raw);
} catch (err) {
  console.warn("Yerel veri okunamadı:", err);
  rows = [];
}

function save() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(rows)); } catch (err) { console.warn("Yerel depolama kullanılamıyor:", err); }
}

function safeCsvCell(value) {
  const text = String(value ?? "");
  const guarded = /^[=+\\-@]/.test(text) ? "'" + text : text;
  return '"' + guarded.replace(/"/g, '""') + '"';
}

function renderBreakdown(list) {
  if (!BREAKDOWN_KEY) return;
  const host = document.getElementById("breakdownBars");
  if (!host) return;
  host.replaceChildren();
  if (list.length === 0) {
    const empty = document.createElement("div");
    empty.className = "meta";
    empty.textContent = "Dağılım grafiği için en az 1 kayıt ekleyin.";
    host.appendChild(empty);
    return;
  }
  const counts = {};
  for (const r of list) {
    const label = String(r[BREAKDOWN_KEY] || "Diğer");
    if (label === "__proto__" || label === "constructor" || label === "prototype") continue;
    counts[label] = (counts[label] || 0) + 1;
  }
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6);
  const maxVal = Math.max(1, ...entries.map((e) => e[1]));
  for (const [label, cnt] of entries) {
    const row = document.createElement("div");
    row.style.display = "grid";
    row.style.gridTemplateColumns = "140px 1fr 48px";
    row.style.alignItems = "center";
    row.style.gap = "10px";

    const nameEl = document.createElement("span");
    nameEl.className = "meta";
    nameEl.textContent = label;

    const track = document.createElement("div");
    track.style.height = "8px";
    track.style.borderRadius = "999px";
    track.style.background = "var(--border)";
    track.style.overflow = "hidden";

    const fill = document.createElement("div");
    fill.style.height = "100%";
    fill.style.width = Math.round((cnt / maxVal) * 100) + "%";
    fill.style.background = "var(--accent)";
    track.appendChild(fill);

    const numEl = document.createElement("span");
    numEl.className = "meta";
    numEl.style.textAlign = "right";
    numEl.style.fontVariantNumeric = "tabular-nums";
    numEl.textContent = String(cnt);

    row.appendChild(nameEl);
    row.appendChild(track);
    row.appendChild(numEl);
    host.appendChild(row);
  }
}

function render() {
  document.getElementById("countTotal").textContent = String(rows.length);
  if (NUM_FIELD_KEY) {
    const nums = rows.map((r) => Number(r[NUM_FIELD_KEY])).filter((n) => Number.isFinite(n));
    const sum = nums.reduce((a, b) => a + b, 0);
    const avg = nums.length > 0 ? sum / nums.length : 0;
    const sumEl = document.getElementById("numSumVal");
    const avgEl = document.getElementById("numAvgVal");
    if (sumEl) sumEl.textContent = sum.toLocaleString("tr-TR", { maximumFractionDigits: 2 });
    if (avgEl) avgEl.textContent = avg.toLocaleString("tr-TR", { maximumFractionDigits: 2 });
  }

  const searchEl = document.getElementById("searchInput");
  const q = searchEl ? searchEl.value.trim().toLocaleLowerCase("tr-TR") : "";
  const tbody = document.getElementById("tableBody");
  tbody.replaceChildren();

  let filtered = rows.filter((r) => !q || FIELDS.some((f) => String(r[f.key] || "").toLocaleLowerCase("tr-TR").includes(q)));
  renderBreakdown(filtered);

  if (sortKey) {
    const field = FIELDS.find((f) => f.key === sortKey);
    filtered = filtered.slice().sort((a, b) => {
      const av = String(a[sortKey] ?? "");
      const bv = String(b[sortKey] ?? "");
      const cmp = field && field.inputType === "number"
        ? Number(av || 0) - Number(bv || 0)
        : av.localeCompare(bv, "tr-TR");
      return sortAsc ? cmp : -cmp;
    });
  }

  if (filtered.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = FIELDS.length + 1;
    td.className = "empty";
    td.textContent = "Henüz kayıt bulunmuyor.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const r of filtered) {
    const tr = document.createElement("tr");
    for (const f of FIELDS) {
      const td = document.createElement("td");
      td.textContent = f.inputType === "password" ? "••••••" : String(r[f.key] ?? "");
      tr.appendChild(td);
    }
    const actTd = document.createElement("td");
    actTd.style.textAlign = "right";
    actTd.style.whiteSpace = "nowrap";

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "ghost";
    editBtn.style.padding = "5px 9px";
    editBtn.style.fontSize = "12px";
    editBtn.style.marginRight = "6px";
    editBtn.textContent = "Düzenle";
    editBtn.addEventListener("click", () => {
      editingId = r.id;
      for (const f of FIELDS) {
        document.getElementById(f.key).value = String(r[f.key] ?? "");
      }
      document.getElementById("submitBtn").textContent = "Güncelle";
      document.getElementById("cancelEditBtn").style.display = "inline-block";
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "danger";
    del.textContent = "Sil";
    del.addEventListener("click", () => {
      rows = rows.filter((x) => x.id !== r.id);
      if (editingId === r.id) {
        editingId = null;
        document.getElementById("crudForm").reset();
        document.getElementById("submitBtn").textContent = "Kayıt Ekle";
        document.getElementById("cancelEditBtn").style.display = "none";
      }
      save();
      render();
    });
    actTd.appendChild(editBtn);
    actTd.appendChild(del);
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  }
}

document.getElementById("cancelEditBtn").addEventListener("click", () => {
  editingId = null;
  document.getElementById("crudForm").reset();
  document.getElementById("submitBtn").textContent = "Kayıt Ekle";
  document.getElementById("cancelEditBtn").style.display = "none";
});

for (const btn of document.querySelectorAll(".sort-btn")) {
  btn.addEventListener("click", () => {
    const key = btn.getAttribute("data-key") || "";
    if (sortKey === key) sortAsc = !sortAsc;
    else { sortKey = key; sortAsc = true; }
    render();
  });
}

document.getElementById("crudForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const msg = document.getElementById("formMsg");
  const entry = { id: editingId !== null ? editingId : Date.now() };
  for (const f of FIELDS) {
    const val = document.getElementById(f.key).value.trim();
    if (!val) {
      msg.className = "msg err";
      msg.textContent = f.label + " alanı boş bırakılamaz.";
      return;
    }
    if (f.inputType === "email" && !/^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$/.test(val)) {
      msg.className = "msg err";
      msg.textContent = "Lütfen geçerli bir e-posta adresi girin.";
      return;
    }
    entry[f.key] = val;
  }
  if (editingId !== null) {
    rows = rows.map((x) => (x.id === editingId ? entry : x));
    editingId = null;
    document.getElementById("submitBtn").textContent = "Kayıt Ekle";
    document.getElementById("cancelEditBtn").style.display = "none";
    msg.className = "msg ok";
    msg.textContent = "Kayıt güncellendi.";
  } else {
    rows.unshift(entry);
    msg.className = "msg ok";
    msg.textContent = "Kayıt başarıyla eklendi.";
  }
  e.target.reset();
  save();
  render();
});

${hasSearch ? `document.getElementById("searchInput").addEventListener("input", render);` : ''}
${hasCsv ? `document.getElementById("csvBtn").addEventListener("click", () => {
  const header = FIELDS.map((f) => safeCsvCell(f.label)).join(",");
  const lines = rows.map((r) => FIELDS.map((f) => safeCsvCell(r[f.key])).join(","));
  const blob = new Blob([[header].concat(lines).join("\\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "kayitlar.csv";
  a.click();
});` : ''}
${hasJson ? `document.getElementById("jsonBtn").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(rows, null, 2)], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "kayitlar.json";
  a.click();
});` : ''}
render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildKanbanAppHtml(opts: HtmlBuildOptions): string {
  const hasSearch = opts.features.has('search') || true;
  const hasJson = opts.features.has('exportJson') || opts.features.has('exportCsv') || true;

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Görevleri Yapılacaklar, Devam Ediyor ve Tamamlandı sütunları arasında taşıyın.</p>
      <form id="kanbanForm" class="row">
        <input id="taskTitle" type="text" placeholder="Yeni kart başlığı..." required style="flex:1; min-width:180px" />
        <select id="taskPrio" style="width:120px">
          <option value="Normal">Normal</option>
          <option value="Yüksek">Yüksek</option>
          <option value="Düşük">Düşük</option>
        </select>
        <button type="submit">Kart Ekle</button>
      </form>
      <div class="row" style="margin-top:12px; justify-content:space-between">
        ${hasSearch ? '<input id="searchInput" type="search" placeholder="Kartlarda ara..." style="width:220px" />' : '<span></span>'}
        <div class="row">
          <span id="summaryText" class="meta">0 kart</span>
          ${hasJson ? '<button type="button" id="jsonBtn" class="ghost">JSON İndir</button>' : ''}
        </div>
      </div>
    </div>
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px">
      <div class="card" style="margin:0">
        <strong style="display:block; margin-bottom:10px">Yapılacaklar (<span id="cntTodo">0</span>)</strong>
        <div id="colTodo"></div>
      </div>
      <div class="card" style="margin:0">
        <strong style="display:block; margin-bottom:10px">Devam Ediyor (<span id="cntDoing">0</span>)</strong>
        <div id="colDoing"></div>
      </div>
      <div class="card" style="margin:0">
        <strong style="display:block; margin-bottom:10px">Tamamlandı (<span id="cntDone">0</span>)</strong>
        <div id="colDone"></div>
      </div>
    </div>`;

  const script = `const STORAGE_KEY = "yerel_kanban_v1";
const COLUMNS = ["todo", "doing", "done"];
let cards = [
  { id: 1, title: "Örnek analiz görevini incele", priority: "Yüksek", col: "todo" },
  { id: 2, title: "Arayüz testlerini hazırla", priority: "Normal", col: "doing" },
  { id: 3, title: "İlk sürümü doğrula", priority: "Düşük", col: "done" }
];
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) cards = JSON.parse(saved);
} catch (err) {
  console.warn("Kanban verisi okunamadı:", err);
}

function save() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(cards)); } catch (err) { console.warn("Yerel depolama kullanılamıyor:", err); }
}

function moveCard(cardId, delta) {
  cards = cards.map((c) => {
    if (c.id !== cardId) return c;
    const idx = COLUMNS.indexOf(c.col);
    const nextIdx = Math.max(0, Math.min(COLUMNS.length - 1, idx + delta));
    return { id: c.id, title: c.title, priority: c.priority, col: COLUMNS[nextIdx] };
  });
  save();
  render();
}

function renderColumn(colId, containerId, countId, list) {
  const box = document.getElementById(containerId);
  box.replaceChildren();
  document.getElementById(countId).textContent = String(list.length);

  if (list.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "Kart yok";
    box.appendChild(empty);
    return;
  }

  const colIdx = COLUMNS.indexOf(colId);
  for (const c of list) {
    const card = document.createElement("div");
    card.style.border = "1px solid var(--border)";
    card.style.borderRadius = "10px";
    card.style.padding = "10px";
    card.style.marginBottom = "8px";
    card.style.background = "var(--input)";

    const title = document.createElement("div");
    title.style.fontWeight = "600";
    title.style.fontSize = "13px";
    title.textContent = c.title;

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = "Öncelik: " + c.priority;

    const acts = document.createElement("div");
    acts.className = "row";
    acts.style.marginTop = "8px";
    acts.style.gap = "6px";

    if (colIdx > 0) {
      const prevBtn = document.createElement("button");
      prevBtn.type = "button";
      prevBtn.className = "ghost";
      prevBtn.style.padding = "4px 8px";
      prevBtn.style.fontSize = "11px";
      prevBtn.textContent = "← Geri";
      prevBtn.addEventListener("click", () => moveCard(c.id, -1));
      acts.appendChild(prevBtn);
    }

    if (colIdx < COLUMNS.length - 1) {
      const nextBtn = document.createElement("button");
      nextBtn.type = "button";
      nextBtn.style.padding = "4px 8px";
      nextBtn.style.fontSize = "11px";
      nextBtn.textContent = "İleri →";
      nextBtn.addEventListener("click", () => moveCard(c.id, 1));
      acts.appendChild(nextBtn);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger";
    delBtn.textContent = "Sil";
    delBtn.addEventListener("click", () => {
      cards = cards.filter((x) => x.id !== c.id);
      save();
      render();
    });
    acts.appendChild(delBtn);

    card.appendChild(title);
    card.appendChild(meta);
    card.appendChild(acts);
    box.appendChild(card);
  }
}

function render() {
  const searchEl = document.getElementById("searchInput");
  const q = searchEl ? searchEl.value.trim().toLocaleLowerCase("tr-TR") : "";
  const visible = cards.filter((c) => !q || c.title.toLocaleLowerCase("tr-TR").includes(q));
  document.getElementById("summaryText").textContent = String(visible.length) + " kart";
  renderColumn("todo", "colTodo", "cntTodo", visible.filter((c) => c.col === "todo"));
  renderColumn("doing", "colDoing", "cntDoing", visible.filter((c) => c.col === "doing"));
  renderColumn("done", "colDone", "cntDone", visible.filter((c) => c.col === "done"));
}

document.getElementById("kanbanForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const titleEl = document.getElementById("taskTitle");
  const prioEl = document.getElementById("taskPrio");
  const text = titleEl.value.trim();
  if (!text) return;
  cards.unshift({ id: Date.now(), title: text, priority: prioEl.value, col: "todo" });
  titleEl.value = "";
  save();
  render();
});

${hasSearch ? `document.getElementById("searchInput").addEventListener("input", render);` : ''}
${hasJson ? `document.getElementById("jsonBtn").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(cards, null, 2)], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "kanban.json";
  a.click();
});` : ''}
render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildQuizAppHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">İlerleme çubuklu, açıklamalı ve skor hesaplamalı çoktan seçmeli test uygulaması.</p>
      <div style="height:8px; background:var(--border); border-radius:999px; overflow:hidden; margin-bottom:16px">
        <div id="progressBar" style="height:100%; width:0%; background:var(--accent); transition:width 200ms"></div>
      </div>
      <div id="quizBody"></div>
    </div>`;

  const script = `const QUESTIONS = [
  {
    q: "JavaScript'te NaN değerini doğru kontrol eden yöntem hangisidir?",
    options: ["x === NaN", "Number.isNaN(x)", "typeof x === 'nan'", "x == undefined"],
    answer: 1,
    info: "IEEE 754 standardına göre NaN === NaN her zaman false döner; Number.isNaN(x) kullanılmalıdır."
  },
  {
    q: "Python'da varsayılan liste argümanı (def f(x=[]):) neden hataya yol açar?",
    options: ["Sözdizimi hatası verir", "Tüm çağrılar aynı liste nesnesini paylaşır", "Listeler değiştirilemez", "Bellegi her çağrıda siler"],
    answer: 1,
    info: "Varsayılan argüman yalnızca fonksiyon tanımlandığında bir kez oluşturulur; x=None kullanılmalıdır."
  },
  {
    q: "SQL enjeksiyonunu (SQLi) engellemenin en güvenli yolu hangisidir?",
    options: ["String birleştirme", "Parametreli sorgu (prepared statement)", "SELECT * kullanmak", "Boş catch bloğu yazmak"],
    answer: 1,
    info: "Kullanıcı girdisi SQL metnine yapıştırılmamalı, yer tutucular ($1, ?) ile ayrı geçilmelidir."
  },
  {
    q: "JavaScript dizisinde son elemanı almanın modern ve doğru yolu hangisidir?",
    options: ["dizi[-1]", "dizi.at(-1)", "dizi.last", "dizi[dizi.length]"],
    answer: 1,
    info: "dizi[-1] JavaScript'te undefined döner; dizi.at(-1) sondan indeksleme yapar."
  },
  {
    q: "Parola saklamak için aşağıdaki yöntemlerden hangisi güvenlidir?",
    options: ["Düz metin", "MD5 özet", "SHA-1 özet", "scrypt / PBKDF2 + rastgele tuz (salt)"],
    answer: 3,
    info: "MD5 ve SHA-1 kırıktır; yavaş ve tuzlanmış KDF algoritmaları (scrypt, PBKDF2, argon2) kullanılmalıdır."
  }
];

let current = 0;
let score = 0;
let answered = false;

function render() {
  const bar = document.getElementById("progressBar");
  const root = document.getElementById("quizBody");
  root.replaceChildren();

  if (current >= QUESTIONS.length) {
    bar.style.width = "100%";
    const h2 = document.createElement("h2");
    h2.style.margin = "0 0 8px";
    h2.textContent = "Test Tamamlandı! Skor: " + score + " / " + QUESTIONS.length;
    const p = document.createElement("p");
    p.className = "sub";
    p.textContent = "Başarı oranı: %" + Math.round((score / QUESTIONS.length) * 100);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Yeniden Başlat";
    btn.addEventListener("click", () => {
      current = 0;
      score = 0;
      answered = false;
      render();
    });
    root.appendChild(h2);
    root.appendChild(p);
    root.appendChild(btn);
    return;
  }

  bar.style.width = Math.round((current / QUESTIONS.length) * 100) + "%";
  const item = QUESTIONS[current];

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = "Soru " + (current + 1) + " / " + QUESTIONS.length;

  const qEl = document.createElement("h2");
  qEl.style.fontSize = "17px";
  qEl.style.margin = "8px 0 14px";
  qEl.textContent = item.q;

  const optsWrap = document.createElement("div");
  optsWrap.style.display = "grid";
  optsWrap.style.gap = "8px";

  const feedback = document.createElement("div");
  feedback.className = "msg";

  const nextBtn = document.createElement("button");
  nextBtn.type = "button";
  nextBtn.style.marginTop = "14px";
  nextBtn.style.display = "none";
  nextBtn.textContent = current === QUESTIONS.length - 1 ? "Sonucu Gör" : "Sonraki Soru →";
  nextBtn.addEventListener("click", () => {
    current += 1;
    answered = false;
    render();
  });

  item.options.forEach((optText, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ghost";
    b.style.textAlign = "left";
    b.style.padding = "11px 14px";
    b.textContent = optText;
    b.addEventListener("click", () => {
      if (answered) return;
      answered = true;
      if (idx === item.answer) {
        score += 1;
        b.style.borderColor = "var(--ok)";
        b.style.color = "var(--ok)";
        feedback.className = "msg ok";
        feedback.textContent = "Doğru! " + item.info;
      } else {
        b.style.borderColor = "var(--danger)";
        b.style.color = "var(--danger)";
        feedback.className = "msg err";
        feedback.textContent = "Yanlış. " + item.info;
      }
      nextBtn.style.display = "inline-block";
    });
    optsWrap.appendChild(b);
  });

  root.appendChild(meta);
  root.appendChild(qEl);
  root.appendChild(optsWrap);
  root.appendChild(feedback);
  root.appendChild(nextBtn);
}

render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildConverterAppHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Sıcaklık, uzunluk, ağırlık ve örnek kur dönüştürücüsü (çevrimdışı sabit örnek kurlar içerir).</p>
      <div class="grid">
        <div>
          <label class="meta" for="catSelect">Kategori</label>
          <select id="catSelect">
            <option value="length">Uzunluk</option>
            <option value="weight">Ağırlık</option>
            <option value="temp">Sıcaklık</option>
            <option value="currency">Para Birimi (Örnek Kur)</option>
          </select>
        </div>
        <div>
          <label class="meta" for="valInput">Değer</label>
          <input id="valInput" type="number" step="any" value="100" />
        </div>
        <div>
          <label class="meta" for="fromSelect">Kaynak Birim</label>
          <select id="fromSelect"></select>
        </div>
        <div>
          <label class="meta" for="toSelect">Hedef Birim</label>
          <select id="toSelect"></select>
        </div>
      </div>
      <div class="stat" style="margin-top:16px">
        <div class="stat-label">Sonuç</div>
        <div id="resultBox" class="stat-val">0</div>
      </div>
      <div id="noteBox" class="meta" style="margin-top:8px"></div>
    </div>`;

  const script = `const UNITS = {
  length: {
    m: { label: "Metre (m)", factor: 1 },
    km: { label: "Kilometre (km)", factor: 1000 },
    cm: { label: "Santimetre (cm)", factor: 0.01 },
    inch: { label: "İnç (in)", factor: 0.0254 },
    ft: { label: "Fit (ft)", factor: 0.3048 },
    mi: { label: "Mil (mi)", factor: 1609.344 }
  },
  weight: {
    kg: { label: "Kilogram (kg)", factor: 1 },
    g: { label: "Gram (g)", factor: 0.001 },
    lb: { label: "Pound (lb)", factor: 0.45359237 },
    oz: { label: "Ons (oz)", factor: 0.02834952 }
  },
  temp: {
    C: { label: "Celsius (°C)", factor: 1 },
    F: { label: "Fahrenheit (°F)", factor: 1 },
    K: { label: "Kelvin (K)", factor: 1 }
  },
  currency: {
    TRY: { label: "Türk Lirası (TRY)", factor: 1 },
    USD: { label: "ABD Doları (USD)", factor: 35.0 },
    EUR: { label: "Euro (EUR)", factor: 38.0 }
  }
};

function populateUnits() {
  const cat = document.getElementById("catSelect").value;
  const fromEl = document.getElementById("fromSelect");
  const toEl = document.getElementById("toSelect");
  fromEl.replaceChildren();
  toEl.replaceChildren();
  const entries = Object.entries(UNITS[cat]);
  for (const [key, meta] of entries) {
    const o1 = document.createElement("option");
    o1.value = key;
    o1.textContent = meta.label;
    fromEl.appendChild(o1);
    const o2 = document.createElement("option");
    o2.value = key;
    o2.textContent = meta.label;
    toEl.appendChild(o2);
  }
  if (entries.length > 1) toEl.selectedIndex = 1;
  document.getElementById("noteBox").textContent =
    cat === "currency"
      ? "Not: Para birimi kurları çevrimdışı örnek değerlerdir; canlı piyasa verisi değildir."
      : "";
  convert();
}

function convertTemp(val, from, to) {
  let c = val;
  if (from === "F") c = (val - 32) * (5 / 9);
  else if (from === "K") c = val - 273.15;
  if (to === "F") return c * (9 / 5) + 32;
  if (to === "K") return c + 273.15;
  return c;
}

function convert() {
  const cat = document.getElementById("catSelect").value;
  const val = Number(document.getElementById("valInput").value);
  const from = document.getElementById("fromSelect").value;
  const to = document.getElementById("toSelect").value;
  const out = document.getElementById("resultBox");
  if (!Number.isFinite(val)) {
    out.textContent = "Geçerli sayı girin";
    return;
  }
  const result = cat === "temp"
    ? convertTemp(val, from, to)
    : (val * UNITS[cat][from].factor) / UNITS[cat][to].factor;
  out.textContent = result.toFixed(4).replace(/\\.?0+$/, "") + " " + to;
}

document.getElementById("catSelect").addEventListener("change", populateUnits);
document.getElementById("valInput").addEventListener("input", convert);
document.getElementById("fromSelect").addEventListener("change", convert);
document.getElementById("toSelect").addEventListener("change", convert);
populateUnits();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildFormAppHtml(opts: HtmlBuildOptions): string {
  const minPw = 8;
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Anlık e-posta, telefon ve şifre gücü doğrulaması yapan güvenli form.</p>
      <form id="valForm" class="grid" style="grid-template-columns:1fr">
        <div>
          <label class="meta" for="nameInput">Ad Soyad</label>
          <input id="nameInput" type="text" placeholder="Adınız Soyadınız" required />
        </div>
        <div>
          <label class="meta" for="emailInput">E-posta</label>
          <input id="emailInput" type="email" placeholder="ornek@alanadi.com" required />
        </div>
        <div>
          <label class="meta" for="phoneInput">Telefon (TR)</label>
          <input id="phoneInput" type="tel" placeholder="0555 123 45 67" required />
        </div>
        <div>
          <label class="meta" for="pwInput">Parola (min ${minPw} karakter)</label>
          <input id="pwInput" type="password" placeholder="Güçlü bir parola girin" required />
          <div style="height:6px; background:var(--border); border-radius:999px; margin-top:6px; overflow:hidden">
            <div id="pwMeter" style="height:100%; width:0%; background:var(--danger); transition:width 180ms"></div>
          </div>
          <div id="pwHint" class="meta" style="margin-top:4px">Güç: Henüz girilmedi</div>
        </div>
        <button type="submit">Doğrula ve Kaydet</button>
      </form>
      <div id="formMsg" class="msg"></div>
    </div>
    <div class="card">
      <strong>Doğrulanan Başvurular</strong>
      <ul id="entriesList" class="list"></ul>
    </div>`;

  const script = `const entries = [];

function scorePassword(pw) {
  let score = 0;
  if (pw.length >= ${minPw}) score += 1;
  if (/[A-ZÇĞİÖŞÜ]/.test(pw)) score += 1;
  if (/[a-zçğıöşü]/.test(pw)) score += 1;
  if (/\\d/.test(pw)) score += 1;
  if (/[^A-Za-zÇĞİÖŞÜçğıöşü0-9]/.test(pw)) score += 1;
  return score;
}

function updateMeter() {
  const pw = document.getElementById("pwInput").value;
  const s = scorePassword(pw);
  const meter = document.getElementById("pwMeter");
  const hint = document.getElementById("pwHint");
  meter.style.width = (s * 20) + "%";
  if (s <= 2) {
    meter.style.background = "var(--danger)";
    hint.textContent = "Güç: Zayıf";
  } else if (s <= 3) {
    meter.style.background = "#d97706";
    hint.textContent = "Güç: Orta";
  } else {
    meter.style.background = "var(--ok)";
    hint.textContent = "Güç: Güçlü";
  }
}

function renderEntries() {
  const ul = document.getElementById("entriesList");
  ul.replaceChildren();
  if (entries.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Henüz gönderilmiş başvuru yok.";
    ul.appendChild(empty);
    return;
  }
  for (const item of entries) {
    const li = document.createElement("li");
    li.className = "item";
    const info = document.createElement("div");
    const t = document.createElement("div");
    t.textContent = item.name;
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = item.email + " · " + item.phone;
    info.appendChild(t);
    info.appendChild(m);
    li.appendChild(info);
    ul.appendChild(li);
  }
}

document.getElementById("pwInput").addEventListener("input", updateMeter);
document.getElementById("valForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = document.getElementById("nameInput").value.trim();
  const email = document.getElementById("emailInput").value.trim();
  const phone = document.getElementById("phoneInput").value.trim();
  const pw = document.getElementById("pwInput").value;
  const msg = document.getElementById("formMsg");
  const digits = phone.replace(/\\D/g, "");

  if (name.length < 2) {
    msg.className = "msg err";
    msg.textContent = "Ad Soyad en az 2 karakter olmalıdır.";
    return;
  }
  if (!/^[^\\s@]+@[^\\s@]+\\.[^\\s@]{2,}$/.test(email)) {
    msg.className = "msg err";
    msg.textContent = "Geçerli bir e-posta adresi girin.";
    return;
  }
  if (!/^(?:90)?0?5\\d{9}$/.test(digits)) {
    msg.className = "msg err";
    msg.textContent = "Geçerli bir Türkiye cep telefonu numarası girin (ör. 0555 123 45 67).";
    return;
  }
  if (scorePassword(pw) < 3) {
    msg.className = "msg err";
    msg.textContent = "Parola en az orta güçte olmalıdır (büyük/küçük harf, rakam ve min ${minPw} karakter).";
    return;
  }

  entries.unshift({ name, email, phone });
  e.target.reset();
  updateMeter();
  msg.className = "msg ok";
  msg.textContent = "Başvuru doğrulandı ve listeye eklendi (parola saklanmadı).";
  renderEntries();
});

renderEntries();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

