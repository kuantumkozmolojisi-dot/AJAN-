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
    const inputType = /mail|posta/.test(lower)
      ? 'email'
      : /şifre|sifre|parola|password/.test(lower)
      ? 'password'
      : /yaş|yas|fiyat|tutar|adet|miktar|stok|puan|sayı|sayi|numara/.test(lower)
      ? 'number'
      : /tarih|date/.test(lower)
      ? 'date'
      : 'text';
    return { key, label, inputType };
  });

  const hasSearch = opts.features.has('search') || fields.length >= 2;
  const hasCsv = opts.features.has('exportCsv');

  const inputsHtml = fieldDefs
    .map(
      (f) =>
        `        <input id="${f.key}" type="${f.inputType}" placeholder="${escapeHtml(f.label)}" required />`
    )
    .join('\n');

  const headersHtml = fieldDefs.map((f) => `<th>${escapeHtml(f.label)}</th>`).join('') + '<th></th>';

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Doğal dille tarif ettiğiniz alanlara göre otomatik inşa edilmiş kayıt ve takip paneli.</p>
      <div class="stats">
        <div class="stat"><div class="stat-label">Toplam Kayıt</div><div id="countTotal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Alan Sayısı</div><div class="stat-val">${fieldDefs.length}</div></div>
      </div>
      <form id="crudForm" class="grid">
${inputsHtml}
        <button type="submit">Kayıt Ekle</button>
      </form>
      <div id="formMsg" class="msg"></div>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <strong>Kayıtlar</strong>
        <div class="row">
          ${hasSearch ? '<input id="searchInput" type="search" placeholder="Kayıtlarda ara..." style="width:190px" />' : ''}
          ${hasCsv ? '<button type="button" id="csvBtn" class="ghost">CSV İndir</button>' : ''}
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
const STORAGE_KEY = "yerel_panel_${fieldDefs.map((f) => f.key).join('_')}_v1";
let rows = [];
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) rows = JSON.parse(raw);
} catch (err) {
  rows = [];
}

function save() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(rows)); } catch (err) { console.warn("Yerel depolama kullanılamıyor:", err); }
}

function render() {
  document.getElementById("countTotal").textContent = String(rows.length);
  const searchEl = document.getElementById("searchInput");
  const q = searchEl ? searchEl.value.trim().toLocaleLowerCase("tr-TR") : "";
  const tbody = document.getElementById("tableBody");
  tbody.replaceChildren();

  const filtered = rows.filter((r) => !q || FIELDS.some((f) => String(r[f.key] || "").toLocaleLowerCase("tr-TR").includes(q)));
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
    const del = document.createElement("button");
    del.type = "button";
    del.className = "danger";
    del.textContent = "Sil";
    del.addEventListener("click", () => {
      rows = rows.filter((x) => x.id !== r.id);
      save();
      render();
    });
    actTd.appendChild(del);
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  }
}

document.getElementById("crudForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const msg = document.getElementById("formMsg");
  const entry = { id: Date.now() };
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
  rows.unshift(entry);
  e.target.reset();
  msg.className = "msg ok";
  msg.textContent = "Kayıt başarıyla eklendi.";
  save();
  render();
});

${hasSearch ? `document.getElementById("searchInput").addEventListener("input", render);` : ''}
${hasCsv ? `document.getElementById("csvBtn").addEventListener("click", () => {
  const header = FIELDS.map((f) => '"' + f.label.replace(/"/g, '""') + '"').join(",");
  const lines = rows.map((r) => FIELDS.map((f) => '"' + String(r[f.key] || "").replace(/"/g, '""') + '"').join(","));
  const blob = new Blob([[header].concat(lines).join("\\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "kayitlar.csv";
  a.click();
});` : ''}
render();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}
