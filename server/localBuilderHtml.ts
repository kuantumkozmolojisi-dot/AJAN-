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

export function buildRegexLabHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Düzenli ifadeleri (Regex) canlı test edin, eşleşmeleri ve yakalama gruplarını inceleyin.</p>
      <div class="row" style="margin-bottom:10px">
        <input id="patternInput" type="text" value="\\\\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\\\\.[A-Za-z]{2,})\\\\b" placeholder="Örüntü (ör. \\\\d+)" />
        <input id="flagsInput" type="text" value="gi" style="max-width:96px" placeholder="Bayrak (gi)" />
      </div>
      <div style="margin-bottom:10px">
        <label class="meta" for="sampleSelect">Hazır Örüntü Seç</label>
        <select id="sampleSelect">
          <option value="email">E-posta Adresleri</option>
          <option value="phone">Türkiye Telefon Numaraları</option>
          <option value="date">Tarih (GG.AA.YYYY)</option>
          <option value="hex">Hex Renk Kodları</option>
        </select>
      </div>
      <div>
        <label class="meta" for="sourceText">Test Metni</label>
        <textarea id="sourceText" rows="4">İletişim: ekip@kodstudyosu.dev ve destek@ornek.com.tr — Tarih: 22.12.2026 — Tel: 0555 123 45 67 — Renk: #2563EB</textarea>
      </div>
      <div id="regexStatus" class="msg"></div>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:center">
        <strong>Eşleşmeler (<span id="matchCount">0</span>)</strong>
        <button id="runMatchBtn" type="button" class="secondary">Yeniden Çalıştır</button>
      </div>
      <ul id="matchList" class="list"></ul>
    </div>`;

  const script = `const PRESETS = {
  email: { pattern: "\\\\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\\\\.[A-Za-z]{2,})\\\\b", flags: "gi" },
  phone: { pattern: "(?:\\\\+90|0)?\\\\s*5\\\\d{2}\\\\s*\\\\d{3}\\\\s*\\\\d{2}\\\\s*\\\\d{2}", flags: "g" },
  date: { pattern: "\\\\b(\\\\d{2})[./-](\\\\d{2})[./-](\\\\d{4})\\\\b", flags: "g" },
  hex: { pattern: "#(?:[0-9a-fA-F]{3}){1,2}\\\\b", flags: "gi" }
};

function evaluateRegex() {
  const pat = document.getElementById("patternInput").value;
  const rawFlags = document.getElementById("flagsInput").value.replace(/[^gimsuy]/g, "");
  const text = document.getElementById("sourceText").value;
  const status = document.getElementById("regexStatus");
  const list = document.getElementById("matchList");
  const countEl = document.getElementById("matchCount");
  list.replaceChildren();

  if (!pat) {
    countEl.textContent = "0";
    status.className = "msg";
    status.textContent = "Test etmek için bir düzenli ifade girin.";
    return;
  }

  let re;
  try {
    re = new RegExp(pat, rawFlags);
  } catch (err) {
    countEl.textContent = "0";
    status.className = "msg err";
    status.textContent = "Geçersiz Regex: " + (err && err.message ? err.message : String(err));
    return;
  }

  const matches = [];
  if (re.global) {
    let m;
    let guard = 0;
    while ((m = re.exec(text)) !== null && guard < 200) {
      guard += 1;
      matches.push({ value: m[0], index: m.index, groups: m.slice(1) });
      if (m[0].length === 0) re.lastIndex += 1;
    }
  } else {
    const single = re.exec(text);
    if (single) matches.push({ value: single[0], index: single.index, groups: single.slice(1) });
  }

  countEl.textContent = String(matches.length);
  status.className = "msg ok";
  status.textContent = matches.length > 0 ? matches.length + " eşleşme bulundu." : "Eşleşme bulunamadı.";

  if (matches.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Eşleşen sonuç yok.";
    list.appendChild(empty);
    return;
  }

  for (const m of matches) {
    const li = document.createElement("li");
    li.className = "item";
    const info = document.createElement("div");
    const val = document.createElement("div");
    val.textContent = m.value;
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = "İndeks: " + m.index + (m.groups.length ? " · Gruplar: [" + m.groups.join(", ") + "]" : "");
    info.appendChild(val);
    info.appendChild(meta);
    li.appendChild(info);
    list.appendChild(li);
  }
}

document.getElementById("sampleSelect").addEventListener("change", (e) => {
  const p = PRESETS[e.target.value];
  if (p) {
    document.getElementById("patternInput").value = p.pattern;
    document.getElementById("flagsInput").value = p.flags;
    evaluateRegex();
  }
});
document.getElementById("patternInput").addEventListener("input", evaluateRegex);
document.getElementById("flagsInput").addEventListener("input", evaluateRegex);
document.getElementById("sourceText").addEventListener("input", evaluateRegex);
document.getElementById("runMatchBtn").addEventListener("click", evaluateRegex);
evaluateRegex();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildEncodingStudioHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">JSON biçimlendirme, Base64/URL kodlama-çözme ve metin analizi stüdyosu.</p>
      <div class="grid" style="grid-template-columns:1fr; gap:10px">
        <div class="row">
          <select id="opSelect">
            <option value="json-pretty">JSON Biçimlendir (Pretty Print)</option>
            <option value="json-minify">JSON Sıkıştır (Minify)</option>
            <option value="b64-enc">Base64 Kodla (Encode)</option>
            <option value="b64-dec">Base64 Çöz (Decode)</option>
            <option value="url-enc">URL Kodla</option>
            <option value="url-dec">URL Çöz</option>
          </select>
          <button id="transformBtn" type="button">Dönüştür</button>
          <button id="swapBtn" type="button" class="secondary">Çıktıyı Girdiye Al</button>
        </div>
        <div>
          <label class="meta" for="rawInput">Girdi</label>
          <textarea id="rawInput" rows="5">{"proje":"Kod Stüdyo","aktif":true,"ajanlar":["A1","A2","A3"]}</textarea>
        </div>
        <div id="opMsg" class="msg"></div>
        <div>
          <label class="meta" for="outText">Çıktı</label>
          <textarea id="outText" rows="6" readonly></textarea>
        </div>
      </div>
      <div class="stats" style="margin-top:12px">
        <div class="stat"><div class="stat-label">Karakter</div><div id="statChars" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Satır</div><div id="statLines" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">FNV-1a Özet</div><div id="statHash" class="stat-val" style="font-size:0.95rem">-</div></div>
      </div>
    </div>`;

  const script = `function fnv1aHex(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}

function runTransform() {
  const mode = document.getElementById("opSelect").value;
  const src = document.getElementById("rawInput").value;
  const outEl = document.getElementById("outText");
  const msgEl = document.getElementById("opMsg");

  document.getElementById("statChars").textContent = String(src.length);
  document.getElementById("statLines").textContent = String(src ? src.split(/\\r?\\n/).length : 0);
  document.getElementById("statHash").textContent = fnv1aHex(src);

  try {
    let result = "";
    if (mode === "json-pretty") {
      result = JSON.stringify(JSON.parse(src), null, 2);
    } else if (mode === "json-minify") {
      result = JSON.stringify(JSON.parse(src));
    } else if (mode === "b64-enc") {
      const bytes = new TextEncoder().encode(src);
      let bin = "";
      bytes.forEach((b) => { bin += String.fromCharCode(b); });
      result = btoa(bin);
    } else if (mode === "b64-dec") {
      const bin = atob(src.trim());
      const bytes = Uint8Array.from(bin, (ch) => ch.charCodeAt(0));
      result = new TextDecoder().decode(bytes);
    } else if (mode === "url-enc") {
      result = encodeURIComponent(src);
    } else if (mode === "url-dec") {
      result = decodeURIComponent(src);
    }
    outEl.value = result;
    msgEl.className = "msg ok";
    msgEl.textContent = "İşlem başarıyla tamamlandı.";
  } catch (err) {
    outEl.value = "";
    msgEl.className = "msg err";
    msgEl.textContent = "Dönüştürme hatası: " + (err && err.message ? err.message : String(err));
  }
}

document.getElementById("transformBtn").addEventListener("click", runTransform);
document.getElementById("opSelect").addEventListener("change", runTransform);
document.getElementById("rawInput").addEventListener("input", runTransform);
document.getElementById("swapBtn").addEventListener("click", () => {
  const out = document.getElementById("outText").value;
  if (out) {
    document.getElementById("rawInput").value = out;
    runTransform();
  }
});
runTransform();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildGeneratorStudioHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">crypto.getRandomValues ile kriptografik olarak güvenli parola ve UUID v4 üreteci.</p>
      <div class="grid" style="margin-bottom:12px">
        <div>
          <label class="meta" for="lenInput">Parola Uzunluğu (<span id="lenVal">16</span>)</label>
          <input id="lenInput" type="range" min="8" max="48" value="16" />
        </div>
        <div class="row" style="align-items:center">
          <label class="meta"><input id="chkUpper" type="checkbox" checked style="width:auto" /> Büyük</label>
          <label class="meta"><input id="chkNum" type="checkbox" checked style="width:auto" /> Rakam</label>
          <label class="meta"><input id="chkSym" type="checkbox" checked style="width:auto" /> Sembol</label>
        </div>
      </div>
      <div class="row">
        <button id="genPwBtn" type="button">Güçlü Parola Üret</button>
        <button id="genUuidBtn" type="button" class="secondary">UUID v4 Üret</button>
        <button id="copyBtn" type="button" class="secondary">Kopyala</button>
      </div>
      <div id="genResult" class="stat-val" style="margin-top:14px; font-family:monospace; word-break:break-all; padding:12px; border:1px solid var(--border); border-radius:8px; background:var(--input)">-</div>
      <div id="genMsg" class="msg"></div>
    </div>
    <div class="card">
      <strong>Son Üretilenler</strong>
      <ul id="historyList" class="list"></ul>
    </div>`;

  const script = `const historyItems = [];

function secureRandomInt(max) {
  const arr = new Uint32Array(1);
  crypto.getRandomValues(arr);
  return arr[0] % max;
}

function generatePassword() {
  const len = Number(document.getElementById("lenInput").value);
  let pool = "abcdefghijkmnopqrstuvwxyz";
  if (document.getElementById("chkUpper").checked) pool += "ABCDEFGHJKLMNPQRSTUVWXYZ";
  if (document.getElementById("chkNum").checked) pool += "23456789";
  if (document.getElementById("chkSym").checked) pool += "!@#$%^&*-_+=";
  let out = "";
  for (let i = 0; i < len; i++) {
    out += pool.charAt(secureRandomInt(pool.length));
  }
  showOutput(out, "Kriptografik parola üretildi (" + len + " karakter).");
}

function generateUuidV4() {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  const uuid = [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
  showOutput(uuid, "RFC 4122 uyumlu UUID v4 üretildi.");
}

function showOutput(val, note) {
  document.getElementById("genResult").textContent = val;
  const msg = document.getElementById("genMsg");
  msg.className = "msg ok";
  msg.textContent = note;
  historyItems.unshift(val);
  if (historyItems.length > 8) historyItems.pop();
  renderHistory();
}

function renderHistory() {
  const ul = document.getElementById("historyList");
  ul.replaceChildren();
  for (const val of historyItems) {
    const li = document.createElement("li");
    li.className = "item";
    const span = document.createElement("span");
    span.style.fontFamily = "monospace";
    span.textContent = val;
    li.appendChild(span);
    ul.appendChild(li);
  }
}

document.getElementById("lenInput").addEventListener("input", (e) => {
  document.getElementById("lenVal").textContent = e.target.value;
});
document.getElementById("genPwBtn").addEventListener("click", generatePassword);
document.getElementById("genUuidBtn").addEventListener("click", generateUuidV4);
document.getElementById("copyBtn").addEventListener("click", async () => {
  const val = document.getElementById("genResult").textContent;
  const msg = document.getElementById("genMsg");
  if (!val || val === "-") return;
  try {
    await navigator.clipboard.writeText(val);
    msg.className = "msg ok";
    msg.textContent = "Panoya kopyalandı.";
  } catch (err) {
    console.error(err);
    msg.className = "msg err";
    msg.textContent = "Pano izni sağlanamadı; metni elle seçip kopyalayabilirsiniz.";
  }
});
generatePassword();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildMarkdownStudioHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">XSS korumalı (innerHTML kullanmayan) canlı Markdown önizleyici.</p>
      <div class="grid">
        <div>
          <label class="meta" for="mdSource">Markdown Girdisi</label>
          <textarea id="mdSource" rows="12"># Proje Özeti

Bu araç Markdown metinlerini doğrudan güvenli DOM düğümleriyle işler.

## Özellikler
- Başlık ve liste desteği
- Alıntı blokları
- Kod satırı ve istatistikler

> Tüm çıktılar XSS riskine karşı textContent ile oluşturulur.</textarea>
        </div>
        <div>
          <label class="meta">Canlı Güvenli Önizleme</label>
          <div id="mdPreview" style="padding:12px; border:1px solid var(--border); border-radius:8px; min-height:240px; background:var(--input)"></div>
        </div>
      </div>
    </div>`;

  const script = `function renderMarkdownSafe() {
  const raw = document.getElementById("mdSource").value;
  const host = document.getElementById("mdPreview");
  host.replaceChildren();

  const lines = raw.split(/\\r?\\n/);
  let currentList = null;

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      currentList = null;
      continue;
    }
    if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      if (!currentList) {
        currentList = document.createElement("ul");
        currentList.style.paddingLeft = "20px";
        host.appendChild(currentList);
      }
      const li = document.createElement("li");
      li.textContent = trimmed.slice(2);
      currentList.appendChild(li);
      continue;
    }
    currentList = null;
    if (trimmed.startsWith("### ")) {
      const h3 = document.createElement("h3");
      h3.textContent = trimmed.slice(4);
      host.appendChild(h3);
    } else if (trimmed.startsWith("## ")) {
      const h2 = document.createElement("h2");
      h2.style.fontSize = "1.15rem";
      h2.style.margin = "10px 0 6px";
      h2.textContent = trimmed.slice(3);
      host.appendChild(h2);
    } else if (trimmed.startsWith("# ")) {
      const h1 = document.createElement("h1");
      h1.style.fontSize = "1.35rem";
      h1.textContent = trimmed.slice(2);
      host.appendChild(h1);
    } else if (trimmed.startsWith("> ")) {
      const bq = document.createElement("blockquote");
      bq.style.borderLeft = "3px solid var(--accent)";
      bq.style.paddingLeft = "10px";
      bq.style.color = "var(--muted)";
      bq.textContent = trimmed.slice(2);
      host.appendChild(bq);
    } else {
      const p = document.createElement("p");
      p.style.margin = "6px 0";
      p.textContent = trimmed;
      host.appendChild(p);
    }
  }
}

document.getElementById("mdSource").addEventListener("input", renderMarkdownSafe);
renderMarkdownSafe();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildColorStudioHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Hex/RGB dönüştürme ve WCAG 2.1 erişilebilirlik kontrast oranı hesaplayıcı.</p>
      <div class="grid" style="margin-bottom:14px">
        <div>
          <label class="meta" for="fgColor">Ön Plan (Metin Rengi)</label>
          <div class="row">
            <input id="fgColor" type="color" value="#0f172a" style="max-width:70px; padding:4px" />
            <input id="fgHex" type="text" value="#0f172a" />
          </div>
        </div>
        <div>
          <label class="meta" for="bgColor">Arka Plan Rengi</label>
          <div class="row">
            <input id="bgColor" type="color" value="#f5f6f8" style="max-width:70px; padding:4px" />
            <input id="bgHex" type="text" value="#f5f6f8" />
          </div>
        </div>
      </div>
      <div id="previewBox" style="padding:20px; border:1px solid var(--border); border-radius:10px; margin-bottom:14px">
        <div style="font-size:1.15rem; font-weight:700">Örnek Başlık ve Arayüz Metni</div>
        <div style="font-size:0.9rem; margin-top:4px">Bu metin seçtiğiniz renk çiftinin okunabilirliğini gösterir.</div>
      </div>
      <div class="stats">
        <div class="stat"><div class="stat-label">Kontrast Oranı</div><div id="ratioVal" class="stat-val">-</div></div>
        <div class="stat"><div class="stat-label">WCAG AA</div><div id="aaVal" class="stat-val">-</div></div>
        <div class="stat"><div class="stat-label">WCAG AAA</div><div id="aaaVal" class="stat-val">-</div></div>
      </div>
    </div>`;

  const script = `function hexToRgb(hex) {
  const clean = hex.trim().replace(/^#/, "");
  const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
  if (!/^[0-9a-fA-F]{6}$/.test(full)) return null;
  const num = parseInt(full, 16);
  return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
}

function luminance(rgb) {
  const srgb = [rgb.r, rgb.g, rgb.b].map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * srgb[0] + 0.7152 * srgb[1] + 0.0722 * srgb[2];
}

function updateContrast() {
  const fg = hexToRgb(document.getElementById("fgHex").value);
  const bg = hexToRgb(document.getElementById("bgHex").value);
  if (!fg || !bg) return;

  const box = document.getElementById("previewBox");
  box.style.color = document.getElementById("fgHex").value;
  box.style.background = document.getElementById("bgHex").value;

  const l1 = luminance(fg);
  const l2 = luminance(bg);
  const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);

  document.getElementById("ratioVal").textContent = ratio.toFixed(2) + ":1";
  document.getElementById("aaVal").textContent = ratio >= 4.5 ? "GEÇTİ" : "BAŞARISIZ";
  document.getElementById("aaaVal").textContent = ratio >= 7.0 ? "GEÇTİ" : "BAŞARISIZ";
}

document.getElementById("fgColor").addEventListener("input", (e) => {
  document.getElementById("fgHex").value = e.target.value;
  updateContrast();
});
document.getElementById("bgColor").addEventListener("input", (e) => {
  document.getElementById("bgHex").value = e.target.value;
  updateContrast();
});
document.getElementById("fgHex").addEventListener("input", updateContrast);
document.getElementById("bgHex").addEventListener("input", updateContrast);
updateContrast();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildChartStudioHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Etiket ve sayısal değerlerden dinamik SVG çubuk grafik ve özet istatistik üretin.</p>
      <div class="row" style="margin-bottom:10px">
        <input id="labelInput" type="text" placeholder="Etiket (ör. Mayıs)" />
        <input id="valueInput" type="number" step="any" placeholder="Değer" />
        <button id="addPointBtn" type="button">Veri Ekle</button>
      </div>
      <div class="stats">
        <div class="stat"><div class="stat-label">Toplam</div><div id="sumVal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Ortalama</div><div id="avgVal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">En Yüksek</div><div id="maxVal" class="stat-val">0</div></div>
      </div>
    </div>
    <div class="card">
      <svg id="barChart" width="100%" height="220" viewBox="0 0 640 220" role="img" aria-label="Veri grafiği"></svg>
    </div>`;

  const script = `const series = [
  { label: "Ocak", value: 42 },
  { label: "Şubat", value: 68 },
  { label: "Mart", value: 54 },
  { label: "Nisan", value: 89 }
];

function renderChart() {
  const svg = document.getElementById("barChart");
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const vals = series.map((s) => s.value);
  const sum = vals.reduce((a, b) => a + b, 0);
  const max = vals.length ? Math.max(...vals, 1) : 1;
  document.getElementById("sumVal").textContent = sum.toFixed(1).replace(/\\.0$/, "");
  document.getElementById("avgVal").textContent = vals.length ? (sum / vals.length).toFixed(1) : "0";
  document.getElementById("maxVal").textContent = vals.length ? String(Math.max(...vals)) : "0";

  const ns = "http://www.w3.org/2000/svg";
  const width = 640;
  const chartH = 165;
  const count = Math.max(series.length, 1);
  const slot = (width - 40) / count;
  const barW = Math.min(54, Math.max(18, slot * 0.6));

  series.forEach((item, idx) => {
    const h = Math.max(4, Math.round((Math.max(0, item.value) / max) * chartH));
    const x = 20 + idx * slot + (slot - barW) / 2;
    const y = 180 - h;

    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", String(x));
    rect.setAttribute("y", String(y));
    rect.setAttribute("width", String(barW));
    rect.setAttribute("height", String(h));
    rect.setAttribute("rx", "4");
    rect.setAttribute("fill", "#2563eb");
    svg.appendChild(rect);

    const valTxt = document.createElementNS(ns, "text");
    valTxt.setAttribute("x", String(x + barW / 2));
    valTxt.setAttribute("y", String(Math.max(14, y - 6)));
    valTxt.setAttribute("text-anchor", "middle");
    valTxt.setAttribute("font-size", "11");
    valTxt.setAttribute("fill", "currentColor");
    valTxt.textContent = String(item.value);
    svg.appendChild(valTxt);

    const lblTxt = document.createElementNS(ns, "text");
    lblTxt.setAttribute("x", String(x + barW / 2));
    lblTxt.setAttribute("y", "204");
    lblTxt.setAttribute("text-anchor", "middle");
    lblTxt.setAttribute("font-size", "11");
    lblTxt.setAttribute("fill", "currentColor");
    lblTxt.textContent = item.label.slice(0, 10);
    svg.appendChild(lblTxt);
  });
}

document.getElementById("addPointBtn").addEventListener("click", () => {
  const lbl = document.getElementById("labelInput").value.trim();
  const num = Number(document.getElementById("valueInput").value);
  if (!lbl || !Number.isFinite(num)) return;
  series.push({ label: lbl, value: num });
  document.getElementById("labelInput").value = "";
  document.getElementById("valueInput").value = "";
  renderChart();
});
renderChart();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildGameAppHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">İki kişilik veya bilgisayara karşı oynanabilen interaktif XOX (Tic-Tac-Toe) oyunu.</p>
      <div class="row" style="justify-content:space-between; align-items:center; margin-bottom:14px">
        <select id="modeSelect" style="max-width:220px">
          <option value="cpu">Bilgisayara Karşı (X vs O)</option>
          <option value="pvp">İki Oyuncu</option>
        </select>
        <button id="resetGameBtn" type="button" class="secondary">Yeni Oyun</button>
      </div>
      <div id="boardGrid" style="display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; max-width:300px; margin:0 auto"></div>
      <div id="gameStatus" class="msg ok" style="text-align:center; margin-top:14px">Sıra: X</div>
      <div class="stats" style="margin-top:14px">
        <div class="stat"><div class="stat-label">X Skoru</div><div id="scoreX" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Berabere</div><div id="scoreD" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">O Skoru</div><div id="scoreO" class="stat-val">0</div></div>
      </div>
    </div>`;

  const script = `const WIN_LINES = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6]
];
let board = Array(9).fill("");
let turn = "X";
let over = false;
const scores = { X: 0, O: 0, D: 0 };

function checkWinner(state) {
  for (const [a, b, c] of WIN_LINES) {
    if (state[a] && state[a] === state[b] && state[a] === state[c]) return state[a];
  }
  return state.every(Boolean) ? "D" : null;
}

function cpuMove() {
  if (over) return;
  const open = [];
  for (let i = 0; i < board.length; i++) {
    if (!board[i]) open.push(i);
  }
  if (open.length === 0) return;
  let chosen = open[0];
  for (const idx of open) {
    const copy = board.slice();
    copy[idx] = "O";
    if (checkWinner(copy) === "O") { chosen = idx; break; }
  }
  if (chosen === open[0]) {
    for (const idx of open) {
      const copy = board.slice();
      copy[idx] = "X";
      if (checkWinner(copy) === "X") { chosen = idx; break; }
    }
  }
  if (chosen === open[0] && board[4] === "") chosen = 4;
  makeMove(chosen);
}

function makeMove(idx) {
  if (over || board[idx]) return;
  board[idx] = turn;
  const res = checkWinner(board);
  const statusEl = document.getElementById("gameStatus");
  if (res) {
    over = true;
    scores[res] += 1;
    document.getElementById("scoreX").textContent = String(scores.X);
    document.getElementById("scoreO").textContent = String(scores.O);
    document.getElementById("scoreD").textContent = String(scores.D);
    statusEl.className = "msg ok";
    statusEl.textContent = res === "D" ? "Oyun berabere bitti!" : "Kazanan: " + res + "!";
    renderBoard();
    return;
  }
  turn = turn === "X" ? "O" : "X";
  statusEl.textContent = "Sıra: " + turn;
  renderBoard();
  if (!over && turn === "O" && document.getElementById("modeSelect").value === "cpu") {
    cpuMove();
  }
}

function renderBoard() {
  const grid = document.getElementById("boardGrid");
  grid.replaceChildren();
  board.forEach((cell, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = cell ? "" : "secondary";
    btn.style.height = "84px";
    btn.style.fontSize = "1.5rem";
    btn.style.fontWeight = "700";
    btn.textContent = cell || "·";
    btn.addEventListener("click", () => makeMove(idx));
    grid.appendChild(btn);
  });
}

function resetGame() {
  board = Array(9).fill("");
  turn = "X";
  over = false;
  document.getElementById("gameStatus").textContent = "Sıra: X";
  renderBoard();
}

document.getElementById("resetGameBtn").addEventListener("click", resetGame);
document.getElementById("modeSelect").addEventListener("change", resetGame);
renderBoard();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildUniversalInteractiveHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const promptClean = (opts.rawPrompt || opts.title || 'Özel Araç').trim();
  const baseFields = opts.entities.length >= 2
    ? opts.entities.slice(0, 4)
    : ['Senaryo / Kalem', 'Ana Değer', 'Katsayı / Oran', 'Hedef Sınır'];

  const inputSpecs = baseFields.map((label, idx) => {
    const lower = label.toLocaleLowerCase('tr-TR');
    const isTextLike = /ad|isim|başlık|baslik|açıklama|aciklama|not|kategori|senaryo|konu|kalem|durum|tip/i.test(lower);
    const isNum = !isTextLike || idx === 1 || idx === 2;
    const defaultVal = !isNum
      ? 'Örnek Senaryo'
      : idx === 0
      ? '100'
      : idx === 1
      ? '120'
      : idx === 2
      ? '1.25'
      : '100';
    return { label, isNum, defaultVal, idx };
  });

  const inputRows = inputSpecs
    .map(
      (spec) => `        <div>
          <label class="meta" for="param_${spec.idx}">${escapeHtml(spec.label)}</label>
          <input id="param_${spec.idx}" type="${spec.isNum ? 'number' : 'text'}" step="any" value="${escapeHtml(spec.defaultVal)}" data-label="${escapeHtml(spec.label)}" data-kind="${spec.isNum ? 'number' : 'text'}" />
        </div>`
    )
    .join('\n');

  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">İsteğiniz için üretilen tam etkileşimli çalışma alanı: ${escapeHtml(promptClean.slice(0, 150))}</p>
      <div class="grid" style="margin-bottom:12px">
${inputRows}
      </div>
      <div class="row">
        <button id="runCalcBtn" type="button">Hesapla &amp; Kaydet</button>
        <button id="sampleBtn" type="button" class="secondary">Örnek Senaryo Ekle</button>
        <button id="exportCsvBtn" type="button" class="secondary">CSV İndir</button>
        <button id="exportJsonBtn" type="button" class="secondary">JSON İndir</button>
        <button id="clearAllBtn" type="button" class="secondary">Temizle</button>
      </div>
      <div id="studioMsg" class="msg"></div>
      <div class="stats" style="margin-top:12px">
        <div class="stat"><div class="stat-label">Son Sonuç</div><div id="resScore" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Ortalama</div><div id="resAvg" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Durum</div><div id="resStatus" class="stat-val" style="font-size:1rem">Hazır</div></div>
        <div class="stat"><div class="stat-label">Kayıt Sayısı</div><div id="resCount" class="stat-val">0</div></div>
      </div>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:center; margin-bottom:10px">
        <strong>Senaryo Karşılaştırma Grafiği</strong>
        <input id="searchLogs" type="text" placeholder="Kayıtlarda ara..." style="max-width:220px" />
      </div>
      <svg id="chartSvg" viewBox="0 0 640 160" width="100%" height="160" role="img" aria-label="Senaryo karşılaştırma grafiği" style="display:block; background:rgba(148,163,184,0.08); border-radius:10px; margin-bottom:12px"></svg>
      <strong>Çalıştırma &amp; Kayıt Geçmişi</strong>
      <ul id="runHistory" class="list"></ul>
    </div>`;

  const storageKey = 'ajan_universal_studio_v1';
  const script = `const FIELD_COUNT = ${inputSpecs.length};
const STORAGE_KEY = "${storageKey}";
let runLogs = [];

function loadSaved() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) runLogs = parsed.slice(0, 40);
    }
  } catch {
    runLogs = [];
  }
}

function persistLogs() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(runLogs.slice(0, 40)));
  } catch (err) {
    const msgEl = document.getElementById("studioMsg");
    if (msgEl && !msgEl.textContent) {
      msgEl.textContent = "Tarayıcı depolaması kullanılamadı: " + (err && err.message ? err.message : "geçici oturum modu");
    }
  }
}

function evaluateScenario(saveToHistory) {
  const inputs = [];
  const nums = [];
  let titleText = "";
  for (let i = 0; i < FIELD_COUNT; i++) {
    const el = document.getElementById("param_" + i);
    const label = el.getAttribute("data-label") || ("Alan " + (i + 1));
    const kind = el.getAttribute("data-kind") || "text";
    const val = el.value.trim();
    if (kind === "number") {
      const n = Number(val);
      const safe = Number.isFinite(n) ? n : 0;
      nums.push(safe);
      inputs.push({ label, value: safe });
    } else {
      if (!titleText && val) titleText = val;
      inputs.push({ label, value: val || "-" });
    }
  }

  const primary = nums.length > 0 ? nums[0] : 0;
  const factor = nums.length > 1 ? nums[1] : 1;
  const target = nums.length > 2 ? nums[2] : 50;
  const computed = Number((primary * (factor === 0 ? 1 : factor)).toFixed(2));
  const passed = computed >= target;

  document.getElementById("resScore").textContent = String(computed);
  document.getElementById("resStatus").textContent = passed ? "Hedef Üstü" : "Hedef Altı";
  const msg = document.getElementById("studioMsg");
  msg.className = passed ? "msg ok" : "msg err";
  msg.textContent = (titleText ? titleText + ": " : "") + "Hesaplanan değer (" + computed + ") hedef sınıra (" + target + ") göre değerlendirildi.";

  if (saveToHistory) {
    runLogs.unshift({
      id: Date.now() + "-" + Math.floor(Math.random() * 1000),
      label: titleText || ("Senaryo #" + (runLogs.length + 1)),
      computed,
      target,
      passed,
      summary: inputs.map((x) => x.label + ": " + x.value).join(" · "),
      at: new Date().toLocaleTimeString("tr-TR")
    });
    persistLogs();
    renderLogs();
  }
}

function renderChart(visibleLogs) {
  const svg = document.getElementById("chartSvg");
  svg.replaceChildren();
  const sample = visibleLogs.slice(0, 8).reverse();
  if (sample.length === 0) return;
  const maxVal = Math.max(1, ...sample.map((x) => Math.abs(x.computed)));
  const ns = "http://www.w3.org/2000/svg";
  const colW = 600 / sample.length;

  sample.forEach((item, i) => {
    const h = Math.max(10, Math.round((Math.abs(item.computed) / maxVal) * 105));
    const x = Math.round(24 + i * colW);
    const y = 130 - h;
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", String(x));
    rect.setAttribute("y", String(y));
    rect.setAttribute("width", String(Math.max(18, Math.round(colW * 0.56))));
    rect.setAttribute("height", String(h));
    rect.setAttribute("rx", "5");
    rect.setAttribute("fill", item.passed ? "#16a34a" : "#2563eb");

    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", String(x));
    txt.setAttribute("y", "148");
    txt.setAttribute("font-size", "10");
    txt.setAttribute("fill", "#64748b");
    txt.textContent = String(item.computed);

    svg.appendChild(rect);
    svg.appendChild(txt);
  });
}

function renderLogs() {
  const query = (document.getElementById("searchLogs").value || "").trim().toLowerCase();
  const filtered = query
    ? runLogs.filter((l) => (l.label + " " + l.summary).toLowerCase().includes(query))
    : runLogs;

  document.getElementById("resCount").textContent = String(runLogs.length);
  const avg = runLogs.length > 0
    ? Number((runLogs.reduce((s, x) => s + x.computed, 0) / runLogs.length).toFixed(2))
    : 0;
  document.getElementById("resAvg").textContent = String(avg);

  renderChart(filtered);

  const ul = document.getElementById("runHistory");
  ul.replaceChildren();
  if (filtered.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = query ? "Aramayla eşleşen kayıt bulunamadı." : "Henüz kaydedilmiş senaryo yok.";
    ul.appendChild(empty);
    return;
  }

  for (const log of filtered) {
    const li = document.createElement("li");
    li.className = "item";
    const left = document.createElement("div");
    const t = document.createElement("div");
    t.textContent = log.label + " — Sonuç: " + log.computed + " (" + (log.passed ? "Uygun" : "Hedef Altı") + ")";
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = log.summary + " · " + log.at;
    left.appendChild(t);
    left.appendChild(m);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "secondary";
    del.textContent = "Sil";
    del.addEventListener("click", () => {
      runLogs = runLogs.filter((x) => x.id !== log.id);
      persistLogs();
      renderLogs();
    });

    li.appendChild(left);
    li.appendChild(del);
    ul.appendChild(li);
  }
}

document.getElementById("runCalcBtn").addEventListener("click", () => evaluateScenario(true));
document.getElementById("searchLogs").addEventListener("input", renderLogs);
document.getElementById("clearAllBtn").addEventListener("click", () => {
  runLogs = [];
  persistLogs();
  renderLogs();
});
document.getElementById("sampleBtn").addEventListener("click", () => {
  for (let i = 0; i < FIELD_COUNT; i++) {
    const el = document.getElementById("param_" + i);
    if (el.getAttribute("data-kind") === "number") {
      el.value = i === 0 ? "145" : i === 1 ? "160" : i === 2 ? "1.35" : "120";
    } else {
      el.value = "Senaryo #" + (runLogs.length + 1);
    }
  }
  evaluateScenario(true);
});
document.getElementById("exportCsvBtn").addEventListener("click", () => {
  const rows = [["Baslik", "Sonuc", "Hedef", "Durum", "Saat"]];
  for (const l of runLogs) {
    rows.push([l.label, String(l.computed), String(l.target), l.passed ? "Uygun" : "Hedef Alti", l.at]);
  }
  const csv = rows.map((r) => r.map((c) => '"' + String(c).replace(/"/g, '""') + '"').join(",")).join("\\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "calisma_sonuclari.csv";
  a.click();
});
document.getElementById("exportJsonBtn").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(runLogs, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "calisma_sonuclari.json";
  a.click();
});

loadSaved();
if (runLogs.length === 0) {
  evaluateScenario(true);
} else {
  renderLogs();
}`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildStorefrontAppHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const vat = opts.vatRate ?? 20;
  const disc = opts.discountRate ?? 10;
  const promptLower = (opts.rawPrompt || opts.title).toLocaleLowerCase('tr-TR');
  const isCoffee = /kahve|kafe|coffee|espresso|latte|pastane|fırın/i.test(promptLower);
  const isBook = /kitap|yayın|dergi|kırtasiye/i.test(promptLower);
  const isTech = /teknoloji|elektronik|kulaklık|klavye|laptop|yazılım/i.test(promptLower);

  const seedProducts = isCoffee
    ? [
        { id: 1, name: 'Etiyopya Yirgacheffe (250g)', category: 'Çekirdek', price: 340, badge: 'Taze Kavrum', hue: '#b45309' },
        { id: 2, name: 'V60 Seramik Demleme Seti', category: 'Ekipman', price: 680, badge: 'Popüler', hue: '#1d4ed8' },
        { id: 3, name: 'Soğuk Demleme Karafı', category: 'Ekipman', price: 520, badge: 'Yeni', hue: '#0f766e' },
        { id: 4, name: 'Brezilya Santos Espresso', category: 'Çekirdek', price: 295, badge: 'Dengeli', hue: '#7c2d12' },
        { id: 5, name: 'Kağıt Filtre (100 Adet)', category: 'Aksesuar', price: 120, badge: 'Stokta', hue: '#475569' },
        { id: 6, name: 'Hassas Barista Tartısı', category: 'Ekipman', price: 890, badge: 'Pro', hue: '#1e293b' },
      ]
    : isBook
    ? [
        { id: 1, name: 'Temiz Yazılım Mimarisi', category: 'Mühendislik', price: 280, badge: 'Baskı 4', hue: '#1d4ed8' },
        { id: 2, name: 'Algoritma Tasarım Rehberi', category: 'Mühendislik', price: 350, badge: 'Önerilen', hue: '#0f766e' },
        { id: 3, name: 'Tipografi ve Görsel Düzen', category: 'Tasarım', price: 240, badge: 'Yeni', hue: '#7c2d12' },
        { id: 4, name: 'Dağıtık Sistemler Pratiği', category: 'Mühendislik', price: 390, badge: 'Pro', hue: '#334155' },
        { id: 5, name: 'Etkileşim Tasarımı Notları', category: 'Tasarım', price: 210, badge: 'Popüler', hue: '#b45309' },
        { id: 6, name: 'Kareli Eskiz Defteri (A5)', category: 'Kırtasiye', price: 135, badge: 'Stokta', hue: '#475569' },
      ]
    : isTech
    ? [
        { id: 1, name: 'Mekanik Kablosuz Klavye', category: 'Donanım', price: 2450, badge: 'Popüler', hue: '#1e293b' },
        { id: 2, name: 'USB-C Çoklu Dönüştürücü', category: 'Aksesuar', price: 790, badge: 'Stokta', hue: '#1d4ed8' },
        { id: 3, name: 'Aktif Gürültü Engelleyici Kulaklık', category: 'Ses', price: 3600, badge: 'Yeni', hue: '#0f766e' },
        { id: 4, name: 'Ergonomik Dikey Fare', category: 'Donanım', price: 1290, badge: 'Önerilen', hue: '#334155' },
        { id: 5, name: 'Alüminyum Laptop Standı', category: 'Aksesuar', price: 640, badge: 'Sağlam', hue: '#475569' },
        { id: 6, name: 'Masaüstü LED Işık Barı', category: 'Aydınlatma', price: 980, badge: 'Yeni', hue: '#b45309' },
      ]
    : [
        { id: 1, name: 'Standart Başlangıç Paketi', category: 'Klasik', price: 420, badge: 'Popüler', hue: '#1d4ed8' },
        { id: 2, name: 'Gelişmiş Atölye Seti', category: 'Özel', price: 850, badge: 'Önerilen', hue: '#0f766e' },
        { id: 3, name: 'Kompakt Günlük Seri', category: 'Klasik', price: 290, badge: 'Stokta', hue: '#475569' },
        { id: 4, name: 'Profesyonel Koleksiyon', category: 'Özel', price: 1240, badge: 'Yeni', hue: '#1e293b' },
        { id: 5, name: 'Bakım ve Tamamlayıcı Kiti', category: 'Aksesuar', price: 185, badge: 'Ekonomik', hue: '#b45309' },
        { id: 6, name: 'Sınırlı Üretim Tasarım', category: 'Özel', price: 960, badge: 'Sınırlı', hue: '#7c2d12' },
      ];

  const categories = Array.from(new Set(seedProducts.map((p) => p.category)));
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:flex-start">
        <div>
          <h1>${escapeHtml(opts.title)}</h1>
          <p class="sub">Kategorilere göre filtreleyin, ürünleri inceleyin ve canlı sepetinizde KDV (%${vat}) + indirim hesaplayın.</p>
        </div>
        <div class="row">
          <input id="shopSearch" type="text" placeholder="Ürün ara..." style="width:190px" />
          <select id="catSelect" style="width:140px">
            <option value="all">Tüm Kategoriler</option>
            ${categories.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('')}
          </select>
        </div>
      </div>
      <div id="productGrid" class="grid" style="grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); margin-top:12px"></div>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:10px">
        <strong>Sepet ve Ödeme Özeti</strong>
        <button id="clearCartBtn" type="button" class="ghost">Sepeti Boşalt</button>
      </div>
      <ul id="cartList" class="list"></ul>
      <div class="row" style="margin-top:12px; justify-content:space-between; align-items:center">
        <input id="couponInput" type="text" placeholder="İndirim kodu: INDIRIM${disc}" style="max-width:240px" />
        <button id="checkoutBtn" type="button">Siparişi Tamamla</button>
      </div>
      <div class="stats" style="margin-top:14px">
        <div class="stat"><div class="stat-label">Ara Toplam</div><div id="subVal" class="stat-val">0 TL</div></div>
        <div class="stat"><div class="stat-label">İndirim</div><div id="discVal" class="stat-val">0 TL</div></div>
        <div class="stat"><div class="stat-label">KDV (%${vat})</div><div id="vatVal" class="stat-val">0 TL</div></div>
        <div class="stat"><div class="stat-label">Genel Toplam</div><div id="totalVal" class="stat-val">0 TL</div></div>
      </div>
      <div id="shopMsg" class="msg"></div>
    </div>`;

  const script = `const PRODUCTS = ${JSON.stringify(seedProducts)};
const PRODUCT_BY_ID = new Map(PRODUCTS.map((p) => [p.id, p]));
const VAT_RATE = ${vat};
const DISC_RATE = ${disc};
const cart = new Map();

function formatMoney(n) {
  return n.toFixed(2) + " TL";
}

function addToCart(id) {
  const prev = cart.get(id) || 0;
  cart.set(id, prev + 1);
  renderCart();
}

function changeQty(id, delta) {
  const next = (cart.get(id) || 0) + delta;
  if (next <= 0) cart.delete(id);
  else cart.set(id, next);
  renderCart();
}

function renderCatalog() {
  const q = (document.getElementById("shopSearch").value || "").trim().toLowerCase();
  const cat = document.getElementById("catSelect").value;
  const grid = document.getElementById("productGrid");
  grid.replaceChildren();

  const filtered = PRODUCTS.filter((p) => {
    const okCat = cat === "all" || p.category === cat;
    const okQ = !q || p.name.toLowerCase().includes(q) || p.category.toLowerCase().includes(q);
    return okCat && okQ;
  });

  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "Filtreye uygun ürün bulunamadı.";
    grid.appendChild(empty);
    return;
  }

  for (const p of filtered) {
    const card = document.createElement("div");
    card.style.border = "1px solid var(--border)";
    card.style.borderRadius = "12px";
    card.style.padding = "12px";
    card.style.display = "flex";
    card.style.flexDirection = "column";
    card.style.justifyContent = "space-between";
    card.style.gap = "8px";

    const banner = document.createElement("div");
    banner.style.height = "72px";
    banner.style.borderRadius = "8px";
    banner.style.background = p.hue;
    banner.style.color = "#ffffff";
    banner.style.padding = "10px";
    banner.style.display = "flex";
    banner.style.flexDirection = "column";
    banner.style.justifyContent = "space-between";

    const metaTop = document.createElement("div");
    metaTop.style.fontSize = "11px";
    metaTop.style.opacity = "0.9";
    metaTop.textContent = p.category + " · " + p.badge;

    const priceTop = document.createElement("div");
    priceTop.style.fontWeight = "700";
    priceTop.style.fontSize = "16px";
    priceTop.textContent = p.price + " TL";

    banner.appendChild(metaTop);
    banner.appendChild(priceTop);

    const title = document.createElement("div");
    title.style.fontWeight = "600";
    title.style.fontSize = "14px";
    title.textContent = p.name;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Sepete Ekle";
    btn.addEventListener("click", () => addToCart(p.id));

    card.appendChild(banner);
    card.appendChild(title);
    card.appendChild(btn);
    grid.appendChild(card);
  }
}

function renderCart() {
  const ul = document.getElementById("cartList");
  ul.replaceChildren();
  let sub = 0;

  if (cart.size === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Sepetiniz boş. Yukarıdan ürün ekleyebilirsiniz.";
    ul.appendChild(empty);
  } else {
    for (const [id, qty] of cart.entries()) {
      const prod = PRODUCT_BY_ID.get(id);
      if (!prod) continue;
      const lineTotal = prod.price * qty;
      sub += lineTotal;

      const li = document.createElement("li");
      li.className = "item";

      const info = document.createElement("div");
      const nameEl = document.createElement("div");
      nameEl.textContent = prod.name;
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = qty + " adet × " + prod.price + " TL = " + lineTotal + " TL";
      info.appendChild(nameEl);
      info.appendChild(meta);

      const controls = document.createElement("div");
      controls.className = "row";
      const minus = document.createElement("button");
      minus.type = "button";
      minus.className = "ghost";
      minus.textContent = "-";
      minus.addEventListener("click", () => changeQty(id, -1));

      const plus = document.createElement("button");
      plus.type = "button";
      plus.className = "ghost";
      plus.textContent = "+";
      plus.addEventListener("click", () => changeQty(id, 1));

      controls.appendChild(minus);
      controls.appendChild(plus);
      li.appendChild(info);
      li.appendChild(controls);
      ul.appendChild(li);
    }
  }

  const coupon = (document.getElementById("couponInput").value || "").trim().toUpperCase();
  const discAmt = coupon.startsWith("INDIRIM") ? sub * (DISC_RATE / 100) : 0;
  const taxable = Math.max(0, sub - discAmt);
  const vatAmt = taxable * (VAT_RATE / 100);
  const grand = taxable + vatAmt;

  document.getElementById("subVal").textContent = formatMoney(sub);
  document.getElementById("discVal").textContent = formatMoney(discAmt);
  document.getElementById("vatVal").textContent = formatMoney(vatAmt);
  document.getElementById("totalVal").textContent = formatMoney(grand);
}

document.getElementById("shopSearch").addEventListener("input", renderCatalog);
document.getElementById("catSelect").addEventListener("change", renderCatalog);
document.getElementById("couponInput").addEventListener("input", renderCart);
document.getElementById("clearCartBtn").addEventListener("click", () => {
  cart.clear();
  document.getElementById("shopMsg").textContent = "";
  renderCart();
});
document.getElementById("checkoutBtn").addEventListener("click", () => {
  const msg = document.getElementById("shopMsg");
  if (cart.size === 0) {
    msg.className = "msg err";
    msg.textContent = "Sipariş oluşturmak için sepete en az bir ürün ekleyin.";
    return;
  }
  const totalTxt = document.getElementById("totalVal").textContent;
  msg.className = "msg ok";
  msg.textContent = "Sipariş simülasyonu onaylandı. Toplam tutar: " + totalTxt;
  cart.clear();
  renderCart();
});

renderCatalog();
renderCart();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildLandingAppHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const promptNote = (opts.rawPrompt || opts.title).trim().slice(0, 140);
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:14px; border-bottom:1px solid var(--border); padding-bottom:10px">
        <strong>${escapeHtml(opts.title)}</strong>
        <div class="row">
          <button id="themeBtn" type="button" class="ghost">Tema Değiştir</button>
          <a href="#contactSection" style="color:var(--accent); font-size:13px; font-weight:600; text-decoration:none">İletişim &amp; Talep</a>
        </div>
      </div>
      <div style="padding:12px 0">
        <div class="meta" style="margin-bottom:6px">Özel Web Tanıtım Arayüzü · Tek Dosya Çalışır</div>
        <h1 style="font-size:28px; line-height:1.2; margin-bottom:10px">${escapeHtml(opts.title)}</h1>
        <p class="sub" style="font-size:14px; max-width:58ch">${escapeHtml(promptNote)}</p>
        <div class="row">
          <button id="heroCtaBtn" type="button">Hemen İncele</button>
          <button id="estimateToggleBtn" type="button" class="ghost">Teklif Hesapla</button>
        </div>
      </div>
    </div>
    <div class="card">
      <strong>Öne Çıkan Özellikler</strong>
      <div class="grid" style="margin-top:12px">
        <div class="stat">
          <div style="font-weight:700; margin-bottom:4px">01. Hızlı Mimari</div>
          <div class="meta">Harici bağımlılık gerektirmeyen temiz HTML5 + CSS + JS yapısı.</div>
        </div>
        <div class="stat">
          <div style="font-weight:700; margin-bottom:4px">02. Duyarlı Düzen</div>
          <div class="meta">Masaüstü, tablet ve mobil ekranlara otomatik uyum sağlar.</div>
        </div>
        <div class="stat">
          <div style="font-weight:700; margin-bottom:4px">03. Etkileşimli Akış</div>
          <div class="meta">Anlık teklif hesaplama ve doğrulamalı talep formu içerir.</div>
        </div>
      </div>
    </div>
    <div id="quoteCard" class="card">
      <strong>Anlık Kapsam &amp; Bütçe Hesaplayıcı</strong>
      <div class="grid" style="margin-top:10px">
        <div>
          <label class="meta" for="tierSelect">Paket Seçimi</label>
          <select id="tierSelect">
            <option value="1200">Başlangıç Paketi (1.200 TL)</option>
            <option value="2800">Profesyonel Paket (2.800 TL)</option>
            <option value="5400">Kurumsal Paket (5.400 TL)</option>
          </select>
        </div>
        <div>
          <label class="meta" for="seatRange">Kullanıcı / Adet (<span id="seatVal">3</span>)</label>
          <input id="seatRange" type="range" min="1" max="20" value="3" />
        </div>
      </div>
      <div class="stat" style="margin-top:12px">
        <div class="stat-label">Tahmini Toplam Tutar</div>
        <div id="quoteTotal" class="stat-val">1.800 TL</div>
      </div>
    </div>
    <div id="contactSection" class="card">
      <strong>İletişim &amp; Başvuru Formu</strong>
      <form id="leadForm" class="grid" style="margin-top:10px">
        <input id="leadName" type="text" placeholder="Adınız Soyadınız" required />
        <input id="leadEmail" type="email" placeholder="ornek@eposta.com" required />
        <input id="leadNote" type="text" placeholder="Kısa mesajınız" />
        <button type="submit">Talep Gönder</button>
      </form>
      <div id="leadMsg" class="msg"></div>
      <ul id="leadList" class="list"></ul>
    </div>`;

  const script = `const leads = [];
let darkMode = ${opts.darkTheme ? 'true' : 'false'};

function updateQuote() {
  const base = Number(document.getElementById("tierSelect").value) || 1200;
  const seats = Number(document.getElementById("seatRange").value) || 1;
  document.getElementById("seatVal").textContent = String(seats);
  const total = base + (seats - 1) * 300;
  document.getElementById("quoteTotal").textContent = total.toLocaleString("tr-TR") + " TL";
}

function renderLeads() {
  const ul = document.getElementById("leadList");
  ul.replaceChildren();
  for (const item of leads) {
    const li = document.createElement("li");
    li.className = "item";
    const info = document.createElement("div");
    const t = document.createElement("div");
    t.textContent = item.name + " (" + item.email + ")";
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = item.note + " · " + item.at;
    info.appendChild(t);
    info.appendChild(m);
    li.appendChild(info);
    ul.appendChild(li);
  }
}

document.getElementById("themeBtn").addEventListener("click", () => {
  darkMode = !darkMode;
  document.body.setAttribute("data-theme", darkMode ? "dark" : "light");
  if (darkMode) {
    document.documentElement.style.setProperty("--bg", "#0f172a");
    document.documentElement.style.setProperty("--card", "#1e293b");
    document.documentElement.style.setProperty("--border", "#334155");
    document.documentElement.style.setProperty("--text", "#f8fafc");
    document.documentElement.style.setProperty("--input", "#0b1220");
  } else {
    document.documentElement.style.setProperty("--bg", "#f5f6f8");
    document.documentElement.style.setProperty("--card", "#ffffff");
    document.documentElement.style.setProperty("--border", "#e2e5ea");
    document.documentElement.style.setProperty("--text", "#111827");
    document.documentElement.style.setProperty("--input", "#ffffff");
  }
});

document.getElementById("heroCtaBtn").addEventListener("click", () => {
  document.getElementById("contactSection").scrollIntoView({ behavior: "smooth" });
});
document.getElementById("estimateToggleBtn").addEventListener("click", () => {
  document.getElementById("quoteCard").scrollIntoView({ behavior: "smooth" });
});
document.getElementById("tierSelect").addEventListener("change", updateQuote);
document.getElementById("seatRange").addEventListener("input", updateQuote);

document.getElementById("leadForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = document.getElementById("leadName").value.trim();
  const email = document.getElementById("leadEmail").value.trim();
  const note = document.getElementById("leadNote").value.trim() || "Bilgi talebi";
  const msg = document.getElementById("leadMsg");
  if (name.length < 2 || !email.includes("@")) {
    msg.className = "msg err";
    msg.textContent = "Lütfen geçerli ad ve e-posta girin.";
    return;
  }
  leads.unshift({ name, email, note, at: new Date().toLocaleTimeString("tr-TR") });
  e.target.reset();
  msg.className = "msg ok";
  msg.textContent = "Talebiniz alındı ve oturum listesine kaydedildi.";
  renderLeads();
});

updateQuote();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildCanvasDrawAppHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Fırça rengi, kalınlığı ve aracı seçip tuval üzerinde çizin; görseli PNG olarak indirin.</p>
      <div class="row" style="margin-bottom:12px">
        <select id="toolSelect" style="max-width:140px">
          <option value="pen">Serbest Fırça</option>
          <option value="eraser">Silgi</option>
          <option value="rect">Dikdörtgen</option>
          <option value="circle">Daire</option>
        </select>
        <input id="colorPicker" type="color" value="#1d4ed8" style="width:52px; padding:2px; height:38px" />
        <label class="meta">Kalınlık: <span id="sizeLabel">4</span>px</label>
        <input id="sizeRange" type="range" min="1" max="28" value="4" style="max-width:140px" />
        <button id="undoBtn" type="button" class="ghost">Geri Al</button>
        <button id="clearCanvasBtn" type="button" class="ghost">Temizle</button>
        <button id="savePngBtn" type="button">PNG İndir</button>
      </div>
      <canvas id="drawCanvas" width="720" height="400" style="width:100%; height:auto; border:1px solid var(--border); border-radius:10px; background:#ffffff; cursor:crosshair; touch-action:none; display:block"></canvas>
      <div id="canvasMsg" class="msg">Tuval hazır. Çizmeye başlamak için basılı tutup sürükleyin.</div>
    </div>`;

  const script = `const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
let drawing = false;
let startX = 0;
let startY = 0;
let snapshot = null;
const historyStack = [];

function initCanvasBg() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  pushHistory();
}

function pushHistory() {
  if (historyStack.length >= 20) historyStack.shift();
  historyStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
}

function getPos(ev) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (ev.clientX - rect.left) * scaleX,
    y: (ev.clientY - rect.top) * scaleY
  };
}

canvas.addEventListener("pointerdown", (ev) => {
  const pos = getPos(ev);
  drawing = true;
  startX = pos.x;
  startY = pos.y;
  snapshot = ctx.getImageData(0, 0, canvas.width, canvas.height);
  ctx.beginPath();
  ctx.moveTo(pos.x, pos.y);
});

canvas.addEventListener("pointermove", (ev) => {
  if (!drawing) return;
  const pos = getPos(ev);
  const tool = document.getElementById("toolSelect").value;
  const size = Number(document.getElementById("sizeRange").value) || 4;
  const color = document.getElementById("colorPicker").value;

  ctx.lineWidth = size;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = tool === "eraser" ? "#ffffff" : color;

  if (tool === "pen" || tool === "eraser") {
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
  } else {
    ctx.putImageData(snapshot, 0, 0);
    ctx.beginPath();
    if (tool === "rect") {
      ctx.strokeRect(startX, startY, pos.x - startX, pos.y - startY);
    } else if (tool === "circle") {
      const r = Math.hypot(pos.x - startX, pos.y - startY);
      ctx.arc(startX, startY, r, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
});

function stopDrawing() {
  if (!drawing) return;
  drawing = false;
  pushHistory();
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointerleave", stopDrawing);

document.getElementById("sizeRange").addEventListener("input", (e) => {
  document.getElementById("sizeLabel").textContent = e.target.value;
});

document.getElementById("undoBtn").addEventListener("click", () => {
  if (historyStack.length > 1) {
    historyStack.pop();
    ctx.putImageData(historyStack[historyStack.length - 1], 0, 0);
  }
});

document.getElementById("clearCanvasBtn").addEventListener("click", () => {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  pushHistory();
});

document.getElementById("savePngBtn").addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = "cizim.png";
  link.href = canvas.toDataURL("image/png");
  link.click();
  document.getElementById("canvasMsg").textContent = "Çizim PNG olarak indirildi.";
});

initCanvasBg();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildMemoryGameHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:10px">
        <div>
          <h1>${escapeHtml(opts.title)}</h1>
          <p class="sub">Eşleşen kart çiftlerini en az hamle ve en kısa sürede bulun.</p>
        </div>
        <button id="restartBtn" type="button">Yeniden Başlat</button>
      </div>
      <div class="stats">
        <div class="stat"><div class="stat-label">Hamle</div><div id="movesVal" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Eşleşme</div><div id="pairsVal" class="stat-val">0 / 8</div></div>
        <div class="stat"><div class="stat-label">Süre</div><div id="timeVal" class="stat-val">0 sn</div></div>
      </div>
      <div id="memBoard" style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:10px; max-width:440px; margin:0 auto"></div>
      <div id="memMsg" class="msg" style="text-align:center"></div>
    </div>`;

  const script = `const SYMBOLS = ["AST", "SQL", "DOM", "API", "CSS", "GIT", "SVG", "CPU"];
let cards = [];
let flipped = [];
let matched = new Set();
let moves = 0;
let seconds = 0;
let locked = false;
let timerId = null;

function shuffleList(arr) {
  const copy = arr.slice();
  for (let i = copy.length - 1; i > 0; i--) {
    const randArr = new Uint32Array(1);
    crypto.getRandomValues(randArr);
    const j = randArr[0] % (i + 1);
    const tmp = copy[i];
    copy[i] = copy[j];
    copy[j] = tmp;
  }
  return copy;
}

function startGame() {
  if (timerId) clearInterval(timerId);
  cards = shuffleList([...SYMBOLS, ...SYMBOLS]);
  flipped = [];
  matched = new Set();
  moves = 0;
  seconds = 0;
  locked = false;
  document.getElementById("movesVal").textContent = "0";
  document.getElementById("pairsVal").textContent = "0 / 8";
  document.getElementById("timeVal").textContent = "0 sn";
  document.getElementById("memMsg").textContent = "";
  timerId = setInterval(() => {
    seconds += 1;
    document.getElementById("timeVal").textContent = seconds + " sn";
  }, 1000);
  renderBoard();
}

function handleCardClick(idx) {
  if (locked || matched.has(idx) || flipped.includes(idx)) return;
  flipped.push(idx);
  renderBoard();

  if (flipped.length === 2) {
    moves += 1;
    document.getElementById("movesVal").textContent = String(moves);
    const [a, b] = flipped;
    if (cards[a] === cards[b]) {
      matched.add(a);
      matched.add(b);
      flipped = [];
      const pairCount = matched.size / 2;
      document.getElementById("pairsVal").textContent = pairCount + " / 8";
      renderBoard();
      if (matched.size === cards.length) {
        clearInterval(timerId);
        const msg = document.getElementById("memMsg");
        msg.className = "msg ok";
        msg.textContent = "Tebrikler! " + moves + " hamlede ve " + seconds + " saniyede tamamlandı.";
      }
    } else {
      locked = true;
      setTimeout(() => {
        flipped = [];
        locked = false;
        renderBoard();
      }, 650);
    }
  }
}

function renderBoard() {
  const board = document.getElementById("memBoard");
  board.replaceChildren();
  cards.forEach((sym, idx) => {
    const open = flipped.includes(idx) || matched.has(idx);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.style.height = "82px";
    btn.style.fontSize = open ? "15px" : "20px";
    btn.style.fontFamily = "ui-monospace, monospace";
    btn.style.background = matched.has(idx) ? "var(--ok)" : open ? "var(--accent)" : "var(--input)";
    btn.style.color = open ? "#ffffff" : "var(--muted)";
    btn.style.border = "1px solid var(--border)";
    btn.textContent = open ? sym : "?";
    btn.addEventListener("click", () => handleCardClick(idx));
    board.appendChild(btn);
  });
}

document.getElementById("restartBtn").addEventListener("click", startGame);
startGame();`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildAudioSynthAppHtml(opts: HtmlBuildOptions): string {
  const body = `    <div class="card">
      <h1>${escapeHtml(opts.title)}</h1>
      <p class="sub">Web Audio API ile gerçek zamanlı ses sentezi: tuşlara tıklayın veya klavyeden A–K tuşlarını kullanın.</p>
      <div class="row" style="margin-bottom:14px">
        <select id="waveSelect" style="max-width:170px">
          <option value="triangle">Triangle (Yumuşak)</option>
          <option value="sine">Sine (Saf Ton)</option>
          <option value="sawtooth">Sawtooth (Parlak)</option>
          <option value="square">Square (Retro)</option>
        </select>
        <label class="meta">BPM: <span id="bpmLabel">110</span></label>
        <input id="bpmRange" type="range" min="60" max="180" value="110" style="max-width:140px" />
        <button id="metroBtn" type="button" class="ghost">Metronom Başlat</button>
      </div>
      <div id="pianoRow" style="display:grid; grid-template-columns:repeat(8, minmax(0, 1fr)); gap:8px"></div>
      <div id="synthMsg" class="msg">Son çalınan nota bekleniyor.</div>
    </div>`;

  const script = `const NOTES = [
  { label: "Do (C4)", key: "a", freq: 261.63 },
  { label: "Re (D4)", key: "s", freq: 293.66 },
  { label: "Mi (E4)", key: "d", freq: 329.63 },
  { label: "Fa (F4)", key: "f", freq: 349.23 },
  { label: "Sol (G4)", key: "g", freq: 392.00 },
  { label: "La (A4)", key: "h", freq: 440.00 },
  { label: "Si (B4)", key: "j", freq: 493.88 },
  { label: "Do (C5)", key: "k", freq: 523.25 }
];

let audioCtx = null;
let metroId = null;

function ensureCtx() {
  if (!audioCtx) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (Ctor) audioCtx = new Ctor();
  }
  return audioCtx;
}

function playTone(freq, label) {
  const ctx = ensureCtx();
  const msg = document.getElementById("synthMsg");
  if (!ctx) {
    msg.textContent = "Tarayıcı ses motoru bu pencerede kullanılamıyor.";
    return;
  }
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = document.getElementById("waveSelect").value;
  osc.frequency.setValueAtTime(freq, ctx.currentTime);
  gain.gain.setValueAtTime(0.22, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.45);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + 0.46);
  msg.textContent = "Çalınan nota: " + label + " (" + freq + " Hz)";
}

const row = document.getElementById("pianoRow");
NOTES.forEach((n) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.style.height = "128px";
  btn.style.display = "flex";
  btn.style.flexDirection = "column";
  btn.style.justifyContent = "flex-end";
  btn.style.alignItems = "center";
  btn.style.background = "var(--input)";
  btn.style.color = "var(--text)";
  btn.style.border = "1px solid var(--border)";
  btn.textContent = n.label + " [" + n.key.toUpperCase() + "]";
  btn.addEventListener("click", () => playTone(n.freq, n.label));
  row.appendChild(btn);
});

window.addEventListener("keydown", (ev) => {
  const found = NOTES.find((x) => x.key === ev.key.toLowerCase());
  if (found) playTone(found.freq, found.label);
});

document.getElementById("bpmRange").addEventListener("input", (e) => {
  document.getElementById("bpmLabel").textContent = e.target.value;
});

document.getElementById("metroBtn").addEventListener("click", () => {
  const btn = document.getElementById("metroBtn");
  if (metroId) {
    clearInterval(metroId);
    metroId = null;
    btn.textContent = "Metronom Başlat";
    return;
  }
  const bpm = Number(document.getElementById("bpmRange").value) || 110;
  const intervalMs = Math.max(250, Math.round(60000 / bpm));
  btn.textContent = "Metronomu Durdur";
  playTone(660, "Metronom");
  metroId = setInterval(() => playTone(660, "Metronom"), intervalMs);
});`;

  return wrapHtml(opts.title, opts.darkTheme, body, script);
}

export function buildPhysics3dSimHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const isDark = opts.darkTheme !== false;
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:flex-start; margin-bottom:12px">
        <div>
          <h1>${escapeHtml(opts.title)}</h1>
          <p class="sub">Gerçek zamanlı 3B perspektif fizik motoru: fareyle sürükleyip kamerayı döndürün, tekerlekle yakınlaşın.</p>
        </div>
        <div class="row">
          <select id="simMode" style="width:170px">
            <option value="box">Yerçekimi Kutusu</option>
            <option value="orbit">Yörünge (Çekim Merkezi)</option>
            <option value="zerog">Sıfır Yerçekimi Çarpışma</option>
          </select>
          <button id="toggleRunBtn" type="button">Duraklat</button>
          <button id="addBallBtn" type="button" class="ghost">+ Cisim</button>
          <button id="impulseBtn" type="button" class="ghost">İtki Ver</button>
          <button id="resetSimBtn" type="button" class="ghost">Sıfırla</button>
        </div>
      </div>

      <div style="position:relative; border-radius:12px; overflow:hidden; border:1px solid var(--border); background:#0b1220">
        <canvas id="physCanvas" width="880" height="440" style="width:100%; height:auto; display:block; cursor:grab; touch-action:none"></canvas>
      </div>

      <div class="grid" style="margin-top:14px">
        <div>
          <label class="meta">Yerçekimi: <span id="gravVal">9.8</span> m/s²</label>
          <input id="gravRange" type="range" min="0" max="24" step="0.2" value="9.8" />
        </div>
        <div>
          <label class="meta">Sekme (Esneklik): <span id="bounceVal">0.84</span></label>
          <input id="bounceRange" type="range" min="0.2" max="1" step="0.02" value="0.84" />
        </div>
        <div>
          <label class="meta">Zaman Hızı: <span id="speedVal">1.0</span>x</label>
          <input id="speedRange" type="range" min="0.2" max="2" step="0.1" value="1" />
        </div>
      </div>

      <div class="stats" style="margin-top:14px; margin-bottom:0">
        <div class="stat"><div class="stat-label">Cisim Sayısı</div><div id="statBodies" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Kinetik Enerji</div><div id="statEnergy" class="stat-val">0 J</div></div>
        <div class="stat"><div class="stat-label">Toplam Çarpışma</div><div id="statHits" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Kamera Açısı</div><div id="statCam" class="stat-val" style="font-size:15px">0° / 22°</div></div>
      </div>
    </div>`;

  const script = `const canvas = document.getElementById("physCanvas");
const ctx = canvas.getContext("2d");
const BOX = 150;
const COLORS = ["#38bdf8", "#f97316", "#22c55e", "#e879f9", "#facc15", "#f43f5e", "#2dd4bf", "#a78bfa"];

let running = true;
let simMode = "box";
let gravity = 9.8;
let restitution = 0.84;
let timeScale = 1.0;
let collisions = 0;

let yaw = 0.58;
let pitch = 0.36;
let camDist = 520;
let dragging = false;
let lastPtrX = 0;
let lastPtrY = 0;

let bodies = [];
let randState = 133791;

function nextUnit() {
  randState = (randState * 1664525 + 1013904223) >>> 0;
  return randState / 4294967296;
}

function createBody(index, orbitLayout) {
  const radius = 12 + nextUnit() * 14;
  const color = COLORS[index % COLORS.length];
  if (orbitLayout) {
    const angle = (index / 10) * Math.PI * 2;
    const dist = 62 + (index % 3) * 34;
    const speed = Math.sqrt(36000 / Math.max(40, dist));
    return {
      x: Math.cos(angle) * dist,
      y: (nextUnit() - 0.5) * 40,
      z: Math.sin(angle) * dist,
      vx: -Math.sin(angle) * speed,
      vy: (nextUnit() - 0.5) * 18,
      vz: Math.cos(angle) * speed,
      r: radius * 0.82,
      m: radius * radius,
      color,
      trail: []
    };
  }
  return {
    x: (nextUnit() - 0.5) * (BOX * 1.3),
    y: (nextUnit() - 0.2) * (BOX * 0.8) + 25,
    z: (nextUnit() - 0.5) * (BOX * 1.3),
    vx: (nextUnit() - 0.5) * 140,
    vy: (nextUnit() - 0.5) * 90,
    vz: (nextUnit() - 0.5) * 140,
    r: radius,
    m: radius * radius * radius * 0.01,
    color,
    trail: []
  };
}

function resetBodies() {
  collisions = 0;
  bodies = [];
  const count = simMode === "orbit" ? 10 : 12;
  for (let i = 0; i < count; i++) {
    bodies.push(createBody(i, simMode === "orbit"));
  }
}

function project(x, y, z) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  const rx = x * cy - z * sy;
  const rz1 = x * sy + z * cy;
  const ry = y * cp - rz1 * sp;
  const rz = y * sp + rz1 * cp + camDist;

  const fov = 480;
  const scale = fov / Math.max(40, rz);
  return {
    sx: canvas.width * 0.5 + rx * scale,
    sy: canvas.height * 0.52 - ry * scale,
    scale,
    depth: rz
  };
}

function drawLine3D(a, b, stroke, width) {
  const pa = project(a[0], a[1], a[2]);
  const pb = project(b[0], b[1], b[2]);
  ctx.beginPath();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width || 1;
  ctx.moveTo(pa.sx, pa.sy);
  ctx.lineTo(pb.sx, pb.sy);
  ctx.stroke();
}

function resolvePairCollision(a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const dz = b.z - a.z;
  const minDist = a.r + b.r;
  const distSq = dx * dx + dy * dy + dz * dz;
  if (distSq <= 0.0001 || distSq >= minDist * minDist) return;

  const dist = Math.sqrt(distSq);
  const nx = dx / dist;
  const ny = dy / dist;
  const nz = dz / dist;
  const overlap = (minDist - dist) * 0.5;
  a.x -= nx * overlap;
  a.y -= ny * overlap;
  a.z -= nz * overlap;
  b.x += nx * overlap;
  b.y += ny * overlap;
  b.z += nz * overlap;

  const rvx = b.vx - a.vx;
  const rvy = b.vy - a.vy;
  const rvz = b.vz - a.vz;
  const velAlongNormal = rvx * nx + rvy * ny + rvz * nz;
  if (velAlongNormal >= 0) return;

  const impulse = -(1 + restitution) * velAlongNormal / (1 / a.m + 1 / b.m);
  const ix = impulse * nx;
  const iy = impulse * ny;
  const iz = impulse * nz;
  a.vx -= ix / a.m;
  a.vy -= iy / a.m;
  a.vz -= iz / a.m;
  b.vx += ix / b.m;
  b.vy += iy / b.m;
  b.vz += iz / b.m;
  collisions += 1;
}

function stepPhysics(dt) {
  const gForce = simMode === "box" ? gravity * 28 : 0;
  const drag = simMode === "zerog" ? 0.999 : 0.996;

  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    if (simMode === "orbit") {
      const distSq = b.x * b.x + b.y * b.y + b.z * b.z + 900;
      const dist = Math.sqrt(distSq);
      const accel = 36000 / distSq;
      b.vx -= (b.x / dist) * accel * dt;
      b.vy -= (b.y / dist) * accel * dt;
      b.vz -= (b.z / dist) * accel * dt;
    } else {
      b.vy -= gForce * dt;
    }

    b.vx *= drag;
    b.vy *= drag;
    b.vz *= drag;
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    b.z += b.vz * dt;

    if (simMode !== "orbit") {
      const limit = BOX - b.r;
      if (b.x > limit) { b.x = limit; b.vx = -Math.abs(b.vx) * restitution; collisions += 1; }
      if (b.x < -limit) { b.x = -limit; b.vx = Math.abs(b.vx) * restitution; collisions += 1; }
      if (b.y > limit) { b.y = limit; b.vy = -Math.abs(b.vy) * restitution; collisions += 1; }
      if (b.y < -limit) { b.y = -limit; b.vy = Math.abs(b.vy) * restitution; collisions += 1; }
      if (b.z > limit) { b.z = limit; b.vz = -Math.abs(b.vz) * restitution; collisions += 1; }
      if (b.z < -limit) { b.z = -limit; b.vz = Math.abs(b.vz) * restitution; collisions += 1; }
    }

    b.trail.push([b.x, b.y, b.z]);
    if (b.trail.length > 14) b.trail.shift();
  }

  for (let i = 0; i < bodies.length; i++) {
    for (let j = i + 1; j < bodies.length; j++) {
      resolvePairCollision(bodies[i], bodies[j]);
    }
  }
}

function renderScene() {
  const grad = ctx.createLinearGradient(0, 0, 0, canvas.height);
  grad.addColorStop(0, "#0b1220");
  grad.addColorStop(1, "#111c33");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Zemin izgarasi
  for (let g = -BOX; g <= BOX; g += 50) {
    drawLine3D([g, -BOX, -BOX], [g, -BOX, BOX], "rgba(148,163,184,0.16)", 1);
    drawLine3D([-BOX, -BOX, g], [BOX, -BOX, g], "rgba(148,163,184,0.16)", 1);
  }

  // 3B kafes kenarlari
  const edges = [
    [[-BOX,-BOX,-BOX],[BOX,-BOX,-BOX]], [[BOX,-BOX,-BOX],[BOX,-BOX,BOX]],
    [[BOX,-BOX,BOX],[-BOX,-BOX,BOX]], [[-BOX,-BOX,BOX],[-BOX,-BOX,-BOX]],
    [[-BOX,BOX,-BOX],[BOX,BOX,-BOX]], [[BOX,BOX,-BOX],[BOX,BOX,BOX]],
    [[BOX,BOX,BOX],[-BOX,BOX,BOX]], [[-BOX,BOX,BOX],[-BOX,BOX,-BOX]],
    [[-BOX,-BOX,-BOX],[-BOX,BOX,-BOX]], [[BOX,-BOX,-BOX],[BOX,BOX,-BOX]],
    [[BOX,-BOX,BOX],[BOX,BOX,BOX]], [[-BOX,-BOX,BOX],[-BOX,BOX,BOX]]
  ];
  for (const e of edges) {
    drawLine3D(e[0], e[1], "rgba(96,165,250,0.4)", 1.3);
  }

  if (simMode === "orbit") {
    const center = project(0, 0, 0);
    const sunGrad = ctx.createRadialGradient(center.sx, center.sy, 2, center.sx, center.sy, 26 * center.scale);
    sunGrad.addColorStop(0, "#fef08a");
    sunGrad.addColorStop(0.55, "#f59e0b");
    sunGrad.addColorStop(1, "rgba(245,158,11,0)");
    ctx.fillStyle = sunGrad;
    ctx.beginPath();
    ctx.arc(center.sx, center.sy, 26 * center.scale, 0, Math.PI * 2);
    ctx.fill();
  }

  const projected = bodies.map((b) => ({ b, p: project(b.x, b.y, b.z) }));
  projected.sort((u, v) => v.p.depth - u.p.depth);

  // Zemin golgeleri
  if (simMode !== "orbit") {
    for (const item of projected) {
      const sh = project(item.b.x, -BOX + 1, item.b.z);
      const heightRatio = Math.max(0.2, 1 - (item.b.y + BOX) / (BOX * 2.5));
      const rx = Math.max(3, item.b.r * sh.scale * heightRatio);
      ctx.fillStyle = "rgba(0,0,0," + (0.36 * heightRatio).toFixed(2) + ")";
      ctx.beginPath();
      ctx.ellipse(sh.sx, sh.sy, rx, rx * 0.42, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Hareket izleri ve golgeli 3B kureler
  let kineticEnergy = 0;
  for (const item of projected) {
    const b = item.b;
    const p = item.p;
    kineticEnergy += 0.5 * b.m * (b.vx * b.vx + b.vy * b.vy + b.vz * b.vz) * 0.001;

    if (b.trail.length > 2) {
      ctx.beginPath();
      ctx.strokeStyle = b.color;
      ctx.globalAlpha = 0.28;
      ctx.lineWidth = 2;
      b.trail.forEach((pt, idx) => {
        const tp = project(pt[0], pt[1], pt[2]);
        if (idx === 0) ctx.moveTo(tp.sx, tp.sy);
        else ctx.lineTo(tp.sx, tp.sy);
      });
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    const rPx = Math.max(4, b.r * p.scale);
    const sph = ctx.createRadialGradient(p.sx - rPx * 0.3, p.sy - rPx * 0.3, rPx * 0.12, p.sx, p.sy, rPx);
    sph.addColorStop(0, "#ffffff");
    sph.addColorStop(0.26, b.color);
    sph.addColorStop(1, "#0f172a");
    ctx.fillStyle = sph;
    ctx.beginPath();
    ctx.arc(p.sx, p.sy, rPx, 0, Math.PI * 2);
    ctx.fill();
  }

  document.getElementById("statBodies").textContent = String(bodies.length);
  document.getElementById("statEnergy").textContent = kineticEnergy.toFixed(1) + " J";
  document.getElementById("statHits").textContent = String(collisions);
  const yawDeg = Math.round(((yaw * 180) / Math.PI) % 360);
  const pitchDeg = Math.round((pitch * 180) / Math.PI);
  document.getElementById("statCam").textContent = yawDeg + "° / " + pitchDeg + "°";
}

let lastTime = performance.now();
function loop(now) {
  const rawDt = Math.min(0.032, Math.max(0.001, (now - lastTime) / 1000));
  lastTime = now;
  if (running) {
    stepPhysics(rawDt * timeScale);
  }
  if (!dragging && simMode === "orbit") {
    yaw += rawDt * 0.14;
  }
  renderScene();
  requestAnimationFrame(loop);
}

canvas.addEventListener("pointerdown", (ev) => {
  dragging = true;
  lastPtrX = ev.clientX;
  lastPtrY = ev.clientY;
  canvas.style.cursor = "grabbing";
});
window.addEventListener("pointermove", (ev) => {
  if (!dragging) return;
  const dx = ev.clientX - lastPtrX;
  const dy = ev.clientY - lastPtrY;
  lastPtrX = ev.clientX;
  lastPtrY = ev.clientY;
  yaw += dx * 0.008;
  pitch = Math.max(-1.25, Math.min(1.25, pitch + dy * 0.008));
});
window.addEventListener("pointerup", () => {
  dragging = false;
  canvas.style.cursor = "grab";
});
canvas.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  camDist = Math.max(280, Math.min(820, camDist + ev.deltaY * 0.45));
}, { passive: false });

document.getElementById("simMode").addEventListener("change", (e) => {
  simMode = e.target.value;
  resetBodies();
});
document.getElementById("toggleRunBtn").addEventListener("click", (e) => {
  running = !running;
  e.target.textContent = running ? "Duraklat" : "Devam Et";
});
document.getElementById("addBallBtn").addEventListener("click", () => {
  if (bodies.length < 36) {
    bodies.push(createBody(bodies.length, simMode === "orbit"));
  }
});
document.getElementById("impulseBtn").addEventListener("click", () => {
  for (const b of bodies) {
    b.vx += (nextUnit() - 0.5) * 260;
    b.vy += 120 + nextUnit() * 180;
    b.vz += (nextUnit() - 0.5) * 260;
  }
});
document.getElementById("resetSimBtn").addEventListener("click", resetBodies);
document.getElementById("gravRange").addEventListener("input", (e) => {
  gravity = Number(e.target.value);
  document.getElementById("gravVal").textContent = gravity.toFixed(1);
});
document.getElementById("bounceRange").addEventListener("input", (e) => {
  restitution = Number(e.target.value);
  document.getElementById("bounceVal").textContent = restitution.toFixed(2);
});
document.getElementById("speedRange").addEventListener("input", (e) => {
  timeScale = Number(e.target.value);
  document.getElementById("speedVal").textContent = timeScale.toFixed(1);
});

resetBodies();
requestAnimationFrame(loop);`;

  return wrapHtml(opts.title, isDark, body, script);
}

export function buildPathfinderLabHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const isDark = opts.darkTheme !== false;
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:flex-start; margin-bottom:12px">
        <div>
          <h1>${escapeHtml(opts.title)}</h1>
          <p class="sub">Izgarada sürükleyerek engel çizin; A*, Dijkstra ve BFS algoritmalarının en kısa yolu nasıl keşfettiğini adım adım izleyin.</p>
        </div>
        <div class="row">
          <select id="algoSelect" style="width:155px">
            <option value="astar">A* (Manhattan)</option>
            <option value="dijkstra">Dijkstra</option>
            <option value="bfs">BFS (Genişlik Öncelikli)</option>
          </select>
          <select id="brushMode" style="width:140px">
            <option value="wall">Araç: Engel Çiz</option>
            <option value="erase">Araç: Sil</option>
            <option value="start">Araç: Başlangıç</option>
            <option value="end">Araç: Hedef</option>
          </select>
          <button id="runBtn" type="button">Çalıştır</button>
          <button id="mazeBtn" type="button" class="ghost">Engel Üret</button>
          <button id="clearPathBtn" type="button" class="ghost">Yolu Temizle</button>
          <button id="resetGridBtn" type="button" class="ghost">Izgarayı Sıfırla</button>
        </div>
      </div>

      <div style="border-radius:12px; overflow:hidden; border:1px solid var(--border); background:#0f172a">
        <canvas id="gridCanvas" width="880" height="440" style="width:100%; height:auto; display:block; cursor:crosshair; touch-action:none"></canvas>
      </div>

      <div class="row" style="justify-content:space-between; margin-top:12px; flex-wrap:wrap">
        <div class="row meta" style="gap:14px">
          <span>■ Başlangıç (Yeşil)</span>
          <span>■ Hedef (Turuncu)</span>
          <span>■ Engel (Koyu)</span>
          <span>■ Ziyaret Edilen (Mavi)</span>
          <span>■ En Kısa Yol (Sarı)</span>
        </div>
        <div class="row" style="min-width:220px">
          <label class="meta" style="white-space:nowrap">Hız: <span id="speedLabel">4</span> adım/kare</label>
          <input id="speedRange" type="range" min="1" max="16" step="1" value="4" style="width:120px" />
        </div>
      </div>

      <div class="stats" style="margin-top:14px; margin-bottom:0">
        <div class="stat"><div class="stat-label">Durum</div><div id="stStatus" class="stat-val" style="font-size:15px">Hazır</div></div>
        <div class="stat"><div class="stat-label">Ziyaret Edilen</div><div id="stVisited" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Yol Uzunluğu</div><div id="stPathLen" class="stat-val">0</div></div>
        <div class="stat"><div class="stat-label">Algoritma Süresi</div><div id="stTime" class="stat-val">0.0 ms</div></div>
      </div>
    </div>`;

  const script = `const canvas = document.getElementById("gridCanvas");
const ctx = canvas.getContext("2d");
const COLS = 40;
const ROWS = 20;
const CELL = 22;

let startCell = { r: 10, c: 5 };
let endCell = { r: 10, c: 34 };
let walls = new Set();
let visitedOrder = [];
let visitedShown = new Set();
let pathOrder = [];
let pathShown = new Set();
let animFrameId = 0;
let animPhase = "idle";
let animIndex = 0;
let speed = 4;
let isDrawing = false;
let randSeed = 918273;

function nextRand() {
  randSeed = (randSeed * 1664525 + 1013904223) >>> 0;
  return randSeed / 4294967296;
}

function keyOf(r, c) {
  return r + "," + c;
}

function parseKey(k) {
  const parts = k.split(",");
  return { r: Number(parts[0]), c: Number(parts[1]) };
}

function inBounds(r, c) {
  return r >= 0 && r < ROWS && c >= 0 && c < COLS;
}

function setStatus(text) {
  document.getElementById("stStatus").textContent = text;
}

function clearSearchVisuals() {
  if (animFrameId) {
    cancelAnimationFrame(animFrameId);
    animFrameId = 0;
  }
  animPhase = "idle";
  animIndex = 0;
  visitedOrder = [];
  visitedShown.clear();
  pathOrder = [];
  pathShown.clear();
  document.getElementById("stVisited").textContent = "0";
  document.getElementById("stPathLen").textContent = "0";
  document.getElementById("stTime").textContent = "0.0 ms";
  setStatus("Hazır");
  drawGrid();
}

function drawCell(r, c, color) {
  ctx.fillStyle = color;
  ctx.fillRect(c * CELL + 1, r * CELL + 1, CELL - 2, CELL - 2);
}

function drawGrid() {
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const k = keyOf(r, c);
      let fill = "#1e293b";
      if (walls.has(k)) fill = "#020617";
      else if (pathShown.has(k)) fill = "#facc15";
      else if (visitedShown.has(k)) fill = "#2563eb";
      drawCell(r, c, fill);
    }
  }
  drawCell(startCell.r, startCell.c, "#22c55e");
  drawCell(endCell.r, endCell.c, "#f97316");
}

function manhattan(r1, c1, r2, c2) {
  return Math.abs(r1 - r2) + Math.abs(c1 - c2);
}

function getNeighbors(r, c) {
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  const out = [];
  for (const d of dirs) {
    const nr = r + d[0];
    const nc = c + d[1];
    if (inBounds(nr, nc) && !walls.has(keyOf(nr, nc))) {
      out.push({ r: nr, c: nc });
    }
  }
  return out;
}

function reconstructPath(prevMap, goalKey) {
  const result = [];
  let cur = goalKey;
  while (cur && prevMap.has(cur)) {
    result.push(cur);
    cur = prevMap.get(cur);
  }
  result.reverse();
  return result;
}

function pickBestIndex(openList, scoreMap) {
  let bestIdx = 0;
  let bestScore = scoreMap.get(openList[0]) ?? Infinity;
  for (let i = 1; i < openList.length; i++) {
    const sc = scoreMap.get(openList[i]) ?? Infinity;
    if (sc < bestScore) {
      bestScore = sc;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function runSearch(algo) {
  const t0 = performance.now();
  const sKey = keyOf(startCell.r, startCell.c);
  const eKey = keyOf(endCell.r, endCell.c);
  const openList = [sKey];
  const closed = new Set();
  const prevMap = new Map();
  const gScore = new Map([[sKey, 0]]);
  const fScore = new Map([[sKey, manhattan(startCell.r, startCell.c, endCell.r, endCell.c)]]);
  const visited = [];
  let found = false;

  while (openList.length > 0) {
    const pickIdx = algo === "bfs" ? 0 : pickBestIndex(openList, algo === "astar" ? fScore : gScore);
    const curKey = openList.splice(pickIdx, 1)[0];
    if (closed.has(curKey)) continue;
    closed.add(curKey);
    visited.push(curKey);
    if (curKey === eKey) {
      found = true;
      break;
    }
    const cur = parseKey(curKey);
    const curG = gScore.get(curKey) ?? Infinity;
    const neighbors = getNeighbors(cur.r, cur.c);
    for (const nb of neighbors) {
      const nbKey = keyOf(nb.r, nb.c);
      if (closed.has(nbKey)) continue;
      const nextG = curG + 1;
      if (nextG < (gScore.get(nbKey) ?? Infinity)) {
        prevMap.set(nbKey, curKey);
        gScore.set(nbKey, nextG);
        fScore.set(nbKey, nextG + manhattan(nb.r, nb.c, endCell.r, endCell.c));
        openList.push(nbKey);
      }
    }
  }

  const elapsed = performance.now() - t0;
  return {
    visited,
    path: found ? reconstructPath(prevMap, eKey) : [],
    found,
    elapsed
  };
}

function stepAnimation() {
  if (animPhase === "visiting") {
    for (let i = 0; i < speed && animIndex < visitedOrder.length; i++) {
      visitedShown.add(visitedOrder[animIndex]);
      animIndex += 1;
    }
    document.getElementById("stVisited").textContent = String(visitedShown.size);
    if (animIndex >= visitedOrder.length) {
      animPhase = pathOrder.length > 0 ? "path" : "done";
      animIndex = 0;
    }
    drawGrid();
    animFrameId = requestAnimationFrame(stepAnimation);
    return;
  }

  if (animPhase === "path") {
    if (animIndex < pathOrder.length) {
      pathShown.add(pathOrder[animIndex]);
      animIndex += 1;
      document.getElementById("stPathLen").textContent = String(pathShown.size);
      drawGrid();
      animFrameId = requestAnimationFrame(stepAnimation);
      return;
    }
    animPhase = "done";
  }

  setStatus(pathOrder.length > 0 ? "Yol Bulundu" : "Yol Yok");
  animFrameId = 0;
}

function generateWalls() {
  clearSearchVisuals();
  walls.clear();
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const k = keyOf(r, c);
      if (k === keyOf(startCell.r, startCell.c) || k === keyOf(endCell.r, endCell.c)) continue;
      if (nextRand() < 0.27) walls.add(k);
    }
  }
  drawGrid();
}

function applyPointer(ev) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / Math.max(1, rect.width);
  const scaleY = canvas.height / Math.max(1, rect.height);
  const c = Math.floor(((ev.clientX - rect.left) * scaleX) / CELL);
  const r = Math.floor(((ev.clientY - rect.top) * scaleY) / CELL);
  if (!inBounds(r, c)) return;
  const k = keyOf(r, c);
  const mode = document.getElementById("brushMode").value;
  if (mode === "wall" && k !== keyOf(startCell.r, startCell.c) && k !== keyOf(endCell.r, endCell.c)) {
    walls.add(k);
  } else if (mode === "erase") {
    walls.delete(k);
  } else if (mode === "start" && !walls.has(k) && k !== keyOf(endCell.r, endCell.c)) {
    startCell = { r, c };
  } else if (mode === "end" && !walls.has(k) && k !== keyOf(startCell.r, startCell.c)) {
    endCell = { r, c };
  }
  drawGrid();
}

canvas.addEventListener("pointerdown", (ev) => {
  isDrawing = true;
  applyPointer(ev);
});
window.addEventListener("pointermove", (ev) => {
  if (isDrawing) applyPointer(ev);
});
window.addEventListener("pointerup", () => {
  isDrawing = false;
});

document.getElementById("speedRange").addEventListener("input", (e) => {
  speed = Number(e.target.value);
  document.getElementById("speedLabel").textContent = String(speed);
});
document.getElementById("runBtn").addEventListener("click", () => {
  clearSearchVisuals();
  const algo = document.getElementById("algoSelect").value;
  const res = runSearch(algo);
  visitedOrder = res.visited;
  pathOrder = res.path;
  document.getElementById("stTime").textContent = res.elapsed.toFixed(2) + " ms";
  setStatus("Aranıyor...");
  animPhase = "visiting";
  animIndex = 0;
  animFrameId = requestAnimationFrame(stepAnimation);
});
document.getElementById("mazeBtn").addEventListener("click", generateWalls);
document.getElementById("clearPathBtn").addEventListener("click", clearSearchVisuals);
document.getElementById("resetGridBtn").addEventListener("click", () => {
  walls.clear();
  startCell = { r: 10, c: 5 };
  endCell = { r: 10, c: 34 };
  clearSearchVisuals();
});

for (let r = 4; r <= 15; r++) {
  if (r !== 10) walls.add(keyOf(r, 15));
  if (r !== 6) walls.add(keyOf(r, 25));
}
drawGrid();`;

  return wrapHtml(opts.title, isDark, body, script);
}

export function buildPortfolioLabHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const isDark = opts.darkTheme !== false;
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:flex-start; margin-bottom:12px">
        <div>
          <h1>${escapeHtml(opts.title)}</h1>
          <p class="sub">Varlık dağılımı, ağırlıklı beklenen getiri, çeşitlendirme/risk skoru ve bileşik büyüme projeksiyonu.</p>
        </div>
        <div class="row">
          <button id="exportCsvBtn" type="button" class="ghost">CSV İndir</button>
          <button id="resetDemoBtn" type="button" class="ghost">Varsayılana Dön</button>
        </div>
      </div>

      <div class="stats">
        <div class="stat"><div class="stat-label">Toplam Portföy</div><div id="kpiTotal" class="stat-val">0 TL</div></div>
        <div class="stat"><div class="stat-label">Yıllık Beklenen Getiri</div><div id="kpiReturn" class="stat-val">%0.0</div></div>
        <div class="stat"><div class="stat-label">Risk / Volatilite Skoru</div><div id="kpiRisk" class="stat-val">0 / 100</div></div>
        <div class="stat"><div class="stat-label">Projeksiyon Sonu</div><div id="kpiProj" class="stat-val">0 TL</div></div>
      </div>

      <div class="grid" style="margin-bottom:14px">
        <div style="border:1px solid var(--border); border-radius:10px; padding:12px">
          <div class="meta" style="margin-bottom:6px; font-weight:600">Kategori Dağılımı</div>
          <svg id="allocSvg" viewBox="0 0 380 175" style="width:100%; height:auto; display:block"></svg>
        </div>
        <div style="border:1px solid var(--border); border-radius:10px; padding:12px">
          <div class="row" style="justify-content:space-between; margin-bottom:6px">
            <span class="meta" style="font-weight:600">Bileşik Büyüme Projeksiyonu</span>
            <span class="meta"><span id="projYearsLabel">10</span> yıl · +<span id="projContribLabel">5000</span> TL/ay</span>
          </div>
          <svg id="growthSvg" viewBox="0 0 380 140" style="width:100%; height:auto; display:block"></svg>
          <div class="row" style="margin-top:6px; gap:10px">
            <input id="yearsRange" type="range" min="1" max="20" step="1" value="10" style="flex:1" />
            <input id="contribRange" type="range" min="0" max="50000" step="1000" value="5000" style="flex:1" />
          </div>
        </div>
      </div>

      <form id="assetForm" class="row" style="flex-wrap:wrap; margin-bottom:12px">
        <input id="aName" placeholder="Varlık adı (ör. BIST 30 ETF)" required style="flex:2; min-width:160px" />
        <select id="aCat" style="flex:1; min-width:120px">
          <option value="Hisse">Hisse</option>
          <option value="ETF">ETF</option>
          <option value="Altın">Altın</option>
          <option value="Tahvil">Tahvil</option>
          <option value="Nakit">Nakit</option>
        </select>
        <input id="aAmount" type="number" min="1" step="100" placeholder="Tutar (TL)" required style="flex:1; min-width:110px" />
        <input id="aReturn" type="number" min="-50" max="200" step="0.5" placeholder="Getiri %" value="18" required style="flex:1; min-width:95px" />
        <input id="aRisk" type="number" min="0" max="100" step="1" placeholder="Risk 0-100" value="45" required style="flex:1; min-width:95px" />
        <button type="submit">Varlık Ekle</button>
      </form>
      <p id="formErr" class="meta" style="color:#ef4444; min-height:16px"></p>

      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th>Varlık</th>
              <th>Kategori</th>
              <th>Tutar (TL)</th>
              <th>Pay</th>
              <th>Getiri %</th>
              <th>Risk</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="assetRows"></tbody>
        </table>
      </div>
    </div>`;

  const script = `const STORE_KEY = "portfoy_analiz_v1";
const SVG_NS = "http://www.w3.org/2000/svg";
const CAT_COLORS = {
  "Hisse": "#3b82f6",
  "ETF": "#10b981",
  "Altın": "#f59e0b",
  "Tahvil": "#8b5cf6",
  "Nakit": "#64748b"
};
const DEFAULT_ASSETS = [
  { id: "p1", name: "Küresel Teknoloji ETF", cat: "ETF", amount: 180000, ret: 22, risk: 58 },
  { id: "p2", name: "Temettü Hisse Sepeti", cat: "Hisse", amount: 120000, ret: 19, risk: 62 },
  { id: "p3", name: "Gram Altın Rezervi", cat: "Altın", amount: 85000, ret: 14, risk: 32 },
  { id: "p4", name: "Kısa Vadeli Tahvil", cat: "Tahvil", amount: 65000, ret: 11, risk: 18 },
  { id: "p5", name: "Acil Durum Nakit", cat: "Nakit", amount: 50000, ret: 5, risk: 4 }
];

let assets = loadAssets();
let projYears = 10;
let monthlyContrib = 5000;

function loadAssets() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (!raw) return DEFAULT_ASSETS.slice();
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : DEFAULT_ASSETS.slice();
  } catch (err) {
    return DEFAULT_ASSETS.slice();
  }
}

function saveAssets() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(assets));
  } catch (err) {
    document.getElementById("formErr").textContent = "Yerel depolama kullanılamıyor; değişiklikler geçici tutuluyor.";
  }
}

function fmtTL(val) {
  return Math.round(val).toLocaleString("tr-TR") + " TL";
}

function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const k of Object.keys(attrs)) {
    el.setAttribute(k, String(attrs[k]));
  }
  return el;
}

function computeMetrics() {
  let total = 0;
  const catTotals = new Map();
  for (const a of assets) {
    total += a.amount;
    catTotals.set(a.cat, (catTotals.get(a.cat) || 0) + a.amount);
  }
  if (total <= 0) {
    return { total: 0, wReturn: 0, riskScore: 0, hhi: 1, catTotals };
  }
  let wReturn = 0;
  let wRisk = 0;
  let hhi = 0;
  for (const a of assets) {
    const w = a.amount / total;
    wReturn += w * a.ret;
    wRisk += w * a.risk;
    hhi += w * w;
  }
  const riskScore = Math.min(100, Math.round(wRisk * 0.78 + hhi * 22));
  return { total, wReturn, riskScore, hhi, catTotals };
}

function renderAllocChart(metrics) {
  const svg = document.getElementById("allocSvg");
  svg.replaceChildren();
  const entries = [...metrics.catTotals.entries()].sort((a, b) => b[1] - a[1]);
  if (entries.length === 0 || metrics.total <= 0) {
    const empty = svgEl("text", { x: 16, y: 80, fill: "#94a3b8", "font-size": 12 });
    empty.textContent = "Grafik için en az bir varlık ekleyin.";
    svg.appendChild(empty);
    return;
  }
  entries.forEach((entry, idx) => {
    const cat = entry[0];
    const amt = entry[1];
    const share = amt / metrics.total;
    const y = 14 + idx * 30;
    const barW = Math.max(4, Math.round(share * 225));
    const color = CAT_COLORS[cat] || "#3b82f6";

    const lbl = svgEl("text", { x: 4, y: y + 14, fill: "currentColor", "font-size": 12 });
    lbl.textContent = cat;
    svg.appendChild(lbl);

    svg.appendChild(svgEl("rect", { x: 74, y: y + 2, width: 225, height: 14, rx: 4, fill: "rgba(148,163,184,0.22)" }));
    svg.appendChild(svgEl("rect", { x: 74, y: y + 2, width: barW, height: 14, rx: 4, fill: color }));

    const pct = svgEl("text", { x: 308, y: y + 14, fill: "currentColor", "font-size": 11 });
    pct.textContent = "%" + (share * 100).toFixed(1);
    svg.appendChild(pct);
  });
}

function renderGrowthChart(metrics) {
  const svg = document.getElementById("growthSvg");
  svg.replaceChildren();
  const r = metrics.wReturn / 100;
  const pts = [];
  let bal = metrics.total;
  pts.push(bal);
  for (let y = 1; y <= projYears; y++) {
    bal = bal * (1 + r) + monthlyContrib * 12;
    pts.push(bal);
  }
  const finalBal = pts[pts.length - 1];
  document.getElementById("kpiProj").textContent = fmtTL(finalBal);
  document.getElementById("projYearsLabel").textContent = String(projYears);
  document.getElementById("projContribLabel").textContent = monthlyContrib.toLocaleString("tr-TR");

  const maxVal = Math.max(1, finalBal * 1.08);
  const coords = pts.map((v, i) => {
    const x = 14 + (i / Math.max(1, projYears)) * 352;
    const y = 122 - (v / maxVal) * 102;
    return x.toFixed(1) + "," + y.toFixed(1);
  });

  svg.appendChild(svgEl("line", { x1: 14, y1: 122, x2: 366, y2: 122, stroke: "rgba(148,163,184,0.35)", "stroke-width": 1 }));
  svg.appendChild(svgEl("polyline", { fill: "none", stroke: "#10b981", "stroke-width": 2.5, points: coords.join(" ") }));

  const lastX = 14 + 352;
  const lastY = 122 - (finalBal / maxVal) * 102;
  svg.appendChild(svgEl("circle", { cx: lastX, cy: lastY, r: 4, fill: "#10b981" }));

  const tStart = svgEl("text", { x: 14, y: 136, fill: "#94a3b8", "font-size": 10 });
  tStart.textContent = "Bugün";
  svg.appendChild(tStart);
  const tEnd = svgEl("text", { x: 325, y: 136, fill: "#94a3b8", "font-size": 10 });
  tEnd.textContent = projYears + ". yıl";
  svg.appendChild(tEnd);
}

function renderTable(metrics) {
  const tbody = document.getElementById("assetRows");
  tbody.replaceChildren();
  for (const a of assets) {
    const tr = document.createElement("tr");
    const share = metrics.total > 0 ? ((a.amount / metrics.total) * 100).toFixed(1) : "0.0";
    const cols = [a.name, a.cat, fmtTL(a.amount), "%" + share, "%" + a.ret.toFixed(1), String(a.risk)];
    for (const val of cols) {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    }
    const tdAct = document.createElement("td");
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "ghost";
    delBtn.textContent = "Sil";
    delBtn.addEventListener("click", () => {
      assets = assets.filter((item) => item.id !== a.id);
      saveAssets();
      renderAll();
    });
    tdAct.appendChild(delBtn);
    tr.appendChild(tdAct);
    tbody.appendChild(tr);
  }
}

function renderAll() {
  const metrics = computeMetrics();
  document.getElementById("kpiTotal").textContent = fmtTL(metrics.total);
  document.getElementById("kpiReturn").textContent = "%" + metrics.wReturn.toFixed(1);
  document.getElementById("kpiRisk").textContent = metrics.riskScore + " / 100";
  renderAllocChart(metrics);
  renderGrowthChart(metrics);
  renderTable(metrics);
}

function safeCsvCell(value) {
  let s = String(value);
  if (/^[=+\\-@]/.test(s)) s = "'" + s;
  return '"' + s.replace(/"/g, '""') + '"';
}

document.getElementById("assetForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const errEl = document.getElementById("formErr");
  errEl.textContent = "";
  const name = document.getElementById("aName").value.trim();
  const cat = document.getElementById("aCat").value;
  const amount = Number(document.getElementById("aAmount").value);
  const ret = Number(document.getElementById("aReturn").value);
  const risk = Number(document.getElementById("aRisk").value);
  if (!name || !Number.isFinite(amount) || amount <= 0) {
    errEl.textContent = "Geçerli bir varlık adı ve pozitif tutar girin.";
    return;
  }
  assets.push({ id: "p-" + Date.now(), name, cat, amount, ret, risk: Math.max(0, Math.min(100, risk)) });
  saveAssets();
  e.target.reset();
  document.getElementById("aReturn").value = "18";
  document.getElementById("aRisk").value = "45";
  renderAll();
});

document.getElementById("yearsRange").addEventListener("input", (e) => {
  projYears = Number(e.target.value);
  renderGrowthChart(computeMetrics());
});
document.getElementById("contribRange").addEventListener("input", (e) => {
  monthlyContrib = Number(e.target.value);
  renderGrowthChart(computeMetrics());
});
document.getElementById("resetDemoBtn").addEventListener("click", () => {
  assets = DEFAULT_ASSETS.slice();
  saveAssets();
  renderAll();
});
document.getElementById("exportCsvBtn").addEventListener("click", () => {
  const header = ["Varlık", "Kategori", "TutarTL", "GetiriYuzde", "Risk"];
  const rows = assets.map((a) => [a.name, a.cat, a.amount, a.ret, a.risk].map(safeCsvCell).join(","));
  const csv = [header.join(","), ...rows].join("\\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "portfoy_analizi.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

renderAll();`;

  return wrapHtml(opts.title, isDark, body, script);
}

export function buildWaveSignalLabHtml(opts: HtmlBuildOptions & { rawPrompt?: string }): string {
  const isDark = opts.darkTheme !== false;
  const body = `    <div class="card">
      <div class="row" style="justify-content:space-between; align-items:flex-start; margin-bottom:12px">
        <div>
          <h1>${escapeHtml(opts.title)}</h1>
          <p class="sub">Üç harmonik sinüs bileşenini birleştirip anlık zaman alanı osiloskobunu ve gerçek DFT frekans spektrumunu inceleyin.</p>
        </div>
        <div class="row">
          <select id="presetSelect" style="width:175px">
            <option value="custom">Özel Girişim</option>
            <option value="square">Kare Dalga Yaklaşımı</option>
            <option value="saw">Testere Dişi Yaklaşımı</option>
            <option value="beat">Vuru (Beat) Girişimi</option>
          </select>
          <button id="playBtn" type="button">Duraklat</button>
        </div>
      </div>

      <div style="border-radius:12px; overflow:hidden; border:1px solid var(--border); background:#0b1220; margin-bottom:10px">
        <canvas id="scopeCanvas" width="880" height="250" style="width:100%; height:auto; display:block"></canvas>
      </div>
      <div style="border-radius:12px; overflow:hidden; border:1px solid var(--border); background:#0b1220">
        <canvas id="specCanvas" width="880" height="170" style="width:100%; height:auto; display:block"></canvas>
      </div>

      <div class="grid" style="margin-top:14px">
        <div style="border:1px solid var(--border); border-radius:10px; padding:10px">
          <div class="meta" style="font-weight:600; color:#38bdf8">1. Bileşen (Ana Harmonik)</div>
          <label class="meta">Frekans: <span id="f1v">2</span> Hz</label>
          <input id="f1" type="range" min="1" max="16" step="0.5" value="2" />
          <label class="meta">Genlik: <span id="a1v">1.0</span></label>
          <input id="a1" type="range" min="0" max="1.5" step="0.05" value="1" />
        </div>
        <div style="border:1px solid var(--border); border-radius:10px; padding:10px">
          <div class="meta" style="font-weight:600; color:#f97316">2. Bileşen</div>
          <label class="meta">Frekans: <span id="f2v">6</span> Hz</label>
          <input id="f2" type="range" min="1" max="20" step="0.5" value="6" />
          <label class="meta">Genlik: <span id="a2v">0.35</span></label>
          <input id="a2" type="range" min="0" max="1.5" step="0.05" value="0.35" />
        </div>
        <div style="border:1px solid var(--border); border-radius:10px; padding:10px">
          <div class="meta" style="font-weight:600; color:#a78bfa">3. Bileşen</div>
          <label class="meta">Frekans: <span id="f3v">10</span> Hz</label>
          <input id="f3" type="range" min="1" max="24" step="0.5" value="10" />
          <label class="meta">Genlik: <span id="a3v">0.2</span></label>
          <input id="a3" type="range" min="0" max="1.5" step="0.05" value="0.2" />
        </div>
      </div>

      <div class="stats" style="margin-top:14px; margin-bottom:0">
        <div class="stat"><div class="stat-label">RMS Genlik</div><div id="stRms" class="stat-val">0.00</div></div>
        <div class="stat"><div class="stat-label">Tepe Değer</div><div id="stPeak" class="stat-val">0.00</div></div>
        <div class="stat"><div class="stat-label">Baskın Frekans</div><div id="stDom" class="stat-val">0.0 Hz</div></div>
        <div class="stat"><div class="stat-label">DFT Örnek Sayısı</div><div class="stat-val">128</div></div>
      </div>
    </div>`;

  const script = `const scopeCanvas = document.getElementById("scopeCanvas");
const scopeCtx = scopeCanvas.getContext("2d");
const specCanvas = document.getElementById("specCanvas");
const specCtx = specCanvas.getContext("2d");
const SAMPLES = 128;

const state = { f1: 2, a1: 1.0, f2: 6, a2: 0.35, f3: 10, a3: 0.2, phase: 0, playing: true };

function syncLabels() {
  document.getElementById("f1v").textContent = String(state.f1);
  document.getElementById("a1v").textContent = state.a1.toFixed(2);
  document.getElementById("f2v").textContent = String(state.f2);
  document.getElementById("a2v").textContent = state.a2.toFixed(2);
  document.getElementById("f3v").textContent = String(state.f3);
  document.getElementById("a3v").textContent = state.a3.toFixed(2);
}

function sampleWave(t) {
  const w1 = state.a1 * Math.sin(2 * Math.PI * state.f1 * t + state.phase);
  const w2 = state.a2 * Math.sin(2 * Math.PI * state.f2 * t + state.phase * 1.15);
  const w3 = state.a3 * Math.sin(2 * Math.PI * state.f3 * t + state.phase * 1.3);
  return { w1, w2, w3, sum: w1 + w2 + w3 };
}

function computeDft(signal) {
  const half = 28;
  const mags = [];
  for (let k = 1; k <= half; k++) {
    let re = 0;
    let im = 0;
    for (let n = 0; n < signal.length; n++) {
      const ang = (2 * Math.PI * k * n) / signal.length;
      re += signal[n] * Math.cos(ang);
      im -= signal[n] * Math.sin(ang);
    }
    mags.push({ freq: k, mag: (Math.hypot(re, im) * 2) / signal.length });
  }
  return mags;
}

function drawTrace(ctx, values, color, width, midY, scaleY) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  for (let i = 0; i < values.length; i++) {
    const x = (i / (values.length - 1)) * scopeCanvas.width;
    const y = midY - values[i] * scaleY;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function renderFrame() {
  const midY = scopeCanvas.height * 0.5;
  const scaleY = 58;
  scopeCtx.fillStyle = "#0b1220";
  scopeCtx.fillRect(0, 0, scopeCanvas.width, scopeCanvas.height);

  scopeCtx.strokeStyle = "rgba(148,163,184,0.18)";
  scopeCtx.lineWidth = 1;
  scopeCtx.beginPath();
  scopeCtx.moveTo(0, midY);
  scopeCtx.lineTo(scopeCanvas.width, midY);
  scopeCtx.stroke();

  const w1Arr = [];
  const w2Arr = [];
  const w3Arr = [];
  const sumArr = [];
  let sumSq = 0;
  let peak = 0;

  for (let i = 0; i < SAMPLES; i++) {
    const t = i / SAMPLES;
    const s = sampleWave(t);
    w1Arr.push(s.w1);
    w2Arr.push(s.w2);
    w3Arr.push(s.w3);
    sumArr.push(s.sum);
    sumSq += s.sum * s.sum;
    const absV = Math.abs(s.sum);
    if (absV > peak) peak = absV;
  }

  drawTrace(scopeCtx, w1Arr, "rgba(56,189,248,0.45)", 1.3, midY, scaleY);
  drawTrace(scopeCtx, w2Arr, "rgba(249,115,22,0.42)", 1.3, midY, scaleY);
  drawTrace(scopeCtx, w3Arr, "rgba(167,139,250,0.42)", 1.3, midY, scaleY);
  drawTrace(scopeCtx, sumArr, "#4ade80", 2.6, midY, scaleY);

  const mags = computeDft(sumArr);
  specCtx.fillStyle = "#0b1220";
  specCtx.fillRect(0, 0, specCanvas.width, specCanvas.height);
  let maxMag = 0.25;
  let domFreq = 0;
  let domMag = 0;
  for (const m of mags) {
    if (m.mag > maxMag) maxMag = m.mag;
    if (m.mag > domMag) {
      domMag = m.mag;
      domFreq = m.freq;
    }
  }
  const slotW = specCanvas.width / mags.length;
  for (let i = 0; i < mags.length; i++) {
    const h = (mags[i].mag / maxMag) * (specCanvas.height - 34);
    specCtx.fillStyle = mags[i].freq === domFreq ? "#4ade80" : "#38bdf8";
    specCtx.fillRect(i * slotW + 5, specCanvas.height - 20 - h, Math.max(6, slotW - 10), h);
    if (i % 2 === 0) {
      specCtx.fillStyle = "#94a3b8";
      specCtx.font = "10px monospace";
      specCtx.fillText(String(mags[i].freq), i * slotW + 8, specCanvas.height - 6);
    }
  }

  document.getElementById("stRms").textContent = Math.sqrt(sumSq / SAMPLES).toFixed(2);
  document.getElementById("stPeak").textContent = peak.toFixed(2);
  document.getElementById("stDom").textContent = domFreq.toFixed(1) + " Hz";
}

function loop() {
  if (state.playing) {
    state.phase += 0.045;
  }
  renderFrame();
  requestAnimationFrame(loop);
}

for (const key of ["f1", "a1", "f2", "a2", "f3", "a3"]) {
  document.getElementById(key).addEventListener("input", (e) => {
    state[key] = Number(e.target.value);
    syncLabels();
  });
}

document.getElementById("presetSelect").addEventListener("change", (e) => {
  const v = e.target.value;
  if (v === "square") {
    Object.assign(state, { f1: 2, a1: 1.1, f2: 6, a2: 0.37, f3: 10, a3: 0.22 });
  } else if (v === "saw") {
    Object.assign(state, { f1: 2, a1: 1.0, f2: 4, a2: 0.5, f3: 6, a3: 0.33 });
  } else if (v === "beat") {
    Object.assign(state, { f1: 7, a1: 0.85, f2: 8, a2: 0.85, f3: 1, a3: 0 });
  }
  for (const key of ["f1", "a1", "f2", "a2", "f3", "a3"]) {
    document.getElementById(key).value = String(state[key]);
  }
  syncLabels();
});

document.getElementById("playBtn").addEventListener("click", (e) => {
  state.playing = !state.playing;
  e.target.textContent = state.playing ? "Duraklat" : "Devam Et";
});

syncLabels();
requestAnimationFrame(loop);`;

  return wrapHtml(opts.title, isDark, body, script);
}



