"use strict";
const $ = (s) => document.querySelector(s);
const I18N = {
  en: { tagline: "Sell sorted waste, keep the nallah clean", tab_chat: "Ask", tab_prices: "Prices", tab_sell: "Sell",
        placeholder: "Ask about prices, sorting, pickup...", forget: "Delete my chat", calc_title: "How much will I earn?",
        calc_help: "Enter approximate weight of each sorted bag.", you_get: "You get", pickup_title: "Book doorstep pickup (5 kg or more)",
        ph_name: "Your name", ph_area: "Lane / area / landmark", ph_phone: "Mobile for UPI (optional)", book: "Book pickup",
        per: "per", bonus: "brand bonus", incl: "incl.", market: "Kabadiwala pays", buyers: "Who buys it", prep: "How to prepare",
        sources: "Sources", listen: "🔊 Listen", helpful: "👍", not_helpful: "👎", thinking: "Thinking...",
        welcome: "Namaste! I am Kachra Saathi. Ask me how to sort waste, today's prices, or how much you can earn.",
        market_cmp: (l, h) => `Kabadiwala would pay about ₹${l} – ₹${h}`, booked: (r, t) => `Booked! Reference ${r}. Estimated ₹${t}.`,
        forgot: "Your chat was deleted.", sugg: ["How much for 5 kg PET bottles?", "Who buys chips packets?", "When is collection?", "What can't I sell?"] },
  hi: { tagline: "छँटा हुआ कचरा बेचें, नाला साफ़ रखें", tab_chat: "पूछें", tab_prices: "दाम", tab_sell: "बेचें",
        placeholder: "दाम, छँटाई, पिकअप के बारे में पूछें...", forget: "मेरी चैट मिटाएँ", calc_title: "मुझे कितने पैसे मिलेंगे?",
        calc_help: "हर थैली का अंदाज़न वज़न लिखें।", you_get: "आपको मिलेंगे", pickup_title: "घर से पिकअप बुक करें (5 किलो या ज़्यादा)",
        ph_name: "आपका नाम", ph_area: "गली / इलाका / पहचान", ph_phone: "UPI के लिए मोबाइल (वैकल्पिक)", book: "पिकअप बुक करें",
        per: "प्रति", bonus: "कंपनी बोनस", incl: "शामिल:", market: "कबाड़ीवाला देता है", buyers: "कौन खरीदता है", prep: "कैसे तैयार करें",
        sources: "स्रोत", listen: "🔊 सुनें", helpful: "👍", not_helpful: "👎", thinking: "सोच रहा हूँ...",
        welcome: "नमस्ते! मैं कचरा साथी हूँ। कचरा कैसे छाँटें, आज के दाम, या आप कितना कमा सकते हैं – मुझसे पूछिए।",
        market_cmp: (l, h) => `कबाड़ीवाला लगभग ₹${l} – ₹${h} देगा`, booked: (r, t) => `बुक हो गया! नंबर ${r}. अंदाज़न ₹${t}.`,
        forgot: "आपकी चैट मिटा दी गई।", sugg: ["5 किलो पीईटी बोतल के कितने पैसे?", "चिप्स के पैकेट कौन खरीदता है?", "कलेक्शन कब होता है?", "क्या नहीं बेच सकते?"] },
  mr: { tagline: "वेगळा केलेला कचरा विका, नाला स्वच्छ ठेवा", tab_chat: "विचारा", tab_prices: "दर", tab_sell: "विका",
        placeholder: "दर, वर्गीकरण, पिकअपबद्दल विचारा...", forget: "माझी चॅट हटवा", calc_title: "मला किती पैसे मिळतील?",
        calc_help: "प्रत्येक पिशवीचे अंदाजे वजन लिहा.", you_get: "तुम्हाला मिळतील", pickup_title: "घरून पिकअप बुक करा (5 किलो किंवा जास्त)",
        ph_name: "तुमचे नाव", ph_area: "गल्ली / परिसर / खूण", ph_phone: "UPI साठी मोबाईल (ऐच्छिक)", book: "पिकअप बुक करा",
        per: "प्रति", bonus: "कंपनी बोनस", incl: "समाविष्ट:", market: "भंगारवाला देतो", buyers: "कोण विकत घेतो", prep: "कसे तयार करावे",
        sources: "स्रोत", listen: "🔊 ऐका", helpful: "👍", not_helpful: "👎", thinking: "विचार करत आहे...",
        welcome: "नमस्कार! मी कचरा साथी. कचरा कसा वेगळा करायचा, आजचे दर, किंवा तुम्ही किती कमवू शकता – मला विचारा.",
        market_cmp: (l, h) => `भंगारवाला सुमारे ₹${l} – ₹${h} देईल`, booked: (r, t) => `बुक झाले! क्रमांक ${r}. अंदाजे ₹${t}.`,
        forgot: "तुमची चॅट हटवली.", sugg: ["5 किलो पीईटी बाटल्यांचे किती पैसे?", "चिप्सची पाकिटे कोण घेतो?", "कलेक्शन कधी असते?", "काय विकता येत नाही?"] },
};
const SPEECH_LANG = { en: "en-IN", hi: "hi-IN", mr: "mr-IN" };
let lang = localStorage.getItem("pp_lang") || "en";
let sessionId = localStorage.getItem("pp_session") || null;
let prices = null;
let busy = false;
const t = (k) => I18N[lang][k] ?? I18N.en[k];

function esc(s) { return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function md(s) { // tiny safe markdown: escape first, then bold/italic
  return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|\s)_(.+?)_(?=\s|$)/g, "$1<i>$2</i>");
}

function applyI18n() {
  document.documentElement.lang = lang;
  $("#lang").value = lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => (el.placeholder = t(el.dataset.i18nPh)));
  const sg = $("#suggestions"); sg.innerHTML = "";
  t("sugg").forEach((q) => { const b = document.createElement("button"); b.textContent = q; b.onclick = () => send(q); sg.appendChild(b); });
  if (prices) { renderPrices(); renderCalc(); }
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === b.dataset.tab));
}));
$("#lang").addEventListener("change", (e) => { lang = e.target.value; localStorage.setItem("pp_lang", lang); applyI18n(); });

// ---------------------------------------------------------------- chat
function addBubble(role, text) {
  const d = document.createElement("div");
  d.className = `bubble ${role}`;
  d.innerHTML = md(text);
  $("#messages").appendChild(d);
  d.scrollIntoView({ block: "end" });
  return d;
}

function speak(text) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.replace(/[*_#]/g, ""));
  u.lang = SPEECH_LANG[lang];
  speechSynthesis.speak(u);
}

async function send(text) {
  text = (text ?? $("#msg").value).trim();
  if (!text || busy) return;
  busy = true; $("#msg").value = "";
  addBubble("user", text);
  const bot = addBubble("bot", t("thinking"));
  bot.classList.add("typing");
  let answer = "", meta = null, first = true;
  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId, lang }) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).replace(/^data: /, ""); buf = buf.slice(i + 2);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "meta") { meta = ev; sessionId = ev.session_id; localStorage.setItem("pp_session", sessionId); }
        else if (ev.type === "reset") { answer = ""; }
        else if (ev.type === "token") { if (first) { first = false; } answer += ev.text; bot.innerHTML = md(answer); bot.scrollIntoView({ block: "end" }); }
        else if (ev.type === "done") { finishBot(bot, answer, meta, ev); }
      }
    }
  } catch (e) {
    bot.innerHTML = `<span class="err">${esc(String(e))}</span>`;
  } finally { bot.classList.remove("typing"); busy = false; }
}

function finishBot(bot, answer, meta, done) {
  if (meta && meta.calc && meta.calc.lines.length) {
    const c = document.createElement("div"); c.className = "calcbox";
    c.innerHTML = meta.calc.lines.map((l) => `${esc(l.names[lang] || l.name)}: ${l.qty} ${l.unit} × ₹${l.rate_total} = <b>₹${l.amount}</b>`).join("<br>")
      + `<br><b>= ₹${meta.calc.total}</b>`;
    bot.appendChild(c);
  }
  const m = document.createElement("div"); m.className = "meta";
  const listen = document.createElement("button"); listen.textContent = t("listen"); listen.onclick = () => speak(answer);
  m.appendChild(listen);
  if (done.message_id) {
    for (const [k, v] of [["helpful", true], ["not_helpful", false]]) {
      const b = document.createElement("button"); b.textContent = t(k);
      b.onclick = () => { fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: done.message_id, helpful: v }) }); m.querySelectorAll("button").forEach((x) => x !== listen && (x.disabled = true)); };
      m.appendChild(b);
    }
  }
  if (meta && meta.sources && meta.sources.length) {
    const s = document.createElement("span");
    s.textContent = `${t("sources")}: ` + [...new Set(meta.sources.map((x) => x.source.replace(/\.(md|json)$/, "")))].slice(0, 3).join(", ");
    m.appendChild(s);
  }
  bot.appendChild(m);
}

$("#chatForm").addEventListener("submit", (e) => { e.preventDefault(); send(); });
$("#forget").addEventListener("click", async () => {
  if (sessionId) await fetch(`/api/session/${sessionId}`, { method: "DELETE" });
  sessionId = null; localStorage.removeItem("pp_session"); $("#messages").innerHTML = "";
  addBubble("bot", t("forgot"));
});

// voice input (Web Speech API; works in Chrome on Android)
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SR) {
  const rec = new SR(); rec.interimResults = false; rec.maxAlternatives = 1;
  rec.onresult = (e) => { $("#msg").value = e.results[0][0].transcript; send(); };
  rec.onend = () => $("#mic").classList.remove("on");
  $("#mic").onclick = () => { rec.lang = SPEECH_LANG[lang]; $("#mic").classList.add("on"); rec.start(); };
} else { $("#mic").style.display = "none"; }

async function loadHistory() {
  if (!sessionId) { addBubble("bot", t("welcome")); return; }
  const h = await (await fetch(`/api/history/${sessionId}`)).json();
  if (!h.length) addBubble("bot", t("welcome"));
  h.forEach((m) => addBubble(m.role === "user" ? "user" : "bot", m.content));
}

// ---------------------------------------------------------------- prices
function renderPrices() {
  $("#priceNote").textContent = `${prices.meta.city} · ${prices.meta.updated} · ${prices.meta.note}`;
  $("#priceList").innerHTML = prices.categories.map((c) => {
    const unit = c.unit === "kg" ? (lang === "en" ? "kg" : "किलो") : (lang === "en" ? "litre" : "लीटर");
    return `<div class="pcard"><h4>${esc(c.names[lang])}</h4>
      <span class="rate">₹${c.plasticpay_rate + c.brand_bonus}</span> / ${unit}
      ${c.brand_bonus ? `<span class="bonus">${t("incl")} ₹${c.brand_bonus} ${t("bonus")}</span>` : ""}
      <div class="note">${t("market")}: ₹${c.market_min}–${c.market_max} / ${unit}</div>
      <details><summary>${t("buyers")} · ${t("prep")}</summary><p>${esc(c.buyers.join("; "))}</p><p>${esc(c.prep)}</p></details></div>`;
  }).join("");
}

// ---------------------------------------------------------------- calculator + pickup
const qty = {};
function renderCalc() {
  $("#calcRows").innerHTML = prices.categories.filter((c) => c.plasticpay_rate > 0).map((c) =>
    `<div class="crow"><label for="q_${c.id}">${esc(c.names[lang])}</label>
     <input id="q_${c.id}" data-id="${c.id}" type="number" min="0" max="1000" step="0.1" inputmode="decimal" placeholder="0" value="${qty[c.id] ?? ""}"> ${c.unit === "kg" ? "kg" : "L"}</div>`).join("");
  document.querySelectorAll("#calcRows input").forEach((i) => i.addEventListener("input", () => {
    const v = parseFloat(i.value); if (v > 0) qty[i.dataset.id] = v; else delete qty[i.dataset.id]; recalc();
  }));
  recalc();
}
let calcTimer;
function recalc() {
  clearTimeout(calcTimer);
  calcTimer = setTimeout(async () => {
    const r = await (await fetch("/api/estimate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ items: qty }) })).json();
    $("#calcTotal").textContent = `₹${r.total ?? 0}`;
    $("#calcMarket").textContent = r.lines && r.lines.length ? t("market_cmp")(r.market_low, r.market_high) : "";
  }, 200);
}
$("#pickupForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const body = Object.fromEntries(f.entries()); body.items = qty;
  if (!body.phone) delete body.phone;
  const res = await fetch("/api/pickup", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await res.json();
  const out = $("#pickupResult");
  if (res.ok) { out.className = "note ok"; out.textContent = t("booked")(j.ref, j.estimate.total); e.target.reset(); }
  else { out.className = "note err"; out.textContent = typeof j.detail === "string" ? j.detail : (j.detail || []).map((d) => d.msg).join("; "); }
});

(async function init() {
  prices = await (await fetch("/api/prices")).json();
  applyI18n();
  loadHistory();
})();
