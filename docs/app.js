// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
// Sponsor-a-Paw front end: everything runs in the browser.
import { WaitModel, careGoal } from "./model.js";

const DAILY_COST = { dog: 10, cat: 6 }; // RM per day; an assumption shelters can change
const MAX_SQUARES = 130;
const LATE_DAY = 100;
const RATE_LIMIT = { count: 5, windowMs: 10 * 60 * 1000 };
const MIN_FILL_MS = 2500;
const STORE = "spa.v1";

const $ = (sel, root = document) => root.querySelector(sel);
const rm = (n) => `RM ${Math.round(n).toLocaleString("en-MY")}`;

const store = {
  read() {
    try { return JSON.parse(localStorage.getItem(STORE)) || { sponsored: {}, times: [] }; }
    catch { return { sponsored: {}, times: [] }; }
  },
  write(state) {
    try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* private mode: keep in memory */ }
  },
};

let model, labels, pets = [], saved = store.read();

function petType(p) { return p.type === "cat" ? "cat" : "dog"; }
function breedName(p) {
  const list = petType(p) === "cat" ? labels.catBreeds : labels.dogBreeds;
  return list[String(p.breed1)] || "Mixed breed";
}
function ageText(m) {
  m = Number(m);
  if (m < 12) return `${m} month${m === 1 ? "" : "s"}`;
  const y = Math.floor(m / 12);
  return `${y} year${y === 1 ? "" : "s"}`;
}

function enrich(p) {
  const pred = model.predict(p);
  const days = Math.max(1, Math.round(pred.days));
  const extra = saved.sponsored[p.id]?.days || 0;
  const covered = Math.min(days, (p.coveredDays || 0) + extra);
  const sponsors = (p.sponsors || 0) + (saved.sponsored[p.id]?.count || 0);
  return { ...p, pred, days, covered, sponsors, goal: careGoal(days, { type: petType(p), dailyCost: DAILY_COST }) };
}

function renderStrip(el, days, covered, just = 0) {
  const n = Math.min(MAX_SQUARES, days);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < n; i++) {
    const sq = document.createElement("i");
    if (i < covered - just) sq.className = "cov";
    else if (i < covered) { sq.className = "just"; sq.style.setProperty("--n", i - (covered - just)); }
    else if (i >= LATE_DAY) sq.className = "late";
    frag.appendChild(sq);
  }
  el.replaceChildren(frag);
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", `${days} expected days, ${covered} covered by sponsors`);
}

function legend() {
  const d = document.createElement("p");
  d.className = "legend";
  d.innerHTML = '<span>day still to cover</span><span class="k-cov">covered by a sponsor</span><span class="k-late">past 100 days</span>';
  return d;
}

function renderHero() {
  const list = pets.map(enrich).sort((a, b) => (b.days - b.covered) - (a.days - a.covered));
  const p = list[0];
  if (!p) return;
  const fig = $("#hero-pet");
  renderStrip($(".strip", fig), p.days, p.covered);
  const cap = $("figcaption", fig);
  cap.innerHTML = "";
  const name = document.createElement("strong");
  name.textContent = `${p.name}, ${breedName(p).toLowerCase()} ${petType(p)}, ${ageText(p.ageMonths)}`;
  const line = document.createElement("span");
  line.textContent = `Expected wait about ${p.days} days. ${p.covered} covered so far; ${rm((p.days - p.covered) * DAILY_COST[petType(p)])} still needed. `;
  const btn = document.createElement("button");
  btn.className = "btn";
  btn.textContent = `Sponsor ${p.name}`;
  btn.addEventListener("click", () => openPet(p.id));
  cap.append(name, line, legend(), btn);
  btn.style.marginTop = "12px";
}

function renderFeed() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  const order = $("#sort").value;
  let list = pets.map(enrich).filter((p) => kind === "all" || petType(p) === kind);
  const sorters = {
    uncovered: (a, b) => (b.days - b.covered) - (a.days - a.covered),
    wait: (a, b) => b.days - a.days,
    name: (a, b) => a.name.localeCompare(b.name),
  };
  list.sort(sorters[order]);
  const ol = $("#tags");
  const shown = showAll ? list : list.slice(0, FIRST_PAGE);
  ol.replaceChildren(...shown.map(tagFor));
  const more = $("#show-all");
  more.hidden = showAll || list.length <= FIRST_PAGE;
  more.textContent = `Show all ${list.length} pets`;
}

let showAll = false;
const FIRST_PAGE = 12;

function tagFor(p) {
  const li = document.createElement("li");
  li.className = "tag";
  const h = document.createElement("h3");
  h.textContent = p.name;
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `${breedName(p)}, ${ageText(p.ageMonths)}, ${labels.states[String(p.state)] || "Malaysia"}`;
  const wait = document.createElement("p");
  wait.className = "wait";
  wait.innerHTML = `Expected wait <b>${p.days} days</b>`;
  if (p.pred.longStay >= 0.5) {
    const flag = document.createElement("span");
    flag.className = "flag";
    flag.textContent = "Likely to wait past 100 days";
    wait.append(flag);
  }
  const strip = document.createElement("div");
  strip.className = "strip";
  renderStrip(strip, p.days, p.covered);
  const goal = document.createElement("p");
  goal.className = "goal";
  const left = Math.max(0, p.days - p.covered);
  goal.innerHTML = `<span>${p.covered} of ${p.days} days covered</span><span>${rm(left * DAILY_COST[petType(p)])} to go</span>`;
  const btn = document.createElement("button");
  btn.className = "btn";
  btn.textContent = left ? `Sponsor ${p.name}` : `${p.name} is fully covered`;
  btn.disabled = !left;
  btn.addEventListener("click", () => openPet(p.id));
  li.append(h, meta, wait, strip, goal, btn);
  return li;
}

function bandsFor(pred) {
  const box = document.createElement("div");
  box.className = "bands";
  box.setAttribute("aria-label", "Chance of each wait band");
  model.classLabels.forEach((label, i) => {
    const row = document.createElement("div");
    const pct = Math.round(pred.proba[i] * 100);
    row.innerHTML = `<span>${label}</span><span class="bar"><i style="width:${pct}%"></i></span><span>${pct}%</span>`;
    box.append(row);
  });
  return box;
}

// ---- sponsorship (test mode) ----

function openPet(id) {
  const base = pets.find((x) => x.id === id);
  if (!base) return;
  const p = enrich(base);
  const dialog = $("#pet-dialog");
  const body = $(".dialog-body", dialog);
  const perDay = DAILY_COST[petType(p)];
  const left = Math.max(0, p.days - p.covered);
  const options = [
    { days: Math.min(7, left) || 7, label: "Cover a week" },
    { days: Math.min(30, left) || 30, label: "Cover a month" },
    { days: left || 30, label: "Cover every remaining day" },
  ];
  body.innerHTML = "";
  const title = document.createElement("h2");
  title.id = "pet-title";
  title.textContent = p.name;
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `${breedName(p)} ${petType(p)}, ${ageText(p.ageMonths)}, ${labels.states[String(p.state)] || "Malaysia"}. ${p.rescuer}.`;
  const desc = document.createElement("p");
  desc.textContent = p.description;
  const why = document.createElement("p");
  why.innerHTML = `The model expects ${p.name} to wait about <b>${p.days} days</b>. At ${rm(perDay)} a day for food and basic vet care, that is ${rm(p.days * perDay)}. ${p.sponsors} sponsor${p.sponsors === 1 ? " has" : "s have"} covered ${p.covered} days.`;
  const strip = document.createElement("div");
  strip.className = "strip strip-lg";
  renderStrip(strip, p.days, p.covered);

  const choices = document.createElement("div");
  choices.className = "choices";
  let chosen = options[0];
  options.forEach((o, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "choice";
    b.setAttribute("aria-pressed", String(i === 0));
    b.innerHTML = `<b>${rm(o.days * perDay)}</b>${o.label} (${o.days} days)`;
    b.addEventListener("click", () => {
      chosen = o;
      choices.querySelectorAll(".choice").forEach((x) => x.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      pay.textContent = `Sponsor ${o.days} days for ${rm(o.days * perDay)} (test mode)`;
    });
    choices.append(b);
  });

  const form = document.createElement("form");
  form.className = "checkout";
  form.noValidate = true;
  form.innerHTML = `
    <label>Email for the receipt <input name="email" type="email" autocomplete="email" required></label>
    <label class="hp" aria-hidden="true">Website <input name="website" tabindex="-1" autocomplete="off"></label>`;
  const pay = document.createElement("button");
  pay.className = "btn";
  pay.type = "submit";
  pay.textContent = `Sponsor ${chosen.days} days for ${rm(chosen.days * perDay)} (test mode)`;
  const msg = document.createElement("p");
  msg.setAttribute("role", "status");
  form.append(pay, msg);
  const opened = Date.now();
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const problem = checkSponsorship(form, opened, chosen.days * perDay);
    if (problem) {
      msg.className = "notice err";
      msg.textContent = problem;
      return;
    }
    record(p.id, chosen.days, chosen.days * perDay);
    const after = enrich(base);
    renderStrip(strip, after.days, after.covered, Math.min(chosen.days, after.covered));
    msg.className = "notice";
    msg.textContent = `Sponsored in test mode. ${after.name}'s next ${chosen.days} days are covered. No money moved.`;
    pay.disabled = true;
    renderFeed();
    renderHero();
  });

  body.append(title, meta, why, strip, legend(), bandsFor(p.pred), desc, choices, form);
  if (!left) {
    choices.remove();
    form.remove();
    const done = document.createElement("p");
    done.className = "notice";
    done.textContent = `Every expected day for ${p.name} is covered. Thank you, sponsors.`;
    body.append(done);
  }
  dialog.showModal();
}

/** Abuse safeguards that cost nothing to run: honeypot, fill time, rate limit, sane amounts. */
function checkSponsorship(form, opened, amount) {
  const data = new FormData(form);
  if (String(data.get("website") || "").trim()) return "This sponsorship could not be accepted.";
  if (Date.now() - opened < MIN_FILL_MS) return "That was quicker than a person can fill the form. Please try again.";
  const email = String(data.get("email") || "").trim();
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email)) return "Enter an email address for the receipt, such as name@example.com.";
  if (amount < 5 || amount > 2000) return "Sponsorships run from RM 5 to RM 2,000 at a time.";
  const now = Date.now();
  saved.times = (saved.times || []).filter((t) => now - t < RATE_LIMIT.windowMs);
  if (saved.times.length >= RATE_LIMIT.count) return "Too many sponsorships from this browser in 10 minutes. Try again later.";
  return "";
}

function record(id, days, amount) {
  const s = saved.sponsored[id] || { days: 0, count: 0, amount: 0 };
  saved.sponsored[id] = { days: s.days + days, count: s.count + 1, amount: s.amount + amount };
  saved.times = [...(saved.times || []), Date.now()];
  store.write(saved);
}

// ---- rescuer checker ----

function fillSelect(select, entries, selected) {
  select.replaceChildren(...entries.map(([value, text]) => {
    const o = document.createElement("option");
    o.value = value;
    o.textContent = text;
    if (String(value) === String(selected)) o.selected = true;
    return o;
  }));
}

function setupChecker() {
  const form = $("#listing");
  const breeds = () => Object.entries(form.type.value === "cat" ? labels.catBreeds : labels.dogBreeds);
  fillSelect(form.breed1, breeds(), form.type.value === "cat" ? 266 : 307);
  fillSelect(form.color1, Object.entries(labels.colors), 1);
  fillSelect(form.state, Object.entries(labels.states), 41326);
  form.type.addEventListener("change", () => fillSelect(form.breed1, breeds(), form.type.value === "cat" ? 266 : 307));
  const update = () => renderCheck(Object.fromEntries(new FormData(form)));
  form.addEventListener("input", update);
  form.addEventListener("change", update);
  update();
}

function renderCheck(pet) {
  const out = $("#listing-result");
  const pred = model.predict(pet);
  const days = Math.max(1, Math.round(pred.days));
  const type = pet.type === "cat" ? "cat" : "dog";
  out.innerHTML = "";
  const big = document.createElement("p");
  big.className = "big";
  big.textContent = `${days} days`;
  const band = document.createElement("p");
  band.className = "band";
  band.textContent = `Expected wait. Most likely band: ${pred.band}. Chance of waiting past 100 days: ${Math.round(pred.longStay * 100)}%.`;
  const strip = document.createElement("div");
  strip.className = "strip";
  renderStrip(strip, days, 0);
  const goal = document.createElement("p");
  goal.textContent = `Care goal while waiting: ${rm(days * DAILY_COST[type])} at ${rm(DAILY_COST[type])} a day.`;
  const tipsTitle = document.createElement("h3");
  tipsTitle.textContent = "Changes that shorten the wait";
  const tips = document.createElement("ul");
  tips.className = "tips";
  const list = model.whatIf(pet).slice(0, 4);
  if (!list.length) {
    const li = document.createElement("li");
    li.textContent = "This listing already has what the model looks for.";
    tips.append(li);
  }
  list.forEach((t) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${t.label}</span><b>${Math.round(t.daysSaved)} day${Math.round(t.daysSaved) === 1 ? "" : "s"} sooner</b>`;
    tips.append(li);
  });
  const note = document.createElement("p");
  note.className = "fine";
  note.textContent = "Estimates from listing patterns, not promises: a real person still has to fall in love.";
  out.append(big, band, strip, goal, bandsFor(pred), tipsTitle, tips, note);
}

function renderModelCard(sizeKb) {
  const m = model.json.metrics || {};
  const rows = [
    ["Trained on", `${(model.json.trained_rows || 0).toLocaleString("en-MY")} PetFinder.my listings`],
    ["Spots likely 100+ day waits (AUC)", m.long_stay_auc?.toFixed(2)],
    ["Wait-band agreement (QWK)", m.qwk?.toFixed(2)],
    ["Typical error in days", m.days_mae ? `${Math.round(m.days_mae)} days` : ""],
  ];
  const dl = $("#model-card dl");
  dl.replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v || "n/a";
    return [dt, dd];
  }));
  document.querySelectorAll("[data-trained-rows]").forEach((el) => (el.textContent = (model.json.trained_rows || 0).toLocaleString("en-MY")));
  document.querySelectorAll("[data-model-size]").forEach((el) => (el.textContent = `${sizeKb} KB`));
}

async function main() {
  const [modelRes, petsRes, labelsRes] = await Promise.all([
    fetch("model/model.json"), fetch("data/pets.json"), fetch("data/labels.json"),
  ]);
  const modelText = await modelRes.text();
  model = new WaitModel(JSON.parse(modelText));
  pets = (await petsRes.json()).pets;
  labels = await labelsRes.json();
  renderModelCard(Math.round(modelText.length / 1024));
  renderHero();
  renderFeed();
  document.querySelectorAll('input[name="kind"]').forEach((r) => r.addEventListener("change", renderFeed));
  $("#sort").addEventListener("change", renderFeed);
  $("#show-all").addEventListener("click", () => { showAll = true; renderFeed(); });
  setupChecker();
}

main().catch((err) => {
  const box = document.createElement("p");
  box.className = "notice err";
  box.textContent = `The page could not load its model or listings (${err.message}). Reload to try again.`;
  document.querySelector("main").prepend(box);
});
