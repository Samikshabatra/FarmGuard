"use strict";
// FarmGuard dashboard. Data comes from src/farmguard/edge/console.py.

const $ = (id) => document.getElementById(id);
const NAMES = {
  elephant: "Elephant", deer: "Deer", human: "Human",
  empty: "Nothing found", other_animal: "Other animal",
};
const ANIMALS = ["elephant", "deer", "human"];
const name = (label) => NAMES[label] || label;
const pct = (p) => `${(p * 100).toFixed(1)}%`;
const keyOf = (e) => `${e.session}/${e.event}`;
// Without an alert the system said "nothing", whatever the last photo looked like.
const verdict = (e) => (e.alert ? e.label : "empty");

const pad = (n) => String(n).padStart(2, "0");
const dayKey = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
const dateOf = (e) => new Date(e.ts * 1000);
const dayOf = (e) => dayKey(dateOf(e));
const fromKey = (k) => new Date(`${k}T00:00:00`);
const longDay = (d) =>
  d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
const clock = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
const fullTime = (d) => `${longDay(d)}  ${clock(d)}:${pad(d.getSeconds())}`;

// Build an element. Strings become text nodes, so nothing from the logs is read as HTML.
function build(node, props, kids) {
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v != null) node.setAttribute(k, v);
  }
  node.append(...kids.flat().filter((x) => x != null));
  return node;
}
const el = (tag, props = {}, ...kids) => build(document.createElement(tag), props, kids);
const svg = (tag, props = {}, ...kids) =>
  build(document.createElementNS("http://www.w3.org/2000/svg", tag), props, kids);
const icon = (id) => svg("svg", { "aria-hidden": "true" }, svg("use", { href: `#i-${id}` }));

let state = null;
let events = [];
let version = null;
let day = null; // null = today
let eventsDay = ""; // "" = all days
let view = "live";
let kind = "all";
let period = null; // days shown in Analytics; null = the whole history
let open = { list: [], i: 0 };

const historyDays = () => state.site.history_days || 30; // configs/site.yaml
function lastDays(n) {
  return Array.from({ length: n }, (_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (n - 1 - i));
    return dayKey(d);
  });
}

// ---- settings -------------------------------------------------------------------------------

const prefs = { mono: true, guide: true, ...JSON.parse(localStorage.getItem("farmguard") || "{}") };
const named = (k) => prefs[k] || state?.site[k] || "";

function applyPrefs() {
  document.body.classList.toggle("mono", prefs.mono);
  $("initials").textContent = named("initials");
  $("place").textContent = `${named("field")}  /  ${named("camera")}`;
  placeGuide();
}
$("open-settings").onclick = () => {
  for (const input of $("settings").querySelectorAll("input")) {
    if (input.type === "checkbox") input.checked = prefs[input.name];
    else input.value = named(input.name);
  }
  $("settings").showModal();
};
$("settings").addEventListener("input", ({ target: t }) => {
  // An emptied name falls back to configs/site.yaml.
  prefs[t.name] = t.type === "checkbox" ? t.checked : t.value.trim();
  localStorage.setItem("farmguard", JSON.stringify(prefs));
  applyPrefs();
});

// ---- notes: acknowledged, saved, reviewed ---------------------------------------------------

function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => ($("toast").hidden = true), 6000);
}
async function note(list, changes) {
  for (const e of [list].flat()) {
    try {
      const r = await fetch("/api/note", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session: e.session, event: e.event, ...changes }),
      });
      const body = await r.json();
      if (!r.ok) throw new Error(body.error);
      e.note = body;
      const current = events.find((x) => keyOf(x) === keyOf(e));
      if (current) current.note = body;
    } catch {
      toast("Not saved. Check that the dashboard is still running, then try again.");
      break;
    }
  }
  render();
}
function markSave(button, e) {
  button.setAttribute("aria-pressed", String(!!e.note.saved));
  button.setAttribute("aria-label", e.note.saved ? "Remove from saved" : "Save event");
  button.onclick = () => note(e, { saved: !e.note.saved });
  return button;
}

// ---- monitor --------------------------------------------------------------------------------

const openWarnings = () =>
  events.filter((e) => e.session === state?.session.id && e.alert && e.level >= 2 && !e.note.ack);

function statusText(s) {
  const thinking = /thinking on frame (\d+)\/(\d+)/.exec(s);
  if (thinking) return `Checking photo ${thinking[1]} of ${thinking[2]}`;
  const seen = /: (\w+) p=/.exec(s);
  if (seen) return `Last photo: ${name(seen[1]).toLowerCase()}`;
  if (s.includes("hold still")) return "Motion seen, hold still";
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// The guide box is a share of the whole camera picture; the panel crops that picture (cover).
function placeGuide() {
  const roi = state?.live.roi ?? 1;
  const img = $("feed");
  const on = prefs.guide && roi < 1 && !img.hidden && img.naturalWidth > 0;
  $("roi").hidden = !on;
  if (!on) return;
  const box = $("camera").getBoundingClientRect();
  const scale = Math.max(box.width / img.naturalWidth, box.height / img.naturalHeight) * roi;
  $("roi").style.width = `${img.naturalWidth * scale}px`;
  $("roi").style.height = `${img.naturalHeight * scale}px`;
}
addEventListener("resize", placeGuide);

function renderLive() {
  const { live, session } = state;
  const online = live.online && live.frame_age !== null && live.frame_age < 5;
  $("cam-state").classList.toggle("on", online);
  $("cam-state").lastElementChild.textContent = online ? "Camera online" : "Camera offline";

  const feed = $("feed");
  const showing = online && view === "live";
  if (showing && !feed.getAttribute("src")) feed.src = `${session.view_url}clean`;
  if (!online) feed.removeAttribute("src"); // connect again when the camera is back
  feed.hidden = !showing;
  $("offline").hidden = online || view !== "live";
  $("status").textContent = showing ? statusText(live.status) : "";
  $("camera").classList.toggle("alert", showing && (live.alert?.level ?? 0) >= 2);
  placeGuide();
}

function drawWarning(list) {
  const e = list[0];
  if (e) {
    const flag = svg("svg", { viewBox: "0 0 24 22", "aria-hidden": "true" }, svg("path", { d: "M12 0 24 22H0z" }));
    $("warning").replaceChildren(
      el("p", { class: "flag on" }, flag, "Active warning"),
      el("h2", {}, `${name(e.label)} detected`),
      el("p", { class: "conf" }, `${pct(e.p)} confidence`),
      el("div", { class: "actions" },
        el("button", { class: "primary", onclick: () => note(e, { ack: true }) }, "Acknowledge"),
        markSave(el("button", { class: "icon save" }, icon("save")), e)),
      ...(list.length > 1
        ? [el("button", { class: "plain", onclick: () => note(list, { ack: true }) }, `Acknowledge all ${list.length} warnings`)]
        : []));
  } else {
    const last = events.find((x) => x.alert);
    const today = last && dayOf(last) === dayKey(new Date());
    $("warning").replaceChildren(
      el("p", { class: "flag" }, el("i"), "No open warnings"),
      el("h2", {}, "All clear"),
      el("p", { class: "conf" }, last
        ? `Last seen: ${name(last.label).toLowerCase()}, ${clock(dateOf(last))}${today ? "" : ` on ${longDay(dateOf(last))}`}`
        : "Nothing seen yet"));
  }
}

function renderWarning() {
  const list = openWarnings();
  const e = list[0];
  // Redraw only on change, so the buttons keep keyboard focus.
  const key = JSON.stringify([dayKey(new Date()), list.length, e || events.find((x) => x.alert)]);
  if (renderWarning.key !== key) drawWarning(list);
  renderWarning.key = key;
  if (!e?.photo) view = "live";
  $("view-switch").hidden = !e?.photo;
  for (const b of $("view-switch").children) b.setAttribute("aria-pressed", String(b.dataset.view === view));
  $("still").hidden = view !== "photo";
  if (view === "photo" && $("still").getAttribute("src") !== e.photo) {
    $("still").src = e.photo;
    $("still").alt = `${name(e.label)} at ${clock(dateOf(e))}`;
  }
  tick();
}
$("view-switch").onclick = ({ target }) => {
  if (!target.dataset.view) return;
  view = target.dataset.view;
  renderWarning();
  renderLive();
};
function tick() {
  const shown = view === "photo" ? openWarnings()[0] : null;
  $("clock").textContent = fullTime(shown ? dateOf(shown) : new Date());
}

const thumb = (e) =>
  e.photo ? el("img", { class: "thumb", src: e.photo, alt: "", loading: "lazy" }) : el("span", { class: "thumb" });

function strip(id, list) {
  const frames = list.flatMap((e) => e.frames);
  // Newest run only: earlier runs may have used the laptop, which is far faster than the board.
  const timed = list.filter((e) => e.session === list[0].session).flatMap((e) => e.frames);
  const ms = timed.reduce((sum, f) => sum + f.us, 0) / 1000 / (timed.length || 1);
  const seen = list.filter((e) => e.alert);
  const cells = [
    ["Frames processed", frames.length.toLocaleString("en-GB")],
    ["Events", seen.length],
    ["Warnings", seen.filter((e) => e.level >= 2).length],
    ["Avg. latency", frames.length ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms` : "No data"],
  ];
  $(id).replaceChildren(...cells.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v))));
}

function renderMonitor() {
  const today = dayKey(new Date());
  const shown = day || today;
  $("day").value = shown;
  $("day").max = today;
  $("day").min = lastDays(historyDays())[0];
  $("day-text").textContent = longDay(fromKey(shown));
  const list = events.filter((e) => dayOf(e) === shown);
  const seen = list.filter((e) => e.alert);
  $("recent").replaceChildren(...(seen.length
    ? seen.slice(0, 3).map((e, i) => el("li", {}, el("button", { onclick: () => openReview(seen, i) },
        thumb(e), el("b", {}, name(e.label)), el("time", {}, clock(dateOf(e))), icon("go"))))
    : [el("li", { class: "none" }, shown === today
        ? "Nothing seen today yet. Events appear here as soon as the camera sees an animal or a person."
        : "Nothing was seen on this day. Pick another day above.")]));
  $("more").hidden = seen.length <= 3;
  $("more").textContent = `See all ${seen.length} events`;
  $("more").onclick = () => { eventsDay = shown; };
  strip("strip", list);
  renderWarning();
  renderLive();
}
$("day").onchange = ({ target }) => {
  day = target.value && target.value !== dayKey(new Date()) ? target.value : null;
  renderMonitor();
};
$("full").onclick = () =>
  document.fullscreenElement ? document.exitFullscreen() : $("camera").requestFullscreen();

// ---- events ---------------------------------------------------------------------------------

function choices(id, options, value, pick) {
  $(id).replaceChildren(...options.map(([k, text]) =>
    el("button", { "aria-pressed": String(k === value), onclick: () => pick(k) }, text)));
}
function subline(e) {
  const r = e.note.review;
  if (!r) return el("p", { class: "sub" }, `${pct(e.p)} confidence`);
  if (r === verdict(e)) return el("p", { class: "sub" }, "You confirmed this");
  return el("p", { class: "sub bad" }, `You said: ${r === "empty" ? "nothing" : name(r).toLowerCase()}`);
}
function renderEvents() {
  const days = [...new Set(events.map(dayOf))];
  if (eventsDay && !days.includes(eventsDay)) eventsDay = "";
  $("events-day").replaceChildren(el("option", { value: "" }, "All days"),
    ...days.map((d) => el("option", { value: d }, longDay(fromKey(d)))));
  $("events-day").value = eventsDay;
  $("events-day-text").textContent = eventsDay ? longDay(fromKey(eventsDay)) : "All days";
  choices("kind", [["all", "All"], ...ANIMALS.map((a) => [a, name(a)]), ["none", "No alert"]], kind,
    (k) => { kind = k; renderEvents(); });

  const saved = $("only-saved").checked;
  const list = events.filter((e) =>
    (!eventsDay || dayOf(e) === eventsDay) && (!saved || e.note.saved) &&
    (kind === "none" ? !e.alert : e.alert && (kind === "all" || e.label === kind)));
  $("events-count").textContent = list.length === 1 ? "1 event" : `${list.length} events`;
  const groups = new Map();
  list.forEach((e, i) => groups.set(dayOf(e), [...(groups.get(dayOf(e)) || []), i]));
  $("wall").replaceChildren(...[...groups].flatMap(([k, items]) => [
    el("h2", {}, longDay(fromKey(k))),
    el("div", { class: "wall" }, items.map((i) => {
      const e = list[i];
      return el("button", { onclick: () => openReview(list, i) }, thumb(e),
        el("div", { class: "row" }, el("b", {}, name(e.label)), el("time", {}, clock(dateOf(e)))),
        subline(e));
    })),
  ]));
  if (!list.length) {
    $("wall").append(el("p", { class: "none" }, saved
      ? "No saved events here. Open an event and press the bookmark to save it."
      : "No events match. Choose another day or animal."));
  }
}
$("events-day").onchange = ({ target }) => { eventsDay = target.value; renderEvents(); };
$("only-saved").onchange = renderEvents;

// ---- review dialog --------------------------------------------------------------------------

function openReview(list, i) {
  open = { list, i };
  renderReview();
  $("review").showModal();
}
function renderReview() {
  const e = open.list[open.i];
  if (e.photo) $("review-img").src = e.photo;
  $("review-img").hidden = !e.photo;
  $("review-img").alt = `Camera photo: ${name(e.label)}`;
  $("review-title").textContent = e.alert ? `${name(e.label)} detected` : "No alert";
  $("review-when").textContent = fullTime(dateOf(e)).replace("  ", ", ");
  $("votes").replaceChildren(...e.frames.map((f, i) =>
    el("li", {}, el("span", {}, `Photo ${i + 1}`), el("b", {}, name(f.label)), el("em", {}, pct(f.p)))));
  const r = e.note.review;
  $("verdict").replaceChildren(
    el("h3", {}, "What was really there?"),
    el("div", { class: "choices" }, [...ANIMALS, "empty"].map((a) =>
      el("button", { "aria-pressed": String(r === a), onclick: () => note(e, { review: r === a ? null : a }) },
        a === "empty" ? "Nothing" : name(a)))),
    el("p", {}, !r ? "Your answer is counted in Analytics."
      : r === verdict(e) ? "The model was right. Counted in Analytics." : "The model was wrong. Counted in Analytics."));
  $("newer").disabled = open.i === 0;
  $("older").disabled = open.i >= open.list.length - 1;
  markSave($("review-save"), e);
}
function step(n) {
  if (!open.list[open.i + n]) return;
  open.i += n;
  renderReview();
}
$("newer").onclick = () => step(-1);
$("older").onclick = () => step(1);
$("review").addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") step(-1);
  if (e.key === "ArrowRight") step(1);
});
for (const d of document.querySelectorAll("dialog")) {
  d.addEventListener("click", (e) => {
    if (e.target === d || e.target.closest("[data-close]")) d.close();
  });
}

// ---- analytics ------------------------------------------------------------------------------

function tips(value, what) {
  const show = (ev) => {
    const tip = $("tip");
    tip.replaceChildren(el("b", {}, value), what);
    tip.hidden = false;
    const r = ev.currentTarget.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(Math.max(8, r.x + r.width / 2 - t.width / 2), innerWidth - t.width - 8)}px`;
    tip.style.top = `${Math.max(8, r.y - t.height - 8)}px`;
  };
  const hide = () => { $("tip").hidden = true; };
  return {
    onpointerenter: show, onfocus: show, onpointerleave: hide, onblur: hide,
    tabindex: "0", "aria-label": `${what}: ${value}`,
  };
}
const visits = (n) => (n === 1 ? "1 visit" : `${n} visits`);

// One row of columns per animal on the same scale, so no colour key is needed.
function drawPerDay(seen, days) {
  const W = 620, left = 84, rowH = 92, top = 18, plot = 62;
  const data = ANIMALS.map((a) => days.map((d) => seen.filter((e) => e.label === a && dayOf(e) === d).length));
  const max = Math.max(1, ...data.flat());
  const slot = (W - left) / days.length;
  const bar = Math.min(24, slot * 0.7);
  const root = svg("svg", { viewBox: `0 0 ${W} ${rowH * 3 + 22}`, role: "group", "aria-label": "Visits per day" });
  data.forEach((row, r) => {
    const base = r * rowH + top + plot;
    root.append(svg("text", { class: "name", x: 0, y: base }, name(ANIMALS[r])),
      svg("line", { x1: left, x2: W, y1: base + 0.5, y2: base + 0.5, stroke: "#c9c9c9" }));
    const peak = Math.max(...row);
    row.forEach((n, i) => {
      const x = left + slot * i + (slot - bar) / 2;
      const h = (n / max) * plot;
      if (n) {
        const k = Math.min(4, h);
        root.append(svg("path", {
          fill: "#0d0d0d",
          d: `M${x} ${base}v${k - h}q0 ${-k} ${k} ${-k}h${bar - 2 * k}q${k} 0 ${k} ${k}v${h - k}z`,
        }));
        if (n === peak && row.indexOf(peak) === i) {
          root.append(svg("text", { class: "val", x: x + bar / 2, y: base - h - 5, "text-anchor": "middle" }, n));
        }
      }
      root.append(svg("rect", {
        class: "hit", x: left + slot * i, y: base - plot - 14, width: slot, height: plot + 14,
        ...tips(visits(n), `${name(ANIMALS[r])}, ${longDay(fromKey(days[i]))}`),
      }));
    });
  });
  const every = Math.ceil(days.length / 7);
  days.forEach((d, i) => {
    if ((days.length - 1 - i) % every) return;
    root.append(svg("text", { x: left + slot * (i + 0.5), y: rowH * 3 + 12, "text-anchor": "middle" },
      fromKey(d).toLocaleDateString("en-GB", { day: "numeric", month: "short" })));
  });
  $("per-day").replaceChildren(root);
}

// Darker = more visits in that hour.
function drawPerHour(seen) {
  const count = ANIMALS.map((a) => Array.from({ length: 24 }, (_, h) =>
    seen.filter((e) => e.label === a && dateOf(e).getHours() === h).length));
  const max = Math.max(0, ...count.flat());
  const shade = (n) => {
    const v = n ? Math.round(200 - 187 * (n / max)) : 240;
    return `background:rgb(${v} ${v} ${v})`;
  };
  const columns = [el("col", { style: "width:84px" }), ...Array.from({ length: 24 }, () => el("col"))];
  $("per-hour").replaceChildren(
    el("table", { class: "hours" },
      el("colgroup", {}, columns),
      el("tbody", {}, count.map((row, r) => el("tr", {},
        el("th", { scope: "row", class: "who" }, name(ANIMALS[r])),
        row.map((n, h) => el("td", {
          style: shade(n), ...tips(visits(n), `${name(ANIMALS[r])}, ${pad(h)}:00 to ${pad(h)}:59`),
        }))))),
      el("tfoot", {}, el("tr", {}, el("td", { style: "height:auto" }),
        [0, 6, 12, 18].map((h) => el("th", { colspan: "6" }, `${pad(h)}:00`))))),
    el("p", { class: "none" }, max
      ? `Darker means more visits. Most for one animal in one hour: ${max}.`
      : "No visits in this period."));
}

function sessionStart(id) {
  const m = /(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)/.exec(id);
  return `${longDay(new Date(+m[1], m[2] - 1, +m[3]))}, ${m[4]}:${m[5]}`;
}
function renderAnalytics() {
  const all = historyDays();
  choices("period", [[1, "Today"], [all, `Last ${all} days`]], period ?? all,
    (k) => { period = k; renderAnalytics(); });
  const days = lastDays(period ?? all);
  const list = events.filter((e) => dayOf(e) >= days[0]);
  const seen = list.filter((e) => e.alert);
  strip("totals", list);
  drawPerDay(seen, days);
  drawPerHour(seen);

  const checked = list.filter((e) => e.note.review);
  const right = checked.filter((e) => e.note.review === verdict(e));
  $("checks").replaceChildren(checked.length
    ? el("p", {}, `The model was right in ${right.length} of ${checked.length} checked ${checked.length === 1 ? "event" : "events"}.`)
    : el("p", { class: "none" }, "No events checked in this period. Open an event and answer “What was really there?” to measure the model in your own field."));

  const s = state.session;
  const facts = s.model
    ? [["Model", s.model], ["Runs on", s.backend === "serial" ? "ESP32 board" : "This laptop"],
       ["Picture size", `${s.size} × ${s.size} pixels, black and white`], ["Started", sessionStart(s.id)]]
    : [["Model", "No session yet"]];
  $("facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
}

// ---- pages and polling ----------------------------------------------------------------------

const PAGES = { monitor: renderMonitor, events: renderEvents, analytics: renderAnalytics };
const page = () => (location.hash.slice(2) in PAGES ? location.hash.slice(2) : "monitor");

function render() {
  if (!state) return;
  PAGES[page()]();
  if ($("review").open) renderReview();
}
function route() {
  for (const p of Object.keys(PAGES)) $(p).hidden = p !== page();
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash === `#/${page()}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  $("tip").hidden = true;
  if (page() !== "monitor") $("feed").removeAttribute("src"); // stop the video while it is not shown
  scrollTo(0, 0);
  render();
}
addEventListener("hashchange", route);

async function poll() {
  try {
    const next = await (await fetch("/api/state")).json();
    const first = !state;
    state = next;
    if (first) applyPrefs();
    if (next.version !== version) {
      events = await (await fetch("/api/events")).json();
      version = next.version;
      render();
    }
    if (page() === "monitor") renderLive();
  } catch {
    $("cam-state").classList.remove("on");
    $("cam-state").lastElementChild.textContent = "Dashboard not reachable";
  }
  setTimeout(poll, 1000);
}
setInterval(tick, 1000);
$("feed").addEventListener("load", placeGuide);
route();
poll();
