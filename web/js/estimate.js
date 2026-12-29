import { curves } from "./charts.js";
import { clamp, count, find, html, loadJson, middle, percent } from "./kit.js";
import { onLanguage, pick, say } from "./language.js";
import { picker } from "./picker.js";
import { layPlan, legend } from "./plan.js";

const USES = { home: ["سكني", "Residential"], shop: ["تجاري", "Commercial"], farm: ["زراعي", "Agricultural"] };
const TRUST = [
  ["ثقة عالية", "High confidence"],
  ["ثقة جيدة", "Good confidence"],
  ["ثقة متوسطة", "Medium confidence"],
  ["ثقة منخفضة", "Low confidence"],
];
const START = { city: "جدة", district: "الفيحاء" };
const uses = [...document.getElementsByName("use")];
const [{ areas, cities }, { tiers }] = await Promise.all([loadJson("data/cities.json"), loadJson("data/home.json")]);
const chosen = { city: cities.find(({ city }) => city[0] === START.city), district: START.district, use: "home", area: 375 };
const ruler = [Math.log(areas[0]), Math.log(areas.at(-1))];
let places = {};
let edited = false;

function between(values) {
  const next = Math.max(1, areas.findIndex((area) => area >= chosen.area));
  const part = Math.log(chosen.area / areas[next - 1]) / Math.log(areas[next] / areas[next - 1]);
  return Math.exp(Math.log(values[next - 1]) * (1 - part) + Math.log(values[next]) * part);
}

function neat(value) {
  const step = value >= 1000 ? 10 : value >= 100 ? 5 : 1;
  return Math.round(value / step) * step;
}

const round = (value) => (value >= 1e6 ? Math.round(value / 1e4) * 1e4 : Math.round(value / 1e3) * 1e3);

function answer() {
  const place = places[chosen.district][chosen.use];
  const [low, meter, high] = [place.low, place.meter, place.high].map((values) => neat(between(values)));
  const nearest = areas.reduce((best, area, i) => (Math.abs(area - chosen.area) < Math.abs(areas[best] - chosen.area) ? i : best), 0);
  const level = place.tier[nearest];
  const { median_error: error } = tiers[level];

  find("place").textContent = say(
    `${USES[chosen.use][0]}، حي ${chosen.district}، ${chosen.city.city[0]}`,
    `${USES[chosen.use][1]}, ${chosen.district}, ${chosen.city.city[1]}`,
  );
  find("meter").textContent = count(meter);
  find("low").textContent = count(low);
  find("high").textContent = count(high);
  const spot = (Math.log(meter / low) / Math.log(high / low)) * 100;
  find("needle").style.left = `${clamp(spot, 4, 96)}%`;
  find("total").textContent = say(
    `عقار مساحته ${count(chosen.area)} م² بهذا السعر يساوي قرابة ${count(round(meter * chosen.area))} ريال، من ${count(round(low * chosen.area))} إلى ${count(round(high * chosen.area))}.`,
    `At this price a ${count(chosen.area)} m² property comes to about ${count(round(meter * chosen.area))} SAR, between ${count(round(low * chosen.area))} and ${count(round(high * chosen.area))}.`,
  );
  find("trust").dataset.level = level;
  find("trust-name").textContent = pick(TRUST[level]);
  find("trust-text").textContent = say(
    `في الاختبار كان الخطأ في نصف التقديرات من هذه الدرجة أقل من ${percent(error)}.${level === 3 ? " الصفقات هنا قليلة أو متباعدة الأسعار، فاعتمد على النطاق لا على الرقم." : ""}`,
    `In the test, half of the estimates at this level were off by less than ${percent(error)}.${level === 3 ? " Sales here are few or far apart in price, so rely on the range, not the number." : ""}`,
  );
  return place;
}

function drawSales(place) {
  const holder = find("sales");
  const prices = place.sales.map((sale) => sale[2]);
  const centre = middle(prices);
  const span = [centre / 2, centre * 2];
  const small = holder.clientWidth < 560;
  layPlan(holder, place.sales, { deep: small ? 54 : 74, perRow: small ? 6 : 12, prices: span, label: say("آخر الصفقات", "Latest sales") });
  legend(find("sales-legend"), span.map(neat));
}

function drawHistory(place) {
  const { history } = place;
  const values = history.map(([, meter]) => meter);
  const top = Math.max(...values) * 1.15;
  const step = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].find((size) => top / size <= 6) ?? 50000;
  const ticks = Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step);
  const years = history.map(([name], i) => [name.slice(0, 4), i]).filter(([year], i, all) => !i || all[i - 1][0] !== year);
  const gap = history.length / (find("history").clientWidth / 48);
  const shown = years.filter(([, i], at) => !at || i - years[at - 1][1] >= gap);
  curves(find("history"), {
    label: say("وسيط سعر المتر في كل ربع", "Median price per m² by quarter"), dots: history.length < 30, format: count, height: 260, names: history.map(([name]) => name.replace("-", " Q")),
    x: { span: [-0.4, Math.max(1, history.length - 0.6)], ticks: shown.map(([, i]) => i), format: (i) => history[i][0].slice(0, 4), name: "" },
    y: { span: [0, top], ticks, format: count, name: say("ريال للمتر", "SAR per m²") },
    series: [{ name: "", points: values.map((value, i) => [i, value]) }],
    pad: { left: 56 },
  });
}

function remember() {
  const address = new URL(location);
  for (const [name, value] of Object.entries({ ...chosen, city: chosen.city.id })) address.searchParams.set(name, value);
  history.replaceState(null, "", address);
}

function show({ redraw = true } = {}) {
  find("city").value = pick(chosen.city.city);
  find("district").value = chosen.district;
  const available = places[chosen.district];
  if (!available[chosen.use]) chosen.use = Object.keys(available)[0];
  for (const input of uses) {
    input.disabled = !available[input.value];
    input.checked = input.value === chosen.use;
  }
  const place = answer();
  if (redraw) {
    drawSales(place);
    drawHistory(place);
  }
  if (edited) remember();
}

async function openCity(city, district) {
  places = await loadJson(`data/cities/${city.id}.json`);
  chosen.city = city;
  chosen.district = places[district] ? district : city.districts.reduce((best, name) => (busy(name) > busy(best) ? name : best));
  show();
}

const busy = (name) => Object.values(places[name]).reduce((sum, { history }) => sum + history.reduce((all, [, , n]) => all + n, 0), 0);

function setArea(value, from) {
  chosen.area = clamp(Math.round(value) || areas[0], areas[0], areas.at(-1));
  if (from !== "number") find("area").value = chosen.area;
  if (from !== "slider") find("area-slide").value = ((Math.log(chosen.area) - ruler[0]) / (ruler[1] - ruler[0])) * 1000;
}

function areaChanged(value, from) {
  edited = true;
  setArea(value, from);
  show({ redraw: false });
}

function listen() {
  const cityOptions = () => cities.map((city) => ({ label: pick(city.city), note: pick(city.region), search: city.city.join(" "), city })).sort((a, b) => b.city.districts.length - a.city.districts.length);
  const districtOptions = () => chosen.city.districts.map((name) => ({ label: name, name }));
  picker(find("city"), find("cities"), cityOptions, ({ city }) => {
    edited = true;
    openCity(city);
  });
  picker(find("district"), find("districts"), districtOptions, ({ name }) => {
    edited = true;
    chosen.district = name;
    show();
  });
  for (const id of ["city", "district"]) {
    find(id).addEventListener("blur", () => (find(id).value = id === "city" ? pick(chosen.city.city) : chosen.district));
  }
  for (const input of uses) {
    input.addEventListener("change", () => {
      edited = true;
      chosen.use = input.value;
      show();
    });
  }
  find("area").addEventListener("input", (event) => Number(event.target.value) >= areas[0] && areaChanged(Number(event.target.value), "number"));
  find("area").addEventListener("change", (event) => areaChanged(Number(event.target.value)));
  find("area-slide").addEventListener("input", (event) => {
    const value = Math.exp(ruler[0] + (event.target.value / 1000) * (ruler[1] - ruler[0]));
    areaChanged(value > 1000 ? Math.round(value / 50) * 50 : Math.round(value / 5) * 5, "slider");
  });
  find("form").addEventListener("submit", (event) => event.preventDefault());
}

const asked = new URLSearchParams(location.search);
if (USES[asked.get("use")]) chosen.use = asked.get("use");
setArea(Number(asked.get("area")) || chosen.area);
listen();
const city = asked.has("city") ? cities.find(({ id }) => id === Number(asked.get("city"))) : undefined;
await openCity(city ?? chosen.city, asked.get("district") ?? (city ? undefined : START.district));
onLanguage(show);
