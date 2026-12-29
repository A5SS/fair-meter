import { drawIn } from "./charts.js";
import { say } from "./language.js";
import { count, find, html, onceVisible, shade, shades, still, svg } from "./kit.js";

const PRICES = [1500, 12000];
const PLAY = 3200;

function rowsFor(sales, width, perRow) {
  const rows = Math.max(2, Math.round(sales.length / perRow));
  const target = sales.reduce((sum, [, area]) => sum + area, 0) / rows;
  const result = [[]];
  let filled = 0;
  for (const sale of sales) {
    if (filled >= target && result.length < rows) {
      result.push([]);
      filled = 0;
    }
    result.at(-1).push(sale);
    filled += sale[1];
  }
  return result.map((row) => {
    const street = Math.min(14, width / 50);
    const room = width - street;
    const whole = row.reduce((sum, [, area]) => sum + area, 0);
    let x = 0;
    return row.map((sale, i) => {
      if (i === Math.floor(row.length / 2)) x += street;
      const wide = (sale[1] / whole) * room;
      const spot = { sale, x, wide };
      x += wide;
      return spot;
    });
  });
}

export function layPlan(holder, sales, { deep, perRow, prices, label }) {
  const width = holder.clientWidth;
  const rows = rowsFor(sales, width, perRow);
  const street = 14;
  const height = rows.length * deep + (Math.ceil(rows.length / 2) - 1) * street;
  const root = svg("svg", { width: "100%", height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  const nodes = [];
  rows.forEach((row, r) => {
    const y = r * deep + Math.floor(r / 2) * street;
    for (const { sale, x, wide } of row) {
      const [when, area, meter] = sale;
      const node = svg("rect", { class: "parcel sold", x, y, width: Math.max(1, wide), height: deep });
      node.dataset.color = shade(meter, prices);
      node.style.fill = node.dataset.color;
      node.dataset.tip = `${when}\n${count(area)} ${say("م²", "m²")}\n${count(meter)} ${say("ريال للمتر", "SAR per m²")}`;
      root.append(node);
      nodes.push(node);
    }
  });
  holder.replaceChildren(root);
  return nodes;
}

export function legend(holder, [low, high]) {
  const swatches = html("b", { "aria-hidden": "true" }, ...shades.map((color) => html("i", { style: `background: ${color}` })));
  holder.replaceChildren(html("span", {}, `${count(low)} ${say("ريال للمتر فأقل", "SAR per m² or less")}`), swatches, html("span", {}, `${count(high)} ${say("فأكثر", "or more")}`));
}

export function growingPlan({ sales: every, years }) {
  const holder = find("plan");
  const slider = find("plan-time");
  let sales = every;
  let nodes = [];

  function show() {
    const until = Number(slider.value);
    nodes.forEach((node, i) => {
      const sold = i < until;
      if (node.classList.contains("sold") === sold) return;
      node.classList.toggle("sold", sold);
      node.style.fill = sold ? node.dataset.color : "";
    });
    const year = sales[until - 1][0].slice(0, 4);
    const text = say(`وسيط المتر في ${year}: ${count(years[year])} ريال`, `${year} median: ${count(years[year])} SAR per m²`);
    find("plan-read").textContent = text;
    slider.setAttribute("aria-valuetext", text);
  }

  function marks() {
    const seen = new Set();
    const spots = [];
    sales.forEach(([when], i) => {
      const year = when.slice(0, 4);
      const at = i / (sales.length - 1);
      if (seen.has(year) || at > 0.98) return;
      seen.add(year);
      if (!spots.length || at - spots.at(-1).at > 44 / holder.clientWidth) spots.push({ year, at: Math.max(at, 18 / holder.clientWidth) });
    });
    find("plan-years").replaceChildren(...spots.map(({ year, at }) => html("span", { style: `left: ${(at * 100).toFixed(1)}%` }, year)));
  }

  let playing = 0;
  function play() {
    const start = performance.now();
    const step = (now) => {
      const part = Math.min(1, (now - start) / PLAY);
      slider.value = Math.max(1, Math.round((1 - (1 - part) ** 2) * sales.length));
      show();
      playing = part < 1 ? requestAnimationFrame(step) : 0;
    };
    playing = requestAnimationFrame(step);
  }

  function paint() {
    const small = holder.clientWidth < 600;
    const part = Number(slider.value) / Number(slider.max);
    sales = small ? every.filter((_, i) => i % 2 === 0) : every;
    slider.max = sales.length;
    slider.value = Math.max(1, Math.round(part * sales.length));
    nodes = layPlan(holder, sales, {
      deep: small ? 26 : 38,
      perRow: small ? 20 : 54,
      prices: PRICES,
      label: say("مخطط صفقات حي النرجس", "Plan of the sales in An Narjis"),
    });
    marks();
    show();
  }

  drawIn(holder, paint);
  legend(find("plan-legend"), PRICES);
  if (slider.dataset.ready) return;
  slider.dataset.ready = "yes";
  slider.addEventListener("input", () => {
    cancelAnimationFrame(playing);
    show();
  });
  if (!still.matches) onceVisible(holder, play);
}
