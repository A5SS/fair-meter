import { say } from "./language.js";
import { clamp, count, html, logScale, onWidth, percent, scale, svg } from "./kit.js";

export const INK = "#16181d";
export const TAPE = "#f2b200";
export const GREY = "#9aa0aa";
export const MARK = "#c8281e";

const redraws = new WeakMap();

export function drawIn(holder, paint) {
  const known = redraws.has(holder);
  redraws.set(holder, paint);
  if (!known) onWidth(holder, () => redraws.get(holder)(holder.clientWidth));
  else if (holder.clientWidth) paint(holder.clientWidth);
}

export function sheet(holder, width, { height, x, y, pad = {}, label }) {
  const { top = 26, right = 14, bottom = 42, left = 46 } = pad;
  const root = svg("svg", { class: "xy", height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  const across = (x.log ? logScale : scale)(x.span, [left, width - right]);
  const up = (y.log ? logScale : scale)(y.span, [height - bottom, top]);
  for (const tick of y.ticks) {
    root.append(
      svg("line", { class: "grid", x1: left, x2: width - right, y1: up(tick), y2: up(tick) }),
      svg("text", { x: left - 8, y: up(tick) + 4, "text-anchor": "end" }, y.format(tick)),
    );
  }
  root.append(svg("line", { class: "axis", x1: left, x2: width - right, y1: height - bottom, y2: height - bottom }));
  for (const tick of x.ticks) {
    const at = across(tick);
    root.append(
      svg("line", { class: "axis", x1: at, x2: at, y1: height - bottom, y2: height - bottom + 5 }),
      svg("text", { x: at, y: height - bottom + 19, "text-anchor": "middle" }, x.format(tick)),
    );
  }
  if (y.name) root.append(svg("text", { x: 0, y: 12, "text-anchor": "start" }, y.name));
  if (x.name) root.append(svg("text", { x: width - right, y: height - 4, "text-anchor": "end" }, x.name));
  holder.replaceChildren(root);
  return { root, across, up, left, right: width - right, top, bottom: height - bottom };
}

export function path(points, attributes) {
  const route = points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
  return svg("path", { d: route, stroke: INK, "stroke-width": 2, ...attributes });
}

export function curves(holder, { label, height = 280, x, y, series, pad, names, dots = false, format = percent }) {
  drawIn(holder, (width) => {
    const space = sheet(holder, width, { height, x, y, pad, label });
    for (const { name, points, color = INK, dash, at = "end", lift = -10, tips = points } of series) {
      const placed = points.map(([a, b]) => [space.across(a), space.up(b)]);
      space.root.append(path(placed, { stroke: color, "stroke-dasharray": dash }));
      placed.forEach(([cx, cy], i) => {
        if (dots) space.root.append(svg("circle", { cx, cy, r: 4, fill: color, stroke: "#fff", "stroke-width": 1.5 }));
        if (tips) {
          const tip = `${name && `${name}\n`}${names?.[i] ?? x.format(points[i][0])}: ${format(points[i][1])}`;
          space.root.append(svg("circle", { cx, cy, r: 11, fill: "transparent", "data-tip": tip }));
        }
      });
      const spot = at === "start" ? placed[0] : at === "end" ? placed.at(-1) : placed[at];
      const anchor = at === "start" ? "start" : at === "end" ? "end" : "middle";
      space.root.append(svg("text", { class: "strong halo", x: spot[0], y: spot[1] + lift, "text-anchor": anchor }, name));
    }
  });
}

export function bars(holder, items, { top = Math.max(...items.map((item) => item.value)), format = percent } = {}) {
  const rows = items.map(({ name, value, lead, tip }) => {
    const bar = html("div", { class: "bar", style: `width: ${(clamp(value / top, 0, 1) * 100).toFixed(1)}%` });
    return html("div", { class: lead ? "row lead-row" : "row", "data-tip": tip }, html("b", {}, name), html("div", {}, bar), html("span", { dir: "ltr" }, format(value)));
  });
  holder.replaceChildren(html("div", { class: "rows" }, ...rows));
}

export function columns(holder, { label, height = 270, names, values, name, base = 0, top, ticks, format, lead }) {
  drawIn(holder, (width) => {
    const x = { span: [0, names.length], ticks: [], format: String, name };
    const space = sheet(holder, width, { height, x, y: { span: [0, top], ticks, format }, pad: { left: 40, bottom: 44 }, label });
    const step = space.across(1) - space.across(0);
    values.forEach((value, i) => {
      const [left, y] = [space.across(i) + step * 0.14, space.up(value)];
      const fill = lead?.(i) ? TAPE : INK;
      space.root.append(
        svg("rect", { x: left, y, width: step * 0.72, height: space.bottom - y, fill }),
        svg("text", { class: "strong", x: left + step * 0.36, y: y - 7, "text-anchor": "middle" }, format(value)),
        svg("text", { x: left + step * 0.36, y: space.bottom + 19, "text-anchor": "middle" }, names[i]),
      );
    });
    if (base) space.root.append(svg("line", { x1: space.left, x2: space.right, y1: space.up(base), y2: space.up(base), stroke: MARK, "stroke-width": 1.5 }));
  });
}

export function cloud(holder, points) {
  drawIn(holder, (width) => {
    const span = [18, 16000];
    const ticks = width < 500 ? [30, 300, 3000] : [30, 100, 300, 1000, 3000, 10000];
    const height = clamp(width * 0.86, 320, 560);
    const space = sheet(holder, width, {
      height,
      x: { log: true, span, ticks, format: count, name: say("سعر المتر الفعلي بالريال", "Price paid per m², SAR") },
      y: { log: true, span, ticks, format: count, name: say("المتوقع", "Estimated") },
      pad: { left: 52 },
      label: say("السعر المتوقع مقابل الفعلي لكل حي", "Estimated against paid price for each district"),
    });
    const edge = (factor) => span.map((end) => [space.across(end), space.up(clamp(end * factor, ...span))]);
    space.root.append(path(edge(1), { stroke: INK, "stroke-width": 1.5 }));
    for (const [district, city, paid, guess, sales] of points) {
      const tip = `${district}، ${city}\n${say("الفعلي", "Paid")} ${count(paid)}\n${say("المتوقع", "Estimated")} ${count(guess)}\n${count(sales)} ${say("صفقة", "sales")}`;
      const near = Math.abs(guess / paid - 1) <= 0.1;
      const looks = { fill: near ? TAPE : "#fff", stroke: INK, "stroke-width": 1, "fill-opacity": near ? 0.9 : 0.7 };
      space.root.append(svg("circle", { cx: space.across(paid), cy: space.up(guess), r: width < 500 ? 3.5 : 4.5, ...looks, "data-tip": tip }));
    }
    const key = [[TAPE, say("الفرق 10% أو أقل", "Within 10%")], ["#fff", say("أكثر من 10%", "Further off")]];
    key.forEach(([fill, name], i) => {
      const y = space.top + 12 + i * 22;
      space.root.append(
        svg("circle", { cx: space.left + 16, cy: y, r: 5, fill, stroke: INK }),
        svg("text", { class: "halo", x: space.left + 28, y: y + 4, "text-anchor": "start" }, name),
      );
    });
  });
}

export function whiskers(holder, items, { label, span, ticks, format, height = 40, names = 150 }) {
  drawIn(holder, (width) => {
    const left = width < 480 ? 112 : names;
    const total = items.length * height + 62;
    const root = svg("svg", { class: "xy", height: total, viewBox: `0 0 ${width} ${total}`, role: "img", "aria-label": label });
    const across = scale(span, [left, width - 14]);
    const floor = items.length * height + 12;
    for (const tick of ticks) {
      root.append(
        svg("line", { class: tick ? "grid" : "axis", x1: across(tick), x2: across(tick), y1: 4, y2: floor }),
        svg("text", { x: across(tick), y: floor + 20, "text-anchor": "middle" }, format(tick)),
      );
    }
    items.forEach(({ name, value, low, high }, i) => {
      const y = i * height + height / 2 + 6;
      const tip = `${name && `${name}\n`}${format(value)} (${format(low)}, ${format(high)})`;
      root.append(
        svg("text", { class: "strong", x: 0, y: y + 5, "text-anchor": "start" }, name),
        svg("line", { x1: across(low), x2: across(high), y1: y, y2: y, stroke: INK, "stroke-width": 2.5 }),
        svg("circle", { cx: across(value), cy: y, r: 6, fill: low > 0 ? TAPE : "#fff", stroke: INK, "stroke-width": 1.5 }),
        svg("rect", { x: left, y: y - height / 2, width: width - left, height, fill: "transparent", "data-tip": tip }),
      );
    });
    holder.replaceChildren(root);
  });
}
