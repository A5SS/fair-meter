import { INK, MARK, drawIn, sheet } from "./charts.js";
import { say } from "./language.js";
import { clamp, count, find, svg } from "./kit.js";

let current = 1;
let turn = () => {};

export function stage(example) {
  const holder = find("stage");
  const heaviest = Math.max(...example.past.map((sale) => sale[3]));

  drawIn(holder, (width) => {
    const small = width < 560;
    const height = small ? Math.min(330, innerHeight * 0.42) : 520;
    const space = sheet(holder, width, {
      height,
      x: { log: true, span: [90, 4200], ticks: small ? [100, 300, 1000, 3000] : [100, 200, 400, 1000, 2000, 4000], format: count, name: say("المساحة م²", "Area, m²") },
      y: { log: true, span: [2200, 9600], ticks: [2500, 3500, 5000, 7000, 9000], format: count, name: say("سعر المتر بالريال", "Price per m², SAR") },
      pad: { left: 50, right: 12 },
      label: say("صفقات حي الفيحاء السابقة وتقدير النموذج", "Past sales in Al Fayha and the estimate"),
    });
    const target = space.across(example.area);
    const [low, high] = example.range.map(space.up);
    const late = (step, ...children) => svg("g", { class: "late", "data-from": step }, ...children);
    const level = (price, name, color, lift, extra = {}) => [
      svg("line", { x1: space.left, x2: space.right, y1: space.up(price), y2: space.up(price), stroke: color, "stroke-width": 2, ...extra }),
      svg("text", { class: "strong halo", x: space.right, y: space.up(price) + lift, "text-anchor": "end" }, `${name} ${count(price)}`),
    ];
    const models = late(3, ...level(example.boosted, "LightGBM", INK, -7), ...level(example.neural, "PyTorch", INK, 17));
    models.dataset.until = 3;

    const dots = example.past.map(([area, meter, , weight]) => {
      const tip = `${count(area)} ${say("م²", "m²")}\n${count(meter)} ${say("ريال للمتر", "SAR per m²")}\n${say("الوزن", "Weight")} ${(weight * 100).toFixed(1)}%`;
      const dot = svg("circle", { class: "sale", cx: space.across(area), cy: space.up(meter), r: 5, "data-tip": tip });
      dot.dataset.heavy = Math.sqrt(weight / heaviest) * (small ? 12 : 19);
      return dot;
    });
    const range = late(4, svg("rect", { x: space.left, y: high, width: space.right - space.left, height: low - high, fill: "#ffc61a", "fill-opacity": 0.38 }));
    const line = svg("line", { x1: target, x2: target, y1: space.top, y2: space.bottom, stroke: MARK, "stroke-width": 1.5, "stroke-dasharray": "3 4" });
    const paid = late(
      4,
      svg("circle", { cx: target, cy: space.up(example.paid), r: 8, fill: MARK, stroke: "#fff", "stroke-width": 2 }),
      svg("text", { class: "strong halo", x: target + 14, y: space.up(example.paid) - 4, "text-anchor": "start" }, `${say("بيعت بسعر", "Sold at")} ${count(example.paid)}`),
    );
    const name = svg("text", { class: "strong halo", x: target + 7, y: space.top + 6, "text-anchor": "start" }, say("العقار المطلوب 205.7 م²", "The plot, 205.7 m²"));
    space.root.append(range, line, ...dots, name, models, late(4, ...level(Math.round(example.blend), say("التقدير", "Estimate"), INK, 19, { "stroke-width": 3 })), paid);

    turn = (step) => {
      space.root.classList.toggle("weighed", step >= 2);
      for (const dot of dots) dot.style.r = step >= 2 ? `${Math.max(1.5, dot.dataset.heavy)}px` : "5px";
      for (const node of space.root.querySelectorAll(".late")) {
        node.classList.toggle("on", step >= node.dataset.from && step <= (node.dataset.until ?? 9));
      }
    };
    turn(current);
  });
}

export function followSteps() {
  const steps = [...document.querySelectorAll(".steps li")];
  const choose = () => {
    const line = innerHeight * (innerWidth <= 900 ? 0.72 : 0.55);
    const passed = steps.filter((step) => step.getBoundingClientRect().top < line).length;
    const next = clamp(passed, 1, steps.length);
    if (next === current && steps[next - 1].classList.contains("on")) return;
    current = next;
    steps.forEach((step, i) => step.classList.toggle("on", i === next - 1));
    turn(next);
  };
  addEventListener("scroll", choose, { passive: true });
  choose();
}
