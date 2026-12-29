const SVG = "http://www.w3.org/2000/svg";
const whole = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export const still = matchMedia("(prefers-reduced-motion: reduce)");
export const find = (id) => document.getElementById(id);
export const count = (value) => whole.format(value);
export const percent = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;
export const middle = (values) => values.toSorted((a, b) => a - b)[values.length >> 1];
export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function build(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes)) if (value !== undefined) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

export const html = (tag, attributes = {}, ...children) => build(document.createElement(tag), attributes, children);

const isolated = (text) => (/[\u0600-\u06ff]/.test(text) ? `\u2067${text}\u2069` : text);

export function svg(tag, attributes = {}, ...children) {
  return build(document.createElementNS(SVG, tag), attributes, tag === "text" ? children.map(isolated) : children);
}

export async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

export function scale([low, high], [start, end]) {
  return (value) => start + ((value - low) / (high - low)) * (end - start);
}

export function logScale([low, high], range) {
  const inner = scale([Math.log(low), Math.log(high)], range);
  return (value) => inner(Math.log(value));
}

export function onWidth(holder, draw) {
  let last = 0;
  new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width && width !== last) draw((last = width));
  }).observe(holder);
}

export function onceVisible(node, action) {
  const watcher = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      watcher.disconnect();
      action();
    },
    { threshold: 0.25 },
  );
  watcher.observe(node);
}

const STEPS = ["#fff0b8", "#ffd75c", "#f5a81c", "#d96c14", "#a53a12", "#5a1a0c"];

export const shade = (meter, [low, high]) =>
  STEPS[clamp(Math.floor(((Math.log(meter) - Math.log(low)) / (Math.log(high) - Math.log(low))) * STEPS.length), 0, STEPS.length - 1)];

export const shades = STEPS;

const bubble = html("div", { class: "tip", role: "tooltip", hidden: "" });
document.body.append(bubble);

function showTip(event) {
  const target = event.target.closest?.("[data-tip]");
  bubble.hidden = !target;
  if (!target) return;
  bubble.textContent = target.dataset.tip;
  const box = bubble.getBoundingClientRect();
  const left = clamp(event.clientX - box.width / 2, 8, document.documentElement.clientWidth - box.width - 8);
  const above = event.clientY - box.height - 14;
  bubble.style.transform = `translate(${left}px, ${above < 8 ? event.clientY + 22 : above}px)`;
}

document.addEventListener("pointermove", showTip);
document.addEventListener("pointerdown", showTip);
document.addEventListener("scroll", () => (bubble.hidden = true), { passive: true });
