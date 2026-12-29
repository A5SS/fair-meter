import { onLanguage, say } from "./language.js";
import { clamp, html } from "./kit.js";

const STOPS = [
  ["start", "البداية", "Start"],
  ["problem", "المشكلة", "Problem"],
  ["method", "النموذج", "Model"],
  ["features", "المميزات", "Features"],
  ["accuracy", "الدقة", "Accuracy"],
  ["compare", "المقارنة", "Comparison"],
  ["charts", "الرسومات", "Charts"],
  ["tools", "التقنيات", "Tools"],
  ["try", "التجربة", "Try it"],
];

export function rail() {
  const list = document.querySelector(".rail ol");
  const stops = STOPS.map(([id, ar, en]) => {
    const label = html("span");
    const link = html("a", { href: `#${id}` }, label);
    list.append(html("li", {}, link));
    onLanguage(() => (label.textContent = say(ar, en)));
    return { id, link, section: document.getElementById(id) };
  });
  const above = document.querySelectorAll(".top nav a");

  function place() {
    const whole = document.documentElement.scrollHeight - innerHeight;
    for (const { link, section } of stops) {
      const top = section.getBoundingClientRect().top + scrollY - 88;
      link.style.top = `${clamp(top / whole, 0.02, 0.98) * 100}%`;
    }
    move();
  }

  function move() {
    const whole = document.documentElement.scrollHeight - innerHeight;
    document.documentElement.style.setProperty("--read", clamp(scrollY / whole, 0, 1).toFixed(4));
    const here = stops.findLast(({ section }) => section.getBoundingClientRect().top < innerHeight * 0.4) ?? stops[0];
    for (const { id, link } of stops) id === here.id ? link.setAttribute("aria-current", "true") : link.removeAttribute("aria-current");
    for (const link of above) link.hash === `#${here.id}` ? link.setAttribute("aria-current", "true") : link.removeAttribute("aria-current");
  }

  addEventListener("scroll", move, { passive: true });
  new ResizeObserver(place).observe(document.body);
}
