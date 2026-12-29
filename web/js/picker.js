import { say } from "./language.js";
import { html } from "./kit.js";

const SHOWN = 60;

const plain = (text) =>
  text
    .toLowerCase()
    .replace(/[\u064b-\u0652\u0640]/g, "")
    .replace(/[أإآ]/g, "ا")
    .replace(/ة/g, "ه")
    .replace(/ى/g, "ي")
    .trim();

function rank(option, wanted) {
  const words = plain(option.search ?? option.label);
  if (!wanted) return 0;
  const bare = words.replace(/^ال/, "");
  const target = wanted.replace(/^ال/, "");
  if (bare === target) return 0;
  if (bare.startsWith(target)) return 1;
  return wanted.split(/\s+/).every((part) => words.includes(part)) ? 2 : -1;
}

export function picker(input, list, getOptions, onPick) {
  let shown = [];
  let active = -1;
  let typed = "";
  let latest = 0;

  function close() {
    list.hidden = true;
    active = -1;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }

  function mark(index) {
    active = index;
    [...list.children].forEach((node, i) => node.setAttribute("aria-selected", i === index));
    list.children[index]?.scrollIntoView({ block: "nearest" });
    input.setAttribute("aria-activedescendant", `${list.id}-${index}`);
  }

  async function open(wanted) {
    const turn = ++latest;
    const options = await getOptions();
    if (turn !== latest || document.activeElement !== input) return;
    const ranked = options.map((option) => ({ option, at: rank(option, plain(wanted)) })).filter(({ at }) => at >= 0);
    shown = ranked.sort((a, b) => a.at - b.at).slice(0, SHOWN).map(({ option }) => option);
    const rows = shown.map((option, i) =>
      html("li", { id: `${list.id}-${i}`, role: "option", "aria-selected": "false" }, option.label, html("small", {}, option.note ?? "")),
    );
    if (!rows.length) rows.push(html("li", { class: "none" }, say("لا يوجد حي بهذا الاسم، جرّب كتابة أقصر", "Nothing by that name. Try fewer letters")));
    list.replaceChildren(...rows);
    list.hidden = false;
    active = -1;
    input.setAttribute("aria-expanded", "true");
  }

  function choose(index) {
    const option = shown[index];
    if (!option) return;
    input.value = option.label;
    typed = "";
    close();
    onPick(option);
  }

  input.addEventListener("focus", () => {
    input.select();
    open(input.value === typed ? typed : "");
  });
  input.addEventListener("click", () => list.hidden && open(""));
  input.addEventListener("input", () => {
    typed = input.value;
    open(typed);
  });
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape") close();
    if (event.key === "Enter" && !list.hidden) {
      event.preventDefault();
      choose(Math.max(0, active));
    }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    if (!list.hidden && shown.length) mark((active + (event.key === "ArrowDown" ? 1 : -1) + shown.length) % shown.length);
  });
  list.addEventListener("pointerdown", (event) => event.preventDefault());
  list.addEventListener("click", (event) => {
    const row = event.target.closest("[role=option]");
    if (row) choose([...list.children].indexOf(row));
  });
}
