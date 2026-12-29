import { english } from "./english.js";

const root = document.documentElement;
const marked = [...document.querySelectorAll("[data-t]")];
const arabic = new Map(marked.map((node) => [node, node.innerHTML]));
const hinted = [...document.querySelectorAll("[data-hint]")];
const hints = new Map(hinted.map((node) => [node, node.placeholder]));
const titled = document.title;
const listeners = [];

export const isArabic = () => root.lang === "ar";
export const say = (ar, en) => (isArabic() ? ar : en);
export const pick = ([ar, en]) => say(ar, en);

export function onLanguage(listener) {
  listeners.push(listener);
  listener();
}

function apply(language) {
  root.lang = language;
  root.dir = language === "ar" ? "rtl" : "ltr";
  for (const node of marked) node.innerHTML = say(arabic.get(node), english[node.dataset.t]);
  for (const node of hinted) node.placeholder = say(hints.get(node), english[node.dataset.hint]);
  document.title = say(titled, english[document.body.dataset.title]);
  for (const button of document.querySelectorAll(".lang")) {
    button.textContent = say("EN", "عربي");
    button.lang = say("en", "ar");
    button.setAttribute("aria-label", say("Switch to English", "التبديل إلى العربية"));
  }
}

function switchTo(language) {
  localStorage.setItem("language", language);
  apply(language);
  const address = new URL(location);
  address.searchParams.delete("lang");
  history.replaceState(null, "", address);
  for (const listener of listeners) listener();
}

const asked = new URLSearchParams(location.search).get("lang") ?? localStorage.getItem("language");
apply(asked === "en" ? "en" : "ar");
for (const button of document.querySelectorAll(".lang")) {
  button.addEventListener("click", () => switchTo(isArabic() ? "en" : "ar"));
}
