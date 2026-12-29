import { bars, cloud, columns, curves, whiskers, GREY, INK } from "./charts.js";
import { count, find, html, loadJson, percent, shade } from "./kit.js";
import { onLanguage, pick, say } from "./language.js";
import { picker } from "./picker.js";
import { growingPlan } from "./plan.js";
import { rail } from "./rail.js";
import { followSteps, stage } from "./stage.js";

const MODELS = {
  "City median": ["وسيط المدينة", "City median"],
  "District median": ["وسيط الحي", "District median"],
  "Weighted comparables": ["صفقات مشابهة موزونة", "Weighted comparables"],
  "Ridge regression": ["Ridge", "Ridge"],
  "Random forest": ["Random Forest", "Random Forest"],
  "Network, tabular only": ["شبكة بدون الصفقات السابقة", "Network without past sales"],
  "Network, mean of sales": ["شبكة بمتوسط الصفقات", "Network with a plain mean"],
  "Attention network": ["شبكة attention", "Attention network"],
  LightGBM: ["LightGBM", "LightGBM"],
  "Final blend": ["نموذجنا النهائي", "Our final model"],
};
const TIERS = [["عالية", "High"], ["جيدة", "Good"], ["متوسطة", "Medium"], ["منخفضة", "Low"]];
const REMOVED = {
  "district-sales": ["صفقات الحي", "District sales"],
  "city-sales": ["صفقات المدينة", "City sales"],
  "place-names": ["أسماء الأماكن", "Place names"],
  area: ["المساحة", "Area"],
  time: ["الوقت", "Time"],
  use: ["التصنيف", "Property use"],
  anchor: ["سعر البداية", "Anchor price"],
};
const short = (value) => percent(value, 0);
const signed = (value) => `${value > 0 ? "+" : ""}${value.toFixed(3)}`;
const quarter = (name) => `${name.slice(0, 4)} Q${name.at(-1)}`;

function twins({ example }) {
  const plots = example.meter.map((meter, i) =>
    html(
      "div",
      { class: "plot", style: `background: ${i ? "#fff" : shade(meter, [1500, 12000])}` },
      html("span", {}, new Date(example.dates[i]).toLocaleDateString(say("ar-u-ca-gregory-nu-latn", "en-GB"), { day: "numeric", month: "long", year: "numeric" })),
      html("div", {}, html("strong", {}, `${count(meter * example.area)} ${say("ريال", "SAR")}`), html("span", {}, `${count(meter)} ${say("ريال للمتر", "SAR per m²")}`)),
    ),
  );
  find("twins").replaceChildren(...plots);
}

function gaps({ shares }) {
  const names = [
    ["أقل من 5%", "Under 5%"], ["5 إلى 10%", "5 to 10%"], ["10 إلى 20%", "10 to 20%"],
    ["20 إلى 50%", "20 to 50%"], ["50 إلى 100%", "50 to 100%"], ["الضعف فأكثر", "Double or more"],
  ];
  const looks = ["#e4e6ea", "#d9dce1", "#c9cdd4", "#ffd75c", "#ffc61a", "#f2a516"];
  const parts = shares.map((share, i) =>
    html("div", { style: `flex: ${share} 1 0; background: ${looks[i]}; --share: ${(share * 200).toFixed(0)}%` }, html("b", { dir: "ltr" }, short(share)), html("span", {}, pick(names[i]))),
  );
  find("gaps").replaceChildren(html("div", { class: "gapbar" }, ...parts));
}

function benchmark(rows) {
  const span = [0.24, 0.54];
  const spot = (value) => `${((value - span[0]) / (span[1] - span[0])) * 100}%`;
  const heads = [["الطريقة", "Method"], ["وسيط الخطأ", "Median error"], ["", ""], ["R²", "R²"]];
  const body = rows.toSorted((a, b) => a.median_error - b.median_error).map((row) => {
    const dot = html(
      "div",
      { class: "dot", "data-tip": `${percent(row.median_error_low)} – ${percent(row.median_error_high)}` },
      html("i", { style: `left: ${spot(row.median_error_low)}; right: calc(100% - ${spot(row.median_error_high)})` }),
      html("b", { style: `left: ${spot(row.median_error)}` }),
    );
    return html(
      "tr",
      { class: row.model === "Final blend" ? "final" : "" },
      html("th", { scope: "row" }, pick(MODELS[row.model])),
      html("td", { "data-label": say("الخطأ", "Error") }, percent(row.median_error)),
      html("td", { class: "track" }, dot),
      html("td", { "data-label": "R²" }, row.r2.toFixed(3)),
    );
  });
  const head = html("thead", {}, html("tr", {}, ...heads.map((name) => html("th", { scope: "col" }, pick(name)))));
  find("benchmark").replaceChildren(html("table", { class: "bench" }, head, html("tbody", {}, ...body)));
}

function tiers(rows, total) {
  const heads = [["درجة الثقة", "Confidence"], ["من التقديرات", "Of estimates"], ["وسيط الخطأ", "Median error"], ["ضمن 20% من السعر", "Within 20%"]];
  const body = rows.map((row, i) =>
    html("tr", {}, html("th", { scope: "row" }, pick(TIERS[i])), html("td", {}, short(row.rows / total)), html("td", {}, percent(row.median_error)), html("td", {}, short(row.within_20))),
  );
  const head = html("thead", {}, html("tr", {}, ...heads.map((name) => html("th", { scope: "col" }, pick(name)))));
  const caption = html("caption", {}, say("أربع درجات ثقة", "Four levels of confidence"));
  find("tiers").replaceChildren(html("table", { class: "tiers" }, caption, head, html("tbody", {}, ...body)));
}

function training({ learning, size }) {
  const names = { train: say("التدريب", "Training"), valid: say("التحقق", "Validation") };
  const both = (points) => [
    { name: names.train, points: points("train"), color: GREY, lift: -10 },
    { name: names.valid, points: points("valid"), lift: -10 },
  ];
  const { rounds, trees, network } = learning;
  const format = (value) => value.toFixed(2);
  const loss = say("متوسط الخطأ اللوغاريتمي", "Mean absolute log error");
  curves(find("fig-trees"), {
    label: loss, format: (value) => value.toFixed(3),
    x: { span: [0, rounds.at(-1)], ticks: [0, 250, 500, 750], format: count, name: say("عدد الأشجار", "Trees") },
    y: { span: [0.36, 0.52], ticks: [0.36, 0.4, 0.44, 0.48, 0.52], format, name: loss },
    series: both((part) => rounds.map((round, i) => [round, trees[part][i]])),
  });
  const epochs = network.valid.length;
  curves(find("fig-network"), {
    label: loss, dots: true, format: (value) => value.toFixed(3),
    x: { span: [0.7, epochs + 0.3], ticks: network.valid.map((_, i) => i + 1), format: String, name: say("الجولة", "Epoch") },
    y: { span: [0.38, 0.48], ticks: [0.38, 0.4, 0.42, 0.44, 0.46, 0.48], format, name: loss },
    series: both((part) => network[part].map((value, i) => [i + 1, value])),
  });
  const sizes = size.map((row) => row.rows_used);
  curves(find("fig-size"), {
    label: say("وسيط الخطأ بحسب حجم التدريب", "Median error by training size"), dots: true,
    x: { log: true, span: [50_000, 1_400_000], ticks: sizes, format: (value) => (value > 1e6 ? "1.2M" : `${Math.round(value / 1000)}K`), name: say("صفقة", "Sales") },
    y: { span: [0.255, 0.275], ticks: [0.255, 0.26, 0.265, 0.27, 0.275], format: percent },
    series: [{ name: "LightGBM", points: size.map((row) => [row.rows_used, row.median_error]), at: "start", lift: -14 }],
  });
}

function testing({ ablation, rolling, calibration, attention, history, regions }) {
  whiskers(find("fig-ablation"), ablation.map((row) => ({ name: pick(REMOVED[row.removed]), value: row.mae_gap, low: row.mae_gap_low, high: row.mae_gap_high })), {
    label: say("أثر حذف كل مجموعة", "Effect of removing each group"),
    span: [Math.min(-0.005, ...ablation.map((row) => row.mae_gap_low)), Math.max(...ablation.map((row) => row.mae_gap_high)) * 1.05],
    ticks: [0, 0.01, 0.02, 0.03, 0.04].filter((tick) => tick < Math.max(...ablation.map((row) => row.mae_gap_high)) * 1.05),
    format: signed,
  });
  const quarters = [...new Set(rolling.map((row) => row.quarter))];
  const following = (model) => quarters.map((name, i) => [i, rolling.find((row) => row.quarter === name && row.model === model).median_error]);
  const few = innerWidth < 600;
  curves(find("fig-rolling"), {
    label: say("وسيط الخطأ في كل ربع", "Median error in each quarter"), dots: true, height: 320,
    x: { span: [-0.3, quarters.length - 0.7], ticks: quarters.map((_, i) => i).filter((i) => !few || i % 3 === 0), format: (i) => quarter(quarters[i]), name: "" },
    y: { span: [0.16, 0.36], ticks: [0.16, 0.2, 0.24, 0.28, 0.32, 0.36], format: short },
    series: [
      { name: pick(MODELS["District median"]), points: following("District median"), color: GREY, at: 1, lift: -14 },
      { name: "LightGBM", points: following("LightGBM"), at: 1, lift: 24 },
    ],
  });
  const areas = attention.area_gaps.slice(1, -1).map((edge) => short(Math.exp(edge) - 1));
  columns(find("fig-area"), {
    label: say("الوزن بحسب فرق المساحة", "Weight by difference in area"),
    names: attention.area.map((_, i) => (i < areas.length ? `<${areas[i]}` : say("أكثر", "More"))),
    values: attention.area, top: Math.max(...attention.area) * 1.2, ticks: [0, 1, 2, 3, 4].filter((tick) => tick <= Math.max(...attention.area) * 1.15),
    format: (value) => `${value.toFixed(value % 1 ? 1 : 0)}×`, base: 1, lead: (i) => i === 0, name: say("فرق المساحة", "Difference in area"),
  });
  curves(find("fig-calibration"), {
    label: say("النسبة الموعودة والمتحققة", "Promised and held share"), dots: true,
    x: { span: [0, 1], ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], format: short, name: say("الموعود", "Promised") },
    y: { span: [0, 1], ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], format: short, name: say("المتحقق", "Held") },
    series: [
      { name: "", points: [[0, 0], [1, 1]], color: GREY, dash: "4 5", tips: null },
      { name: say("النموذج", "Model"), points: calibration.map((row) => [row.promised, row.held]), at: 3, lift: -16 },
    ],
  });
  columns(find("fig-history"), {
    label: say("الخطأ بحسب تاريخ الحي", "Error by district history"),
    names: ["0", "1–4", "5–19", "20–49", "50–127", "128"], height: 420, values: history, top: 0.65, ticks: [0, 0.2, 0.4, 0.6], format: short, lead: (i) => i === 5, name: say("صفقات سابقة", "Past sales"),
  });
  bars(find("fig-regions"), regions.map((row) => ({ name: pick(row.region), value: row.median_error, tip: `${count(row.rows)} ${say("صفقة", "sales")}, R² ${row.r2.toFixed(2)}`, lead: row === regions[0] })));
}

function trust({ kept }) {
  curves(find("kept"), {
    label: say("الخطأ بحسب نسبة التقديرات المأخوذة", "Error by share of estimates kept"), dots: true, height: 260,
    x: { span: [0, 1], ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], format: short, name: say("أوثق التقديرات", "Most confident estimates kept") },
    y: { span: [0, 0.3], ticks: [0, 0.1, 0.2, 0.3], format: short },
    series: [{ name: say("وسيط الخطأ", "Median error"), points: kept, at: 9, lift: -18 }],
  });
}

function market({ quarters, sales }) {
  const years = quarters.map((name, i) => [name, i]).filter(([name]) => name.endsWith("-1"));
  curves(find("market"), {
    label: say("عدد الصفقات في كل ربع", "Sales in each quarter"), format: count, height: 260, names: quarters.map(quarter),
    x: { span: [0, quarters.length - 1], ticks: years.map(([, i]) => i), format: (i) => quarters[i].slice(0, 4), name: "" },
    y: { span: [0, 90_000], ticks: [0, 30_000, 60_000, 90_000], format: count, name: say("صفقات كل ربع", "Sales per quarter") },
    series: [{ name: "", points: sales.map((value, i) => [i, value]), color: INK }],
    pad: { left: 56 },
  });
}

function search() {
  let places;
  const options = async () => {
    places ??= loadJson("data/cities.json");
    const { cities } = await places;
    const largest = cities.toSorted((a, b) => b.districts.length - a.districts.length);
    return largest.flatMap(({ id, city, districts }) => [
      { label: pick(city), note: say("كل الأحياء", "All districts"), search: city.join(" "), go: `city=${id}` },
      ...districts.map((district) => ({ label: district, note: pick(city), search: `${district} ${city.join(" ")}`, go: `city=${id}&district=${encodeURIComponent(district)}` })),
    ]);
  };
  picker(find("search"), find("found"), options, ({ go }) => (location.href = `estimate.html?${go}`));
}

rail();
search();
const data = await loadJson("data/home.json");
onLanguage(() => {
  growingPlan(data.hero);
  twins(data.problem);
  gaps(data.problem);
  stage(data.example);
  cloud(find("points"), data.points);
  benchmark(data.benchmark);
  tiers(data.tiers, data.test);
  trust(data);
  training(data);
  testing(data);
  market(data.market);
});
followSteps();
