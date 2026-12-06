// Builds the Phase 2 presentation (.pptx). Every number is read from reports/results/, reports/eda/
// or runs/ at build time (CLAUDE.md rule 9).
//   node reports/presentation/build_slides.js <repo root> <out.pptx> [<apply_theme.js>]
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = process.argv[2];
const OUT = process.argv[3];
const APPLY_THEME = process.argv[4];
const RES = path.join(ROOT, "reports", "results");
const FIG = path.join(ROOT, "reports", "figures");
const EDA = path.join(ROOT, "reports", "eda");
const ASSET = path.join(ROOT, "reports", "presentation", "assets");

// ------------------------------------------------------------------ data
function readCsv(file) {
  const [head, ...lines] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}
const summary = readCsv(path.join(RES, "summary.csv"));
const latest = {};
for (const r of summary) latest[r.exp_id] = r;
const R = (id) => { if (!latest[id]) throw new Error(`no run for ${id}`); return latest[id]; };
const v = (id, split) => 100 * Number(R(id)[`${split}_eer`]);           // EER in %
const p = (x, d = 1) => `${x.toFixed(d)}%`;
const e = (id, split, d = 1) => p(v(id, split), d);
const counts = readCsv(path.join(EDA, "counts.csv"));
const itwSpeakers = readCsv(path.join(EDA, "speakers.csv")).find((r) => r.split === "itw").speakers;
const cnt = (split, lab) => Number(counts.find((r) => r.split === split)[lab]).toLocaleString("en-US");
const silence = readCsv(path.join(EDA, "silence_per_utt.csv"));
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const crop = (split, lab) => 100 * median(silence.filter((r) => r.split === split && r.label === String(lab)).map((r) => Number(r.lead_share_of_eval_crop)));
const SEEDS = ["E13", "FINAL_s1", "FINAL_s7"];
const SERVED = "FINAL_s7";
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const sd = (xs) => Math.sqrt(xs.reduce((a, x) => a + (x - mean(xs)) ** 2, 0) / (xs.length - 1));
const seed = (split) => { const xs = SEEDS.map((id) => v(id, split)); return { m: mean(xs), s: sd(xs), min: Math.min(...xs), max: Math.max(...xs) }; };
const ms = (split, d = 1) => `${seed(split).m.toFixed(d)} ± ${seed(split).s.toFixed(d)}%`;
const served = JSON.parse(fs.readFileSync(path.join(ROOT, "runs", R(SERVED).run, "metrics.json"), "utf8"));
const params = (id) => Number(R(id).n_params);
const fmtParams = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : `${Math.round(n / 1e3)} k`);
const nTrained = summary.filter((r) => r.eval_only === "False").length;
const pytest = fs.readFileSync(path.join(FIG, "pytest_summary.txt"), "utf8").trim();
const pngSize = (f) => { const b = fs.readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };

// ------------------------------------------------------------------ theme and layouts
const THEME = {
  name: "SpoofSentinel",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1A17", lt1: "FFFFFF", dk2: "3D3A34", lt2: "EEF1F4",
    accent1: "B04600", accent2: "0A62A3", accent3: "E69F00", accent4: "009E73",
    accent5: "6F6A60", accent6: "56B4E9", hlink: "0A62A3", folHlink: "6F6A60",
  },
};
const HEX = THEME.colors;
const SPLIT_COLORS = ["0072B2", "E69F00", "009E73"]; // dev / eval / ITW, as in the report figures

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "SpoofSentinel: Phase 2 presentation";
pres.author = "SpoofSentinel group";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: M, y: 2.5, w: W - 2 * M, h: 1.4,
    fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "middle" }, text: "" } }],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.9,
      fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { image: { path: path.join(ASSET, "mark_ink.png"), x: M, y: 6.98, w: 0.3, h: 0.24 } },
    { text: { text: "SpoofSentinel · CS455 Deep Learning", options: { x: M + 0.4, y: 6.95, w: 6, h: 0.3,
      fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, margin: 0, valign: "middle" } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, align: "right" },
});

// ------------------------------------------------------------------ helpers
const T = (slide, text, opts) => slide.addText(text, { isTextBox: true, fontFace: THEME.bodyFontFace, margin: 0, ...opts });
function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function image(slide, file, x, y, maxW, maxH, name) {
  const [w, h] = pngSize(file);
  const k = Math.min(maxW / w, maxH / h);
  slide.addImage({ path: file, x: x + (maxW - w * k) / 2, y: y + (maxH - h * k) / 2, w: w * k, h: h * k, objectName: name, altText: name });
}
function card(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name });
}
function stat(slide, x, y, w, big, label, color, name, size = 44) {
  T(slide, big, { x, y, w, h: 0.9, fontFace: THEME.headFontFace, fontSize: size, bold: true, color, objectName: `${name} value` });
  T(slide, label, { x, y: y + 0.95, w, h: 0.9, fontSize: 14, color: C.text2, valign: "top", objectName: `${name} label` });
}
function bullets(slide, items, x, y, w, h, size = 16) {
  T(slide, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { x, y, w, h, fontSize: size, color: C.text1, valign: "top" });
}
function eerChart(slide, ids, labels, x, y, w, h, title, name) {
  const splits = [["dev", "Dev (seen attacks)"], ["eval", "Eval (unseen attacks)"], ["itw", "In-the-Wild"]];
  slide.addChart(pres.charts.BAR, splits.map(([s, n]) => ({ name: n, labels, values: ids.map((id) => Number(v(id, s).toFixed(2))) })), {
    x, y, w, h, barDir: "col", barGrouping: "clustered", chartColors: SPLIT_COLORS,
    showTitle: true, title, titleFontFace: "+mj-lt", titleFontSize: 14, titleColor: HEX.dk1,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk2,
    dataLabelFormatCode: "0.0", showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.dk2,
    valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: HEX.accent5,
    valAxisTitle: "EER (%)", showValAxisTitle: true, valAxisTitleFontSize: 11, valAxisTitleColor: HEX.accent5,
    valGridLine: { color: "E3E1DB", size: 0.5 }, catGridLine: { style: "none" }, valAxisMinVal: 0, objectName: name,
  });
}

// ------------------------------------------------------------------ 1. title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
s.addImage({ path: path.join(ASSET, "mark_white.png"), x: M, y: 0.8, w: 1.6, h: 1.29, objectName: "logo" });
s.addText("SpoofSentinel", { placeholder: "title" });
T(s, "Generalisable audio deepfake detection against unseen synthesis attacks", { x: M, y: 3.85, w: 10.5, h: 0.6, fontSize: 22, color: "D8D4CC", objectName: "subtitle" });
T(s, [
  { text: "Abdul Moaiz (233507) · Abdullah Nadeem (233577) · Shah Abdullah (233585)", options: { breakLine: true } },
  { text: "CS455 Deep Learning, Fall 2026 · Section CS-A-F23-7th · Instructor: Dr. Abdul Jabbar", options: { breakLine: true } },
  { text: "Air University Multan" },
], { x: M, y: 5.3, w: 11, h: 1.2, fontSize: 14, color: "B9B4AA", valign: "top", objectName: "team" });
s.addNotes("Introduce the team and the one-line goal: a detector that tells real human speech from AI-generated speech, and an honest test of whether it works on voice generators and recordings it has never seen.");

// ------------------------------------------------------------------ 2. problem
pres.addSection({ title: "Problem and approach" });
s = content("Problem and approach", "Near-perfect on the benchmark, near chance in the wild",
  "This is the whole project in one slide. On the benchmark's own development data the selected model makes almost no errors. On recordings collected from the internet it is close to tossing a coin. The project asks which design choices shrink that gap.");
card(s, M, 1.6, 3.8, 3.2, "card dev"); card(s, M + 4.1, 1.6, 3.8, 3.2, "card eval"); card(s, M + 8.2, 1.6, 3.8, 3.2, "card itw");
stat(s, M + 0.3, 1.9, 3.3, ms("dev", 2), "EER on the development set: the same attack types as training", C.accent2, "dev stat", 34);
stat(s, M + 4.4, 1.9, 3.3, ms("eval"), "EER on 13 attack systems from the evaluation set, 11 of them unseen", C.accent3, "eval stat", 34);
stat(s, M + 8.5, 1.9, 3.3, ms("itw"), "EER on In-the-Wild: real and fake recordings of public figures", C.accent1, "itw stat", 34);
T(s, "Our selected model (ResNet-18 on log spectrograms), mean ± std over three seeds. EER = equal error rate, lower is better; 50% is chance.",
  { x: M, y: 5.15, w: W - 2 * M, h: 0.5, fontSize: 14, color: C.accent5, objectName: "caption" });
T(s, "Research question: which input representation, architecture and augmentation choices reduce the gap between seen-attack and unseen / real-world error?",
  { x: M, y: 5.75, w: W - 2 * M, h: 0.8, fontSize: 16, bold: true, color: C.text1, objectName: "question" });

// ------------------------------------------------------------------ 3. approach
s = content("Problem and approach", "Five controlled stages, one factor at a time",
  "Each stage changes exactly one factor and passes its winner, chosen on the development set only, to the next stage. E15 and E20 are side experiments; FINAL retrains the winner with three seeds.");
const stages = [["A", "Input", "log spectrogram, mel, LFCC"], ["B", "Architecture", "SimpleCNN, LCNN, ResNet-18, RawNetLite"],
  ["C", "Regularisation", "BatchNorm, dropout, weight decay, silence control"], ["D", "Optimisation", "learning rate, optimiser, batch size, class imbalance"],
  ["E", "Augmentation", "noise + gain, RawBoost, SpecAugment"]];
stages.forEach(([k, t, d], i) => {
  const x = M + i * 2.45;
  s.addShape(pres.shapes.OVAL, { x: x + 0.75, y: 1.65, w: 0.7, h: 0.7, fill: { color: C.text1 }, line: { color: C.text1 }, objectName: `stage ${k} dot` });
  T(s, k, { x: x + 0.75, y: 1.65, w: 0.7, h: 0.7, align: "center", valign: "middle", fontSize: 20, bold: true, color: C.background1, objectName: `stage ${k} letter` });
  if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 1.55, y: 2.0, w: 2.25, h: 0, line: { color: "C9C5BC", width: 1.5, endArrowType: "triangle" }, objectName: `arrow ${i}` });
  T(s, t, { x, y: 2.55, w: 2.2, h: 0.4, align: "center", fontSize: 18, bold: true, color: C.text1, objectName: `stage ${k} title` });
  T(s, d, { x, y: 3.0, w: 2.2, h: 0.9, align: "center", fontSize: 13, color: C.text2, valign: "top", objectName: `stage ${k} detail` });
});
card(s, M, 4.3, 5.9, 2.2, "side card"); card(s, M + 6.2, 4.3, 5.9, 2.2, "final card");
T(s, [{ text: "Side experiments", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "E15: balanced sampler vs class-weighted loss", options: { breakLine: true } },
  { text: "E20: frozen pretrained WavLM features (the one pretrained comparison)" }],
  { x: M + 0.3, y: 4.5, w: 5.3, h: 1.8, fontSize: 14, color: C.text1, valign: "top", objectName: "side text" });
T(s, [{ text: "Final model", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: `Winner retrained with seeds 42, 1 and 7; ${nTrained} training runs in total`, options: { breakLine: true } },
  { text: "Every choice made on the development set; test sets never consulted" }],
  { x: M + 6.5, y: 4.5, w: 5.3, h: 1.8, fontSize: 14, color: C.text1, valign: "top", objectName: "final text" });

// ------------------------------------------------------------------ 4. data
pres.addSection({ title: "Data and method" });
s = content("Data and method", "Trained on ASVspoof 2019, tested on unseen and real audio",
  "Train and dev share six attack systems. The evaluation partition has thirteen, eleven of them new. In-the-Wild is a separate dataset of real and fake recordings of public figures, and it is majority bona fide, unlike ASVspoof.");
s.addTable([
  [{ text: "Split" }, { text: "Role" }, { text: "Real" }, { text: "Fake" }].map((c) => ({ ...c, options: { bold: true, fill: { color: HEX.lt2 } } })),
  ["Train", "learning", cnt("train", "bonafide"), cnt("train", "spoof")],
  ["Dev", "model selection, threshold", cnt("dev", "bonafide"), cnt("dev", "spoof")],
  ["Eval", "test: unseen attacks", cnt("eval", "bonafide"), cnt("eval", "spoof")],
  ["In-the-Wild", "test: real world", cnt("itw", "bonafide"), cnt("itw", "spoof")],
], { x: M, y: 1.6, w: 7.2, colW: [1.5, 2.9, 1.4, 1.4], fontFace: THEME.bodyFontFace, fontSize: 15, color: HEX.dk1,
  border: { type: "solid", pt: 0.75, color: "D8D4CC" }, rowH: 0.5, valign: "middle", objectName: "split table" });
bullets(s, ["16 kHz mono, cached once as 16-bit audio", "4 s crops: random in training, first 4 s at test",
  "Class imbalance (about 9 fake per real) handled by a class-weighted loss"], M, 4.5, 7.2, 1.8, 15);
card(s, 8.3, 1.6, 4.43, 4.7, "attack card");
T(s, [{ text: "Attacks", options: { bold: true, breakLine: true, fontSize: 18 } },
  { text: "Train / dev: A01–A06 (TTS and voice conversion)", options: { breakLine: true } },
  { text: "Eval: A07–A19; A16 and A19 reuse the systems of A04 and A06", options: { breakLine: true } },
  { text: `In-the-Wild: real and deepfake audio of ${itwSpeakers} public figures, collected online` }],
  { x: 8.6, y: 1.85, w: 3.85, h: 4.2, fontSize: 15, color: C.text1, valign: "top", paraSpaceAfter: 10, objectName: "attack text" });

// ------------------------------------------------------------------ 5. silence cue
s = content("Data and method", "A hidden cue: silence at the start of the file",
  "The exploratory analysis in Phase 1 found that real ASVspoof files start with more silence than fake ones, and In-the-Wild reverses this. A model can learn 'long silence means real' and look excellent on ASVspoof while failing on real recordings.");
image(s, path.join(EDA, "silence.png"), M, 1.5, 7.4, 5.2, "silence figure");
T(s, "Share of the model's 4 s input that is leading silence (median)", { x: 8.4, y: 1.6, w: 4.3, h: 0.7, fontSize: 15, bold: true, color: C.text1, objectName: "crop heading" });
[["Eval, real", crop("eval", 0), C.accent2], ["Eval, fake", crop("eval", 1), C.accent1], ["In-the-Wild, real", crop("itw", 0), C.accent2], ["In-the-Wild, fake", crop("itw", 1), C.accent1]]
  .forEach(([lab, val, col], i) => {
    T(s, p(val), { x: 8.4, y: 2.45 + i * 0.95, w: 1.7, h: 0.8, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: col, objectName: `crop ${i} value` });
    T(s, lab, { x: 10.2, y: 2.45 + i * 0.95, w: 2.5, h: 0.8, fontSize: 15, color: C.text2, valign: "middle", objectName: `crop ${i} label` });
  });

// ------------------------------------------------------------------ 6. models
s = content("Data and method", "Four from-scratch models",
  "All four are trained from random initialisation; the feature extraction runs on the GPU inside the model so a checkpoint carries its own front-end. Same loss, optimiser and schedule for all.");
[["SimpleCNN", "E01", "4 conv blocks, BatchNorm, dropout; our baseline"], ["LCNN", "E05", "Light CNN with max-feature-map units, a standard ASVspoof baseline"],
 ["ResNet-18", "E13", "torchvision ResNet-18, one input channel, no pretrained weights"], ["RawNetLite", "E14", "learnable sinc filters on the raw waveform, residual blocks, GRU"]]
  .forEach(([n, id, d], i) => {
    const x = M + i * 3.07;
    card(s, x, 1.6, 2.85, 3.0, `${n} card`);
    T(s, n, { x: x + 0.25, y: 1.8, w: 2.4, h: 0.5, fontSize: 20, bold: true, fontFace: THEME.headFontFace, color: C.text1, objectName: `${n} name` });
    T(s, fmtParams(params(id)), { x: x + 0.25, y: 2.35, w: 2.4, h: 0.6, fontSize: 28, bold: true, color: C.accent2, objectName: `${n} params` });
    T(s, "parameters", { x: x + 0.25, y: 2.95, w: 2.4, h: 0.3, fontSize: 12, color: C.accent5, objectName: `${n} unit` });
    T(s, d, { x: x + 0.25, y: 3.35, w: 2.4, h: 1.1, fontSize: 13, color: C.text2, valign: "top", objectName: `${n} detail` });
  });
bullets(s, ["Class-weighted cross-entropy; AdamW, learning rate 1e-4, warm-up then cosine decay, batch 32",
  "Keep the epoch with the lowest dev EER; stop after 6 epochs without improvement",
  "Every run saves its config, git commit, package list and checkpoints; runs resume after power cuts"], M, 4.95, W - 2 * M, 1.8, 15);

// ------------------------------------------------------------------ 7. protocol
s = content("Data and method", "Evaluation protocol: the test sets are never consulted",
  "This is what makes the results trustworthy. The selection rule was written before the first run. The threshold for accuracy, precision, recall and F1 is the dev EER threshold, frozen and reused unchanged on the test sets.");
[["1", "Select on dev only", "Lowest dev EER; within 0.2 points, lower dev loss; then the cheaper model"],
 ["2", "Freeze the threshold", "The dev EER point sets the decision threshold for every other split"],
 ["3", "Test once", "Eval and In-the-Wild are scored only after the choice is made"]]
  .forEach(([k, t, d], i) => {
    const y = 1.65 + i * 1.35;
    s.addShape(pres.shapes.OVAL, { x: M, y, w: 0.75, h: 0.75, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: `step ${k} dot` });
    T(s, k, { x: M, y, w: 0.75, h: 0.75, align: "center", valign: "middle", fontSize: 22, bold: true, color: C.background1, objectName: `step ${k} number` });
    T(s, t, { x: M + 1.0, y: y - 0.05, w: 5.4, h: 0.45, fontSize: 19, bold: true, color: C.text1, objectName: `step ${k} title` });
    T(s, d, { x: M + 1.0, y: y + 0.42, w: 5.4, h: 0.6, fontSize: 14, color: C.text2, valign: "top", objectName: `step ${k} detail` });
  });
card(s, 7.3, 1.6, 5.43, 3.9, "metric card");
T(s, [{ text: "Metrics", options: { bold: true, breakLine: true, fontSize: 18 } },
  { text: "EER: the error rate where false alarms equal misses (primary)", options: { bullet: true, breakLine: true } },
  { text: "Accuracy, precision, recall, F1, confusion matrix at the frozen threshold", options: { bullet: true, breakLine: true } },
  { text: "Generalisation gap = test EER − dev EER", options: { bullet: true, breakLine: true } },
  { text: "Per-attack EER for A07–A19", options: { bullet: true } }],
  { x: 7.6, y: 1.85, w: 4.85, h: 3.5, fontSize: 15, color: C.text1, valign: "top", paraSpaceAfter: 8, objectName: "metric text" });

// ------------------------------------------------------------------ 8. gap overview
pres.addSection({ title: "Results" });
s = content("Results", "Every run sits far above the no-gap line",
  "One point per run: development EER against test EER on log axes. If a model generalised, its points would sit near the diagonal. None do. Development error differs by fractions of a point between runs, test error by tens of points.");
image(s, path.join(FIG, "gap_scatter.png"), M, 1.4, 6.6, 5.35, "gap scatter");
stat(s, 7.7, 1.8, 5, `${nTrained} runs`, "trained, every one selected and evaluated the same way", C.accent2, "runs stat");
stat(s, 7.7, 3.9, 5, `${p(Math.min(...summary.map((r) => 100 * Number(r.itw_eer))))} – ${p(Math.max(...summary.map((r) => 100 * Number(r.itw_eer))))}`,
  `range of In-the-Wild EER across all runs, while dev EER never exceeds ${p(Math.max(...summary.map((r) => 100 * Number(r.dev_eer))))}`, C.accent1, "itw range stat");

// ------------------------------------------------------------------ 9. architectures
s = content("Results", "Bigger models fit the benchmark, not the real world",
  "Dev error is almost identical across architectures. On In-the-Wild the two large spectrogram models are no better than chance while the smallest model is best. With one seed per model this is an observed pattern, not a law.");
eerChart(s, ["E01", "E05", "E13", "E14"], [`SimpleCNN ${fmtParams(params("E01"))}`, `LCNN ${fmtParams(params("E05"))}`, `ResNet-18 ${fmtParams(params("E13"))}`, `RawNetLite ${fmtParams(params("E14"))}`],
  M, 1.4, 8.2, 5.35, "Stage B: EER by architecture (%)", "architecture chart");
bullets(s, [`Dev EER of SimpleCNN, LCNN and ResNet-18 all within 0.2 points (${e("E13", "dev", 2)}–${e("E01", "dev", 2)}); RawNetLite ${e("E14", "dev", 2)}`, `ResNet-18 won on dev loss and was carried forward`,
  `In-the-Wild: SimpleCNN ${e("E01", "itw")} vs ResNet-18 ${e("E13", "itw")}`, "Extra capacity mostly fits dataset-specific cues"], 9.1, 1.7, 3.63, 4.8, 15);

// ------------------------------------------------------------------ 10. silence shortcut
s = content("Results", "Remove the silence and the score collapses",
  "E09b re-scores the trained baseline after trimming silence from every test file: unseen-attack error jumps. E09a retrains without silence: real-world error drops to the lowest of any run. The model had been listening to silence, not to the voice.");
[["Baseline E01", e("E01", "eval"), "eval EER as trained", C.accent2],
 ["Same model, silence trimmed at test (E09b)", e("E09b", "eval"), "eval EER: the shortcut was doing the work", C.accent1],
 ["Retrained without silence (E09a)", e("E09a", "itw"), `In-the-Wild EER, best of all ${nTrained} runs (baseline ${e("E01", "itw")})`, C.accent4]]
  .forEach(([t, big, lab, col], i) => {
    const x = M + i * 4.1;
    card(s, x, 1.6, 3.85, 3.6, `shortcut card ${i}`);
    T(s, t, { x: x + 0.3, y: 1.8, w: 3.3, h: 0.8, fontSize: 16, bold: true, color: C.text1, valign: "top", objectName: `shortcut ${i} title` });
    stat(s, x + 0.3, 2.75, 3.3, big, lab, col, `shortcut ${i}`);
  });
T(s, "Lesson: a benchmark score can come from a recording artefact. Removing it costs a little on ASVspoof and helps a lot on real audio.",
  { x: M, y: 5.6, w: W - 2 * M, h: 0.8, fontSize: 17, bold: true, color: C.text1, objectName: "shortcut lesson" });

// ------------------------------------------------------------------ 11. augmentation + seeds
s = content("Results", "Augmentation helps on new attacks, but dev cannot see it",
  "Augmentation was added cumulatively to ResNet-18. RawBoost almost halved the unseen-attack error. The dev set ranked these runs the other way, so the rule kept E13. The three seeds of the final configuration show how much In-the-Wild error moves from randomness alone.");
eerChart(s, ["E13", "E17", "E18", "E19"], ["None (E13)", "+ noise, gain", "+ RawBoost", "+ SpecAugment"], M, 1.4, 8.2, 5.35, "Stage E: EER by augmentation (%)", "augmentation chart");
bullets(s, [`RawBoost: eval EER ${e("E13", "eval")} → ${e("E18", "eval")}`, `Dev EER rose (${e("E13", "dev", 2)} → ${e("E18", "dev", 2)}), so dev-only selection kept E13`,
  `Seed spread of the final model on In-the-Wild: ${seed("itw").min.toFixed(1)}–${seed("itw").max.toFixed(1)}%`, "So In-the-Wild differences of a few points between single runs are noise"], 9.1, 1.7, 3.63, 4.8, 15);

// ------------------------------------------------------------------ 12. WavLM
s = content("Results", "Pretrained features: far better on unseen attacks",
  "E20 is our single pretrained comparison: frozen WavLM-base features with a small trained head. It is by far the best on unseen attacks, yet the worst of these three on dev, so our rule would rank it last. On In-the-Wild it only matches our small SimpleCNN baseline.");
eerChart(s, ["E13", "E18", "E20"], ["ResNet-18 (selected)", "ResNet-18 + RawBoost", "WavLM + head (E20)"], M, 1.4, 7.6, 5.35, "Selected model vs best augmentation vs pretrained (%)", "wavlm chart");
bullets(s, [`Eval EER ${e("E20", "eval", 2)}, the lowest of every run`, `Dev EER ${e("E20", "dev", 2)}: ranks last on dev, first on eval`,
  `In-the-Wild ${e("E20", "itw", 2)}, the same as SimpleCNN (${e("E01", "itw", 2)})`, "Pretraining solves unseen attacks, not the real-world shift", "Comparison row only: the course asks for from-scratch models"], 8.5, 1.7, 4.23, 4.9, 15);

// ------------------------------------------------------------------ 13. final model
s = content("Results", "Final model: three seeds, one deployed",
  "The selected configuration retrained with three seeds. The deployed seed is the one with the lowest dev EER, as fixed in the protocol. The confusion matrices use the frozen dev threshold: unseen attacks slip through as real, and on In-the-Wild most real voices are flagged as fake.");
s.addTable([
  ["Seed", "Dev EER", "Eval EER", "ITW EER"].map((t) => ({ text: t, options: { bold: true, fill: { color: HEX.lt2 } } })),
  ...[["42", "E13"], ["1", "FINAL_s1"], ["7 (deployed)", "FINAL_s7"]].map(([k, id]) => [k, e(id, "dev", 2), e(id, "eval"), e(id, "itw")]),
  ["mean ± std", ms("dev", 2), ms("eval"), ms("itw")].map((t) => ({ text: t, options: { bold: true } })),
], { x: M, y: 1.6, w: 5.6, colW: [1.6, 1.3, 1.35, 1.35], fontFace: THEME.bodyFontFace, fontSize: 14, color: HEX.dk1,
  border: { type: "solid", pt: 0.75, color: "D8D4CC" }, rowH: 0.48, valign: "middle", objectName: "seed table" });
bullets(s, [`Deployed model at its frozen threshold: balanced accuracy ${p(100 * served.splits.eval.balanced_accuracy)} on eval, ${p(100 * served.splits.itw.balanced_accuracy)} on In-the-Wild`,
  "The threshold that is perfect on dev does not transfer"], M, 4.4, 5.6, 1.9, 15);
image(s, path.join(FIG, `confusion_${R(SERVED).run.split("_20")[0]}.png`), 6.5, 1.45, 6.23, 5.3, "confusion matrices");

// ------------------------------------------------------------------ 14. failures
s = content("Results", "Its mistakes track recording conditions, not synthesis",
  "The five real recordings it is most sure are fake, and the five fakes it is most sure are real. The genuine clips start speaking immediately with dense, compressed-audio energy; the missed fakes have pauses and a steady noise floor. It is reacting to the channel, the same shortcut as before.");
image(s, path.join(FIG, `failures_itw_${R(SERVED).run.split("_20")[0]}.png`), M, 1.35, W - 2 * M, 4.6, "failure examples");
const scores = readCsv(path.join(ROOT, "runs", R(SERVED).run, "scores_itw.csv")).filter((r) => r.label === "0");
const sat = scores.filter((r) => Number(r.score) >= 0.9999).length;
T(s, `${(100 * sat / scores.length).toFixed(1)}% of genuine In-the-Wild recordings get a fake score of at least 0.9999: for this model, "fake" is the default on internet audio.`,
  { x: M, y: 6.1, w: W - 2 * M, h: 0.7, fontSize: 16, bold: true, color: C.text1, objectName: "failure takeaway" });

// ------------------------------------------------------------------ 15. deployment
pres.addSection({ title: "Deployment" });
s = content("Deployment", "Deployed as a REST API with a plain-language demo page",
  "Live demo goes here. Upload a fake evaluation clip, then a real In-the-Wild clip that the model gets wrong, and point to the reliability table on the page: it states the app's real accuracy, including where it fails.");
image(s, path.join(FIG, "api_demo.png"), M, 1.4, 5.8, 5.35, "demo screenshot");
bullets(s, ["FastAPI: /predict, /model-info, /health and the demo page",
  "Same preprocessing as evaluation; 4 s windows, 2 s hop, mean score", "Live at spoofsentinel.onrender.com (CPU Docker image on Render); model on the Hugging Face Hub",
  `Automated tests: ${pytest}; CI runs tests and the Docker build on every PR`, "Uploads are processed in memory and never stored"], 6.9, 1.6, 5.83, 5.0, 16);

// ------------------------------------------------------------------ 16. conclusions
pres.addSection({ title: "Closing" });
s = content("Closing", "Conclusions and limitations",
  "Close with the answer to the research question: the choices that reduce the gap exist (silence-free training, RawBoost, pretrained features), but a dev set from the training distribution cannot find them. Then the honest limits.");
card(s, M, 1.6, 5.9, 4.9, "conclusions card"); card(s, M + 6.2, 1.6, 5.9, 4.9, "limits card");
T(s, [{ text: "What we found", options: { bold: true, breakLine: true, fontSize: 19 } },
  { text: "The benchmark dev set says almost nothing about generalisation", options: { bullet: true, breakLine: true } },
  { text: `Silence-free training: best In-the-Wild EER (${e("E09a", "itw")})`, options: { bullet: true, breakLine: true } },
  { text: `RawBoost: unseen-attack EER ${e("E13", "eval")} → ${e("E18", "eval")}`, options: { bullet: true, breakLine: true } },
  { text: `Pretrained WavLM: ${e("E20", "eval", 2)} on unseen attacks`, options: { bullet: true, breakLine: true } },
  { text: "None could be chosen by dev-only selection", options: { bullet: true } }],
  { x: M + 0.3, y: 1.85, w: 5.3, h: 4.5, fontSize: 16, color: C.text1, valign: "top", paraSpaceAfter: 8, objectName: "conclusions text" });
T(s, [{ text: "Limitations", options: { bold: true, breakLine: true, fontSize: 19 } },
  { text: "English, 2019-era synthesis systems", options: { bullet: true, breakLine: true } },
  { text: "Single seed per sweep; first-4 s crop at test", options: { bullet: true, breakLine: true } },
  { text: "No codec or telephone-channel augmentation", options: { bullet: true, breakLine: true } },
  { text: "Next: a validation set with held-out attacks or real-world audio", options: { bullet: true } }],
  { x: M + 6.5, y: 1.85, w: 5.3, h: 4.5, fontSize: 16, color: C.text1, valign: "top", paraSpaceAfter: 8, objectName: "limits text" });

// ------------------------------------------------------------------ 17. team + Q&A
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Closing" });
s.addImage({ path: path.join(ASSET, "mark_white.png"), x: M, y: 0.8, w: 1.25, h: 1.01, objectName: "logo" });
s.addText("Thank you. Questions?", { placeholder: "title" });
[["Abdul Moaiz", "Experiment design, models and training, analysis, Hugging Face release"],
 ["Abdullah Nadeem", "Literature review, dataset verification, EDA write-up, reproduction, editing"],
 ["Shah Abdullah", "Demo page and Docker testing, Render deployment, live testing, tests, slides"]]
  .forEach(([n, d], i) => {
    T(s, n, { x: M + i * 4.1, y: 4.4, w: 3.8, h: 0.45, fontSize: 18, bold: true, color: "FFFFFF", objectName: `${n} name` });
    T(s, d, { x: M + i * 4.1, y: 4.9, w: 3.8, h: 1.2, fontSize: 13, color: "B9B4AA", valign: "top", objectName: `${n} role` });
  });
T(s, "spoofsentinel.onrender.com · github.com/igmoiiz/SpoofSentinel · huggingface.co/igmoiiz/SpoofSentinel", { x: M, y: 6.55, w: 11, h: 0.4, fontSize: 13, color: "B9B4AA", objectName: "links" });
s.addNotes("Each member summarises their own part in one sentence, then open the floor for questions.");

// ------------------------------------------------------------------ write
pres.writeFile({ fileName: OUT }).then(async () => {
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
});
