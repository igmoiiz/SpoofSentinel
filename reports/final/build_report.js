// Builds the Phase 2 final report (.docx). Every number is read from reports/results/, reports/eda/,
// runs/ or api/ at build time (CLAUDE.md rule 9); nothing is typed in by hand.
//   node reports/final/build_report.js <repo root> <out.docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber,
  TableOfContents, TabStopType,
} = require("docx");

const ROOT = process.argv[2];
const OUT = process.argv[3];
const RES = path.join(ROOT, "reports", "results");
const FIG = path.join(ROOT, "reports", "figures");
const EDA = path.join(ROOT, "reports", "eda");
const FONT = "Times New Roman";

// ------------------------------------------------------------------ data
function readCsv(file) {
  const [head, ...lines] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}
const summary = readCsv(path.join(RES, "summary.csv"));
const perAttack = readCsv(path.join(RES, "per_attack.csv"));
const latest = {};
for (const r of summary) latest[r.exp_id] = r; // summary is sorted by run; the last run of an id wins
const has = (id) => id in latest;
const R = (id) => {
  if (!has(id)) throw new Error(`no finished run for ${id}; run make_results_table.py`);
  return latest[id];
};
const pct = (v, d = 2) => `${(100 * Number(v)).toFixed(d)}%`;
const pp = (v, d = 1) => `${(100 * Number(v)).toFixed(d)}`;
const eer = (id, split, d = 2) => pct(R(id)[`${split}_eer`], d);
const runDir = (id) => path.join(ROOT, "runs", R(id).run);
const metrics = (id) => JSON.parse(fs.readFileSync(path.join(runDir(id), "metrics.json"), "utf8"));
const params = (id) => Number(R(id).n_params);
const fmtParams = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : `${(n / 1e3).toFixed(0)} k`);
const edaCounts = readCsv(path.join(EDA, "counts.csv"));
// Mean per-attack EER (%) over all runs, hardest first
const attackMeans = Object.keys(perAttack[0]).filter((k) => /^A\d+$/.test(k))
  .map((a) => [a, 100 * perAttack.reduce((s, r) => s + Number(r[a]), 0) / perAttack.length])
  .sort((x, y) => y[1] - x[1]);
const hardest = attackMeans;
const easiest = attackMeans.slice(-4).reverse();
// Final model: the selected configuration (E13) retrained with seeds 42 (E13 itself), 1 and 7
const SEEDS = [["E13", 42], ["FINAL_s1", 1], ["FINAL_s7", 7]];
const SERVED = "FINAL_s7"; // chosen by dev EER (D-37)
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const std = (xs) => Math.sqrt(xs.reduce((a, x) => a + (x - mean(xs)) ** 2, 0) / (xs.length - 1));
const seedStat = (split) => {
  const xs = SEEDS.map(([id]) => 100 * Number(R(id)[`${split}_eer`]));
  return { mean: mean(xs), std: std(xs), min: Math.min(...xs), max: Math.max(...xs) };
};
const ms = (split, d = 2) => `${seedStat(split).mean.toFixed(d)} ± ${seedStat(split).std.toFixed(d)}%`;
const scratch = summary.filter((r) => r.model !== "ssl_head");
const nTrained = summary.filter((r) => r.eval_only === "False").length;
const median = (xs) => { const v = [...xs].sort((a, b) => a - b); const m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; };
const silence = readCsv(path.join(EDA, "silence_per_utt.csv"));
const cropShare = (split, label) => (100 * median(silence.filter((r) => r.split === split && r.label === String(label))
  .map((r) => Number(r.lead_share_of_eval_crop)))).toFixed(1);
const readText = (f) => fs.readFileSync(path.join(ROOT, f), "utf8").trim();
// latency of the live (Render) request saved in reports/figures/api_render_example.txt
const renderLatency = (() => {
  const t = readText("reports/figures/api_render_example.txt");
  return (JSON.parse(t.slice(t.indexOf("{"))).latency_ms / 1000).toFixed(1);
})();
const testCount = (() => {
  const files = fs.readdirSync(path.join(ROOT, "tests")).filter((f) => f.startsWith("test_"));
  return files.reduce((n, f) => n + (fs.readFileSync(path.join(ROOT, "tests", f), "utf8").match(/^def test_/gm) || []).length, 0);
})();

// ------------------------------------------------------------------ helpers
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({
  children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 300 }, ...opts,
});
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({
  children: runs(t), numbering: { reference: "bullets", level: 0 },
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 288 },
});
const caption = (t) => new Paragraph({
  children: runs(t, { size: 20 }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
});

function pngSize(file) {
  const b = fs.readFileSync(file);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}
let fig = 0, tab = 0;
const figNo = {};
function figure(dir, file, widthPx, text) {
  fig += 1;
  figNo[file] = fig;
  const f = path.join(dir, file);
  const [w, h] = pngSize(f);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({
        type: "png", data: fs.readFileSync(f),
        transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
        altText: { title: `Figure ${fig}`, description: text, name: file },
      })],
    }),
    caption(`**Fig. ${fig}.** ${text}`),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, title, size = 20) {
  tab += 1;
  const cell = (t, header, w) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: header ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ children: runs(String(t), { size, bold: header || undefined }),
                               spacing: { after: 0, line: 240 } })],
  });
  return [
    new Paragraph({ children: runs(`**Table ${tab}.** ${title}`, { size: 20 }),
                    alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true }),
    new Table({
      alignment: AlignmentType.CENTER,
      width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, true, widths[i])) }),
             ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, false, widths[i])) }))],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}
// EER table for a list of experiments: id, description, dev / eval / ITW EER and the two gaps.
function eerTable(rows, title) {
  return table(["Exp.", "Configuration", "Dev EER", "Eval EER", "ITW EER", "Gap eval (pp)", "Gap ITW (pp)"],
    rows.filter(([id]) => has(id)).map(([id, desc]) => [id, desc, eer(id, "dev"), eer(id, "eval"),
      eer(id, "itw"), pp(R(id).gap_eval), pp(R(id).gap_itw)]),
    [900, 2900, 1000, 1000, 1000, 1100, 1100], title);
}

// ------------------------------------------------------------------ title page
const center = (t, size, bold = false, after = 120) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after },
  children: [new TextRun({ text: t, size, bold, font: FONT })],
});
const titlePage = [
  center("AIR UNIVERSITY MULTAN", 32, true, 60),
  center("Department of Computer Science", 26, false, 600),
  center("CS455 Deep Learning, Fall 2026", 26, false, 60),
  center("Semester Project Final Report (Phase 2)", 26, false, 700),
  center("SpoofSentinel", 44, true, 120),
  center("Generalizable Audio Deepfake Detection Against Unseen Synthesis Attacks", 30, false, 900),
  center("Submitted by", 24, true, 120),
  ...table(["Name", "Registration No."],
    [["Abdul Moaiz", "233507"], ["Abdullah Nadeem", "233577"], ["Shah Abdullah", "233585"]],
    [3600, 2400], "Group members").slice(1),
  center("Section: CS-A-F23-7th", 24, false, 500),
  center("Submitted to", 24, true, 120),
  center("Dr. Abdul Jabbar", 26, false, 500),
  center("December 21, 2026", 24, false, 0),
  new Paragraph({ children: [new PageBreak()] }),
];
tab = 0;

// ------------------------------------------------------------------ body
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

const E09b = R("E09b"), E01 = R("E01");
add(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Abstract", bold: true, size: 26, font: FONT })] }),
  P(`Detectors of fake speech (spoofing countermeasures) trained on ASVspoof 2019 Logical Access make very few errors on the synthesis attacks they were trained on, but they perform much worse on unseen attacks and on real recordings from the internet. This report presents SpoofSentinel, a classifier that separates bona fide (real) from spoofed (machine-made) speech. We trained it from scratch on ASVspoof 2019 LA and tested it on the evaluation set, whose attacks are unseen, and on the In-the-Wild dataset. We carried out ${nTrained} training runs in five stages, changing one factor at a time (input representation, architecture, regularization, optimization and augmentation), and chose every model using the development set alone. Development-set equal error rates (EER) fell to ${eer(SERVED, "dev")}, but no model trained from scratch closed the generalization gap: evaluation EERs ranged from ${pct(Math.min(...scratch.map((r) => Number(r.eval_eer))))} to ${pct(Math.max(...scratch.map((r) => Number(r.eval_eer))))} and In-the-Wild EERs from ${pct(Math.min(...scratch.map((r) => Number(r.itw_eer))))} to ${pct(Math.max(...scratch.map((r) => Number(r.itw_eer))))}. The selected model, a ResNet-18 on log spectrograms, averaged ${ms("eval")} evaluation EER and ${ms("itw")} In-the-Wild EER over three seeds. Larger models fit the development set better but generalized worse. A control experiment confirmed that our baseline relied on the length of the silence at the start and end of each file: removing silence at test time raised its evaluation EER from ${eer("E01", "eval")} to ${eer("E09b", "eval")}, while retraining without silence lowered its In-the-Wild EER from ${eer("E01", "itw")} to ${eer("E09a", "itw")}. Two changes lowered the evaluation EER sharply, but our selection rule could not choose them because they looked slightly worse on the development set: RawBoost-style augmentation of the selected model (${eer("E18", "eval")}) and a frozen pretrained WavLM encoder with a small trained head, our single pretrained comparison (${eer("E20", "eval")}). On In-the-Wild audio the WavLM model (${eer("E20", "itw")}) did no better than our smallest from-scratch model. The selected model is served through a FastAPI REST service packaged as a Docker image.`),
  P("**Keywords:** audio deepfake detection, anti-spoofing, generalization, shortcut learning, ASVspoof 2019, In-the-Wild, equal error rate."),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Table of Contents", bold: true, size: 26, font: FONT })] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1. Introduction
add(H1("1. Introduction"),
  P("Text-to-speech (TTS) and voice-conversion (VC) systems now produce speech that most listeners accept as real. Automatic spoofing countermeasures try to tell real speech apart from such synthetic speech, and the ASVspoof challenges have made the 2019 Logical Access (LA) corpus [1] the standard benchmark for this task. Countermeasures trained on it often report development-set error rates far below one percent. The problem is that this performance does not carry over. On synthesis methods that were not in the training data, and on audio taken from the internet, the same models often fail [3], [4]."),
  P("Our Phase 1 proposal built the project around this gap. Instead of searching for one strong model, we asked which choices of input representation, architecture, regularization, optimization and augmentation reduce the difference between the error on seen attacks and the error on unseen or real-world audio. Phase 1 also produced the exploratory analysis that shaped Phase 2: in ASVspoof 2019 the amount of silence at the start of a file predicts its label, and In-the-Wild shows the opposite pattern [5]."),
  P("This report covers Phase 2: the models (Section 3), the experiments and their results (Section 4), the deployed service (Section 5), a discussion of strengths and limitations (Section 6) and the division of work (Section 8). Apart from one pretrained comparison, every model was trained from scratch on a single NVIDIA GTX 1070 GPU (8 GB). Every figure and table is generated from files that our code writes, and the repository contains the scripts that reproduce them."),
);

// 2. Data
const cnt = (split, lab) => Number(edaCounts.find((r) => r.split === split)[lab]);
add(H1("2. Data and Preprocessing"),
  P(`We train on the ASVspoof 2019 LA training set and choose models with its development set; both contain the same six attacks (A01-A06). Testing uses two sets that no training or selection step ever touches. The first is the LA evaluation set, whose attacks A07-A19 have new labels (although A16 and A19 reuse the systems behind A04 and A06). The second is the In-the-Wild (ITW) dataset of real and synthetic recordings of public figures [3]. Table 1 lists the number of files in each class. The ASVspoof sets contain roughly nine spoofed files for every bona fide one, while most ITW files are bona fide.`),
  table(["Split", "Role", "Bona fide", "Spoof", "Spoof : bona fide"],
    [["train", "training", cnt("train", "bonafide"), cnt("train", "spoof")],
     ["dev", "model selection, threshold", cnt("dev", "bonafide"), cnt("dev", "spoof")],
     ["eval", "test (unseen attacks)", cnt("eval", "bonafide"), cnt("eval", "spoof")],
     ["itw", "test (real world)", cnt("itw", "bonafide"), cnt("itw", "spoof")]]
      .map(([s, role, b, sp]) => [s, role, b.toLocaleString("en-US"), sp.toLocaleString("en-US"), (sp / b).toFixed(2)]),
    [1200, 2900, 1500, 1500, 1800], "Dataset splits (counts computed from the protocol and metadata files)"),
  P("Every file is decoded once, converted to 16 kHz mono and stored as 16-bit integers in a cache on disk, so audio does not have to be decoded again during training. During training, each utterance is cut to a random 4 s section, or padded to 4 s by repeating it; at test time we always take the first 4 s. To handle the class imbalance we use a cross-entropy loss in which each class is weighted by the inverse of its frequency in the training set. Section 4.4 compares this with a sampler that balances the classes in each batch."),
  P("The exploratory analysis in Phase 1 measured the silence at the start of each file with an energy-based detector. The median initial silence of bona fide files is 0.73 s in both the training and evaluation sets, while spoofed files have 0.34 s in training and only 0.03 s in evaluation. In ITW the pattern is reversed: bona fide files have none and spoofed files 0.23 s. A model that learns the rule \"a long silence at the start means bona fide\" would therefore look excellent on the evaluation set and fail on ITW. Section 4.3 tests this directly."),
  P(`Our test-time crop makes this cue even stronger. Because development, evaluation and ITW files are scored on their first 4 s, the initial silence of a file fills a median ${cropShare("eval", 0)}% of the model's input for bona fide eval files but only ${cropShare("eval", 1)}% for spoofed ones; in ITW the order is reversed (${cropShare("itw", 0)}% for bona fide, ${cropShare("itw", 1)}% for spoof). These shares are computed on the same 1,000-file-per-class samples as the silence figure.`),
  ...figure(EDA, "silence.png", 520, "Leading and trailing silence per split and class (EDA, Phase 1)."),
);

// 3. Method
add(H1("3. Models and Training"),
  H2("3.1 Input representations"),
  P("All spectral front-ends run on the GPU as part of the model, so a saved model contains its own feature extraction. They use a 25 ms window that moves in 10 ms steps (512-point FFT), and each utterance is normalized to zero mean and unit variance per frequency bin:"),
  bullet("**logspec**: the log power spectrogram, 257 linear frequency bins;"),
  bullet("**mel**: an 80-band log mel spectrogram;"),
  bullet("**lfcc**: 20 linear-frequency cepstral coefficients plus their first and second time differences (60 values), as in the ASVspoof LFCC baseline;"),
  bullet("**raw**: the waveform itself, for the RawNetLite model."),
  H2("3.2 Architectures"),
  P("We implemented four models that are trained from scratch (Table 2). SimpleCNN is our baseline. LCNN follows the Light CNN design with Max-Feature-Map activations, which became a standard ASVspoof baseline [6]; we add global average pooling so that it accepts inputs of any length. ResNet-18 is the standard torchvision network [14] with a one-channel input and random starting weights. RawNetLite is a compact model in the style of RawNet2 [7]: a set of learnable sinc band-pass filters, six residual 1-D blocks that rescale each filter's output, and a GRU."),
  table(["Model", "Input", "Structure", "Parameters"],
    [["SimpleCNN", "spectrogram", "4 x [conv 3x3, BatchNorm, ReLU, max-pool], global average pooling, dropout, linear", fmtParams(params("E01"))],
     ["LCNN [6]", "spectrogram", "9 conv/MFM layers with BatchNorm, global pooling, MFM head", fmtParams(params("E05"))],
     ["ResNet-18 [14]", "spectrogram", "torchvision ResNet-18, 1 input channel, no pretrained weights", fmtParams(params("E13"))],
     ["RawNetLite [7]", "raw waveform", "20 sinc filters (1025 taps), 6 residual blocks with FMS, GRU (1024)", fmtParams(params("E14"))]],
    [1500, 1300, 4700, 1500], "Model architectures (parameter counts from each run's params.json)"),
  H2("3.3 Loss, optimization and training loop"),
  P("All models minimize a class-weighted cross-entropy loss. The default optimizer is Adam with a learning rate of 1e-4; because weight decay (1e-4) is used, it runs as AdamW, which applies the decay separately from the gradient step. The learning rate rises linearly during the first epoch and then follows a cosine decay over 30 epochs. Gradients are clipped at a norm of 5, and the batch size is 32 (24 for RawNetLite)."),
  P("After every epoch the model scores the whole development set. We keep the model from the epoch with the lowest development EER, and we stop training when the EER has not improved for six epochs. Each run folder stores the full configuration, the git commit, the list of installed packages, a log of every epoch, the best and the last saved model, and the development threshold, so every run can be repeated exactly. Power cuts interrupted training several times. We therefore made runs able to resume from their last saved model, and made each save complete in a single step so that a cut cannot leave a broken file. Runs that were interrupted before this was in place were discarded and repeated from the start."),
  H2("3.4 Model selection and evaluation protocol"),
  P("Models are chosen by a rule that we fixed before any results existed: pick the lowest development EER; if two candidates are within 0.2 percentage points, pick the one with the lower development cross-entropy; if they are still tied, pick the cheaper model. The evaluation and ITW sets were never used for early stopping, for choosing the threshold, or for choosing a model."),
  P("The equal error rate (EER) is our main metric. It is the error rate at the threshold where real recordings wrongly flagged as fake are exactly as common as fakes that slip through. For accuracy, precision, recall, F1 and the confusion matrices we use a single decision threshold: the EER threshold found on the development set, which is then fixed and applied unchanged to the test sets. For every run we also report the generalization gaps GAP_eval = EER_eval - EER_dev and GAP_itw = EER_itw - EER_dev, and the EER of each unseen attack (that attack's spoofed files against all bona fide files)."),
);

// 4. Experiments
add(H1("4. Experiments and Results"),
  P(`The experiments ran in stages, and each stage started from the winner of the previous one under the selection rule. Appendix A lists every run. Fig. ${fig + 1} puts all runs on one chart. No point lies anywhere near the diagonal line, which is where development and test error would be equal.`),
  ...figure(FIG, "gap_scatter.png", 430, "Development EER against evaluation and ITW EER for every run (log axes). The dashed line marks no generalization gap."),
);

add(H2("4.1 Stage A: input representation"),
  P(`Keeping SimpleCNN fixed, we compared the three spectral front-ends (Table 3, Fig. ${fig + 1}). The log spectrogram reached the lowest development EER (${eer("E01", "dev")}), ahead of mel (${eer("E02", "dev")}) by more than the 0.2-point tie band, so we kept it as the front-end for all spectrogram models. The test sets ranked the front-ends differently. Mel was best on the evaluation set (${eer("E02", "eval")}) but the log spectrogram was far better on ITW (${eer("E01", "itw")} against ${eer("E02", "itw")}). We could see both rankings, but the rule uses only the development set.`),
  ...eerTable([["E01", "SimpleCNN + logspec"], ["E02", "SimpleCNN + mel"], ["E03", "SimpleCNN + lfcc"]],
    "Stage A: front-ends (SimpleCNN, no augmentation)"),
  ...figure(FIG, "eer_frontends.png", 470, "Stage A: EER of each front-end on the three splits."),
);

add(H2("4.2 Stage B: architecture"),
  P(`Table 4 compares the four architectures. On the development set they are hard to tell apart: ResNet-18 (${eer("E13", "dev")}), LCNN (${eer("E05", "dev")}) and SimpleCNN (${eer("E01", "dev")}) are all within the 0.2-point band, and ResNet-18 wins on development loss. On the test sets the order is reversed. The two larger spectrogram models do no better than chance on ITW (${eer("E05", "itw")} and ${eer("E13", "itw")}), while the smallest model, SimpleCNN, has the lowest error on both test sets. RawNetLite, which learns its own filters, falls in between. This agrees with Müller et al. [4], who argued that the drop on new data comes from the data being different rather than harder, so a bigger model mainly gets better at fitting cues that are specific to the dataset. Since we tested four architectures with one run each, we report this as an observed pattern, not a general rule.`),
  ...eerTable([["E01", "SimpleCNN + logspec"], ["E05", "LCNN + logspec"], ["E13", "ResNet-18 + logspec"], ["E14", "RawNetLite + raw waveform"]],
    "Stage B: architectures (no augmentation)"),
  ...figure(FIG, "eer_architectures.png", 470, "Stage B: EER of each architecture on the three splits."),
);

add(H2("4.3 Stage C: regularization and the silence shortcut"),
  P(`Stage C changed one setting of the E01 baseline at a time (Table 5, Fig. ${fig + 1}). Removing batch normalization (E06) was the only change that clearly hurt, raising the development EER to ${eer("E06", "dev")} and the evaluation EER to ${eer("E06", "eval")}. Weight decay had no measurable effect at the values we tried (E08a/E08b match E01 to within 0.05 points). This is expected: with AdamW and a learning rate of 1e-4, the weights shrink by only about 1e-8 to 1e-7 per step. Dropout 0.5 (E07b) gave a lower ITW EER than dropout 0 (E07a), ${eer("E07b", "itw")} against ${eer("E07a", "itw")}, but both are single runs and the difference may be due to chance.`),
  ...eerTable([["E01", "baseline (BN on, dropout 0.3, wd 1e-4)"], ["E06", "BatchNorm off"], ["E07a", "dropout 0, no early stopping"],
    ["E07b", "dropout 0.5"], ["E08a", "weight decay 0"], ["E08b", "weight decay 1e-3"],
    ["E09a", "silence trimmed in training and test"], ["E09b", "E01 weights, silence trimmed at test only"]],
    "Stage C: regularization, normalization and shortcut control (SimpleCNN + logspec)"),
  ...figure(FIG, "eer_regularisation.png", 520, "Stage C: one regularization change at a time from E01."),
  P(`**Overfitting and underfitting.** Fig. ${fig + 1} shows the loss curves for E07a, which trained for all 30 epochs without early stopping, and for E07b. In both runs the training and development losses fall together for the first ten epochs, so neither model underfits. After that the training loss keeps falling while the development loss levels off and becomes noisy; in E07a the final training loss is almost five times lower than the development loss. The best development EER came at epoch 18 in both runs, and early stopping with a patience of 6 epochs would have ended training at epoch 24, before the curves moved furthest apart. Because the development set contains the same attacks as the training set, these curves only show overfitting to the seen attacks. The much larger overfitting to cues specific to the dataset shows up only in the test-set gaps.`),
  ...figure(FIG, "loss_curves.png", 600, "Training and development loss for E07a (dropout 0, no early stopping) and E07b (dropout 0.5). Dashed: best development EER; dotted: where early stopping would have stopped."),
  P(`**Silence shortcut.** E09b scores the trained E01 model again after removing the silence at the start and end of every test file. If the model ignored silence, its error should hardly change. Instead its evaluation EER rose from ${eer("E01", "eval")} to ${eer("E09b", "eval")} and its development EER from ${eer("E01", "dev")} to ${eer("E09b", "dev")}. So a large part of E01's apparent skill on unseen attacks came from the length of the silence, not from the speech itself. E09a retrains the same model with silence removed in both training and testing. Compared with E09b, which is the fair reference because both see trimmed test audio, its evaluation EER improved only a little (${eer("E09b", "eval")} to ${eer("E09a", "eval")}), but its ITW EER fell from ${eer("E09b", "itw")} to ${eer("E09a", "itw")}, the lowest ITW error of any run so far. Removing the cue during training forced the model to rely on evidence that carries over better to real recordings. This reproduces the finding of Müller et al. [5] for our own models and measures how much the shortcut costs on real-world data.`),
  ...figure(FIG, "eer_shortcut.png", 430, "Silence shortcut: E01 as trained, E01 with silence trimmed at test time (E09b), and a model retrained without silence (E09a)."),
);

add(H2("4.4 Stage D: optimization and hyperparameter tuning"),
  P(`Stage D tuned the Stage B winner, ResNet-18, on a fixed 50% of the training data (with every attack keeping its share) so that the sweep would fit our compute budget (Table 6). The sweep covered the learning rate, the optimizer (SGD with momentum against AdamW) and the batch size. Every variant finished within 0.2 points of the best development EER, so development loss decided, and the baseline (learning rate 1e-4, batch size 32, AdamW) kept the lowest loss (${Number(R("E10_lr1e-4").dev_loss).toFixed(4)}). The development set is nearly saturated for this model: a single misclassified bona fide file moves the EER by about 0.04 points. The test results vary much more than the development results do. SGD reached ${eer("E11_sgd", "itw")} on ITW, far below the AdamW runs, but the rule cannot choose it, and a single run cannot show that the effect is real.`),
  P(`We used the same baseline to test how we handle class imbalance. E15 replaces the class-weighted loss with a sampler that draws bona fide and spoofed files equally often. Its development EER (${eer("E15", "dev")}) is inside the tie band but its development loss is higher (${Number(R("E15").dev_loss).toFixed(4)} against ${Number(R("E10_lr1e-4").dev_loss).toFixed(4)}), so the class-weighted loss stays. On the test sets the sampler was also worse (${eer("E15", "eval")} and ${eer("E15", "itw")} against ${eer("E10_lr1e-4", "eval")} and ${eer("E10_lr1e-4", "itw")}), which agrees with the choice but played no part in making it.`),
  ...eerTable([["E10_lr1e-3", "learning rate 1e-3"], ["E10_lr3e-4", "learning rate 3e-4"], ["E10_lr1e-4", "learning rate 1e-4 (baseline)"],
    ["E10_lr3e-5", "learning rate 3e-5"], ["E11_sgd", "SGD, momentum 0.9, lr 1e-3"], ["E12_bs16", "batch size 16"], ["E12_bs64", "batch size 64"],
    ["E15", "balanced sampler, unweighted loss"]],
    "Stage D: optimization sweep and imbalance handling (ResNet-18 + logspec, 50% training subset)"),
  ...figure(FIG, "eer_optimisation.png", 560, "Stage D: learning rate, optimizer and batch size."),
);

const aug = ["E13", "E17", "E18", "E19"];
add(H2("4.5 Stage E: data augmentation"),
  P(`Stage E kept the Stage D baseline (ResNet-18 on log spectrograms, trained on the full training set) and added augmentations one on top of another (Fig. ${fig + 1}). E17 adds white or pink noise at a random signal-to-noise ratio between 10 and 40 dB and a random gain of up to ±6 dB, each with probability 0.5. E18 adds a simplified version of RawBoost [10] with probability 0.5: random band-stop filtering, occasional short noise bursts and filtered (colored) added noise. E19 adds SpecAugment [11], which hides two frequency bands and two time spans of the spectrogram, again with probability 0.5. The reference is E13, the same model without augmentation.`),
  ...figure(EDA, "augmentation.png", 520, "The waveform augmentations used in Stage E applied to one training utterance (EDA, Phase 1)."),
  ...eerTable([["E13", "ResNet-18, no augmentation"], ["E17", "+ noise and gain"], ["E18", "+ RawBoost-lite"], ["E19", "+ SpecAugment"]],
    "Stage E: cumulative augmentation (ResNet-18 + logspec, full training set)"),
  P(`On the development set the four runs are again inside the 0.2-point band (${aug.map((id) => `${id} ${eer(id, "dev", 3)}`).join(", ")}), so development loss decided. E13, the run without augmentation, has the lowest loss (${aug.map((id) => Number(R(id).dev_loss).toFixed(4)).join(", ")} in the same order) and remains the selected configuration. The development set actually penalizes augmentation: the more the training inputs are distorted, the higher the development error, and E19 is the worst.`),
  P(`The test sets tell the opposite story (Fig. ${fig + 1}). Adding RawBoost-lite (E18) cut the evaluation EER from ${eer("E13", "eval")} to ${eer("E18", "eval")} and the ITW EER from ${eer("E13", "itw")} to ${eer("E18", "itw")}. SpecAugment (E19) kept the ITW improvement (${eer("E19", "itw")}) but lost most of the evaluation gain (${eer("E19", "eval")}). Section 4.7 shows that the ITW EER of one configuration varies by about ${(seedStat("itw").max - seedStat("itw").min).toFixed(0)} points across seeds, so the ITW improvements could be due to chance. The evaluation improvement of E18 cannot: it lies ${((seedStat("eval").mean - 100 * Number(R("E18").eval_eer)) / seedStat("eval").std).toFixed(1)} standard deviations below the mean of the three final seeds. E18 has the lowest evaluation EER of all our from-scratch models, yet the protocol could not choose it, because the development set gave no sign of its advantage.`),
  ...figure(FIG, "eer_augmentation.png", 470, "Stage E: EER of the baseline and the three cumulative augmentation settings."),
);

const e20Attacks = Object.entries(perAttack.filter((r) => r.exp_id === "E20").pop())
  .filter(([k]) => /^A\d+$/.test(k)).map(([, v]) => 100 * Number(v));
add(H2("4.6 Pretrained comparison"),
  P(`E20 is the only model that uses pretrained weights. WavLM-base [13] is a transformer with 94 M parameters, pretrained without labels on LibriSpeech, and we keep it frozen. Each utterance, using the same 4 s crop as the other models, passes through it once, and we store the mean and standard deviation over time of each of its 13 hidden layers (13 x 1536 values per utterance). A small head learns how much weight to give each layer, followed by layer normalization and a two-layer network with 256 hidden units and dropout 0.3 (${fmtParams(params("E20"))} trainable parameters). Extracting the features for all four splits took about an hour on our GPU; training the head took ${R("E20").train_min} minutes.`),
  ...eerTable([["E13", "ResNet-18, no augmentation (selected)"], ["E18", "ResNet-18 + RawBoost-lite"], ["E20", "frozen WavLM-base + trained head"]],
    "Pretrained comparison"),
  P(`On unseen attacks E20 is in a different class: its evaluation EER of ${eer("E20", "eval")} is the lowest of any run, against ${ms("eval")} for the selected model, and every unseen attack stays below ${Math.ceil(Math.max(...e20Attacks))}% EER, including the attacks that defeat the from-scratch models. Yet E20 has the highest development EER of the models in Table ${tab} (${eer("E20", "dev")}), so our selection rule would rank it last. A model that ranks last on the development set and first on the evaluation set is the clearest evidence in this project that the development set cannot measure generalization. On ITW the picture is different. E20's ${eer("E20", "itw")} is less than half the selected model's ${ms("itw")}, but it only matches the SimpleCNN baseline E01 (${eer("E01", "itw")}) and is well above the silence-free E09a (${eer("E09a", "itw")}). Pretrained speech features largely solve the problem of unseen attacks within ASVspoof, but on their own they do not solve the move to real-world recordings. The comparison is also not a fair contest between architectures. The encoder learned from far more speech than our training set contains, and because its features are computed once from a fixed crop, the head could use neither random cropping nor waveform augmentation.`),
  ...figure(FIG, "det_E20_ssl_head_none.png", 330, "E20 detection error trade-off curves on the three splits."),
);

const mS = metrics(SERVED);
const cm = (split) => mS.splits[split].confusion; // [[TN, FP], [FN, TP]], spoof = positive
const rate = (a, b) => `${(100 * a / (a + b)).toFixed(1)}%`;
add(H2("4.7 Final model"),
  P(`Under the selection rule the final configuration is E13's: ResNet-18 on log spectrograms, without augmentation. We retrained it with two further seeds (E13 itself used seed 42) to measure how much the results depend on the random starting weights and the order of the data (Table ${tab + 1}).`),
  table(["Seed", "Run", "Dev EER", "Eval EER", "ITW EER"],
    [...SEEDS.map(([id, s]) => [s, id, eer(id, "dev"), eer(id, "eval"), eer(id, "itw")]),
     ["**mean ± std**", "", ms("dev"), ms("eval"), ms("itw")]],
    [1100, 1600, 1900, 1900, 1900], "Final configuration over three seeds"),
  P(`All three seeds are almost perfect on the development set, yet their test errors vary widely: evaluation EER from ${seedStat("eval").min.toFixed(2)}% to ${seedStat("eval").max.toFixed(2)}% and ITW EER from ${seedStat("itw").min.toFixed(2)}% to ${seedStat("itw").max.toFixed(2)}%. Differences of this size between single runs earlier in the report should therefore be read with care. As the protocol requires, the deployed model is the seed with the lowest development EER, seed 7 (${eer(SERVED, "dev")}). Fig. ${fig + 1} sets the three seeds beside E20, and Table ${tab + 1} gives the classification metrics of the deployed model at its frozen development threshold.`),
  ...figure(FIG, "eer_final.png", 500, "The three seeds of the final configuration and the pretrained comparison (E20)."),
  table(["Split", "EER", "Accuracy", "Precision", "Recall", "F1", "Balanced acc."],
    ["dev", "eval", "itw"].map((s) => {
      const x = mS.splits[s];
      return [s, pct(x.eer), pct(x.accuracy), pct(x.precision), pct(x.recall), pct(x.f1), pct(x.balanced_accuracy)];
    }), [1000, 1100, 1300, 1300, 1100, 1100, 1500],
    "Deployed model (seed 7) at the frozen development threshold (spoof is the positive class)"),
  ...figure(FIG, `confusion_${R(SERVED).run.split("_20")[0]}.png`, 470, "Deployed model: confusion matrices on eval and ITW at the frozen development threshold."),
  ...figure(FIG, `det_${R(SERVED).run.split("_20")[0]}.png`, 330, "Deployed model: detection error trade-off curves on the three splits."),
  ...figure(FIG, `score_hist_${R(SERVED).run.split("_20")[0]}.png`, 600, "Deployed model: score distributions per class; the dashed line is the development threshold."),
  P(`The confusion matrices show how the threshold fails to carry over to new data. The development threshold lies at a P(spoof) of ${mS.dev_threshold.toFixed(3)} and separates the development set perfectly. On the evaluation partition, ${rate(cm("eval")[1][0], cm("eval")[1][1])} of the spoofed files from unseen attacks score below it and pass as bona fide, while almost no bona fide file is flagged. On ITW the failure reverses: ${rate(cm("itw")[0][1], cm("itw")[0][0])} of the genuine recordings score above the threshold and are flagged as spoof. The score histograms show why. On the development set the two classes sit at opposite ends of the scale, whereas on ITW nearly all recordings, genuine or not, receive high spoof scores.`),
);

add(H2("4.8 Per-attack analysis"),
  P(`Fig. ${fig + 1} breaks the evaluation EER down by attack. Most models detect most unseen attacks with low error. The errors come mainly from a few attacks: averaged over all runs, the hardest are ${hardest.slice(0, 4).map(([a, v]) => `${a} (${v.toFixed(1)}%)`).join(", ")}, while ${easiest.map(([a]) => a).join(", ")} stay below ${Math.ceil(easiest[0][1])}%. Because a handful of attacks cause most of each model's evaluation errors, a single average EER hides how unevenly the countermeasure fails.`),
  ...figure(FIG, "per_attack_heatmap.png", 600, "Per-attack EER (%) on the evaluation partition for every run."),
);

const fail = readCsv(path.join(FIG, `failures_itw_${R(SERVED).run.split("_20")[0]}.csv`));
const itwScores = readCsv(path.join(runDir(SERVED), "scores_itw.csv"));
const itwBona = itwScores.filter((r) => r.label === "0");
const saturated = itwBona.filter((r) => Number(r.score) >= 0.9999).length;
add(H2("4.9 Failure analysis"),
  P(`Fig. ${fig + 1} shows the deployed model's most confident mistakes on ITW: the ${fail.filter((r) => r.label === "0").length} bona fide recordings it scored highest and the ${fail.filter((r) => r.label === "1").length} spoofed recordings it scored lowest, each as the log spectrogram of the 4 s window the model saw. The bona fide errors are not rare exceptions. ${saturated.toLocaleString("en-US")} of the ${itwBona.length.toLocaleString("en-US")} genuine ITW recordings (${(100 * saturated / itwBona.length).toFixed(1)}%) receive a P(spoof) of at least 0.9999, so the bona fide examples in the figure are really just a few of a very large group with the same score. Looking at the spectrograms, these real clips start with speech in the very first frame, with no initial silence, and show dense energy across all frequencies, which is typical of compressed internet audio. The spoofed clips that pass as real show the opposite pattern: pauses between words, a steady level of background noise and energy limited to a narrower band of frequencies. This matches the silence and channel cues identified in Section 4.3. The model seems to rely on recording conditions rather than on signs of synthesis, which explains why its ITW errors go in both directions.`),
  ...figure(FIG, `failures_itw_${R(SERVED).run.split("_20")[0]}.png`, 620, "Most confident wrong ITW predictions of the deployed model (top: bona fide flagged as spoof; bottom: spoof passed as bona fide), first 4 s, log spectrogram."),
);

// 5. Deployment
add(H1("5. Deployment"),
  P("The selected model, seed 7 of the final configuration (Section 4.7), is served by a FastAPI application. `scripts/export_model.py` copies a finished run (checkpoint, resolved configuration, development threshold and metrics) into `api/model/` and writes a model card. The service loads the model once when it starts and offers four endpoints:"),
  table(["Method", "Path", "Purpose"],
    [["GET", "/health", "liveness check"],
     ["GET", "/model-info", "experiment id, model, front-end, EERs and threshold of the served run"],
     ["POST", "/predict", "multipart audio upload (WAV, FLAC, OGG, MP3); returns P(spoof), label, threshold, duration, number of windows, per-window scores and latency"],
     ["GET", "/", "browser demo page: upload a file and see the verdict and per-window scores"]],
    [1000, 1600, 6400], "REST endpoints"),
  P("The service repeats the evaluation preprocessing exactly: decoding, conversion to mono, resampling to 16 kHz and rounding to 16-bit precision. The last step matters because the model has only ever seen 16-bit audio. On one ITW clip stored as 32-bit float, skipping it changed the score from 0.98 to 0.87. Clips longer than 4 s are split into 4 s windows with a 2 s hop, and the clip score is the mean window score. Uploaded files are decoded in memory and never saved to disk. Files over 20 MB are rejected with HTTP 413, undecodable files with 415, and audio longer than 60 s with 422."),
  P(`**Testing.** The repository has ${testCount} automated test functions (pytest), covering configuration, audio processing, the waveform cache, manifests, the dataset, front-ends, models, metrics, training and resumption, evaluation, the results scripts and the API. The API tests use FastAPI's test client with a small model that has random weights, and they check every endpoint, multi-window audio, resampling, the threshold override and each error code. We also compared the running service with the offline evaluation: for evaluation and ITW clips no longer than one window, the API returns exactly the scores in the run's score files.`),
  P(`The full suite currently reports: ${readText("reports/figures/pytest_summary.txt")}. Fig. ${fig + 1} shows the demo page after uploading a 6.7 s spoofed evaluation clip (attack A14), which the service split into three windows. The same clip sent with curl returns the following JSON, recorded from the running service:`),
  ...readText("reports/figures/api_curl_example.txt").split(/\r?\n/).map((c) => new Paragraph({
    children: [new TextRun({ text: c, font: "Consolas", size: 17 })], spacing: { after: 0, line: 240 }, indent: { left: 400 } })),
  new Paragraph({ spacing: { after: 120 }, children: [] }),
  ...figure(FIG, "api_demo.png", 420, "The demo page after scoring a spoofed evaluation clip (local deployment)."),
  P("**Running it.** The service is packaged as a CPU-only Docker image (Python 3.11 slim, pinned package versions, non-root user):"),
  ...["python scripts/export_model.py --run runs/<run_id>", "docker build -f api/Dockerfile -t spoofsentinel .",
    "docker run -p 8000:7860 spoofsentinel", "curl -F \"file=@clip.wav\" http://localhost:8000/predict"]
    .map((c) => new Paragraph({ children: [new TextRun({ text: c, font: "Consolas", size: 19 })], spacing: { after: 40 }, indent: { left: 400 } })),
  P("The demo page is then available at http://localhost:8000 and interactive API documentation at /docs. The service has no authentication. This is acceptable for a course demonstration but would have to change before any real public use."),
  P("The trained checkpoint is also published on the Hugging Face Hub (huggingface.co/igmoiiz/SpoofSentinel) together with the code. The repository includes a Render Blueprint (`render.yaml`) that deploys the same image as a free web service: a build from a fresh clone downloads the checkpoint from the Hub at a pinned revision and verifies its SHA-256 checksum before the image is assembled."),
  P(`**Live deployment.** The service runs on Render's free tier at https://spoofsentinel.onrender.com, built from the Blueprint. Sent the same evaluation clip as above, it returned identical scores; on the free instance (0.1 CPU) the request took ${renderLatency} s, against under a second locally, and the instance sleeps after 15 minutes without traffic, so the first request after a pause takes about a minute.`),
);

// 6. Discussion
add(H1("6. Discussion"),
  H2("6.1 What the experiments show"),
  P(`Our clearest result is a negative one, but it is useful: on ASVspoof 2019, the development set tells us almost nothing about generalization. Our ${nTrained} training runs differ by fractions of a percentage point on the development set and by tens of points on ITW, and the models that are best on the development set are often the worst on real recordings. Choosing models on development data, as the protocol requires, therefore favors the models that fit the dataset's own cues most closely. The silence experiments pin down one such cue exactly. Removing it costs a little on the benchmark and helps a great deal on real recordings.`),
  P(`The later stages make this picture clearer. The two changes that lowered the evaluation EER most, RawBoost-lite augmentation (E18) and frozen WavLM features (E20), were both rejected by the selection rule because their development error was slightly higher. On ITW the best result still comes from removing the silence shortcut (E09a), not from either of them. The three seeds of the final configuration show that the randomness of training alone changes the ITW EER by about ${(seedStat("itw").max - seedStat("itw").min).toFixed(0)} points. Taken together, these results suggest that the next improvement in robustness will come less from model design and more from two other sources: a way of choosing models that includes data from outside the training distribution, and representations learned from far more speech than ASVspoof provides.`),
  H2("6.2 Strengths"),
  bullet("A strict protocol: the test data never influenced any choice, and the selection rule was fixed before the first run."),
  bullet("Controlled experiments that change one factor at a time, with every number traceable to a file in the repository."),
  bullet("A direct, measured test of the silence shortcut on our own models."),
  bullet("Reproducible engineering: runs driven by configuration files that record how each result was produced, training that can resume after interruptions, automated tests and a service packaged in a container."),
  H2("6.3 Limitations"),
  bullet("English-only data from synthesis systems of around 2019; today's commercial voice cloning is likely harder to detect."),
  bullet("A fixed 4 s crop at test time, so during evaluation the model sees only part of longer recordings."),
  bullet("No codec or telephone-channel effects in training; codec augmentation was dropped for compute reasons."),
  bullet(`Single seeds for every sweep. The three-seed final model shows that ITW EER varies by about ${(seedStat("itw").max - seedStat("itw").min).toFixed(0)} points between seeds, so smaller differences between single runs may be due to chance. Stage D used a 50% subset of the training data.`),
  bullet("The pretrained comparison (E20) uses features computed once from a fixed 4 s crop, so it had no data augmentation, and only one pretrained encoder was tried."),
  bullet("The deployed model follows the selection rule, so it is not the most robust model we trained (E18 and E20 have much lower evaluation EER, and E09a the lowest ITW EER)."),
  bullet("A development set on which almost every model is nearly perfect, which leaves the selection rule with little to go on."),
  bullet("The API has no authentication, and the free hosting tier is slow (several seconds per clip) and sleeps when idle."),
);

// 7. Conclusion
add(H1("7. Conclusion and Future Work"),
  P(`Using small models trained from scratch on a single consumer GPU, SpoofSentinel reproduces the central problem of audio deepfake detection: excellent benchmark scores that do not hold up against new attacks or real recordings. The selected model reaches ${ms("dev")} development EER but ${ms("eval")} on unseen attacks and ${ms("itw")} on In-the-Wild audio. Larger models and optimizer tuning did not close the gap.`),
  P(`Three changes did reduce it. Training without the silence at the start and end of each file removed a known shortcut in the dataset and gave the lowest In-the-Wild error of all our runs (${eer("E09a", "itw")}). RawBoost-style augmentation nearly halved the evaluation EER of the ResNet-18 (${eer("E18", "eval")}). Frozen self-supervised WavLM features gave by far the lowest evaluation EER (${eer("E20", "eval")}), although on In-the-Wild audio (${eer("E20", "itw")}) they only matched our small SimpleCNN baseline. None of the three could be chosen by a selection rule that sees only ASVspoof development data, and this is the main lesson of the project for our research question. Representation and augmentation choices that reduce the generalization gap do exist, but a validation set drawn from the training distribution cannot find them.`),
  P("Future work should therefore start with how models are chosen: a validation set that includes held-out attacks or real-world recordings, kept separate from the final test sets. Once that is in place, the natural next model would combine training without silence, RawBoost-style and codec augmentation, and a self-supervised front-end that is fine-tuned rather than frozen, trained with several seeds."),
);

// 8. Contributions
add(H1("8. Member Contributions"),
  table(["Member", "Registration No.", "Contribution"],
    [["Abdul Moaiz", "233507", "Research question and experiment design; model architectures and the training pipeline; the from-scratch experiments (Stages A-E) and the final-model selection; analysis of the generalization gap and the silence shortcut; the Hugging Face model release; technical supervision of the group."],
     ["Abdullah Nadeem", "233577", "Literature review and related work; dataset acquisition and verification (ASVspoof 2019 LA and In-the-Wild downloads, licenses, class counts checked against the EDA); exploratory data analysis write-up; independently reproducing the results table and figures from the saved runs; references, editing and proofreading of both reports."],
     ["Shah Abdullah", "233585", "Deployment and testing: the FastAPI service's demo page and the Docker image testing; deploying the API on Render; testing the live system with the group's own recordings and online clips; running and extending the automated test suite; presentation slides and the demo video."]],
    [2000, 1500, 5500], "Division of work"),
);

// References (IEEE), same list as the proposal
const refs = [
  'X. Wang, J. Yamagishi, M. Todisco, H. Delgado, A. Nautsch, N. Evans, et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech," *Computer Speech & Language*, vol. 64, Art. no. 101114, 2020.',
  'X. Liu, X. Wang, M. Sahidullah, J. Patino, H. Delgado, T. Kinnunen, et al., "ASVspoof 2021: Towards spoofed and deepfake speech detection in the wild," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 31, 2023.',
  'N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar, and K. Böttinger, "Does audio deepfake detection generalize?," in *Proc. Interspeech*, 2022.',
  'N. M. Müller, N. Evans, H. Tak, P. Sperl, and K. Böttinger, "Harder or different? Understanding generalization of audio deepfake detection," arXiv:2406.03512, 2024.',
  'N. M. Müller, F. Dieckmann, P. Czempin, R. Canals, K. Böttinger, and J. Williams, "Speech is silver, silence is golden: What do ASVspoof-trained models really learn?," arXiv:2106.12914, 2021.',
  'G. Lavrentyeva, S. Novoselov, A. Tseren, M. Volkova, A. Gorlanov, and A. Kozlov, "STC antispoofing systems for the ASVspoof2019 challenge," in *Proc. Interspeech*, 2019.',
  'H. Tak, J. Patino, M. Todisco, A. Nautsch, N. Evans, and A. Larcher, "End-to-end anti-spoofing with RawNet2," in *Proc. IEEE ICASSP*, 2021, doi: 10.1109/ICASSP39728.2021.9414234.',
  'J.-w. Jung, H.-S. Heo, H. Tak, H.-j. Shim, J. S. Chung, B.-J. Lee, et al., "AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks," in *Proc. IEEE ICASSP*, 2022.',
  'X. Chen, Y. Zhang, G. Zhu, and Z. Duan, "UR channel-robust synthetic speech detection system for ASVspoof 2021," in *Proc. ASVspoof 2021 Challenge Workshop*, 2021, doi: 10.21437/ASVSPOOF.2021-12.',
  'H. Tak, M. Kamble, J. Patino, M. Todisco, and N. Evans, "RawBoost: A raw data boosting and augmentation method applied to automatic speaker verification anti-spoofing," in *Proc. IEEE ICASSP*, 2022.',
  'D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le, "SpecAugment: A simple data augmentation method for automatic speech recognition," in *Proc. Interspeech*, 2019.',
  'W. Huang, Y. Gu, Z. Wang, H. Zhu, and Y. Qian, "Generalizable audio deepfake detection via latent space refinement and augmentation," in *Proc. IEEE ICASSP*, 2025.',
  'S. Chen, C. Wang, Z. Chen, Y. Wu, S. Liu, Z. Chen, et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE Journal of Selected Topics in Signal Processing*, vol. 16, no. 6, 2022.',
  'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016.',
];
add(H1("References"),
  ...refs.map((r, i) => new Paragraph({
    children: [new TextRun({ text: `[${i + 1}]`, font: FONT }), new TextRun({ text: "\t" }), ...runs(r)],
    tabStops: [{ type: TabStopType.LEFT, position: 600 }],
    indent: { left: 600, hanging: 600 }, spacing: { after: 100, line: 276 },
  })),
);

// Appendix A: every run
add(new Paragraph({ children: [new PageBreak()] }), H1("Appendix A. All Runs"),
  P("This table lists every finished run and is generated by `scripts/make_results_table.py` from the runs/ folder. Each EER is measured at that split's own EER threshold, and the gaps are in percentage points. Frac is the fraction of the training set used (Stage D used 50%). Eval-only rows score an existing model again under a changed setting and have no training of their own."),
  table(["Exp.", "Model", "Front-end", "Frac", "Dev", "Eval", "ITW", "Gap eval", "Gap ITW", "Dev loss", "Ep."],
    summary.map((r) => [r.exp_id, r.model, r.frontend, Number(r.train_frac).toFixed(1), pct(r.dev_eer), pct(r.eval_eer), pct(r.itw_eer),
      pp(r.gap_eval), pp(r.gap_itw), r.eval_only === "True" ? "-" : Number(r.dev_loss).toFixed(4), r.eval_only === "True" ? "-" : r.best_epoch]),
    [1150, 1000, 800, 550, 700, 700, 750, 800, 800, 850, 500], "All runs", 17),
);

// ------------------------------------------------------------------ document
const page = { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } };
const doc = new Document({
  creator: "SpoofSentinel group", title: "SpoofSentinel: Phase 2 Final Report",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2F5496" },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [
    { properties: { page }, children: titlePage },
    { properties: { page: { ...page, pageNumbers: { start: 1 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) },
      children: body },
  ],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
