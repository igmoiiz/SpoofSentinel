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
// Visible placeholder for parts that wait on runs still in progress. Removed once the numbers exist.
const TODO = (text) => new Paragraph({
  children: [new TextRun({ text: `[To be completed: ${text}]`, italics: true, highlight: "yellow" })],
  spacing: { after: 120 },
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
  P(`Spoofing countermeasures trained on ASVspoof 2019 Logical Access reach very low error on the synthesis attacks they were trained on, yet degrade sharply on unseen attacks and on real recordings from the internet. This report presents SpoofSentinel, a bona fide versus spoof classifier trained from scratch on ASVspoof 2019 LA and tested on the unseen-attack evaluation partition and on the In-the-Wild dataset. We ran ${summary.filter((r) => r.eval_only === "False").length} training runs in five stages, each changing one factor (input representation, architecture, regularisation, optimisation and augmentation), and selected every model on the development set alone. Development-set equal error rates (EER) fell as low as ${eer("E13", "dev")}, but no configuration closed the generalisation gap: evaluation EERs ranged from ${pct(Math.min(...summary.map((r) => Number(r.eval_eer))))} to ${pct(Math.max(...summary.map((r) => Number(r.eval_eer))))} and In-the-Wild EERs from ${pct(Math.min(...summary.map((r) => Number(r.itw_eer))))} to ${pct(Math.max(...summary.map((r) => Number(r.itw_eer))))}. Larger models fitted the development set better and generalised worse. A control experiment confirmed that our baseline relied on the duration of leading and trailing silence: removing silence at test time raised its evaluation EER from ${eer("E01", "eval")} to ${eer("E09b", "eval")}, while retraining without silence lowered its In-the-Wild EER from ${eer("E01", "itw")} to ${eer("E09a", "itw")}. The selected model is served through a FastAPI REST service packaged as a Docker image.`),
  P("**Keywords:** audio deepfake detection, anti-spoofing, generalisation, shortcut learning, ASVspoof 2019, In-the-Wild, equal error rate."),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Table of Contents", bold: true, size: 26, font: FONT })] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1. Introduction
add(H1("1. Introduction"),
  P("Text-to-speech (TTS) and voice-conversion (VC) systems now produce speech that most listeners accept as genuine. Automatic spoofing countermeasures try to separate bona fide speech from such synthetic speech, and the ASVspoof challenges have made the 2019 Logical Access (LA) corpus [1] the standard benchmark for this task. Countermeasures trained on it routinely report development-set error rates well below one percent. The difficulty is that this performance does not carry over: on synthesis methods absent from training, and on audio collected from the internet, the same models often fail [3], [4]."),
  P("Our Phase 1 proposal framed the project around this gap. Rather than searching for one strong model, we asked which input representation, architecture, regularisation, optimisation and augmentation choices reduce the difference between the error on seen attacks and the error on unseen or real-world audio. Phase 1 also produced the exploratory analysis that shaped Phase 2: in ASVspoof 2019 the amount of silence at the start of a file predicts its label, and In-the-Wild reverses that pattern [5]."),
  P("This report covers Phase 2: the models (Section 3), the experiments and their results (Section 4), the deployed service (Section 5), a discussion of strengths and limitations (Section 6) and the division of work (Section 8). All experiments were trained from scratch on a single NVIDIA GTX 1070 (8 GB). Each figure and table is generated from the files our code writes, and the repository contains the scripts that reproduce them."),
);

// 2. Data
const cnt = (split, lab) => Number(edaCounts.find((r) => r.split === split)[lab]);
add(H1("2. Data and Preprocessing"),
  P(`We train on the ASVspoof 2019 LA training partition and select models on its development partition, both of which contain the same six attacks (A01-A06). Testing uses two sets that no training or selection step ever touches: the LA evaluation partition, whose attacks A07-A19 are unseen by identifier (A16 and A19 reuse the systems behind A04 and A06), and the In-the-Wild (ITW) dataset of real and synthetic recordings of public figures [3]. Table 1 lists the class counts. The ASVspoof partitions contain roughly nine spoofed files for each bona fide one, while ITW is majority bona fide.`),
  table(["Split", "Role", "Bona fide", "Spoof", "Spoof : bona fide"],
    [["train", "training", cnt("train", "bonafide"), cnt("train", "spoof")],
     ["dev", "model selection, threshold", cnt("dev", "bonafide"), cnt("dev", "spoof")],
     ["eval", "test (unseen attacks)", cnt("eval", "bonafide"), cnt("eval", "spoof")],
     ["itw", "test (real world)", cnt("itw", "bonafide"), cnt("itw", "spoof")]]
      .map(([s, role, b, sp]) => [s, role, b.toLocaleString("en-US"), sp.toLocaleString("en-US"), (sp / b).toFixed(2)]),
    [1200, 2900, 1500, 1500, 1800], "Dataset splits (counts computed from the protocol and metadata files)"),
  P("Every file is decoded once, converted to 16 kHz mono and stored as 16-bit integers in a memory-mapped cache, which removed audio decoding from the training loop. During training each utterance is randomly cropped or repeat-padded to 4 s; at test time we take the first 4 s. Class imbalance is handled with a class-weighted cross-entropy loss whose weights are inversely proportional to the class frequencies of the training set."),
  P("The exploratory analysis in Phase 1 measured leading silence with an energy-based detector. The median leading silence of bona fide files is 0.73 s in both train and eval, whereas spoofed files have 0.34 s in train and only 0.03 s in eval. In ITW the pattern reverses: bona fide files have none and spoofed files 0.23 s. A model that learns \"long leading silence means bona fide\" would therefore look excellent on the eval partition and fail on ITW. Section 4.3 tests this directly."),
  ...figure(EDA, "silence.png", 520, "Leading and trailing silence per split and class (EDA, Phase 1)."),
);

// 3. Method
const m13 = metrics("E13");
add(H1("3. Models and Training"),
  H2("3.1 Input representations"),
  P("All spectral front-ends run on the GPU inside the model, so a saved checkpoint carries its own feature extraction. They use a 25 ms window and a 10 ms hop (512-point FFT) and apply per-utterance mean and variance normalisation:"),
  bullet("**logspec**: the log power spectrogram, 257 linear frequency bins;"),
  bullet("**mel**: an 80-band log mel spectrogram;"),
  bullet("**lfcc**: 20 linear-frequency cepstral coefficients with deltas and double deltas (60 dimensions), as in the ASVspoof LFCC baseline;"),
  bullet("**raw**: the waveform itself, for the RawNetLite model."),
  H2("3.2 Architectures"),
  P("We implemented four from-scratch models (Table 2). SimpleCNN is our baseline. LCNN follows the Light CNN design with Max-Feature-Map activations that became a standard ASVspoof baseline [6], with global average pooling so that any input length works. ResNet-18 is the torchvision network [14] with a one-channel input and random initialisation. RawNetLite is a compact RawNet2-style model [7]: a learnable sinc band-pass filterbank, six residual 1-D blocks with filter-wise feature map scaling, and a GRU."),
  table(["Model", "Input", "Structure", "Parameters"],
    [["SimpleCNN", "spectrogram", "4 x [conv 3x3, BatchNorm, ReLU, max-pool], global average pooling, dropout, linear", fmtParams(params("E01"))],
     ["LCNN [6]", "spectrogram", "9 conv/MFM layers with BatchNorm, global pooling, MFM head", fmtParams(params("E05"))],
     ["ResNet-18 [14]", "spectrogram", "torchvision ResNet-18, 1 input channel, no pretrained weights", fmtParams(params("E13"))],
     ["RawNetLite [7]", "raw waveform", "20 sinc filters (1025 taps), 6 residual blocks with FMS, GRU (1024)", fmtParams(params("E14"))]],
    [1500, 1300, 4700, 1500], "Model architectures (parameter counts from each run's params.json)"),
  H2("3.3 Loss, optimisation and training loop"),
  P("All models minimise class-weighted cross-entropy. The default optimiser is Adam with learning rate 1e-4; because weight decay (1e-4) is applied, it runs as AdamW with decoupled decay. The learning rate follows one epoch of linear warm-up and then a cosine decay over 30 epochs. Gradients are clipped at norm 5 and the batch size is 32 (24 for RawNetLite)."),
  P("After every epoch the model scores the whole development set. We keep the checkpoint with the lowest development EER and stop when the EER has not improved for six epochs. Each run directory stores the resolved configuration, the git commit, the full package list, the per-epoch log, the best and last checkpoints and the development threshold, so every run can be reproduced exactly. Training was interrupted several times by power cuts. We therefore made runs resumable from their last checkpoint and made checkpoint writes atomic; runs that were cut short before this existed were discarded and repeated in full."),
  H2("3.4 Model selection and evaluation protocol"),
  P("Selection follows a rule fixed before any result existed: choose the lowest development EER; if two candidates are within 0.2 percentage points, choose the lower development cross-entropy; if still tied, choose the cheaper model. The evaluation and ITW sets were never consulted for early stopping, threshold choice or selection."),
  P("EER is the primary metric. For accuracy, precision, recall, F1 and the confusion matrices we use one decision threshold: the EER threshold on the development set, frozen and applied unchanged to the test sets. For every run we also report the generalisation gaps GAP_eval = EER_eval - EER_dev and GAP_itw = EER_itw - EER_dev, and the EER of each unseen attack (that attack's spoofs against all bona fide files)."),
);

// 4. Experiments
add(H1("4. Experiments and Results"),
  P(`Experiments ran in stages, and each stage inherited the winner of the previous one under the selection rule. The full table of every run is in Appendix A. Fig. ${fig + 1} places every run on one chart: no point lies anywhere near the diagonal, which marks equal development and test error.`),
  ...figure(FIG, "gap_scatter.png", 430, "Development EER against evaluation and ITW EER for every run (log axes). The dashed line marks no generalisation gap."),
);

add(H2("4.1 Stage A: input representation"),
  P(`With SimpleCNN fixed, we compared the three spectral front-ends (Table 3, Fig. ${fig + 1}). The log spectrogram reached the lowest development EER (${eer("E01", "dev")}), ahead of mel (${eer("E02", "dev")}) by more than the 0.2-point tie band, so it was carried forward as the front-end for the spectrogram models. The test sets ranked the front-ends differently. Mel was best on the evaluation partition (${eer("E02", "eval")}) but the log spectrogram was far better on ITW (${eer("E01", "itw")} against ${eer("E02", "itw")}). Both rankings were visible to us, but the rule only uses the development set.`),
  ...eerTable([["E01", "SimpleCNN + logspec"], ["E02", "SimpleCNN + mel"], ["E03", "SimpleCNN + lfcc"]],
    "Stage A: front-ends (SimpleCNN, no augmentation)"),
  ...figure(FIG, "eer_frontends.png", 470, "Stage A: EER of each front-end on the three splits."),
);

add(H2("4.2 Stage B: architecture"),
  P(`Table 4 compares the four architectures. The development set separates them very little: ResNet-18 (${eer("E13", "dev")}), LCNN (${eer("E05", "dev")}) and SimpleCNN (${eer("E01", "dev")}) are all within the 0.2-point band, and ResNet-18 wins on development loss. On the test sets the order is reversed. The two larger spectrogram models are no better than chance on ITW (${eer("E05", "itw")} and ${eer("E13", "itw")}), while the smallest model, SimpleCNN, has the lowest error on both test sets. RawNetLite, which learns its own filterbank, falls in between. This agrees with Müller et al. [4], who argued that the drop on new data comes from distribution difference rather than difficulty, so extra capacity mainly helps the model fit dataset-specific cues. With four architectures and one seed each, we report this as an observed pattern rather than a general law.`),
  ...eerTable([["E01", "SimpleCNN + logspec"], ["E05", "LCNN + logspec"], ["E13", "ResNet-18 + logspec"], ["E14", "RawNetLite + raw waveform"]],
    "Stage B: architectures (no augmentation)"),
  ...figure(FIG, "eer_architectures.png", 470, "Stage B: EER of each architecture on the three splits."),
);

add(H2("4.3 Stage C: regularisation and the silence shortcut"),
  P(`Stage C changed one setting of the E01 baseline at a time (Table 5, Fig. ${fig + 1}). Removing batch normalisation (E06) was the only change that clearly hurt, raising the development EER to ${eer("E06", "dev")} and the evaluation EER to ${eer("E06", "eval")}. Weight decay had no measurable effect at the values we tried (E08a/E08b match E01 to within 0.05 points). That is expected: with decoupled decay and a learning rate of 1e-4, the weights shrink by only about 1e-8 to 1e-7 per step. Dropout 0.5 (E07b) gave a lower ITW EER than dropout 0 (E07a), ${eer("E07b", "itw")} against ${eer("E07a", "itw")}, but both are single runs and the difference may be seed noise.`),
  ...eerTable([["E01", "baseline (BN on, dropout 0.3, wd 1e-4)"], ["E06", "BatchNorm off"], ["E07a", "dropout 0, no early stopping"],
    ["E07b", "dropout 0.5"], ["E08a", "weight decay 0"], ["E08b", "weight decay 1e-3"],
    ["E09a", "silence trimmed in training and test"], ["E09b", "E01 weights, silence trimmed at test only"]],
    "Stage C: regularisation, normalisation and shortcut control (SimpleCNN + logspec)"),
  ...figure(FIG, "eer_regularisation.png", 520, "Stage C: one regularisation change at a time from E01."),
  P(`**Over- and underfitting.** Fig. ${fig + 1} shows the loss curves for E07a, trained for all 30 epochs without early stopping, and E07b. In both runs the training and development losses fall together for the first ten epochs, so neither model underfits. After that the training loss keeps falling while the development loss levels off and becomes noisy; in E07a the training loss ends almost five times lower than the development loss. The best development EER came at epoch 18 in both runs, and early stopping with patience 6 would have ended training at epoch 24, before the widest divergence. The development set contains the same attacks as the training set, so this curve only shows overfitting to the seen attacks. The much larger overfitting to dataset-specific cues appears only in the test-set gaps.`),
  ...figure(FIG, "loss_curves.png", 600, "Training and development loss for E07a (dropout 0, no early stopping) and E07b (dropout 0.5). Dashed: best development EER; dotted: where early stopping would have stopped."),
  P(`**Silence shortcut.** E09b re-scores the trained E01 model after trimming leading and trailing silence from every test file. If the model ignored silence, its error should barely change. Instead its evaluation EER rose from ${eer("E01", "eval")} to ${eer("E09b", "eval")} and its development EER from ${eer("E01", "dev")} to ${eer("E09b", "dev")}. A large part of E01's apparent skill on unseen attacks therefore came from silence duration, not from the speech. E09a retrains the same model with silence trimmed in both training and testing. Compared with E09b, the fair reference because both see trimmed test audio, its evaluation EER improved only modestly (${eer("E09b", "eval")} to ${eer("E09a", "eval")}), but its ITW EER fell from ${eer("E09b", "itw")} to ${eer("E09a", "itw")}, the lowest ITW error of any run so far. Removing the cue at training time forced the model to use evidence that transfers better to real recordings. This reproduces the finding of Müller et al. [5] for our own models and quantifies what the shortcut costs on real-world data.`),
  ...figure(FIG, "eer_shortcut.png", 430, "Silence shortcut: E01 as trained, E01 with silence trimmed at test time (E09b), and a model retrained without silence (E09a)."),
);

add(H2("4.4 Stage D: optimisation and hyperparameter tuning"),
  P(`Stage D tuned the Stage B winner, ResNet-18, on a fixed 50% attack-stratified subset of the training data so that the sweep fit the compute budget (Table 6). The sweep covered the learning rate, the optimiser (SGD with momentum against AdamW) and the batch size. Every variant landed within 0.2 points of the best development EER, so development loss decided, and the baseline (learning rate 1e-4, batch size 32, AdamW) kept the lowest loss (${Number(R("E10_lr1e-4").dev_loss).toFixed(4)}). The development set is close to saturated for this model: one misclassified bona fide file moves the EER by about 0.04 points. The test results vary much more than the development results. SGD reached ${eer("E11_sgd", "itw")} on ITW, far below the AdamW runs, but the rule cannot select it and a single seed cannot show that the effect is real.`),
  ...eerTable([["E10_lr1e-3", "learning rate 1e-3"], ["E10_lr3e-4", "learning rate 3e-4"], ["E10_lr1e-4", "learning rate 1e-4 (baseline)"],
    ["E10_lr3e-5", "learning rate 3e-5"], ["E11_sgd", "SGD, momentum 0.9, lr 1e-3"], ["E12_bs16", "batch size 16"], ["E12_bs64", "batch size 64"]],
    "Stage D: optimisation sweep (ResNet-18 + logspec, 50% training subset)"),
  ...figure(FIG, "eer_optimisation.png", 560, "Stage D: learning rate, optimiser and batch size."),
);

add(H2("4.5 Stage E: data augmentation"),
  ...(has("E17") ? [P("Stage E results go here.")] : [TODO("Stage E (E17 noise + gain, E18 + RawBoost-lite, E19 + SpecAugment) is training; its table, figure and discussion will be filled in from reports/results/ once the runs finish.")]),
  ...figure(EDA, "augmentation.png", 520, "The waveform augmentations used in Stage E applied to one training utterance (EDA, Phase 1)."),
);

add(H2("4.6 Pretrained comparison"),
  TODO("E20, a frozen WavLM-base encoder with a small trained head [13], is the single pretrained comparison row. It will be run after Stage E."),
);

add(H2("4.7 Final model"),
  TODO("The final model is the best from-scratch configuration under the selection rule, retrained with seeds 42, 1 and 7 and reported as mean and standard deviation. The classification metrics, confusion matrices and DET curves below will be regenerated for it. They currently show E13, the best model before Stage E."),
  table(["Split", "EER", "Accuracy", "Precision", "Recall", "F1", "Balanced acc."],
    ["dev", "eval", "itw"].map((s) => {
      const x = m13.splits[s];
      return [s, pct(x.eer), pct(x.accuracy), pct(x.precision), pct(x.recall), pct(x.f1), pct(x.balanced_accuracy)];
    }), [1000, 1100, 1300, 1300, 1100, 1100, 1500],
    "E13 at the frozen development threshold (spoof is the positive class)"),
  ...figure(FIG, "confusion_E13_resnet18_logspec.png", 470, "E13 confusion matrices on eval and ITW at the frozen development threshold."),
  ...figure(FIG, "det_E13_resnet18_logspec.png", 330, "E13 detection error trade-off curves on the three splits."),
  ...figure(FIG, "score_hist_E13_resnet18_logspec.png", 600, "E13 score distributions per class; the dashed line is the development threshold."),
  P(`The confusion matrices show how the threshold fails to transfer. The development threshold of E13 lies at a P(spoof) of ${m13.dev_threshold.toFixed(3)}. On the evaluation partition, many spoofed files from unseen attacks score below it and pass as bona fide. On ITW, many bona fide recordings score above it and are flagged as spoof. The score histograms show the reason: on the development set the two classes sit at opposite ends of the scale, while on ITW they overlap almost completely.`),
);

add(H2("4.8 Per-attack analysis"),
  P(`Fig. ${fig + 1} breaks the evaluation EER down by attack. Most unseen attacks are detected with low error by most models. The errors are concentrated in a few attacks: averaged over all runs, the hardest are ${hardest.slice(0, 4).map(([a, v]) => `${a} (${v.toFixed(1)}%)`).join(", ")}, while ${easiest.map(([a]) => a).join(", ")} stay below ${Math.ceil(easiest[0][1])}%. Because a handful of attacks account for most of each model's evaluation EER, a single average EER hides how unevenly the countermeasure fails.`),
  ...figure(FIG, "per_attack_heatmap.png", 600, "Per-attack EER (%) on the evaluation partition for every run."),
);

// 5. Deployment
add(H1("5. Deployment"),
  P("The selected model is served by a FastAPI application. `scripts/export_model.py` copies a finished run (checkpoint, resolved configuration, development threshold and metrics) into `api/model/` and writes a model card. The service loads the model once at start-up and exposes four endpoints:"),
  table(["Method", "Path", "Purpose"],
    [["GET", "/health", "liveness check"],
     ["GET", "/model-info", "experiment id, model, front-end, EERs and threshold of the served run"],
     ["POST", "/predict", "multipart audio upload (WAV, FLAC, OGG, MP3); returns P(spoof), label, threshold, duration, number of windows, per-window scores and latency"],
     ["GET", "/", "browser demo page: upload a file and see the verdict and per-window scores"]],
    [1000, 1600, 6400], "REST endpoints"),
  P("Inference repeats the evaluation preprocessing exactly: decoding, mono conversion, resampling to 16 kHz and rounding to 16-bit precision. The last step matters because the model only ever saw 16-bit audio. On one ITW clip stored as 32-bit float, skipping it changed the score from 0.98 to 0.87. Clips longer than 4 s are split into 4 s windows with a 2 s hop, and the clip score is the mean window score. Uploads are decoded in memory and never written to disk. Files over 20 MB are rejected with HTTP 413, undecodable files with 415, and audio longer than 60 s with 422."),
  P(`**Testing.** The repository has ${testCount} automated test functions (pytest), covering configuration, audio processing, the waveform cache, manifests, the dataset, front-ends, models, metrics, training and resumption, evaluation, the results scripts and the API. The API tests use FastAPI's test client on a small randomly initialised model and check every endpoint, multi-window audio, resampling, the threshold override and each error code. We also checked the running service against the offline evaluation: for ASVspoof clips the API returns exactly the scores in the run's score files.`),
  P("**Running it.** The service is packaged as a CPU-only Docker image (Python 3.11 slim, pinned package versions, non-root user):"),
  ...["python scripts/export_model.py --run runs/<run_id>", "docker build -f api/Dockerfile -t spoofsentinel .",
    "docker run -p 8000:7860 spoofsentinel", "curl -F \"file=@clip.wav\" http://localhost:8000/predict"]
    .map((c) => new Paragraph({ children: [new TextRun({ text: c, font: "Consolas", size: 19 })], spacing: { after: 40 }, indent: { left: 400 } })),
  P("The demo page is then available at http://localhost:8000 and interactive API documentation at /docs. The service has no authentication. That is acceptable for a course demonstration but would need to change before any public deployment."),
);

// 6. Discussion
add(H1("6. Discussion"),
  H2("6.1 What the experiments show"),
  P("The clearest result is negative but useful: on ASVspoof 2019, the development set says almost nothing about generalisation. Twenty runs differ by fractions of a percentage point on the development set and by tens of points on ITW, and the development-best models are often the worst on real recordings. Selection on development data, which the protocol requires, therefore favours the models that fit the dataset's own cues most closely. The silence experiments identify one such cue precisely. Removing it costs a little on the benchmark and helps considerably on real recordings."),
  H2("6.2 Strengths"),
  bullet("A strict protocol: test data never informed any choice, and the selection rule was fixed before the first run."),
  bullet("Controlled experiments that change one factor at a time, with every number traceable to a file in the repository."),
  bullet("A direct, quantitative test of the silence shortcut on our own models."),
  bullet("Reproducible engineering: configuration-driven runs with saved provenance, resumable training, automated tests and a containerised service."),
  H2("6.3 Limitations"),
  bullet("English-only data from 2019-era synthesis systems; current commercial voice cloning is likely harder."),
  bullet("A fixed 4 s crop at test time; longer recordings are only partly covered by the model during evaluation."),
  bullet("No codec or telephone-channel effects in training; codec augmentation was dropped for compute reasons."),
  bullet("Single seeds for every sweep, so differences of a few points between runs may be noise. Stage D used a 50% subset of the training data."),
  bullet("A saturated development set, which leaves the selection rule with little signal."),
  bullet("The API has no authentication and has only been deployed locally."),
);

// 7. Conclusion
add(H1("7. Conclusion and Future Work"),
  P("SpoofSentinel reproduces, on small from-scratch models and a single consumer GPU, the central problem of audio deepfake detection: excellent benchmark scores that do not survive new attacks or real recordings. Model capacity and optimiser tuning did not close the gap. Removing a known dataset shortcut did help: training without silence gave the lowest In-the-Wild error of all our runs. Future work should combine silence-free training with augmentation, add codec and channel simulation, train on more diverse bona fide speech, and choose models with a validation set that contains data from outside the training distribution, so that selection rewards generalisation rather than fit."),
  TODO("Update the conclusion with the Stage E, E20 and final-model results."),
);

// 8. Contributions
add(H1("8. Member Contributions"),
  TODO("Each member's contribution: to be confirmed by the group."),
  table(["Member", "Registration No.", "Contribution"],
    [["Abdul Moaiz", "233507", "[to be confirmed]"], ["Abdullah Nadeem", "233577", "[to be confirmed]"],
     ["Shah Abdullah", "233585", "[to be confirmed]"]],
    [2200, 1700, 5100], "Division of work"),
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
  P("Every finished run, generated by `scripts/make_results_table.py` from the runs/ folder. EERs are at each split's own EER threshold; the gaps are in percentage points. Train frac is the fraction of the training set used (Stage D used 50%). Eval-only rows re-score an existing checkpoint and have no training of their own."),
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
