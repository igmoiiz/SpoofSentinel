// Builds the Phase 1 proposal .docx. Every number below comes from reports/eda/, runs/ or docs/DECISIONS.md.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber,
  TableOfContents, TabStopType,
} = require("docx");

const ROOT = process.argv[2];
const OUT = process.argv[3];
const EDA = path.join(ROOT, "reports", "eda");
const FONT = "Times New Roman";
const CONTENT_W = 9026; // A4 width 11906 minus 2 x 1440 margins (DXA)

// ------------------------------------------------------------------ helpers
// Inline markup: *italic*  and  **bold**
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
const numbered = (t, ref = "objectives") => new Paragraph({
  children: runs(t), numbering: { reference: ref, level: 0 },
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 288 },
});
const caption = (t) => new Paragraph({
  children: runs(t, { size: 20 }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
});

let fig = 0, tab = 0;
function figure(file, widthPx, pxW, pxH, text) {
  fig += 1;
  const h = Math.round(widthPx * pxH / pxW);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({
        type: "png", data: fs.readFileSync(path.join(EDA, file)),
        transformation: { width: widthPx, height: h },
        altText: { title: `Figure ${fig}`, description: text, name: file },
      })],
    }),
    caption(`**Fig. ${fig}.** ${text}`),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, title) {
  tab += 1;
  const cell = (t, header, w) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: header ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: runs(String(t), { size: 20, bold: header || undefined }),
                               spacing: { after: 0, line: 252 } })],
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

// ------------------------------------------------------------------ title page
const center = (t, size, bold = false, after = 120) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after },
  children: [new TextRun({ text: t, size, bold, font: FONT })],
});
const titlePage = [
  center("AIR UNIVERSITY MULTAN", 32, true, 60),
  center("Department of Computer Science", 26, false, 600),
  center("CS455 Deep Learning, Fall 2026", 26, false, 60),
  center("Semester Project Proposal (Phase 1)", 26, false, 700),
  center("SpoofSentinel", 44, true, 120),
  center("Generalizable Audio Deepfake Detection Against Unseen Synthesis Attacks", 30, false, 900),
  center("Submitted by", 24, true, 120),
  ...table(["Name", "Registration No."],
    [["Abdul Moaiz", "233507"], ["Abdullah Nadeem", "233577"], ["Shah Abdullah", "233585"]],
    [3600, 2400], "Group members").slice(1),
  center("Section: CS-A-F23-7th", 24, false, 500),
  center("Submitted to", 24, true, 120),
  center("Dr. Abdul Jabbar", 26, false, 500),
  center("December 7, 2026", 24, false, 0),
  new Paragraph({ children: [new PageBreak()] }),
];
tab = 0; // the members table on the title page is not numbered

// ------------------------------------------------------------------ body
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

add(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Abstract", bold: true, size: 26, font: FONT })] }),
  P("Modern text-to-speech (TTS) and voice-conversion (VC) systems produce speech that listeners can rarely tell apart from a genuine recording. Spoofing countermeasures trained on benchmark data achieve low error on the synthesis methods they were trained on, but their error rises sharply on methods they have never seen and on audio collected from the internet. This proposal describes SpoofSentinel, a binary classifier that separates bona fide from spoofed speech. It is trained from scratch on the ASVspoof 2019 Logical Access (LA) corpus and tested under two harder conditions: the LA evaluation set, whose attacks are absent from training, and the In-the-Wild dataset of real and fake recordings of public figures. Instead of proposing a single model, we run a controlled series of experiments that change one factor at a time (input representation, architecture, regularisation, optimisation and data augmentation) and measure how each choice affects the gap between the equal error rate (EER) on seen attacks and the EER on unseen attacks. Our exploratory analysis has already exposed a silence shortcut in ASVspoof 2019: in the evaluation set, bona fide utterances begin with a median of 0.73 s of silence, compared with 0.03 s for spoofed ones, whereas In-the-Wild shows the opposite pattern. A dedicated control experiment will test whether our models rely on this cue. The best model will be deployed as a REST service."),
  P("**Keywords:** audio deepfake detection, anti-spoofing, generalization, ASVspoof 2019, In-the-Wild, equal error rate."),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Table of Contents", bold: true, size: 26, font: FONT })] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1 Introduction
add(H1("1. Introduction"),
  P("Speech synthesis has improved quickly over the last few years. Neural TTS models can now clone a voice from a few seconds of reference audio, and VC systems can make one speaker sound like another while keeping the original words and timing. These tools have legitimate uses, but they also enable fraud and impersonation. Fake voice messages have been used to authorise payments and to spread political misinformation, and synthetic speech can be used to attack voice-biometric login systems."),
  P("The research community has responded with automatic spoofing countermeasures (CMs): classifiers that decide whether a recording is bona fide (spoken by a real person) or spoofed (produced by a machine). The ASVspoof challenge series has provided the standard data and evaluation protocol for this task since 2015 [1], [2]. On attacks that also appear in training, modern countermeasures reach very low error rates. The difficulty is that a deployed detector will meet synthesis systems that did not exist when it was trained. Several studies show that detectors trained on ASVspoof lose much of their accuracy on unseen attacks and on real-world recordings [3], [4]."),
  P("This project studies that generalization problem under a fixed and modest compute budget: a single NVIDIA GTX 1070 GPU with 8 GB of memory. We train every core model from scratch on ASVspoof 2019 LA and evaluate it on three conditions of increasing difficulty: the development set (seen attacks), the evaluation set (unseen attacks) and the In-the-Wild dataset (real-world audio) [3]. The main deliverable is not a single high-scoring model. It is a controlled comparison that shows which design choices narrow the gap between these conditions, together with a deployed detector that applies the best of them."),
);

// 2 Literature review
add(H1("2. Literature Review"),
  P("This section reviews the work that defines our data, our evaluation protocol and our hypotheses. For each study we note the limitation that our project builds on."),
  H2("2.1 Benchmark datasets"),
  P("Wang et al. [1] introduced the ASVspoof 2019 database. Its Logical Access (LA) partition contains bona fide speech from the VCTK corpus and spoofed speech from 19 TTS and VC systems, labelled A01 to A19. The training and development sets share six attacks (A01 to A06), while the evaluation set contains thirteen (A07 to A19), most of which never appear in training. This design makes LA a natural benchmark for generalization to unseen attacks. Its limitation is that all bona fide audio is clean read speech, recorded under similar conditions, so a model can learn properties of the recording setup rather than properties of synthesis."),
  P("Liu et al. [2] summarised the ASVspoof 2021 challenge, which added channel and codec effects (LA task) and compressed audio from additional sources (DF task). They found that countermeasures are fairly robust to channel effects but generalize poorly to data from new sources. The challenge established that cross-source generalization remains unsolved, but it did not isolate which modelling choices cause the failure."),
  H2("2.2 Generalization to real-world audio"),
  P("Müller et al. [3] re-implemented twelve published countermeasure architectures under one training protocol and evaluated them on a new dataset, In-the-Wild, which contains real and fake recordings of public figures collected from online sources. Every model degraded heavily on this data compared with ASVspoof. They also found that log-spectrogram and constant-Q inputs outperformed mel-scaled inputs. Their study compares published architectures as fixed packages, so the separate effects of front-end, augmentation and regularisation are not measured one at a time."),
  P("In a follow-up study, Müller et al. [4] split the performance drop on new data into a *hardness* component (the new data is intrinsically harder) and a *difference* component (the new data simply differs from the training data). On ASVspoof 2021 DF and In-the-Wild, almost all of the drop came from difference. This suggests that more model capacity will not close the gap on its own, and that the choice of input representation and data augmentation should matter more. This is the hypothesis our experiments test directly."),
  H2("2.3 Shortcut learning in ASVspoof 2019"),
  P("Müller et al. [5] showed that the duration of leading and trailing silence in ASVspoof 2019 LA is correlated with the label: bona fide recordings tend to contain more silence. A classifier that only measures silence duration can reach a surprisingly low error, and removing silence makes many published models much worse. The study shows that benchmark scores can overstate what a model has learned, but it leaves open how much a given model trained from scratch relies on this cue. Our exploratory analysis (Section 7.3) confirms the effect in our data, and experiments E09a and E09b measure it."),
  H2("2.4 Architectures and augmentation"),
  P("Lavrentyeva et al. [6] used Light CNNs (LCNN) with Max-Feature-Map activations, which became a standard ASVspoof baseline. Tak et al. [7] proposed RawNet2, which learns its own filterbank from the raw waveform with sinc convolutions instead of using a fixed spectrogram. Jung et al. [8] later reached state-of-the-art results with graph attention over spectro-temporal features (AASIST). These models are all reported on seen-to-unseen splits of ASVspoof, but rarely on real-world data, and their results come from much larger training budgets than ours."),
  P("Data augmentation is the second main lever. Chen et al. [9] reported a large gap between training and evaluation conditions in ASVspoof 2021 and showed that channel and codec augmentation reduced it. Tak et al. [10] proposed RawBoost, which distorts the raw waveform with random linear and non-linear filtering and additive noise, without needing external noise data. SpecAugment [11] masks random time and frequency bands of the spectrogram and is widely used in speech recognition. Finally, Huang et al. [12] combined features from a self-supervised speech model with latent-space augmentation and reported strong results on ASVspoof and In-the-Wild. Self-supervised models such as WavLM [13] are pretrained on tens of thousands of hours of speech, which makes them a useful upper reference, but they say little about what a model learns from the ASVspoof training data alone."),
  ...table(["Ref.", "Main contribution", "Limitation addressed in this project"], [
    ["[1]", "ASVspoof 2019 LA: 19 attacks, seen/unseen split", "Clean, uniform bona fide audio allows recording-condition shortcuts"],
    ["[2]", "ASVspoof 2021: channel, codec and cross-source conditions", "Shows the failure but does not isolate its causes"],
    ["[3]", "12 architectures under one protocol; In-the-Wild dataset", "Architectures compared as packages, not one factor at a time"],
    ["[4]", "Performance drop is mostly difference, not hardness", "Predicts that capacity alone will not help; not tested on small from-scratch models"],
    ["[5]", "Silence duration predicts the label in ASVspoof 2019", "Reliance on silence not measured for new models"],
    ["[6], [7]", "LCNN and RawNet2 countermeasure architectures", "Reported mainly on ASVspoof, not on real-world audio"],
    ["[9], [10]", "Channel/codec augmentation and RawBoost", "Effect on real-world audio under a small budget is unclear"],
    ["[12], [13]", "Self-supervised features for detection", "Relies on external pretraining; used here only as a comparison row"],
  ], [900, 4000, 4126], "Summary of the reviewed literature"),
);

// 3 Problem statement
add(H1("3. Problem Statement and Research Gap"),
  P("Countermeasures trained on ASVspoof 2019 LA reach low error on attacks seen during training, but their error rises sharply on unseen synthesis attacks and on real-world recordings [3], [4]. Prior work attributes most of this drop to a difference between the training and test distributions rather than to the test data being intrinsically harder [4]. If that is true, the main levers for generalization are the input representation and the training data distribution (through augmentation), not model size."),
  P("What is missing is a single controlled study, run under a small fixed budget, that separates the effect of (i) the input representation, (ii) the architecture family, (iii) regularisation and optimisation settings, (iv) data augmentation and (v) the silence shortcut on the generalization gap. Published comparisons either change several of these factors at once or report results only on ASVspoof. Our project fills this gap with a one-factor-at-a-time design."),
  P("**Research question.** Which input representation, architecture and augmentation choices reduce the generalization gap between the seen-attack EER and the unseen-attack and In-the-Wild EERs?"),
  P("We measure the gap with two quantities, both computed from the same model and the same frozen decision threshold:"),
  P("GAP_eval = EER_eval − EER_dev          GAP_itw = EER_itw − EER_dev", { alignment: AlignmentType.CENTER }),
);

// 4 Motivation
add(H1("4. Motivation"),
  P("Voice-cloning tools are now free, easy to use and good enough to fool people over the phone. Detectors that look strong on a benchmark can still fail on the first real recording they see, and that failure is costly when the detector protects a bank account or a voice-authentication system. Understanding which modelling decisions produce detectors that transfer to new conditions is therefore of practical value."),
  P("The project is also a good fit for a deep learning course. It requires careful data handling, several architecture families, systematic experiments with regularisation, optimisation and augmentation, honest evaluation on held-out data, and deployment as a working service. Because every core model is trained from scratch, the results reflect what the networks learn from the training data itself rather than what a pretrained model already knows."),
);

// 5 Objectives
add(H1("5. Objectives"),
  numbered("Build a reproducible data pipeline for ASVspoof 2019 LA and In-the-Wild, covering manifests, exploratory data analysis, preprocessing and augmentation."),
  numbered("Train convolutional (SimpleCNN, LCNN, ResNet-18) and raw-waveform (RawNet-style) models from scratch, plus one frozen self-supervised model as a comparison row."),
  numbered("Quantify the generalization gap (GAP_eval and GAP_itw) for every configuration under a fixed evaluation protocol."),
  numbered("Identify which representation, regularisation and augmentation choices reduce the gap most, and test whether the models exploit the silence shortcut."),
  numbered("Deploy the selected model as a FastAPI REST service with sliding-window inference and a simple web demo."),
);

// 6 Proposed approach
add(H1("6. Proposed Approach"),
  H2("6.1 Pipeline overview"),
  P("All audio is decoded once, converted to 16 kHz mono and stored in a compact waveform cache. During training, each utterance is cropped or padded to 4 s, optionally augmented, and passed to the model. Feature extraction (the front-end) runs on the GPU as the first layer of the model, so a saved checkpoint carries its own feature extraction and the deployed service cannot drift from the training setup. Each model outputs two logits, and the score of an utterance is the softmax probability of the spoof class. Labels follow the convention bona fide = 0 and spoof = 1."),
  H2("6.2 Input representations"),
  P("We compare three time-frequency representations and the raw waveform. All spectral front-ends use a 25 ms Hann window with a 10 ms hop, so a 4 s input becomes 401 frames."),
  bullet("**Log power spectrogram** (257 linear frequency bins). Linear resolution keeps high-frequency detail, where many vocoder artefacts are found [3]."),
  bullet("**Log mel spectrogram** (80 mel bins), which compresses high frequencies in the way human hearing does."),
  bullet("**Linear-frequency cepstral coefficients (LFCC)**: 20 static coefficients with delta and delta-delta features (60 in total), the classic ASVspoof baseline feature."),
  bullet("**Raw waveform** (64,000 samples), used by the RawNet-style model, which learns its own filterbank."),
  P("Each spectral input is normalised per utterance (mean and variance per frequency bin over time), so no statistics from the training set leak into the test sets."),
  H2("6.3 Candidate architectures"),
  ...table(["ID", "Model", "Input", "Size", "Why it is included"], [
    ["M0", "SimpleCNN: 4 conv blocks (16-32-64-128 channels), BN, global pooling, dropout", "Spectrogram", "97,650 parameters (measured)", "Minimal baseline that anchors every comparison"],
    ["M1", "LCNN with Max-Feature-Map activations [6]", "Spectrogram", "about 0.5-1 M (target)", "Standard countermeasure baseline"],
    ["M2", "ResNet-18 with one input channel [14]", "Spectrogram", "about 11 M (target)", "Tests whether extra capacity helps, as [4] predicts it will not"],
    ["M3", "RawNetLite: sinc filters, residual 1-D blocks, filter-wise scaling [7]", "Raw waveform", "under 1.5 M (target)", "Learned front-end instead of a fixed spectrogram"],
    ["M4", "Frozen WavLM-base [13] with a small trainable head", "Raw waveform", "head only is trained", "Pretrained comparison row, not a core result"],
  ], [600, 2900, 1300, 1600, 2626], "Candidate architectures"),
  H2("6.4 Training and model selection"),
  P("All models are trained with cross-entropy loss weighted by inverse class frequency, the AdamW optimiser (learning rate 10⁻⁴, weight decay 10⁻⁴), a one-epoch linear warm-up followed by cosine decay, gradient clipping at 5.0 and a batch size of 32 by default. Training runs for at most 30 epochs with early stopping after 6 epochs without improvement in the development EER. We use full 32-bit precision because the Pascal-generation GPU has no tensor cores, so mixed precision would bring little speed-up. Every run fixes its random seeds and saves its resolved configuration, git commit and exact package versions alongside its checkpoints."),
  P("Model selection uses the development set only. The evaluation set and In-the-Wild are never used for early stopping, threshold tuning or hyperparameter choice, since doing so would make the unseen-attack results meaningless. Because the development attacks are the same as the training attacks, development EER may not separate configurations well. We therefore fixed a tie-break rule before obtaining any results: choose the lowest development EER; if two candidates are within 0.2 percentage points, prefer the lower development loss; if they are still tied, prefer the cheaper model."),
  H2("6.5 Evaluation metrics"),
  bullet("**Equal error rate (EER)**, the primary metric: the operating point at which the false-acceptance and false-rejection rates are equal. It does not depend on a chosen threshold."),
  bullet("**Generalization gaps** GAP_eval and GAP_itw, as defined in Section 3."),
  bullet("**Accuracy, precision, recall, F1, balanced accuracy and the confusion matrix**, all at the EER threshold computed on the development set and then frozen for the other sets, as a deployed system would have to do."),
  bullet("**Per-attack EER** on the evaluation set (each attack's spoofed utterances against all bona fide ones), which shows which synthesis methods transfer worst."),
  bullet("**Minimum tandem detection cost function (min t-DCF)** on ASVspoof 2019, as a secondary metric. The official speaker-verification score files it needs are included in the dataset."),
  H2("6.6 Experiment plan"),
  P("Experiments are grouped into stages. Each stage changes one factor relative to the best configuration of the previous stage, so that the effect of every choice can be read directly from the results table."),
  ...table(["Stage", "Experiments", "Factor studied"], [
    ["A", "E01-E03", "Input representation: log spectrogram, mel, LFCC (SimpleCNN)"],
    ["B", "E05, E13, E14", "Architecture: LCNN, ResNet-18, RawNetLite"],
    ["C", "E06-E09", "Batch normalisation, dropout, weight decay, and the silence-shortcut control (E09a retrains with silence trimmed; E09b re-scores E01 with silence trimmed at test time only)"],
    ["D", "E10-E12, E15, E16", "Learning rate, optimiser, batch size, class-imbalance handling, and an optional small hyperparameter search (on a 50 % training subset)"],
    ["E", "E17-E19", "Augmentation: noise and gain, RawBoost-style distortion, SpecAugment"],
    ["F", "E20", "Pretrained comparison: frozen WavLM-base features"],
  ], [900, 1900, 6226], "Experiment stages"),
  P("The final configuration will be retrained with three random seeds and reported as mean and standard deviation. Constant-Q features, codec augmentation and a second pretrained model were considered but left out to fit the compute budget; they are listed as future work."),
  H2("6.7 Feasibility"),
  P("We have already run the complete pipeline end to end on the target hardware. A short smoke run of the baseline (E01) on 2 % of the training data wrote every expected output. A timing run measured about 3 minutes of training and 0.3 minutes of development scoring per full epoch, with a peak of 0.9 GB of GPU memory. A 30-epoch run of the baseline therefore takes at most about 1.7 hours, which keeps the full experiment plan within the Phase 2 schedule. Larger models will be timed on their first run."),
  H2("6.8 Deployment"),
  P("The selected model will be served through a FastAPI REST endpoint that accepts an audio file, applies exactly the same decoding and resampling as training, splits the recording into 4 s windows with 50 % overlap and returns the mean spoof probability together with the decision at the frozen development threshold. A minimal web page will allow uploading a file for a live demonstration, and the service will be packaged in a Docker image."),
);

// 7 Dataset
add(H1("7. Dataset"),
  H2("7.1 Sources and licences"),
  P("**ASVspoof 2019 LA** [1] is distributed through the University of Edinburgh DataShare under the Open Data Commons Attribution License. It provides official training, development and evaluation partitions with protocol files that list the speaker, utterance, attack and label of every recording. **In-the-Wild** [3] is distributed on Hugging Face under the CC-BY-SA-4.0 licence. It contains recordings of public figures with a speaker name and a bona fide or spoof label for each file. Both licences permit academic use with attribution. We do not redistribute any audio."),
  P("All statistics below were computed by our scripts from the protocol files, the metadata and the audio headers; none were copied from the dataset papers."),
  H2("7.2 Size, classes and distribution"),
  ...table(["Split", "Bona fide", "Spoof", "Total", "Spoof : bona fide", "Audio (hours)", "Speakers"], [
    ["Train", "2,580", "22,800", "25,380", "8.84", "24.2", "20"],
    ["Development", "2,548", "22,296", "24,844", "8.75", "24.0", "20"],
    ["Evaluation", "7,355", "63,882", "71,237", "8.69", "61.5", "67"],
    ["In-the-Wild", "19,963", "11,816", "31,779", "0.59", "37.9", "54"],
  ], [1500, 1150, 1100, 1150, 1450, 1300, 1376], "Utterances, class balance, duration and speakers per split"),
  P("The three ASVspoof partitions are strongly imbalanced, with almost nine spoofed utterances for every bona fide one (Fig. 1). In-the-Wild is imbalanced in the opposite direction. Within the training and development sets each attack contributes the same number of utterances, and the evaluation set introduces thirteen attacks, A07 to A19 (Fig. 2). Two of these, A16 and A19, reuse the synthesis systems of training attacks A04 and A06 [1], so the evaluation set contains eleven fully unseen systems. We keep this in mind when we analyse per-attack results."),
  ...figure("counts.png", 420, 900, 525, "Number of bona fide and spoofed utterances in each split."),
  ...figure("counts_by_attack.png", 600, 1350, 525, "Spoofed utterances per attack. Train and development share A01-A06; the evaluation set contains A07-A19."),
  P("Speakers do not overlap between the training, development and evaluation partitions, which our validation script checked automatically. In-the-Wild has 54 distinct speaker names in its released metadata; the dataset card mentions 58, and we report the number we computed."),
  H2("7.3 Exploratory data analysis"),
  P("**Data quality.** Raw audio has no missing values in the tabular sense, so we checked instead for unreadable, empty and mis-sampled files. Every file listed in the protocols exists, none has zero length, all are sampled at 16 kHz, and no utterance identifier is duplicated. The development and evaluation folders contain 142 and 696 additional files that belong to the speaker-verification part of the challenge; they are not listed in the countermeasure protocols and are ignored."),
  P("**Durations.** ASVspoof utterances are short: the median is between 2.8 and 3.4 s depending on split and class, and 95 % of them are shorter than 6.3 s. In-the-Wild recordings are longer and more varied, with a 95th percentile of 13.4 s for spoofed audio (Fig. 3). This supports our choice of a 4 s input window for training and of sliding windows at inference time."),
  ...figure("durations_hist.png", 600, 2400, 480, "Distribution of utterance durations per split and class."),
  P("**Silence.** We measured leading and trailing silence on a stratified sample of 1,000 utterances per class and split with an energy-based voice activity detector. The result confirms the shortcut described in [5]. Table 5 and Fig. 4 show that in ASVspoof bona fide utterances begin with much more silence than spoofed ones, and that the difference is largest in the evaluation set. In-the-Wild shows the reverse. A model that learns to associate long leading silence with bona fide speech will therefore do well on ASVspoof and badly on real-world audio, which is why we include the E09 control experiments."),
  ...table(["Split", "Bona fide (s)", "Spoof (s)"], [
    ["Train", "0.73", "0.34"], ["Development", "0.91", "0.34"], ["Evaluation", "0.73", "0.03"], ["In-the-Wild", "0.00", "0.23"],
  ], [3000, 3000, 3026], "Median leading silence per split and class"),
  ...figure("silence.png", 600, 2400, 825, "Leading (top) and trailing (bottom) silence per split and class."),
  P("**Spectral content.** The average log spectrogram of the training set (Fig. 5) differs between the classes mainly in the first second of the input, where bona fide clips are usually silent. This is the same shortcut seen from a different angle, and it shows why a deterministic crop from the start of each utterance makes the cue more visible to a model. Fig. 6 shows one bona fide utterance and six unseen attacks from the evaluation set in each of our input representations."),
  ...figure("mean_logspec.png", 600, 2250, 525, "Mean log spectrogram of 300 bona fide and 300 spoofed training utterances, and their difference."),
  ...figure("examples_eval.png", 560, 2400, 2310, "Example evaluation-set inputs: waveform, log spectrogram, mel spectrogram and LFCC (each coefficient standardised for display)."),
  H2("7.4 Preprocessing"),
  P("The same preprocessing is used for training, evaluation and the deployed service:"),
  numbered("Decode the file, average the channels if it is stereo and convert it to 32-bit floating point.", "steps"),
  numbered("Resample to 16 kHz where needed, using polyphase filtering.", "steps"),
  numbered("Optionally trim leading and trailing silence with an energy threshold of 40 dB below the peak. This is off by default and switched on only in the E09 experiments.", "steps"),
  numbered("Fix the length at 64,000 samples (4 s). Training uses a random crop of longer clips; the development and test sets use a deterministic crop from the start. Shorter clips are padded by repeating the signal, which avoids adding artificial silence.", "steps"),
  numbered("Compute the front-end on the GPU and normalise each utterance per frequency bin.", "steps"),
  P("Steps 1 and 2 are run once per split and stored as 16-bit integer arrays (17 GB in total). For the 16-bit FLAC files of ASVspoof this storage is exactly lossless, and for the floating-point WAV files of In-the-Wild the largest difference we measured was 1.5 × 10⁻⁵, far below any audible or learnable change. Peak normalisation is not applied, because amplitude may itself carry information about the recording conditions."),
  H2("7.5 Handling class imbalance"),
  P("With a spoof-to-bona fide ratio of 8.8 in the training set, an unweighted classifier would favour the spoof class. By default we weight the cross-entropy loss by inverse class frequency, so that each class contributes equally to the loss. Experiment E15 compares this with a class-balanced sampler that draws roughly equal numbers of each class in every batch. The EER itself is insensitive to class balance because it is computed from the two error rates separately."),
  H2("7.6 Data splits"),
  P("We keep the official ASVspoof 2019 LA partitions rather than creating random splits. The training set is used for learning. The development set, which contains the same six attacks, serves as the validation set for early stopping, model selection and threshold calibration, and represents the seen-attack condition. The evaluation set is the unseen-attack test set, and In-the-Wild is a second, real-world test set used only for testing. Using the official partitions keeps our results comparable with the literature and, because the partitions have no speakers in common, prevents a model from scoring well by recognising voices. A random split would mix attacks across sets and destroy the seen/unseen distinction this project studies. For quick checks and the optimisation sweeps of Stage D we use fixed, attack-stratified subsets of the training set, drawn with a fixed seed."),
  H2("7.7 Data augmentation"),
  P("Augmentation is applied to the training set only. Waveform-level augmentations run on the CPU when each utterance is loaded; SpecAugment runs on the GPU in training mode only. Fig. 7 shows the effect of each augmentation on one bona fide utterance."),
  bullet("**Gain:** random amplitude scaling within ±6 dB."),
  bullet("**Additive noise:** white or pink noise at a signal-to-noise ratio drawn between 10 and 40 dB."),
  bullet("**RawBoost-style distortion:** our own simplified re-implementation of the idea in [10], combining random band-stop filtering, sparse impulsive noise and stationary coloured noise."),
  bullet("**SpecAugment** [11]: two frequency masks of up to 20 bins and two time masks of up to 40 frames."),
  P("We deliberately avoid speed and pitch perturbation, because they shift the spectral position of synthesis artefacts and could remove exactly the evidence the detector should learn."),
  ...figure("augmentation.png", 560, 1800, 1710, "One bona fide training utterance under each augmentation, as a waveform and a log-mel spectrogram. Noise is shown at the strongest training setting (10 dB SNR)."),
);

// 8 Expected outcomes
add(H1("8. Expected Outcomes"),
  bullet("A results table of more than twenty configurations, each reporting development, evaluation and In-the-Wild EER together with the two generalization gaps and the threshold-based metrics."),
  bullet("Evidence on which factors reduce the gap. Following [4], we expect representation and augmentation to matter more than model size, and augmentation to reduce GAP_itw more than GAP_eval. We will report whatever the experiments actually show, including results that contradict these expectations."),
  bullet("A measurement of how much the baseline relies on the silence shortcut (E09b) and whether a model trained without it generalizes differently (E09a)."),
  bullet("Training curves that show over- and under-fitting, and a per-attack breakdown that identifies the hardest unseen synthesis methods."),
  bullet("A deployed REST service with a demo page, a Docker image and automated tests."),
  P("We also expect clear limitations. All data is English, the synthesis systems in ASVspoof 2019 predate the newest voice-cloning models, and our compute budget restricts model size and the number of repeated runs. The pretrained comparison row (E20) will show how much is lost by training from scratch, but it is not the focus of the project."),
);

// 9 Timeline
add(H1("9. Work Plan for Phase 2"),
  ...table(["Dates (December 2026)", "Work"], [
    ["8-9", "Remaining model architectures and evaluation script; Stage A experiments"],
    ["10-11", "Stage B (architectures) and Stage C (regularisation and silence control)"],
    ["12-13", "Stage D optimisation sweeps on the 50 % subset"],
    ["14-15", "Stage E augmentation and Stage F pretrained comparison"],
    ["16", "Final configuration with three seeds; results tables and figures"],
    ["17-18", "REST API, tests, Docker image and deployment"],
    ["19-20", "Final report, presentation and demo"],
    ["21", "Buffer and submission"],
  ], [2400, 6626], "Phase 2 schedule"),
);

// References (IEEE)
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

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "SpoofSentinel group", title: "SpoofSentinel: Phase 1 Proposal",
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
    { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    { reference: "objectives", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [
    { properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      children: titlePage },
    { properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 },
                            pageNumbers: { start: 1 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) },
      children: body },
  ],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
