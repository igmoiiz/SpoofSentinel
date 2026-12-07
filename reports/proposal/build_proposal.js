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
  P("Modern text-to-speech (TTS) and voice-conversion (VC) systems produce speech that most listeners cannot tell apart from a real recording. Detectors trained on benchmark data, known as spoofing countermeasures, make few errors on the synthesis methods they were trained on. Their error rises sharply, however, on methods they have never seen and on audio taken from the internet. This proposal describes SpoofSentinel, a binary classifier that separates bona fide (real) speech from spoofed (machine-made) speech. We train it from scratch on the ASVspoof 2019 Logical Access (LA) corpus and test it under two harder conditions: the LA evaluation set, whose attacks do not appear in training, and the In-the-Wild dataset of real and fake recordings of public figures. We do not propose a single model. Instead, we run a controlled series of experiments in which we change one factor at a time (input representation, architecture, regularization, optimization and data augmentation) and measure how each choice affects the gap between the equal error rate (EER) on seen attacks and the EER on unseen attacks. Our exploratory analysis has already found a silence shortcut in ASVspoof 2019. In the evaluation set, bona fide utterances begin with a median of 0.73 s of silence, while spoofed ones begin with only 0.03 s; In-the-Wild shows the opposite pattern. A dedicated control experiment will test whether our models rely on this cue. The best model will be deployed as a REST service."),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Table of Contents", bold: true, size: 26, font: FONT })] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1 Introduction
add(H1("1. Introduction"),
  P("Speech synthesis has improved quickly in recent years. Neural TTS models can now copy a voice from a few seconds of example audio, and VC systems can make one person sound like another while keeping the original words and timing. These tools have honest uses, but they also make fraud and impersonation easier. Fake voice messages have been used to authorize payments and to spread political misinformation, and synthetic speech can be used to break into systems that log users in by their voice."),
  P("Researchers have responded with automatic spoofing countermeasures (CMs). These are classifiers that decide whether a recording is bona fide, meaning spoken by a real person, or spoofed, meaning produced by a machine. Since 2015 the ASVspoof challenges have supplied the standard data and evaluation rules for this task [1], [2]. When an attack also appears in the training data, modern countermeasures make very few errors. In practice, though, a detector will meet synthesis systems that did not exist when it was trained, and several studies show that detectors trained on ASVspoof lose much of their accuracy on unseen attacks and on real-world recordings [3], [4]."),
  P("This project studies that generalization problem with a small, fixed amount of computing power: one NVIDIA GTX 1070 GPU with 8 GB of memory. We train every core model from scratch on ASVspoof 2019 LA and test it under three conditions that become progressively harder: the development set (seen attacks), the evaluation set (unseen attacks) and the In-the-Wild dataset (real-world audio) [3]. Our main goal is a controlled comparison that shows which design choices reduce the gap between these conditions. We will also deploy a detector that uses the best of those choices."),
);

// 2 Literature review
add(H1("2. Literature Review"),
  P("This section reviews the studies that shaped our data, our evaluation method and our hypotheses. For each one we note the limitation that our project addresses."),
  H2("2.1 Benchmark datasets"),
  P("Wang et al. [1] introduced the ASVspoof 2019 database. Its Logical Access (LA) part contains bona fide speech from the VCTK corpus and spoofed speech from 19 TTS and VC systems, labeled A01 to A19. The training and development sets share six attacks (A01 to A06). The evaluation set contains thirteen (A07 to A19), and most of them never appear in training. This makes LA a natural benchmark for testing generalization to unseen attacks. Its weakness is that all of the bona fide audio is clean read speech recorded under similar conditions, so a model can learn features of the recording setup instead of features of synthesis."),
  P("Liu et al. [2] summarized the ASVspoof 2021 challenge. It added transmission-channel and codec effects (the LA task) and compressed audio from other sources (the DF task). The organizers found that countermeasures cope reasonably well with channel effects but generalize poorly to data from new sources. The challenge showed that generalizing across sources is still an open problem, but it did not identify which modeling choices cause the failure."),
  H2("2.2 Generalization to real-world audio"),
  P("Müller et al. [3] re-implemented twelve published countermeasure architectures, trained them all in the same way, and tested them on a new dataset called In-the-Wild, which contains real and fake recordings of public figures gathered online. Every model performed much worse on this data than on ASVspoof. The authors also found that log-spectrogram and constant-Q inputs worked better than mel-scaled inputs. However, they compared each published architecture as a complete package, so the separate effects of the front-end, augmentation and regularization were not measured one at a time."),
  P("In a follow-up study, Müller et al. [4] divided the performance drop on new data into two parts: *hardness*, where the new data is genuinely harder, and *difference*, where the new data is simply unlike the training data. On ASVspoof 2021 DF and In-the-Wild, almost the entire drop came from difference. This suggests that a larger model will not close the gap by itself and that the input representation and data augmentation should matter more. Our experiments test this hypothesis directly."),
  H2("2.3 Shortcut learning in ASVspoof 2019"),
  P("Müller et al. [5] showed that in ASVspoof 2019 LA the length of the silence at the start and end of a recording is linked to its label: bona fide recordings tend to contain more silence. A classifier that looks only at silence length already achieves a surprisingly low error, and removing the silence makes many published models much worse. The study shows that benchmark scores can overstate what a model has learned, but it does not say how much a new model trained from scratch relies on this cue. Our exploratory analysis (Section 7.3) confirms the effect in our data, and experiments E09a and E09b measure it."),
  H2("2.4 Architectures and augmentation"),
  P("Lavrentyeva et al. [6] used Light CNNs (LCNN) with Max-Feature-Map activations, and this design became a standard ASVspoof baseline. Tak et al. [7] proposed RawNet2, which learns its own set of frequency filters directly from the raw waveform using sinc convolutions, instead of relying on a fixed spectrogram. Jung et al. [8] later reached state-of-the-art results by applying graph attention to time-frequency features (AASIST). All of these models are reported on the seen-to-unseen splits of ASVspoof but rarely on real-world data, and they were trained with far more computing power than we have."),
  P("Data augmentation is the second main tool. Chen et al. [9] reported a large mismatch between training and evaluation conditions in ASVspoof 2021 and showed that channel and codec augmentation reduced it. Tak et al. [10] proposed RawBoost, which distorts the raw waveform with random linear and non-linear filtering and added noise, without needing any outside noise recordings. SpecAugment [11] hides random time and frequency bands of the spectrogram and is widely used in speech recognition. Finally, Huang et al. [12] combined features from a self-supervised speech model with augmentation applied inside the model's feature space, and reported strong results on ASVspoof and In-the-Wild. Self-supervised models such as WavLM [13] are pretrained on tens of thousands of hours of speech. They are therefore a useful upper reference, but they tell us little about what a model can learn from the ASVspoof training data alone."),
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
  P("Countermeasures trained on ASVspoof 2019 LA make few errors on attacks they saw during training, but their error rises sharply on unseen synthesis attacks and on real-world recordings [3], [4]. Earlier work explains most of this drop by a difference between the training and test data rather than by the test data being harder [4]. If that explanation is right, generalization depends mainly on the input representation and on the variety of the training data, which augmentation can increase, and much less on model size."),
  P("No single controlled study, run on a small fixed budget, has yet separated the effects of five factors on the generalization gap: (i) the input representation, (ii) the type of architecture, (iii) regularization and optimization settings, (iv) data augmentation and (v) the silence shortcut. Published comparisons either change several of these factors at once or report results on ASVspoof only. Our project addresses this gap by changing one factor at a time."),
  P("**Research question.** Which input representation, architecture and augmentation choices reduce the generalization gap between the seen-attack EER and the unseen-attack and In-the-Wild EERs?"),
  P("We measure the gap with two quantities, both computed from the same model and the same fixed decision threshold:"),
  P("GAP_eval = EER_eval − EER_dev          GAP_itw = EER_itw − EER_dev", { alignment: AlignmentType.CENTER }),
);

// 4 Motivation
add(H1("4. Motivation"),
  P("Voice-cloning tools are now free, easy to use and good enough to fool people over the phone. A detector that looks strong on a benchmark can still fail on the first real recording it meets, and that failure is costly when the detector protects a bank account or a voice-login system. Knowing which modeling decisions produce detectors that still work under new conditions is therefore of real practical value."),
  P("The project also suits a deep learning course well. It needs careful data handling, several types of architecture, systematic experiments with regularization, optimization and augmentation, honest testing on held-out data, and deployment as a working service. Because every core model is trained from scratch, the results show what the networks learn from the training data itself, not what a pretrained model already knew."),
);

// 5 Objectives
add(H1("5. Objectives"),
  numbered("Build a reproducible data pipeline for ASVspoof 2019 LA and In-the-Wild that covers file lists (manifests), exploratory data analysis, preprocessing and augmentation."),
  numbered("Train convolutional (SimpleCNN, LCNN, ResNet-18) and raw-waveform (RawNet-style) models from scratch, plus one frozen self-supervised model as a comparison row."),
  numbered("Quantify the generalization gap (GAP_eval and GAP_itw) for every configuration under a fixed evaluation protocol."),
  numbered("Find out which representation, regularization and augmentation choices reduce the gap most, and test whether the models exploit the silence shortcut."),
  numbered("Deploy the selected model as a FastAPI REST service that scores long recordings in overlapping windows, together with a simple web demo."),
);

// 6 Proposed approach
add(H1("6. Proposed Approach"),
  H2("6.1 Pipeline overview"),
  P("All audio is decoded once, converted to 16 kHz mono and stored in a compact waveform cache. During training, each utterance is cut or padded to 4 s, optionally augmented, and passed to the model. Feature extraction (the front-end) runs on the GPU as the first layer of the model. A saved model therefore contains its own feature extraction, and the deployed service cannot drift away from the training setup. Each model outputs two scores (logits), and the final score of an utterance is the softmax probability of the spoof class. Labels are coded as bona fide = 0 and spoof = 1."),
  H2("6.2 Input representations"),
  P("We compare three time-frequency representations and the raw waveform. All spectral front-ends use a 25 ms Hann window that moves forward in 10 ms steps, so a 4 s input becomes 401 frames."),
  bullet("**Log power spectrogram** (257 linear frequency bins). Linear spacing keeps detail at high frequencies, where many vocoder artifacts appear [3]."),
  bullet("**Log mel spectrogram** (80 mel bins), which squeezes the high frequencies together in the same way human hearing does."),
  bullet("**Linear-frequency cepstral coefficients (LFCC)**: 20 coefficients plus their first and second time differences (60 values in total), the classic ASVspoof baseline feature."),
  bullet("**Raw waveform** (64,000 samples), used by the RawNet-style model, which learns its own frequency filters."),
  P("Each spectral input is normalized within its own utterance (mean and variance of each frequency bin over time), so no statistics from the training set leak into the test sets."),
  H2("6.3 Candidate architectures"),
  ...table(["ID", "Model", "Input", "Size", "Why it is included"], [
    ["M0", "SimpleCNN: 4 conv blocks (16-32-64-128 channels), BN, global pooling, dropout", "Spectrogram", "97,650 parameters (measured)", "Minimal baseline that anchors every comparison"],
    ["M1", "LCNN with Max-Feature-Map activations [6]", "Spectrogram", "about 0.5-1 M (target)", "Standard countermeasure baseline"],
    ["M2", "ResNet-18 with one input channel [14]", "Spectrogram", "about 11 M (target)", "Tests whether extra capacity helps, as [4] predicts it will not"],
    ["M3", "RawNetLite: sinc filters, residual 1-D blocks, filter-wise scaling [7]", "Raw waveform", "under 1.5 M (target)", "Learned front-end instead of a fixed spectrogram"],
    ["M4", "Frozen WavLM-base [13] with a small trainable head", "Raw waveform", "head only is trained", "Pretrained comparison row, not a core result"],
  ], [600, 2900, 1300, 1600, 2626], "Candidate architectures"),
  H2("6.4 Training and model selection"),
  P("By default, all models are trained with a cross-entropy loss weighted by inverse class frequency, the AdamW optimizer (learning rate 10⁻⁴, weight decay 10⁻⁴), a learning rate that rises linearly during the first epoch and then follows a cosine decay, gradient clipping at 5.0, and a batch size of 32. Training runs for at most 30 epochs and stops early if the development EER has not improved for 6 epochs. We use full 32-bit precision because our older (Pascal-generation) GPU has no tensor cores, so mixed precision would hardly speed it up. Every run fixes its random seeds and saves its full configuration, git commit and exact package versions next to its saved models."),
  P("We choose models using the development set only. The evaluation set and In-the-Wild are never used for early stopping, threshold setting or hyperparameter choices, because that would make the unseen-attack results meaningless. Since the development attacks are the same as the training attacks, the development EER may not separate configurations well. We therefore fixed a tie-break rule before seeing any results: choose the lowest development EER; if two candidates are within 0.2 percentage points, prefer the lower development loss; if they are still tied, prefer the cheaper model."),
  H2("6.5 Evaluation metrics"),
  bullet("**Equal error rate (EER)**, the main metric: the error rate at the threshold where false acceptances and false rejections are equally frequent. It does not depend on choosing a threshold in advance."),
  bullet("**Generalization gaps** GAP_eval and GAP_itw, as defined in Section 3."),
  bullet("**Accuracy, precision, recall, F1, balanced accuracy and the confusion matrix**, all computed at the EER threshold found on the development set and then kept fixed for the other sets, as a deployed system would have to do."),
  bullet("**Per-attack EER** on the evaluation set (each attack's spoofed utterances against all bona fide ones), which shows the synthesis methods on which detection transfers worst."),
  bullet("**Minimum tandem detection cost function (min t-DCF)** on ASVspoof 2019, as a secondary metric. The dataset includes the official speaker-verification score files this metric needs."),
  H2("6.6 Experiment plan"),
  P("The experiments are grouped into stages. Each stage changes one factor, starting from the best configuration of the previous stage, so the effect of every choice can be read directly from the results table."),
  ...table(["Stage", "Experiments", "Factor studied"], [
    ["A", "E01-E03", "Input representation: log spectrogram, mel, LFCC (SimpleCNN)"],
    ["B", "E05, E13, E14", "Architecture: LCNN, ResNet-18, RawNetLite"],
    ["C", "E06-E09", "Batch normalization, dropout, weight decay, and the silence-shortcut control (E09a retrains with silence trimmed; E09b re-scores E01 with silence trimmed at test time only)"],
    ["D", "E10-E12, E15, E16", "Learning rate, optimizer, batch size, class-imbalance handling, and an optional small hyperparameter search (on a 50 % training subset)"],
    ["E", "E17-E19", "Augmentation: noise and gain, RawBoost-style distortion, SpecAugment"],
    ["F", "E20", "Pretrained comparison: frozen WavLM-base features"],
  ], [900, 1900, 6226], "Experiment stages"),
  P("The final configuration will be retrained with three random seeds, and we will report the mean and standard deviation. We also considered constant-Q features, codec augmentation and a second pretrained model, but left them out to stay within the compute budget; they are listed as future work."),
  H2("6.7 Feasibility"),
  P("We have already run the whole pipeline from start to finish on the target hardware. A short test run of the baseline (E01) on 2 % of the training data produced every expected output. A timing run took about 3 minutes of training and 0.3 minutes of development scoring per full epoch, and used at most 0.9 GB of GPU memory. A 30-epoch run of the baseline therefore takes at most about 1.7 hours, which keeps the full experiment plan within the Phase 2 schedule. Larger models will be timed on their first run."),
  H2("6.8 Deployment"),
  P("The selected model will be served through a FastAPI REST endpoint. It accepts an audio file, applies exactly the same decoding and resampling as in training, splits the recording into 4 s windows that overlap by 50 %, and returns the mean spoof probability together with the decision at the fixed development threshold. A simple web page will let users upload a file for a live demonstration, and the service will be packaged as a Docker image."),
);

// 7 Dataset
add(H1("7. Dataset"),
  H2("7.1 Sources and licenses"),
  P("**ASVspoof 2019 LA** [1] is distributed through the University of Edinburgh DataShare under the Open Data Commons Attribution License. It comes with official training, development and evaluation partitions, and with protocol files that list the speaker, utterance, attack and label of every recording. **In-the-Wild** [3] is distributed on Hugging Face under the CC-BY-SA-4.0 license. It contains recordings of public figures, with a speaker name and a bona fide or spoof label for each file. Both licenses allow academic use with attribution. We do not redistribute any audio."),
  P("Our scripts computed all of the statistics below from the protocol files, the metadata and the audio file headers; none were copied from the dataset papers."),
  H2("7.2 Size, classes and distribution"),
  ...table(["Split", "Bona fide", "Spoof", "Total", "Spoof : bona fide", "Audio (hours)", "Speakers"], [
    ["Train", "2,580", "22,800", "25,380", "8.84", "24.2", "20"],
    ["Development", "2,548", "22,296", "24,844", "8.75", "24.0", "20"],
    ["Evaluation", "7,355", "63,882", "71,237", "8.69", "61.5", "67"],
    ["In-the-Wild", "19,963", "11,816", "31,779", "0.59", "37.9", "54"],
  ], [1500, 1150, 1100, 1150, 1450, 1300, 1376], "Utterances, class balance, duration and speakers per split"),
  P("The three ASVspoof partitions are strongly imbalanced, with almost nine spoofed utterances for every bona fide one (Fig. 1). In-the-Wild is imbalanced the other way. In the training and development sets each attack contributes the same number of utterances, while the evaluation set introduces thirteen attacks, A07 to A19 (Fig. 2). Two of them, A16 and A19, reuse the synthesis systems of the training attacks A04 and A06 [1], so the evaluation set contains eleven completely unseen systems. We take this into account when we analyze the per-attack results."),
  ...figure("counts.png", 420, 900, 525, "Number of bona fide and spoofed utterances in each split."),
  ...figure("counts_by_attack.png", 600, 1350, 525, "Spoofed utterances per attack. Train and development share A01-A06; the evaluation set contains A07-A19."),
  P("No speaker appears in more than one of the training, development and evaluation partitions; our validation script checked this automatically. The released In-the-Wild metadata contains 54 distinct speaker names. The dataset card mentions 58, but we report the number we counted ourselves."),
  H2("7.3 Exploratory data analysis"),
  P("**Data quality.** Audio files cannot have missing values in the way a table can, so we checked for unreadable files, empty files and files with the wrong sample rate instead. Every file listed in the protocols exists, none is empty, all are sampled at 16 kHz, and no utterance ID appears twice. The development and evaluation folders also hold 142 and 696 extra files that belong to the speaker-verification part of the challenge. They are not listed in the countermeasure protocols, so we ignore them."),
  P("**Durations.** ASVspoof utterances are short. The median length is between 2.8 and 3.4 s, depending on the split and class, and 95 % of them are shorter than 6.3 s. In-the-Wild recordings are longer and vary more, with a 95th percentile of 13.4 s for spoofed audio (Fig. 3). This supports our choice of a 4 s input window for training and of overlapping windows when scoring longer recordings."),
  ...figure("durations_hist.png", 600, 2400, 480, "Distribution of utterance durations per split and class."),
  P("**Silence.** We measured the silence at the start and end of each recording on a stratified sample of 1,000 utterances per class and split, using an energy-based voice activity detector. The result confirms the shortcut described in [5]. Table 5 and Fig. 4 show that in ASVspoof bona fide utterances begin with much more silence than spoofed ones, and that the difference is largest in the evaluation set. In-the-Wild shows the reverse. A model that learns to link long initial silence with bona fide speech will therefore do well on ASVspoof and badly on real-world audio. This is why we include the E09 control experiments."),
  ...table(["Split", "Bona fide (s)", "Spoof (s)"], [
    ["Train", "0.73", "0.34"], ["Development", "0.91", "0.34"], ["Evaluation", "0.73", "0.03"], ["In-the-Wild", "0.00", "0.23"],
  ], [3000, 3000, 3026], "Median leading silence per split and class"),
  ...figure("silence.png", 600, 2400, 825, "Leading (top) and trailing (bottom) silence per split and class."),
  P("**Spectral content.** The average log spectrogram of the training set (Fig. 5) differs between the classes mainly in the first second of the input, where bona fide clips are usually silent. This is the same shortcut seen from another angle. It also shows why always taking the first 4 s of each utterance makes the cue easier for a model to find. Fig. 6 shows one bona fide utterance and six unseen attacks from the evaluation set in each of our input representations."),
  ...figure("mean_logspec.png", 600, 2250, 525, "Mean log spectrogram of 300 bona fide and 300 spoofed training utterances, and their difference."),
  ...figure("examples_eval.png", 560, 2400, 2310, "Example evaluation-set inputs: waveform, log spectrogram, mel spectrogram and LFCC (each coefficient standardized for display)."),
  H2("7.4 Preprocessing"),
  P("The same preprocessing is used for training, evaluation and the deployed service:"),
  numbered("Decode the file, average the channels if it is stereo and convert it to 32-bit floating point.", "steps"),
  numbered("Resample to 16 kHz where needed, using polyphase filtering.", "steps"),
  numbered("Optionally remove the silence at the start and end, using an energy threshold 40 dB below the peak. This step is off by default and switched on only in the E09 experiments.", "steps"),
  numbered("Fix the length at 64,000 samples (4 s). Training takes a random 4 s section of longer clips, while the development and test sets always take the first 4 s. Shorter clips are padded by repeating the signal, so no artificial silence is added.", "steps"),
  numbered("Compute the front-end on the GPU and normalize each utterance per frequency bin.", "steps"),
  P("Steps 1 and 2 run once per split, and the results are stored as 16-bit integer arrays (17 GB in total). For the 16-bit FLAC files of ASVspoof this storage loses nothing at all. For the floating-point WAV files of In-the-Wild the largest difference we measured was 1.5 × 10⁻⁵, far too small to hear or to learn from. We do not normalize the peak volume, because loudness may itself carry information about the recording conditions."),
  H2("7.5 Handling class imbalance"),
  P("The training set has 8.8 spoofed utterances for every bona fide one, so an unweighted classifier would favor the spoof class. By default we weight the cross-entropy loss by inverse class frequency, so both classes count equally in the loss. Experiment E15 compares this with a balanced sampler that puts roughly equal numbers of each class into every batch. The EER itself is not affected by class balance, because it is computed from the two error rates separately."),
  H2("7.6 Data splits"),
  P("We use the official ASVspoof 2019 LA partitions instead of making random splits. The training set is used for learning. The development set, which contains the same six attacks, is our validation set for early stopping, model selection and setting the threshold, and it represents the seen-attack condition. The evaluation set is the unseen-attack test set, and In-the-Wild is a second test set of real-world audio, used only for testing. The official partitions keep our results comparable with published work, and because they share no speakers, a model cannot score well simply by recognizing voices. A random split would mix attacks across the sets and remove the seen/unseen distinction this project studies. For quick checks and for the optimization sweeps of Stage D we use fixed subsets of the training set, drawn with a fixed seed so that every attack keeps its share."),
  H2("7.7 Data augmentation"),
  P("Augmentation is applied to the training set only. Augmentations of the waveform run on the CPU as each utterance is loaded, and SpecAugment runs on the GPU during training only. Fig. 7 shows the effect of each augmentation on one bona fide utterance."),
  bullet("**Gain:** a random change in volume within ±6 dB."),
  bullet("**Added noise:** white or pink noise at a random signal-to-noise ratio between 10 and 40 dB."),
  bullet("**RawBoost-style distortion:** our own simplified version of the method in [10], which combines random band-stop filtering, occasional short noise bursts and steady colored noise."),
  bullet("**SpecAugment** [11]: two frequency masks of up to 20 bins and two time masks of up to 40 frames, which hide parts of the spectrogram."),
  P("We deliberately avoid changing speed or pitch, because doing so moves synthesis artifacts to different frequencies and could remove exactly the evidence the detector should learn from."),
  ...figure("augmentation.png", 560, 1800, 1710, "One bona fide training utterance under each augmentation, as a waveform and a log-mel spectrogram. Noise is shown at the strongest training setting (10 dB SNR)."),
);

// 8 Expected outcomes
add(H1("8. Expected Outcomes"),
  bullet("A results table of more than twenty configurations, each reporting development, evaluation and In-the-Wild EER together with the two generalization gaps and the threshold-based metrics."),
  bullet("Evidence on which factors reduce the gap. Based on [4], we expect the representation and augmentation to matter more than model size, and augmentation to reduce GAP_itw more than GAP_eval. We will report whatever the experiments show, including results that go against these expectations."),
  bullet("A measurement of how much the baseline relies on the silence shortcut (E09b) and whether a model trained without it generalizes differently (E09a)."),
  bullet("Training curves that show overfitting and underfitting, and a per-attack breakdown that identifies the hardest unseen synthesis methods."),
  bullet("A deployed REST service with a demo page, a Docker image and automated tests."),
  P("We also expect clear limitations. All of the data is in English, the synthesis systems in ASVspoof 2019 are older than the newest voice-cloning models, and our compute budget limits both model size and the number of repeated runs. The pretrained comparison (E20) will show how much is lost by training from scratch, but it is not the focus of the project."),
);

// 9 Timeline
add(H1("9. Work Plan for Phase 2"),
  ...table(["Dates (December 2026)", "Work"], [
    ["8-9", "Remaining model architectures and evaluation script; Stage A experiments"],
    ["10-11", "Stage B (architectures) and Stage C (regularization and silence control)"],
    ["12-13", "Stage D optimization sweeps on the 50 % subset"],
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
