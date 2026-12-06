# SpoofSentinel: presentation and demo script

Deck: `SpoofSentinel_Phase2_Slides.pptx`, 17 slides. Speaker notes for every slide are included in the deck.
Build it with `node reports/presentation/build_slides.js <repo root> <out.pptx>`; every number is read from
`reports/` and `runs/`.

## Before the presentation

1. Start the service:
   - **Local:** `uvicorn api.main:app --port 8000` and open http://localhost:8000.
   - **Render:** open https://spoofsentinel.onrender.com about two minutes early, because the free instance sleeps
     after 15 minutes idle. Each clip takes several seconds there (0.1 CPU); the local server is instant, so use it
     as the fallback if the network is slow.
2. Copy the four demo clips below to the desktop. The scores were checked through the API code on 2026-12-06.
3. Keep the "How reliable is it?" section of the page and `reports/final/SpoofSentinel_Phase2_Report.pdf` open in tabs.

| # | File | Truth | App answer | Why show it |
|---|---|---|---|---|
| 1 | `dataset/LA/ASVspoof2019_LA_eval/flac/LA_E_5849185.flac` | real (eval) | real, score 0.0% | correct on a real benchmark voice |
| 2 | `dataset/LA/ASVspoof2019_LA_eval/flac/LA_E_2775552.flac` | fake, attack A14 (eval, unseen) | AI-generated, score 100% (3 slices) | correct on an unseen attack |
| 3 | `dataset/release_in_the_wild/2.wav` | fake (Barack Obama deepfake) | AI-generated, score 100% (4 slices) | correct on a real-world fake |
| 4 | `dataset/release_in_the_wild/5.wav` | **real** (Ayn Rand recording) | AI-generated, score 100% | **the honest failure:** a real internet recording flagged as fake |

## Running order (about 15 minutes plus questions)

| Slides | Speaker | Time | Content |
|---|---|---|---|
| 1–3 | Abdul Moaiz | 3 min | Problem, research question, five-stage design |
| 4–7 | Abdullah Nadeem | 3 min | Data, the silence cue, models, evaluation protocol |
| 8–14 | Abdul Moaiz | 5 min | Results: gap, architectures, shortcut, augmentation, WavLM, final model, failures |
| 15 + live demo | Shah Abdullah | 3 min | Deployment, then clips 1 → 4 in the browser |
| 16–17 | all | 1 min | Conclusions, contributions, questions |

### Live demo

1. Upload clip 1: "A real voice from the benchmark. It says real, with a fake-voice score near 0%."
2. Upload clip 2: "A fake made by a generator the model never trained on. The chart shows all three 4-second slices above the cut-off."
3. Upload clip 3: "A deepfake of Barack Obama from the internet. Caught."
4. Upload clip 4: "This is a *real* recording, and the app calls it AI-generated. That is the finding of our project, not a bug in the demo."
5. Scroll to "How reliable is it?": "The page itself tells users this. On internet recordings it is right only about half the time, and slide 14 shows why."

## Likely questions and short answers

- **Why is dev EER 0%? Is that leakage?**
  - Dev contains the same six attack generators (A01–A06) as training, but different files and speakers.
  - That's why the page labels it "the easy test". The real tests are eval (11 unseen attacks) and In-the-Wild.
- **Did you tune anything on eval or In-the-Wild?**
  - No. Model choice, early stopping and the decision threshold all used dev only, by a rule written before the first run (report §3.4, `docs/DECISIONS.md`).
  - That's also why E18 and E20 were not deployed, even though they score better on the test sets.
- **The page says 14.8% error on eval but 76.3% right answers. Which is it?**
  - Both are true. EER uses the best cut-off for each test set.
  - "Right answers" is the balanced accuracy at the app's single fixed cut-off, chosen on dev. The gap between them is the threshold failing to transfer (slide 13).
- **Why is In-the-Wild so bad?**
  - The model learned recording conditions, such as leading silence and channel noise, instead of signs of synthesis.
  - Slide 10 proves the silence part: trimming silence at test time raised eval EER from 7.7% to 26.6%.
  - Slide 14 shows the failures.
- **Why not deploy WavLM (E20) if it is better?**
  - It is better on unseen attacks, but dev ranks it last, so the protocol cannot pick it.
  - It also only ties our small SimpleCNN on In-the-Wild.
  - The course also asks for from-scratch models, with pretrained ones as a comparison row only.
- **Are the differences between runs significant?**
  - The three seeds of the final model show In-the-Wild EER moving from 43.3% to 53.1%, so single-run In-the-Wild differences of a few points are noise.
  - The E18 eval gain is about 2.8 standard deviations, so it is a real effect.
- **How do you handle class imbalance?**
  - A class-weighted loss.
  - E15 tested a balanced sampler instead; it lost on dev loss and was also worse on both test sets.
