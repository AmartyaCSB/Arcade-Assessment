
# Generative Video System — Arcade Take-Home
 
A small system that produces a 4-second, 1280×720 clip of a model walking in red
sneakers carrying a Nike swoosh, in a 1990s VHS commercial look. Ran it 5×, scored
every clip, and showed the system getting better across versions.
 
I have tried pure prompt iteration as the baseline and then followed it up with CV techniques. 
A logo is a flat vector mark,
and a diffusion model can't hold one of those together through denoising. It smears
it, doubles it, or invents a lookalike. So I stopped trying to make the model draw
the logo and built around by generating the scene, placing the brand
pixels with code. Most of the work below is arriving at that approach and then making
the placement honestly.
 
---
 
## Results
 
Each version ran 5 times. Per-clip numbers land in `outputs/results.csv`
when you run the batch locally (see [Outputs](#outputs) below for the actual
clips and CSV from my own runs).
 
| Version | Approach | metric pass | placement-aware pass | logo match | placement OK |
|---|---|---|---|---|---|
| **V0** naive | Sora 2, "Nike swoosh" in the prompt | 1 / 5 | 1 / 5 | 27.7 % | 100 %† |
| **V1** conditioned | `gpt-image-1` paints the swoosh into frame 0, Sora animates it | 2 / 5 | 2 / 5 | 34.3 % | 90 % |
| **V2** composite | Sora makes a logo-free scene; GPT-4o finds the shoes; OpenCV composites the real PNG | 5 / 5 | **4 / 5** | **91.3 %** | 68 % |
 
Two of the V0/V1 runs came back `moderation_blocked` — Sora rejects a prompt that
names "Nike" outright. That's a problem for V0/V1 and one more
argument for V2 whose prompt never mentioned the brand.
 
---
 
## Outputs
 
The generated MP4s, intermediate first-frame PNGs, the source Nike logo
assets, and `results.csv` are **not** in this repo — they're kept out via
`.gitignore` to avoid redistributing the brand assets and bulky binaries.
 
**[All clips + `results.csv` on Google Drive →](https://drive.google.com/drive/folders/1jzgAMzfMqvebiqx4-7fGthBjKbges7a8?usp=sharing)**
 
The source Nike logo the runner expects at
`Nike Logos/004_001-nike-logos-swoosh-black.jpg` is the asset provided with
the take-home brief; drop that folder back in, then follow
[How to run](#how-to-run) below to reproduce. A full batch is ~$6.50.
 
---
 
## Approach & Learnings
 
**V0: Put everything in the prompt.** One Sora call asking for the shoes, the
walk, the VHS look, and the swoosh. The output is great; the swoosh is wrong every
time as its doubled, warped, or absent. It just can't reproduce a clean vector shape under noise. Confirmed the
brief's warning, and turned up the moderation block as a bonus failure mode.
The model prompt failed in producing actual/ non-AI looking result.
 
**V1: condition the first frame.** I used `gpt-image-1` (edit mode,
`input_fidelity: high`) to paste the real swoosh into a starting frame, then handed
that to Sora as a reference. Frame 0 looks excellent. Then Sora animates, the camera
reframes, and the logo gets re-synthesized away over the clip. Lesson: conditioning
the *start* doesn't constrain the *sequence*. Template match collapses to ~2% even
though the judge still scores it high — it sees a swoosh-ish blur and is satisfied. Also wanted to experiement with Textual Inversion, Dreambooth and Dynamic Concepts but it would have been a long ML project to train from scratch. 
 
**V2: Generate the scene, composite the logo.** Plain red shoes from Sora, no brand
mention and alpha-composite the real PNG onto each detected shoe per frame. The
logo is now pixel-perfect and identical every frame, because its the source
file. This was a pure geometry problem: where do the shoes go.
 
I iterated the detector four times, each verified against the same cached
`run_NN_raw_no_logo.mp4` files at $0 Sora cost which frees re-run loop is the real
payoff of separating generation from post-processing:
 
| | detector | result |
|---|---|---|
| a | largest red contour (HSV) | 1/5 — two touching shoes merge into one bbox; logo lands between them |
| b | + erosion to split blobs, crop, aspect gate | 3/5 — but red brick and awnings still slip through |
| c | GPT-4o per-frame shoe bboxes | 3/5 fully, 2/5 partial — robust to background reds |
| d | + validity gate + miss-decay | **4/5 placement-pass** |
 
**The moment that mattered.** After step (c), my eval said V2 was a clean 5/5. Then
I actually watched the clips and two of them had a swoosh floating on the sidewalk
next to a shoe that had walked out of frame. This is because template matching answers *is
the swoosh in the frame*, not *is it on a shoe* — and for a composite that's nearly
circular, because I pasted the real PNG in, so of course it matches itself. The
number was measuring my own input.
 
So I added a third check: one GPT-4o yes/no per sampled frame — "is *every* visible
swoosh on a shoe?" — reported as `placement_ok_pct`, and a `pass_with_placement`
column that requires it. Now the metric agrees with my eyes (5/5 → 4/5), and step
(d)'s validity gate (reject bboxes too small or hugging the frame edge) plus
miss-decay (drop a logo slot after 3 missed frames instead of ghosting it) killed
the worst floating cases. The honest remaining failure is one clip where a back shoe
is mostly cropped but its sliver still passes the gate.
 
The thing I'm taking away: **an eval that agrees with your headline number is
useless if it doesn't agree with your eyes.** I came within one `git commit` of
shipping a perfect-looking 5/5 that floated logos on the pavement.
 
---
 
## How to run
 
**Prereqs:** Python 3.13+, [`uv`](https://docs.astral.sh/uv/), `ffmpeg` on PATH, an
OpenAI key with Sora 2 access.
 
```powershell
uv sync                                  # install deps
Copy-Item .env.example .env              # then add OPENAI_API_KEY=sk-...
uv run python -m src.prep_logo           # one-time: logo JPG -> transparent PNG
uv run python -m src.smoke_test --sora   # ~$0.40 access check
uv run python -m src.runner --reset-csv  # full V0/V1/V2 x5 (~$6, ~22 min)
```
 
While iterating: `--versions v2 --runs 5` (one version), `--eval-only` (re-score
existing clips), `recomposite_v2` (re-place logos from cached raw clips, $0). Clips
land in `outputs/{v0,v1,v2}/run_NN.mp4`; scores in `outputs/results.csv`.
 
---
 
## Brief's questions
 
**What was built?** A three-tier system that moves control of the logo from the
model (V0) → first-frame conditioning (V1) → deterministic compositing with GPT-4o
shoe localization (V2). Every clip is scored by a three-part evaluator — template
match, a 4-axis GPT-4o rubric, and a placement check.
 
**Main failure modes?** V0: garbled/invented swoosh, plus moderation blocks on the
brand name. V1: the conditioned logo drifts away during animation. V2: placement of
touching shoes, background reds, and finally off-frame shoes whose sliver bbox lands
in the air. Each one is what motivated the next iteration above.
 
**Biggest improvement.** Taking the logo out of the generative path entirely and that's
the 28%→91% fidelity jump, and nothing in prompt-space could touch it. A close
second I didn't expect to matter as much: adding the placement metric, which caught a
failure the headline number was hiding.
 
**How to evaluate?** Three stacked checks, two pass columns
(`pass` = match + rubric; `pass_with_placement` adds the on-shoe check). I kept the
old column on purpose so the blind spot stays visible in the data. Deterministic and
LLM checks cover each other's weaknesses: the rubric over-rates mangled V0 logos; the
template match over-rates floating V2 logos.
 
**If I had one more day** — in priority order:
1. **Stop the framing drift at the source.** The last failure is a shoe leaving frame
   mid-clip. A tighter Sora prompt ("static low-angle shoe-level lockoff, both shoes
   always visible") and a well-framed reference start attacks the cause, not the
   symptom. Highest leverage.
2. **Perspective-aware compositing** — 4 corner points + `cv2.findHomography` to warp
   the swoosh onto the shoe instead of laying it flat.
3. **Track shoes by identity, not x-position** — IoU association or a small Kalman
   filter, so a logo can't jump shoes when one exits frame (a real limitation today).
4. **The LoRA/AnimateDiff route I deliberately skipped** — flashier, almost certainly
   less reliable than compositing, and would have eaten the whole budget. Choosing not
   to build it was part of the point.
5. **A ML training with Dreambooth, textual inversion or dynamic concepts from huggingface finetuning** The idea is to embed the textual embeddings of the logo along with an image of the product and then use vision diffusion models.
6. Docker, so grading is one command.
---
 
## Cost & determinism
 
A full batch is ~$6.50 (mostly Sora; ~$0.13/clip GPT-4o for V2 detection; cents for
the judges). Sora has no seed and GPT-4o's seed breaks with image inputs, so the
system isn't bit-reproducible — which is fine, because the brief tests *handling*
variability, not removing it. V2's answer: the part that must stay stable (the brand
mark) is stable because it's never generated, while the scene around it varies run to
run, which is what you'd want anyway.