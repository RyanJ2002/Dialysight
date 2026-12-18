# DialySight

**Bedside temporal risk monitoring for hemodialysis — on-device, camera-based, privacy-preserving.**

ASUS UGen AI League 2026 · Battlefield Lightning · Workplace AI
Hardware: **ASUS UGen300 M.2 AI Module 8GB** (Hailo-10H) · HailoRT 5.3.2

---

## The claim

> **A single frame cannot see gradual risk, and a single threshold cannot survive false positives.
> We solve both with a temporal layer — and a temporal layer needs continuous high-frequency sampling.
> That is why this workload needs the accelerator.**

Venous needle dislodgement during dialysis is not an instantaneous event. It is preceded by a
period of slow arm drift — and **that drift looks completely normal in any individual frame**.
Existing detection systems (Redsense, AcuSense) are contact-based and fire *after* blood has
already leaked. We operate upstream of them.

```
arm begins to drift ──→ needle loosens ──→ blood leaks ──→ major bleed
         ▲                                      ▲
    DialySight                        Redsense / AcuSense
```

**We do not replace leak detection. We intervene before it.**

---

## Stage II status

Stage I was a CPU prototype. Stage II runs on the UGen300, and the headline result is not a
speed-up — it is that **the alarm count did not change**:

| Perturbation | DialySight | Single threshold |
|---|---|---|
| Backend CPU ↔ UGen300 · demo.mp4 @ 10 FPS | **3 = 3** — event for event, Δt ≤ 0.5 s | 19 vs 22 |
| Frame rate 30 → 10 FPS · demo.mp4 · CPU | **3 = 3** | 29 → 19 |
| Frame rate 30 → 10 FPS · demo.mp4 · UGen300 | **3 = 3** | 37 → 22 |
| Frame rate 30 → 10 FPS · clip1 · UGen300 | **1 = 1** | 45 → 17 |

Four independent perturbations. Our count never moved; the control's moved every time.
The keypoints really do differ between backends — see
[Backend equivalence](#backend-equivalence-the-keypoints-differ-the-events-do-not).

Everything below is measured on our hardware with the shipping configuration
(`features.arm_mode: vector`, `inference.target_fps: 10.0`, `share_device`/`share_model` on),
and every number names the script that reproduces it.

---

## Deployment: one edge box per 8 beds

We are explicit about this: **on raw throughput, a central GPU wins.** Compute is not the
argument. Deployment topology and where the pixels live are.

Stage I planned one accelerator per bed. Stage II measured 8 beds on one card, so the unit
is now a **bay box**: a host plus one UGen300 M.2, serving the 8 beds of one bay.

| | Central GPU server | Stage I plan: one card per bed | **Stage II measured: one card per 8 beds** |
|---|---|---|---|
| Video on the hospital network | All beds | None | **None** — cameras wired to the bay box |
| Accelerators for 8 beds | Shared | 8 | **1** |
| Host CPU left for screens and records | — | — | **~88%** (11–12% used at 8 beds) |
| If one unit fails | The whole ward | One bed | **8 beds** — must show MONITORING LOST |
| Pilot deployment | Build the whole stack | Buy two modules | Buy one box |
| Server room | Required | Not required | Not required |

**The privacy line is unchanged from Stage I, and it is the line that matters:** raw frames
never reach the hospital network. Only event text leaves the box. That is enforced in code,
not by convention — `sink.validate_payload()` rejects any nested structure, so an attempt to
smuggle a keypoint array into an outbound payload raises rather than quietly putting patient
imagery on the network.

**Two honest qualifications.**

1. **The camera link is not chosen and not measured.** USB extension or PoE cameras on an
   isolated segment are both viable; we have measured neither. Either way the rule holds —
   no video on the hospital network.
2. **Every throughput number on this page was measured by decoding files, not by capturing
   from 8 live cameras.** Live capture costs host CPU differently, and the 11–12% figure has
   not been re-measured that way. See [What we do not claim](#what-we-claim-and-what-we-do-not).

### Bandwidth

A bed emits a heartbeat every 5 seconds plus an event when one occurs. Measured: a two-bed
run accumulated **23.9 KB over 306 seconds** at a mean payload of **247 bytes**.
`scripts/selftest.py` prints the projection for a 30-bed unit — **8.5 kbps of event text**,
against **~120,000 kbps** for 30 streams of 1080p video.

---

## Architecture

```
8 cameras  (one per bed)
  │   raw frames — never on the hospital network
  ▼
┌──────────────────────────────────────────────┐
│  Host · intake                               │
│  decode; throttle each bed to a tested 10 FPS│
└──────────────────────────────────────────────┘
  │
  ▼
┌──────────────────────────────────────────────┐
│  UGen300 M.2 · Hailo-10H                     │
│  yolov8s_pose.hef · per-frame pose keypoints │
│  one process, 8 threads:                     │
│  one shared VDevice, model configured once   │
└──────────────────────────────────────────────┘
  │  17 keypoints + confidence per frame (numbers, not pixels)
  ▼
┌──────────────────────────────────────────────┐
│  Host CPU — temporal layer, per bed          │
│   0. confidence filter                       │
│   1. feature extraction                      │
│   2. smoothing (median, window 7)            │
│   3. sliding windows, O(1): 5 s / 60 s / 15 m│
│   4a. slow channel — hysteresis state machine│
│   4b. fast channel — amplitude + persistence │
│   5. multi-signal consensus + confidence     │
└──────────────────────────────────────────────┘
  │  events — flat scalars only, 247 bytes mean (measured)
  ▼
template-based session record  ──→  nurse station (text only)
```

**The temporal layer runs entirely on the host CPU**, 0.04 ms per frame (Stage I measurement,
0.08% of the frame budget). A 15-minute window holds ~216 KB; all statistics use O(1)
incremental updates.

**No LLM in the alarm path.** Alarms must be reproducible and auditable: the same input gives
the same alarm, every time. One optional exception, outside the alarm path: a small language
model on the same card (Qwen3-1.7B through the Hailo GenAI Python API, `--llm hailo`) does two
things for the session record — see "On-device language model" below. It is off unless the
station is started with `--llm`, and it only gets the card after every bed has ended its
session: monitoring comes first, and the two never run at the same time.

### Dual channel

| | Fast channel | Slow channel |
|---|---|---|
| Event type | Acute, visually obvious | Gradual, invisible in a single frame |
| Watches | Amplitude within a 1 s window | Deviation from baseline, over minutes |
| Confirms by | The displacement **holding** for 0.8 s | Sustained exceedance for 5 s |
| Latency | 0.80 s (measured) | ~6 s (design budget) |
| Example | Patient sits up, arm yanked away | Arm drift, rising agitation |
| Reads | `feats` (absolute) | `dev` (relative to baseline) |

The temporal layer actively *hurts* acute events — a confirmation window is, by construction,
a delay. Lowering the slow channel's confirmation time to cover them would undo the very
mechanism that suppresses the large majority of false positives. Hence two channels over one
shared inference pass.

**The hard part of the fast channel is not detecting large movements.** It is telling a real
movement apart from a pose-estimation glitch — a frame where the model puts the wrist on a
blanket fold or an IV pole. Both look identical in amplitude. The difference shows up in the
following second: a real movement *stays*, a glitch snaps back. So the fast channel verifies
persistence before alerting, and reports how many glitches it rejected (`glitch_rejected`).
On the Stage I evaluation clip it rejected 2 of 4 triggers.

### Saying "unknown" instead of "normal"

The fusion layer returns a risk score **and** a confidence in that score. When occlusion
leaves too little signal, the state is `UNRELIABLE`, and the nurse station shows
**"無法判定"** — not a green light. On demo.mp4 at the shipping setting, **4.62%** of frames
were unreliable and 1.29% degraded. On clip2 (a blanket over the arm) it was **46.11%**, and
there the control reported 1 alarm while DialySight reported **0** — the system said it could
not see, instead of saying all was well.

A naive consensus vote would report "no signal voted abnormal", i.e. *normal*, which is the
most dangerous failure mode a monitoring system has: it makes staff believe someone is
watching when nobody is. Our answer to "what if a blanket covers the arm?" is therefore not
"we can see through blankets" — we cannot — but **"we know when we cannot see, and we say so."**

Reliability gating is per-signal, keyed on the keypoints each feature actually depends on,
not on the fraction of all 17 keypoints visible. A patient lying under a blanket never shows
knees or ankles; that is normal, not occlusion. So a covered arm down-weights
`arm_displacement` while `torso_angle` keeps voting.

### Why a frame can be unreliable — and the label we had to fix

`src/temporal/cause.py` classifies *why* a frame could not be read, so the nurse station can
say "bed 7, arm covered" instead of "bed 7, unreliable". Measured distribution over
all seven clips (539 unreliable frames):

| Cause | Frames | Share |
|---|---|---|
| `no_person` — no person detected | 502 | 93.1% |
| `occluded_unclassified` — blanket, limb out of frame | 31 | **5.8%** |
| `low_light` | 3 | 0.6% |
| `other_person_present` | 3 | 0.6% |

`occluded_unclassified` is concentrated in one clip: 30 of those 31 frames are demo.mp4,
where the subject rolls over and sits up, so limbs leave the frame and occlude each other.
demo.mp4 alone is **24.0%** (30 / 125). Aggregating without it reads 0.2% — an order of
magnitude lower and a different decision. `run_clips.py` therefore refuses to print a verdict
unless the run covered every registered clip.

**`no_person` used to be labelled "out of bed". That label was wrong and we removed it.**
The system knows only that it cannot detect a person; it cannot distinguish an empty bed from
a patient under a blanket. In clip2 the patient never left the bed, yet 396 frames landed in
this cause. Labelling it "out of bed" would send a nurse looking for a patient who had not
moved, and would claim a capability we do not have. The label is now
**"偵測不到人" / "no person detected"**, and three checks in `selftest.py` section 13 pin that
property — changing it back fails the self-test.

Separating an empty bed from an occluded patient needs **temporal continuity** (a patient
tracked one second ago does not vanish: leaving the bed is a gradual exit from the ROI,
occlusion is keypoints disappearing in place), not a semantic model. **That rule is not
implemented** — `bed_occupancy` is still staged for a later phase.

### Patient identification, and what we found out the hard way

Identification is meant to be two conditions: the person must be inside the bed region (ROI)
and lying down. On clip3 (a second person at the bed) it works — but only the ROI does the work:

```
patient selected in        780 / 780 frames
frames with ≥ 2 people     306  → 306 / 306 kept only the patient
excluded                   308 person-detections, all for being outside the bed region
                             0 for posture (the posture check is off at this camera position)
```

**The posture condition is camera-dependent, and that assumption was never written down.**
`torso_tilt_deg` measures the shoulder→hip vector against the image horizontal. Our footage
is 720×1280 portrait with the bed running top to bottom, so a lying patient's torso vector is
near-vertical: median tilt **79.2°**, with **100% of frames** above the 45° limit. The check
excluded the patient along with everyone else.

This is not a mis-set threshold — **the geometric signal does not exist at this camera
position.** Comparing against the bed axis instead would not help either, because a standing
nurse is also vertical. At this angle, identification rests on the ROI alone. Posture stays
in the design for cameras where the bed runs across the image.

**And the first run looked like a pass.** With posture on, 0 of 780 frames selected anyone.
Keypoints were all invalid → no features → no baseline → the fusion layer never evaluated →
"unreliable 0.00%" was 0/0, the cause histogram was empty, and both configurations reported
0 alarms. **Every zero was an empty zero, and the report was indistinguishable from a clean
clip.** `run_clips.py` now checks baseline-ready and the patient-selection rate before
reporting any number and flags the whole run invalid below 1%; `run_demo.py` warns about the
configuration before it starts and detects a baseline that never establishes while running.

---

## Quick start

```bash
git clone <repo-url> && cd dialysight
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Verify the core logic without footage, hardware or model weights (~5 s)
python scripts/selftest.py
```

`selftest.py` runs **261 checks** and needs nothing but Python and the requirements — the one
check that needs a Hailo card is skipped on machines without one. It exercises the sliding
windows, both channels, the fusion layer, subject selection, bleeding discrimination, payload
validation, the cause classifier, the 2-D arm feature, device/model sharing, input throttling,
the frame-rate audit, clip resolution, an end-to-end pipeline run on synthetic keypoints, the
renderer and the session record, and it prints the headline numbers so they are reproducible
on any machine rather than only on ours. The synthetic benchmark is seeded
(`random.seed(0)`), so **two machines that report different numbers here have different
code** — the fastest way to confirm a teammate's checkout matches yours.

### Reproducing the measured results

These need the footage, and the Hailo rows need the card:

```bash
# Backend equivalence: same events on CPU and UGen300 (3 = 3)
#   steps 1–2 need the card; step 3 runs anywhere
python scripts/dump_keypoints.py --video data/clips/demo.mp4 \
    --out results/equivalence/demo_cpu.json --backend ultralytics
python scripts/dump_keypoints.py --video data/clips/demo.mp4 \
    --out results/equivalence/demo_hailo.json \
    --backend hailo --hef models/yolov8s_pose.hef
python scripts/verify_equivalence.py \
    --cpu results/equivalence/demo_cpu.json \
    --hailo results/equivalence/demo_hailo.json

# Every clip, one table — alarm counts and cause histograms
python scripts/run_clips.py --backend hailo
python scripts/run_clips.py --backend hailo --only clip1    # just one
python scripts/run_clips.py --backend ultralytics --reuse   # replay existing dumps

# Where the reduction comes from — one mechanism at a time
python scripts/run_ablation.py

# How many beds one card holds
python scripts/bench_streams.py --probe                     # architecture check, ~10 s
python scripts/bench_streams.py --sweep --seconds 60        # shape
python scripts/bench_streams.py --seconds 300 --repeat 24   # the sustained number

# Luma distribution, to calibrate the dark_luma threshold
python scripts/calibrate_luma.py --dark data/clips/clip4_lowlight2.mp4 \
                                 --lit  data/clips/clip5_quiet.mp4

# Watch it run
python scripts/run_demo.py --video data/clips/demo.mp4 --backend hailo --show
python scripts/nurse_station.py --port 8420                 # http://localhost:8420

# One command: nurse station + bedside + browser
python demo.py                  # four clips as four beds on one card; click a bed on the station to open its bedside view
python demo.py single           # one bed, demo.mp4
python demo.py grid             # keep all bedside views open in one 2×2 window instead
python demo.py nocard           # no accelerator: replays keypoint dumps, mock language model
```

Both screens start in English with the light theme. Bedside window: **L** switches language,
**N** steps the brightness, **Q** quits. Nurse station: language and brightness buttons, top right.

When a bed is clicked, the station sends the bedside box one bed id and nothing else; the box opens the
window on its own screen. No frame goes to the station or onto the network — on the demo PC both
simply share one machine.

### On-device language model

Started with `python scripts/nurse_station.py --llm hailo` (or through `demo.py`). Two uses, both
after the alarm has already been raised and logged:

| Use | What the model sees | What can reach the record |
|---|---|---|
| **Sorting the nurse's note** | One phrase of the nurse's free text at a time. Phrases with explicit wording are placed by keyword rules first; the model only gets the phrases the rules cannot place | Nothing the model wrote: it answers with one letter (complaint / action / response / other) and the field holds the nurse's own words. Editable before sign-off |
| **Two-sentence session summary** | Facts the code has already counted (alert times, durations, acknowledgements, watch count, unreliable minutes) | The model's sentences, only if every number and every alert time matches the event log; otherwise the template is used |

The check is on the language model's wording, not on the pose model. The summary adds no
information beyond the facts it is given.

Measured on UGen300, one run per case, on test cases we wrote ourselves
(`python scripts/try_llm.py --llm hailo`, results in `results/llm_trial/`):
model load about 7.0 s; note sorting by the model alone 14 of 19 phrases in the intended field,
2.08 s per phrase (the rules were added because of this result);
session summary 3 of 3 cases passed the check, 8.4–25.1 s to generate.

**Step-by-step operating guide (Chinese)** — bedside screen, nurse station, record sign-off,
`--demo` mode and the optional on-card language model: [docs/USAGE.md](docs/USAGE.md).

`run_demo.py` writes `results/events_<bed>.jsonl`. Open it: one JSON object per line, flat
scalars only — no pixels, no coordinates, nothing from which a frame could be reconstructed.
That file *is* the privacy argument.

No accelerator is required for the self-test, the ablation, or the third step of the
equivalence check. Nothing in the repo needs a camera — `config/webcam.yaml` uses one if you
have it.

---

## Repository layout

```
src/
  inference/
    base.py                 ★ the contract: FrameObservation + InferenceBackend
                              input throttling (target_fps) and the frame-rate audit
    subject.py              ★ pick the patient out of a multi-person frame
    ultralytics_backend.py    development backend (laptop) — AGPL, see Licensing
    replay_backend.py         replay from pre-dumped JSON — fastest iteration
    hailo_backend.py        ★ UGen300 backend: shared VDevice + shared configured model
  temporal/
    filter.py               layer 0 — confidence filtering
    features.py             layer 1 — keypoints → clinically meaningful scalars
                              arm deviation is 2-D (see "A feature that was blind")
    color.py                layer 1 — pose-guided bleeding detection (optional, off)
    smooth.py               layer 2 — median / moving average / EWMA
    window.py               layer 3 — sliding windows, O(1) mean/std/slope
    state_machine.py        layer 4 — slow channel: hysteresis state machine ★
    fast_channel.py         layer 4 — fast channel: amplitude + persistence ★
    cause.py                ★ why a frame is unreliable — observation, never inference
  fusion.py                 layer 5 — weighted consensus + explicit confidence ★
  pipeline.py               glue — no algorithm logic lives here
  sink.py                   ★ event output; payload validation enforces
                              "no imagery leaves the box" in code
  report.py                 template-based session record (no LLM)
  visualize.py              OpenCV compositing — bedside UI + side-by-side comparison
  station/dashboard.html    nurse-station UI: beds, events, record sign-off (zero imagery)
  station/records.py        end-of-treatment draft + fact check, note sorting, gated LLM summary
  station/hailo_llm.py      Qwen3 on the card through the Hailo GenAI Python API
  station/demo.py           `--demo` bed simulator (real payload format)
config/
  default.yaml              experiment group — the shipping configuration
  baseline.yaml             control group — see "How the control group is defined"
  webcam.yaml               try it right now with a laptop camera
scripts/
  selftest.py               ★ 261 checks, no footage and no hardware required
  verify_equivalence.py     ★ CPU vs UGen300 at three layers: keypoints, features, events
  run_clips.py              ★ every clip, one table, identical settings
  bench_streams.py          ★ multi-stream throughput, sweep and sustained
  run_ablation.py           ★ one mechanism at a time
  calibrate_luma.py         luma distribution, for the dark_luma threshold
  stage1_results.py         the Stage I comparison, with environment fingerprint
  dump_keypoints.py         offline keypoint extraction (provenance recorded)
  plot_feature.py           feature diagnostics + three go/no-go checks
  run_comparison.py         side-by-side comparison video
  run_demo.py               full pipeline + bedside render
  demo_multibed.py          several clips as several beds: one process, one shared card
  launch_demo.py            preflight + station + bedside + browser (`demo.py` is the short form)
  try_llm.py                on-device language model trial: raw output, verdict, seconds
  record_demo.py            screen recording + periodic screenshots into docs/demofile/
  run_experiment.py         batch replay over pre-dumped keypoints
  nurse_station.py          HTTP collector + overview page
  benchmark.py              latency, FPS, CPU and memory
  probe_hef.py              inspect a HEF's inputs, outputs and network groups
  check_device.py           is the card present and what runtime is installed
  check_git_safety.py       pre-push check that no imagery is staged
data/
  annotations.md            ground truth for every clip
results/
  README.md                 which file backs which claim
```

### The one interface that matters

Every module downstream of inference speaks only `FrameObservation`. Swapping the backend
from `ultralytics` to `hailo` is a one-line config change; **no downstream code changes**.
That is what made the Stage II port a configuration change rather than a rewrite.

```python
@dataclass
class FrameObservation:
    frame_idx: int
    timestamp: float
    keypoints: list[Keypoint]     # always 17, missing ones have confidence=0.0
    depth_map: np.ndarray | None = None
    raw_frame: np.ndarray | None = None
```

Coordinates are normalised to 0–1 so thresholds survive a change of camera or resolution.

---

## Model and runtime

| Item | Value |
|---|---|
| Accelerator | ASUS UGen300 M.2 8 GB (Hailo-10H), slot M2_1, PCIe `0000:01:00.0` |
| Runtime | HailoRT 5.3.2, firmware 5.3.2 |
| Model | `yolov8s_pose.hef`, 13,799,424 bytes, 640×640 |
| Accuracy | **AP 56.3** on Hailo-10H (Hailo Model Zoo) |
| Decode | box and keypoint decode + NMS on the host (NumPy) |
| Power | **8.58 W** label rating (3.3 V × 2.6 A). Wall power of the box not measured |
| Licence | AGPL-3.0 — see [Licensing](#licensing) |
| MIT fallback | `centerpose_regnetx_800mf` — AP 43.3, same keypoint interface |

We use **pre-compiled HEFs from the Hailo Model Zoo** — we do not train and we do not compile.

**Stage I planned four models on one card per bed**: pose, low-light enhancement (`zero_dce`),
depth (`scdepthv3`) and re-ID. **Stage II deployed one** — pose — and spent the card on more
beds instead. Depth, re-ID and low-light models are not running. Patient identification uses
the bed region. This was a deliberate change, not a shortfall: the card's budget bought
capacity rather than modalities.

> **HEF versioning:** a HEF must match your HailoRT version (`hailortcli --version`).
> Hailo-8 HEFs do not run on Hailo-10H.

> **Licensing note:** `yolov8s_pose` is derived from Ultralytics YOLOv8 and carries AGPL-3.0
> regardless of format. Compiling it to a HEF does not change its licence.

---

## Stage II results

All counts at the shipping setting: `arm_mode: vector`, input throttled to 10 FPS.
"Single threshold" is the same feature with one fixed cut-off, no smoothing, no hysteresis,
no confirmation window, no cooldown.

### Every clip, numerator and denominator

| Clip | What it tests | Length | Frames | Single @10 | Single @30 | DialySight | Slow/fast | Unreliable |
|---|---|---|---|---|---|---|---|---|
| demo.mp4 · CPU | Roll-over, sit-up, leaving bed | 300.6 s | 3,007 | **19** | 29 | **3** | 1 / 2 | — |
| demo.mp4 · UGen300 | Same clip, Hailo backend | 300.6 s | 3,007 | **22** | 37 | **3** | 1 / 2 | 4.62% |
| clip1 | Slow outward arm drift | 148.9 s | 1,490 | **17** | 45 | **1** | 1 / 0 | 0.00% |
| clip2 | Blanket over the arm | 116.1 s | 1,162 | **1** | 2 | **0** | 0 / 0 | 46.11% |
| clip3 | Second person at the bed | 77.9 s | 780 | **0** | — | **0** | 0 / 0 | 0.00% |
| clip4 | Dim room (mean luma 75/255) | 146.7 s | 1,468 | **2** | 7 | **1** | 1 / 0 | 0.00% |
| clip5 | Quiet patient | 126.6 s | 1,267 | **0** | — | **0** | 0 / 0 | 0.00% |
| clip6 | Genuine low light (luma 19.2) | 118.1 s | 1,182 | **15** | — | **1** | 1 / 0 | 1.93% |
| Synthetic | `selftest.py` section 3 — any machine | — | — | **19** | — | **1** | — | — |

**No headline percentage.** The reduction ranges from 50% to 97.8% across these clips, and on
clip4 the denominator is 2. Numerator and denominator for every row instead.

- **clip1** is the scene Stage I never had: a clean gradual drift, caught **once**, by the slow
  channel, 93.63 → 123.23 s. Peak deviation **0.1643** against a 0.15 threshold — **9.5% above
  it**. Thin.
- **clip2** is where the fusion layer earns its keep: 46.11% of frames unreliable, and the
  count goes 1 → 0 because the system reports that it cannot see.
- **clip4 is a dim room, not a low-light test.** Median luma 75/255 and 0% unreliable frames,
  so the `dark_luma` threshold was never even queried.
- **clip6 is the low-light test.** Median luma **19.21** (range 18.44–19.64), against 98.45
  for clip5 under normal light — 100% of its frames fall below the 40.0 threshold. The slow
  channel detected the real arm movement **0.74 s after it began** (ground truth 40 s, detected
  40.74 s), once, against 15 alarms from the single threshold. Two caveats travel with it:
  **24.52% of frames ran on degraded signal** (1.29% on demo.mp4), and the event never
  resolved — it held to the end of the clip, 16 s past the end of the movement, so we cannot
  say when it would have cleared. That is consistent with the 30 s cooldown that Stage I
  flagged as un-retuned.

### Backend equivalence: the keypoints differ, the events do not

| Layer | @10 FPS | @30 FPS |
|---|---|---|
| Median keypoint shift, all 17 | 7.91 px | 7.91 px |
| The 6 keypoints features depend on | 9.53 px | 9.52 px |
| Validity flips | 0.033% | 0.089% |
| Max single-frame feature gap | **0.1181** | 0.1466 |

**Said before you ask:** in one frame the two backends' feature values differ by 0.1181 —
almost 80% of the 0.15 threshold. It never became an event because the slow channel requires
5 seconds of persistence. That is the mechanism doing its job, and we would rather state it
than have it found.

So the honest claim is: **different at the keypoint layer, identical at the event layer** —
and the control group proves that property is not free. The temporal layer does more than cut
alarm noise; it absorbs the accelerator's numeric error and changes in sampling rate.

### Where the reduction comes from

One mechanism at a time, on a single Hailo keypoint dump of demo.mp4 at the shipping 10 FPS —
so the bed region and person selection are baked into the input and identical across every
step. Reproduce with `python scripts/run_ablation.py --video data/clips/demo.mp4 --backend hailo`.

| Configuration | Alarms | vs ① | This step | At 30 FPS |
|---|---|---|---|---|
| ① Single threshold, no smoothing | 22 | — | — | 37 |
| ② + median smoothing, window 7 | 6 | −72.7% | **−16** | 14 |
| ③ + hysteresis 0.15 / 0.10 | 5 | −77.3% | −1 | 12 |
| ④ + waiting: 1 s enter, 5 s confirm | 1 | −95.5% | **−4** | 1 |
| ⑤ + 30 s cooldown | 1 | −95.5% | 0 | 1 |
| ⑥ + fusion layer | 1 | −95.5% | 0 | 1 |
| ⑦ Full DialySight (+ fast channel) | 3 | −86.4% | **+2** | 3 |

**Two mechanisms do the work: smoothing and waiting.** Both act on the feature's time series,
and the bed region is fixed across the comparison — so "the reduction comes from the judgement
logic" holds, but it should be stated as **smoothing plus waiting**, not as "the state
machine". The cheapest mechanism does the most, and we prefer to say that ourselves.

Three limits that belong with the table:

- **Cooldown and fusion show 0 here.** Not useless — untestable on this clip, because only one
  alarm is left after ④. The fusion layer's case is clip2.
- **The fast channel is +2, not a reduction.** It is a detector, not a suppressor, and both
  clean catches on the Stage I footage came from it.
- **The ranking is the same at 30 FPS** (last column), so this decomposition is not an
  artefact of the sampling rate. The ratios differ; the ordering does not.

> A trap worth recording: `SingleThresholdStateMachine` reads *only* the threshold and ignores
> enter/confirm/cooldown times. Our first attempt at this ablation added those parameters to it
> and reported "no change" — the numbers were meaningless. From ③ on, the real
> `HysteresisStateMachine` is used.

### Capacity: 8 beds on one card

| | UGen300 | CPU, same host |
|---|---|---|
| **Claimed (measured)** | **8 beds × 10 FPS, 2 hours continuous, 29% headroom** | **2 beds** |
| Upper bound from throughput | 10.5 beds (104.7 ÷ 10, zero headroom) | 2.9 beds |
| Host CPU at saturation | **11.6–12.0%** | 100% |

Every row below is a **2-hour sustained measurement**: 24 segments × 300 s per stream count,
input throttled to 10 FPS, clips looped. The card ran **12.1 hours continuously** across all
six load levels — 144 segments, no failure, no restart.
Reproduce with `python scripts/bench_streams.py --seconds 300 --repeat 24`.

| Streams | Total FPS (mean) | Range | Per stream | Host CPU |
|---|---|---|---|---|
| 1 | 23.48 | 20.21–25.25 | 23.48 | ~9.6% |
| 2 | 62.23 | 38.66–67.42 | **31.1** | ~10% |
| 3 | 92.22 | 91.86–92.45 | **30.7** | ~11.1% |
| 4 | 102.55 | 102.19–102.87 | 25.6 | ~12.1% |
| 6 | 103.30 | 103.07–103.54 | 17.2 | ~11.9% |
| **8** | **104.69** | 103.00–107.83 | 13.1 | ~11.8% |

The 8-stream level in detail, since that is the claim:

| Measure | Value |
|---|---|
| Mean over 24 segments (2.01 h) | **104.69 FPS** |
| First 12 segments → last 12 | 105.23 → 104.16, **−1.0%** |
| Lowest per stream, worst segment | **12.87 FPS** — 28.7% above the 10 FPS target |
| Host CPU | 11.6–12.0% (two excursions to 17.0 and 20.0) |
| Wall time per segment | 301.4–303.0 s — even, so the load really was 8-way |

**Throughput fell 1.0% across two hours, with no monotonic decline** — segment 22 of 24 is the
highest reading in the block. The two high readings coincide with host CPU excursions, i.e.
other activity on a shared machine, not card behaviour. Thermal throttling looks like a
downward ramp; there is none here.

★ **This is the argument for the accelerator, and it is not the single-stream ratio.**
Per-stream speed *rises* on the UGen300 from 1 to 2 streams (23.5 → 31.1, +32%) and holds
through 3 — the card was waiting idle — while on CPU it *falls* from the first extra stream,
because CPU is compute-bound and the work is being sliced thinner. A single-stream comparison
understates the accelerator several-fold, because one pipeline cannot keep the card busy. The
bed-count ratio is **4×** (8 vs 2). An accelerator's value appears under parallel load — and a
dialysis unit is nothing but parallel beds.

> **An earlier version of this table was wrong and is worth recording.** A 60-second sweep per
> level read 27.48 / 61.81 / 99.60 / 109.68 / 110.51 / 110.22 FPS — higher than the sustained
> figures at five of the six levels, because 60 seconds measures a cold card. We quoted 110.2
> FPS as steady state before the sustained run existed. It is 104.69.

The card also leaves the host alone: 11–12% at 8 beds, against 100% at 2 beds on CPU. The host
still has to run the bedside screens, the nurse-station link and the records.

> **A measurement we got wrong first.** Our first 2-hour run did not loop the clips. Short
> clips ended, load decayed from 8 streams to 1, total throughput read **120.8 FPS**, and the
> last stream ran alone at 19.69 FPS while the others sat at 13–15. With looping on, every
> segment takes ~302 s and per-stream FPS is even — the signature of true parallel load.
> `inference.loop_source` exists for this and is a benchmark-only setting.

### Frame rate is not a "more is better" setting

| Frame rate (FPS) | Result on demo.mp4 | vs native 30 FPS |
|---|---|---|
| 30 · 14 · 13 · 12 · 10 · 6 · 5 | slow 1 + fast 2 | reproduces |
| **18.42 · 15 · 13.78** | slow 1 + **fast 3** | one extra alarm |
| 3 | slow 1 + fast 0 | fast channel lost |
| 1 | 0 | everything lost |

**Not monotonic.** 14 FPS is clean and 13.78 FPS is not — a 1.6% difference flips the result.
So there is no rule like "≥ 5 FPS is fine": every rate we use has to be tested on its own.

This is why input is throttled rather than best-effort. Without a throttle the effective rate
drifts with load, and **8 unthrottled streams land at 13.78 FPS each — exactly a rate that adds
an alarm.** With `inference.target_fps: 10`, every bed runs at a tested rate no matter how many
beds share the card.

`base.py` audits this at runtime and warns if the delivered rate drifts more than 5% from the
target. The audit also answers a second, sharper question — see below.

> ⚠️ **A hazard we have measured for, not yet measured.** `stream()` derives each frame's
> timestamp as `idx / fps` — a *synthetic* clock. For a file that is correct and deliberate
> (reproducible, independent of machine speed). For a **live camera** it assumes every frame
> the camera produced was read. If the host falls behind and the driver drops frames, `idx`
> advances more slowly than real time, so the synthetic timestamps fall behind the wall clock —
> and the temporal layer's 1 s entry, 5 s confirmation and 60 s / 15 min windows are all
> measured on that clock. Drop half the camera's frames and a "5 second confirmation" becomes
> ten real seconds, silently. Every number on this page came from files, which cannot exhibit
> this. The audit in `base.py` now compares the two clocks on live sources and warns when they
> diverge by more than 10%; we deliberately report rather than change the time base, because
> changing it would invalidate every measurement here. Measuring it with real cameras is
> outstanding work.

### Thermal and sustained runs

| Configuration | Temperature | Throughput |
|---|---|---|
| Bare card, slot M2_2 | **115.42°C** | 55.87 FPS sustained |
| Slot M2_1 + board heatsink, cold | 55.45°C | — |
| Same, 300 s sustained, single-stream inference | 85.35°C | 149.22 FPS |
| Same, **4 h** sustained, single-stream inference | — | 142.97 FPS (−4.2%, ~2.06 M frames) |
| **8 streams end-to-end, 2 h sustained** | — | **104.69 FPS** (−1.0% over 2.01 h) |
| **All six load levels, back to back** | — | **12.1 h continuous**, 144 segments, no restart |

**Cooling is not optional**: 115°C bare in slot M2_2, 85°C in M2_1 under the board heatsink
while running 2.7× the throughput.

Not measured: wall power of the whole box; multi-stream runs longer than 2 hours.

### Making the card serve 8 beds

Four measured fixes, in the order we hit them:

1. **One VDevice per pipeline → stream 2 failed** with `HAILO_OUT_OF_PHYSICAL_DEVICES(74)`,
   "requested: 1, found: 0", in both thread and process mode — so it was neither the GIL nor
   IPC. **A shared VDevice** (`share_device: true`, `HailoSchedulingAlgorithm.ROUND_ROBIN`)
   fixed two streams.
2. **Stream 3 then hung** on `Waiting for async job to finish has failed with timeout
   (10000ms)`: the same HEF had become three network groups, and the scheduler was swapping
   device contexts. **Sharing one configured model** (`share_model: true` — the HEF is
   configured exactly once) gave us 8.
3. **Teardown left the card unusable.** Every segment ended with `Lost communication with the
   server. This may happen if VDevice is released while the CIM is in use.` Harmless to the
   numbers, but an unclean teardown can stop the *next* process from opening the card — and
   "the demo finished, we restarted, and the card would not open" is the worst way to lose a
   live presentation. Cause: a local variable still held the configured infer model. Fix: drop
   the references explicitly and `gc.collect()` before releasing the VDevice. Re-run: zero
   HailoRT messages.
4. **Input throttling**, for the frame-rate reason above.

**This is one process with 8 threads, not 8 processes.** Each thread owns only its own
bindings and input/output buffers. Cross-process sharing would need `device_group_id` plus the
HailoRT multi-process service; we do not use it. The `server` and `CIM` in HailoRT's teardown
message are its internal vocabulary, not evidence of multiple processes.

### A feature that was blind

`arm_displacement` returned `hypot(wrist − shoulder)` — a scalar. Subtracting the shoulder
correctly rejects whole-body slide down the bed, but taking the magnitude throws away
direction, which makes the feature **structurally blind to rotation about the shoulder**.
clip1's motion was 65% tangential, so the length-based feature measured a deviation of exactly
0.00000 and raised 0 alarms on the one clip filmed to test the core claim.

The feature is now composed from its two components (`arm_dx`, `arm_dy`) and the deviation is
taken in 2-D. `selftest.py` section 15 pins all four cases: a 60° rotation about the shoulder
reads exactly 0.00000 under the old length mode and 0.1250 under the vector mode; pure radial
movement is caught identically by both (0.1200), so the change lost nothing; and a whole-body
slide of 0.25 is still ignored by both, so the benefit of measuring relative to the shoulder
survived.

---

## Stage I results (laptop CPU)

Kept for continuity; superseded where Stage II measured the same thing.

Session A of the Stage I footage: **300.6 s, 9,019 frames, 720×1280 at 30 fps**, simulated
scene, team member acting as the patient. Control **29** alarms, DialySight **3**. The control
fired **26 times for a single rolling-over movement**, 14 of them within 8.4 seconds;
DialySight reported that movement once. A second, quiet 192-second session produced **0 alarms
from either configuration**.

### Detection latency

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| Decode | 0.23 | 0.28 | 0.44 |
| Pose inference | 49.73 | 58.37 | 76.26 |
| **Temporal layer** | **0.04** | 0.07 | 0.12 |
| Total | 50.00 | 58.76 | 77.40 |

Milliseconds, MacBook Air 13-inch (M3) 8 GB, **`device: cpu`** — the Neural Engine and GPU are
not used. 19.1 FPS single stream; 30.3% of the whole machine's CPU for one bed. Fast-channel
detection latency: **0.80 s measured**, against a 0.8 s design budget.

### How the control group is defined

`config/baseline.yaml` deliberately models the naive approach — one threshold, no hysteresis,
no confirmation window, no cooldown, and **no smoothing**. Being unsmoothed is what makes it
fire repeatedly on one movement, and it is also why **its count varies by ±1 between
machines**: without a median filter, a difference in the third decimal place of a keypoint
flips a threshold crossing. The DialySight side is unaffected — 3 alarms on every machine we
have run it on, which is the invariance table at the top of this page.

`scripts/stage1_results.py` records an environment fingerprint alongside the numbers for this
reason.

### Numbers we corrected since Stage I

| Stage I said | Measured | Why it changed |
|---|---|---|
| 16 beds per card (161 ÷ 10) | **8 beds** (run) · 10.5 upper bound | 161 FPS was the datasheet; end-to-end over 8 streams for 2 h is 103.3 FPS |
| ~3 beds on CPU (100% ÷ 30.3%) | **2 beds** | Utilisation estimate replaced by a direct run on the same host |
| 161 FPS | **104.69 FPS** (8 streams, 2 h) · 142.97 FPS (1 stream, 4 h) | Datasheet → measured |
| AP 56.8 | **AP 56.3** | Checked against the Model Zoo configuration for Hailo-10H |
| 2.5 W typical | **8.58 W** label rating | 3.3 V × 2.6 A on the card label; wall power not measured |
| 29 → 3 (−89.7%) | **19 → 3** at 10 FPS · 29 → 3 at 30 FPS | Stage II ships a 10 FPS input throttle; both rates are on this page |
| 55 self-tests | **142** | New test groups for Stage II |
| Temporal layer 0.26 ms | **0.04 ms** per frame (0.08%) | Corrected during Stage I; listed for completeness |
| "No clean gradual event in our footage" | **clip1 has one** — slow channel, 1 alarm, peak 0.1643 | Filmed 30 Nov |
| "The reduction has not been separated from pre-processing" | **Separated** — smoothing −23, waiting −11 | Ablation, 1 Dec |
| "Patient identification validated on synthetic data only" | **Validated on real footage** (306/306), with a camera-dependence caveat | 2 Dec |

---

## What we claim, and what we do not

**We claim**

1. Single-frame analysis cannot observe gradual risk — an architectural argument, not a clinical one
2. The temporal layer reduces false positives — measured against interference footage, with the
   contribution of each mechanism separated
3. The event output is invariant to a backend swap and to a 3× change in frame rate, while the
   control's is not — measured over four perturbations
4. One UGen300 sustains 8 beds at 10 FPS for 2 hours with 29% headroom; the same host on CPU
   manages 2
5. Raw video never reaches the hospital network — enforced in `sink.validate_payload()`

**We do not claim**

1. **No clinical efficacy claim.** Staged footage, no real patients — we cannot produce evidence
   that this reduces dislodgement incidence
2. **No replacement of nursing judgement**
3. **Not a medical device.** This is prototype validation, not a certified product
4. **No replacement of leak-detection systems.** Redsense and AcuSense are better at the
   post-leak stage and already carry clearance. We operate at a different point in time
5. **Evidence is narrow.** Staged scenes, one actor, one camera position, 6 clips
6. **Detection margin is thin.** clip1 peaks 9.5% above the 0.15 threshold, clip4 22%. The
   threshold itself was tuned on the old length-based feature; the 6 clips give independent
   support (quiet-class maximum 0.0102 against event-class minimum 0.1655, a 16.2× gap) but it
   is **not a calibrated value**
7. **Identification is one condition short at this camera position.** The posture check fails
   when the bed runs vertically in the image, so the bed region carries identification alone —
   validated on one camera position and one second-person scene
8. **The cause classifier cannot tell an empty bed from an occluded patient.** `no_person` is
   93.5% of unreliable frames and the fix (temporal continuity) is **not implemented**
9. **Bed-exit and sit-up detection are not implemented.** `bed_occupancy` is staged for a later
   phase; only `arm_displacement` produces events today
10. **The bleeding discriminator is implemented but not validated.** It passes a synthetic test
    separating seepage from a red blanket by colour monotonicity; it is off by default
11. **Low light is measured on one clip, and the threshold is not calibrated.** clip6 (median
    luma 19.21) is a genuine low-light scene and detection held, but a single clip is not a
    characterisation. `dark_luma: 40.0` now has measurement support — it sits inside a 78.6-wide
    gap between the dark clip's p99 (19.60) and the lit clip's p01 (98.22), with 100% of dark
    frames below it and 0% of lit frames — but **the midpoint of an n=2 gap is not the model's
    failure boundary**, so this is support, not calibration. Finding the real boundary means
    darkening a lit clip step by step until keypoint validity collapses; we have not done that
12. **Throughput was measured from files, not live cameras.** 8 live capture streams cost host
    CPU differently, and the camera link itself is not chosen or measured. The benchmark decodes
    all 30 FPS and discards two thirds, so 103.3 FPS is conservative — but the host CPU figure
    is not
13. **Multi-stream sustained running is measured to 2 hours.** A dialysis session is 4 hours.
    The 4-hour run was single-stream pure inference
14. **Frame-rate sensitivity and the ablation were measured on demo.mp4 only** — the only clip
    with fast events. The 8-stream test used 6 source clips with 2 repeated
15. **Fault isolation across the 8 shared threads is untested.** One camera dropping or one
    thread raising mid-session could in principle affect the other 7; we have not tried it
16. On the Stage I footage, **2 of 4 labelled events were caught cleanly**, and the 30 s
    slow-channel cooldown flagged then has not been re-tuned
17. All hardware numbers are tied to one borrowed host, slot M2_1, under the board heatsink

---

## Data

**No real patient footage is used at any stage.** All validation uses simulated scenes recorded
in our lab with team members acting. Clinical collaborators contribute domain knowledge — event
definitions, risk criteria, threshold guidance — and no images or records.

This is deliberate: it avoids IRB scheduling risk, keeps the repository complete and shareable,
and keeps the licensing position clean.

`results/` holds the summary files behind every number on this page, so they can be checked
without the card or the footage — see [`results/README.md`](results/README.md).

---

## Licensing

This repository is licensed under **AGPL-3.0** — see [`LICENSE`](LICENSE). A full component
inventory is in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

AGPL-3.0 is required because pose estimation uses **Ultralytics YOLOv8** (`yolov8s-pose` /
`yolov8s_pose.hef`), and Ultralytics is AGPL-3.0. Compiling a YOLOv8 model to a HEF does
**not** change its licence, so the deployed card carries the same obligation as the laptop
prototype.

**Scope of the dependency.** The `ultralytics` *package* is one of three interchangeable
inference backends, imported lazily inside `make_backend()` (`src/inference/base.py`). The
`replay` and `hailo` backends do not import it. But the *model lineage* is what carries the
licence, and the HEF shares it.

**Open item, disclosed here rather than discovered later.** The competition terms grant the
organisers a perpetual, royalty-free, sublicensable commercial licence **for winning entries**.
AGPL-3.0 does not permit granting those rights. The submission-stage grant — reproduction and
public display for non-commercial promotion — *is* fully supported by AGPL-3.0, so there is no
conflict at this stage.

An all-permissive path exists: **`centerpose_regnetx_800mf`** from the Hailo Model Zoo (MIT,
AP 43.3 against 56.3), which presents the same keypoint interface. Switching models re-runs
**every measurement on this page**, because a different model produces a different keypoint
distribution and every temporal threshold would need re-calibrating. Days before the final,
that trade is not worth making blind — so we disclose the licence rather than switch, and the
migration path and its accuracy cost are on the record here.

---

## References

- Hailo Model Zoo — https://github.com/hailo-ai/hailo_model_zoo (use the `master` branch for Hailo-10H)
- Hailo-10H pose estimation — [`HAILO10H_pose_estimation.rst`](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_pose_estimation.rst)
- HailoRT — https://github.com/hailo-ai/hailort
- `hailo-apps` — https://github.com/hailo-ai/hailo-apps
- ASUS UGen series — https://www.asus.com/motherboards-components/ai-accelerator/ugen/
- AcuSense concentric-ring blood-leakage sensor with IoMT multi-bed monitoring — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8914681/
- Venous pressure simulation for VND detection (incl. Redsense FDA clearance) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10278846/
- VND monitoring patent (source for the blanket-occlusion and roll-over descriptions) — https://patents.google.com/patent/US8348850

Code comments are written in Traditional Chinese for the team; this README is in English for review.
