# Recording guide: building the RoadWarden video dataset

**Goal:** about **44 fixed-camera clips (2–5 min each, 10+ min for parking)** of Indian traffic, plus **known-speed test
drives**, recorded so the footage can train models, measure accuracy honestly, and (anonymised) be released as an open dataset.

**Before you go:** charge phone + power bank · clear 15–20 GB · tripod or phone clamp · print or open the
[field log](templates/clip_log.csv) · carry college ID and a one-line note about the project.

---

## 1. Where to stand

| Do | Don't |
|---|---|
| A **footbridge, balcony, or first/second-floor window** looking along the road, **4–8 m up** | Stand in or beside live traffic, or block a footbridge walkway |
| Look **down the road at 20–45°**, so vehicles are seen from the front or back | Film **straight down** (Day 1 showed COCO models miss most vehicles from directly above) |
| Get the **owner's permission** for any private balcony, rooftop, or campus | Use a drone (needs permits) or film from inside a moving vehicle |
| Keep the **whole junction** in frame: stop line, signal head, the lanes | Pan, zoom, or move the phone during a clip: **one clip = one fixed position** |

**What must be visible, by clip type**

- **Signalised junction:** the **stop line** across all lanes **and the signal head** (or at least its glow). If the light isn't
  in frame, note the signal changes in the field log with times: the scene config supports a signal *schedule*.
- **Two-wheeler roads:** riders large enough that you can count heads and see helmets when you pause the video.
- **Plates:** on the nearest vehicles, pause and zoom. If you can read the plate yourself, the model has a chance.
- **Speed clips:** a straight stretch with **lane markings** you can measure (see §4).

## 2. Camera settings (phone)

| Setting | Value | Why |
|---|---|---|
| Resolution / frame rate | **1080p at 30 fps** (use **60 fps** for speed clips if your phone has it) | Enough detail for plates; higher fps = finer speed timing |
| Lens | **Main 1× lens.** Not ultra-wide | Ultra-wide distortion bends straight lines and breaks speed calibration |
| Focus & exposure | **Lock** (long-press AE/AF lock on iPhone; Pro/Manual mode on Android) | Stops brightness "pumping" when a white bus passes; keeps the signal colour stable |
| Stabilisation | **Off** when on a tripod | Electronic stabilisation crops and warps frames, which moves the road under the calibration |
| Orientation | **Landscape** | Matches how traffic cameras see the road |
| Audio | Record it if you must, but it is **stripped before use** (§6) | Conversations are personal data and useless to the model |
| iPhone format | **Settings → Camera → Formats → Most Compatible** (H.264) | HEVC files won't play in most browsers on Windows/Linux, so the labelling tool can't open them |
| Phone | **Do Not Disturb / airplane mode**, screen brightness low | A call can stop a recording; saves battery and heat |

Storage: plan on **roughly 100–200 MB per minute** at 1080p30. Wipe the lens before every session.

## 3. Shot list (what to record)

| Category | Clips | Length | Trains / tests |
|---|---|---|---|
| Signalised junction, stop line + signal visible | **12** | 3–5 min (≥ 2 full signal cycles) | Red-light jump, stop line |
| Two-wheeler-heavy road | **10** | 2–4 min | Helmet, triple riding, plates |
| One-way street or divided road | **6** | 3–5 min | Wrong-way |
| Straight marked road (+ known-speed drives, §4) | **6** | 2–4 min | Overspeed, speed accuracy |
| No-parking stretch (bus stop, junction corner, "No Parking" sign) | **4** | **10–15 min** | Illegal parking |
| **Negative controls:** ordinary traffic, no violation expected | **6** | 5 min | False alarms per hour |

**Spread across conditions:** at least **30% evening or night**, some **rain** if you get the chance, and a mix of quiet and
crowded traffic. Several sites matter more than many clips from one spot: aim for **6+ different locations**.

**Naming:** `site_YYYYMMDD_HHMM_condition_nn.mp4`, e.g. `jn01_20261230_1815_dusk_01.mp4`. Fill one row of the
[field log](templates/clip_log.csv) per clip, **while you are still on site**, and jot the time of anything notable
("2:13 bike, 3 riders, no helmets"). These notes make labelling much faster.

## 4. Known-speed test (for real speed accuracy)

The simulator says the speed error is about 1.5 km/h. This test is how we find out whether that holds on a real road.

1. **Pick a safe road you're allowed to use:** a campus or society internal road, empty, straight, with a footbridge,
   building or terrace above it. Never on a public road in traffic.
2. **Mark 4 calibration points** on the road surface or kerb with chalk or tape: a rectangle about one lane wide
   and 15–30 m long. **Measure with a tape measure** (don't rely on standard lane-marking sizes). Write the
   distances in the field log, and photograph the marks from the camera position.
3. **Record from above**, phone fixed, 60 fps if available.
4. **A friend drives through at steady, legal speeds:** 20, 30, 40 km/h (and the road's limit, if higher and safe),
   **3 passes each**, holding the speed for ~10 s before the marked zone. Read the speed off a **GPS speedometer app**,
   not the car's speedometer, which usually over-reads. Note each pass's time and GPS speed in the log.

This gives `speed_reference` labels (§5) to compare RoadWarden's km/h against. We never need anyone to speed:
accuracy at legal speeds is what we're measuring.

## 5. Labelling

**Use the labelling tool:** run `roadwarden label` (or open `roadwarden/tools/label_tool.html` in Chrome, Edge or Firefox).
It works offline and plays the clip from your disk; nothing is uploaded.

1. **Open video** (or drag it in). Paste the clip's field-log notes into *Field notes*: each `m:ss` becomes a bookmark.
2. Press **1–7** to pick the event type, pause at the moment it happens (`←`/`→` step one frame), and **click the vehicle**.
3. Add a plate or GPS speed in *Selected event* if needed, tick *Every violation in this clip is labelled* when done.
4. **Save labels** (`Ctrl+S`) and put the `.yaml` next to the video. Work in progress is kept in the browser if you close the tab.

Each clip gets a YAML file next to it with the same name, e.g. `jn01_20261230_1815_dusk_01.yaml`. See the
[annotated example](templates/annotation_example.yaml). Check your labels with:

```bash
roadwarden check-labels data/clips/
```

Then measure accuracy. The report lands in `runs/benchmark/report.md`:

```bash
roadwarden benchmark data/clips/
```

Every label needs its `scene` file (the site's calibration). Five or more clips are needed for confidence intervals.
Change settings only while looking at some of the clips, and keep the others for the final score.

Key rules:
- `complete: true` means **every** violation in the clip is labelled. Only complete clips count towards precision
  (otherwise an unlabelled real violation would be scored as a false alarm).
- `t` is when it happens: the moment of crossing for red-light, when it starts for the others.
- `where` is a rough point on the vehicle at time `t`, as fractions of the frame (0–1). It tells the evaluator *which*
  vehicle you meant.
- Add `plate` **only** if you can read it with certainty from the video. A guessed label poisons the OCR benchmark.

## 6. Privacy, safety and the law

- **Safety first:** never step into the road, never distract drivers, leave if security or police ask you to. Explain
  the project calmly and comply.
- **Strip audio** before anything else: `ffmpeg -i in.mp4 -an -c:v copy out.mp4`.
- **Keep raw footage private.** Faces and number plates are personal data. Raw clips stay on your drive; only
  **blurred** versions (faces and plates, done by RoadWarden's privacy module on Day 9) are ever published.
- **Don't publish or report individuals.** This dataset is for research; it is not for posting anyone's violation online.
- **The law is not settled:** India's **Digital Personal Data Protection Act, 2023** excludes some *publicly available*
  personal data, but commentators note the exemption is narrow and its terms are undefined ([India Briefing](https://www.india-briefing.com/news/india-dpdp-act-publicly-available-personal-data-46899.html/),
  [Law.asia](https://law.asia/publicly-available-data-dpdpa/)). This guide is not legal advice: before releasing the dataset,
  **ask your college (faculty supervisor or ethics committee)**, and release only anonymised footage.

## 7. Public datasets to combine with your clips

Your own clips are the core benchmark. These add training volume for the two models we train on Days 6–7.
**Check each licence yourself before use, and record it in `DATA_SOURCES.md`.**

| Dataset | What | Access / licence |
|---|---|---|
| [AI City Challenge, Track 5 (2023, 2024)](https://arxiv.org/abs/2404.09432) | Helmet-rule violations, **traffic cameras in India**; 100 train videos; classes for motorbike, driver and passengers with/without helmet | Request via the [dataset form](https://docs.google.com/forms/d/e/1FAIpQLSdOVC33d-R23PCuBdSsmo08e-98HiDLykhIIAzryjzjYoilVQ/viewform); **research only, no commercial use**. Best match for us |
| [EdgeVision (Mendeley Data)](https://data.mendeley.com/datasets/j82bnw7gsr) | 2,392 images: BikeWithRider / Helmet / NoHelmet, in VOC, YOLO and COCO formats | Licence not stated in search results: check the page |
| Roboflow Universe helmet sets, e.g. [helmet and no-helmet rider](https://universe.roboflow.com/avisentv6/helmet-and-no-helmet-rider-detection-ahshg) | Helmet / no-helmet boxes, YOLO export | Several list **CC BY 4.0** or MIT: check each |
| [Indian Licence Plate Dataset in the wild](https://arxiv.org/abs/2111.06054) | 16,192 images, 21,683 plates with 4-point plate and per-character labels | Code and data on GitHub (`sanchit2843/Indian_LPR`): check licence |
| [Indian license plate detection (Roboflow)](https://universe.roboflow.com/samarth-verma/indian-license-plate-detection-dph6l) | Plate boxes incl. bike and taxi plates | CC BY 4.0 |
| [India Driving Dataset (IIIT Hyderabad)](https://cvit.iiit.ac.in/ncvpripg19/idd-challenge/index.html) | Dash-cam scenes with Indian vehicle classes (autos, etc.) | Registration required; licence terms not confirmed |

Note: research-only datasets (AI City) can train models for this portfolio project, but models trained on them can't
be used commercially, and the data itself can't be redistributed in our dataset release.

## 8. After each session (10 minutes)

1. Copy clips off the phone into `data/clips/` (git-ignored) and back them up.
2. Strip audio (§6).
3. Finish the field log rows.
4. Run `roadwarden calibrate --source <clip> --scene <scene.yaml>` for each new site and check the overlay.
