# SELFWATCH accuracy improvement plan

Prepared 23 December 2026 from three sources: the project's own experiment
ledger (`docs/PROJECT_LOG.md`, E01–E31), a reading pass over the saved paper
library (`Desktop/SELFWATCH_RESEARCH/papers`), and an online search for newer
papers and datasets.

**How far to trust the numbers.** Project numbers come from the experiment
ledger. Paper numbers were extracted from PDF text by reading passes and have
not been re-checked line by line; figure-only values and appendices were not
read. Items marked *(snippet)* were seen only in search results. CoWeave was
read from its abstract only. No dataset was downloaded, no registration was
made and no terms were accepted.

**Status, 24 December 2026.** The Phase 0 tracker is built and is the portal
default; results are E32 in `docs/PROJECT_LOG.md`. Two suggestions below were
tested and rejected: a 0.1 detector cutoff, and changing the YOLO26 head (the
installed Ultralytics already uses the NMS head by default). Deferred crossing
decisions and a controlled ReID-schedule test are still to do. The Phase 3 rules
for non-overlapping views and the Phase 4 interval, wiring and correction code are
built and checked in simulation or code tests only (E34); both still need real data.
E35 closed the remaining Phase 0 items: the ReID schedule costs at most about 3
IDF1 points, and crossing repair gave no gain on MOT17-02. SOLIDER-S is too slow
for the live default without TensorRT.

## 1. Where accuracy is lost today

| # | Problem | Project evidence |
|---|---|---|
| 1 | Detector misses people | i.c.sens overhead: 40.1% recall (YOLO26n-seg), 49.7% (YOLO26s). MOT17-09: 94.5% recall on clearly visible people, 22.5% on low-visibility ones (E23, E29). |
| 2 | Local tracker loses to plain ByteTrack | MOT17-09, same detections: ByteTrack 36 ID switches / 46.3 HOTA; best memory-tracker policy 96 / 42.9 (E22). |
| 3 | ReID is weak across views and under-used | SOLIDER-S beats OSNet on WILDTRACK pair coverage (68% vs 58%) but is not default. Scheduled ReID scored 40% IDF1 vs 55% with full ReID, in an uncontrolled comparison (E22, E30). |
| 4 | No valid non-overlap handoff benchmark | Handoff recovery 0/33. i.c.sens cross-view labels are inconsistent; sequence 0007 is no longer a clean test (E28–E30). |
| 5 | Custody is not wired and is a proximity rule | `pipeline.py` calls the visit engine without item tracks or floor positions; a pickup is a wrist within 65 px of an item box on one frame. |

IDF1 counts every missed detection as an identity miss (Ristani et al.,
1609.01775), so problem 1 caps every identity score downstream. WILDTRACK's
own paper reports the same effect: projected single-view detections reach only
0.43 recall against 0.74 for joint multi-view detection.

## 2. Plan

### Phase 0 — Tracker and detector-interface tests (no new data)

Run each as a single-variable comparison on the cached MOT17-02 (development)
and MOT17-09 (evaluation) detections.

| Change | Paper evidence |
|---|---|
| Add a ByteTrack/BoT-SORT-style tracker to `selfwatch_v2` as a selectable option; keep phantom/warm memory only for long-gap recovery | E22. BoxMOT's MOT17 ablation split: BoT-SORT 69.68 HOTA, StrongSORT 68.05, ByteTrack 67.68. TrackTrack (CVPR 2025) Tab. 4–6: joint low-score association plus track-aware births, 67.3 → 69.1 HOTA. |
| ~~Lower the detector cutoff to about 0.1 so weak boxes reach the tracker~~ **Tested, rejected:** lower IDF1 and HOTA on MOT17-02 (E32). Passing NMS-suppressed boxes separately is untested. | TrackTrack Tab. 7: suppressed boxes give 62.1 → 63.3 HOTA on DanceTrack. |
| Remove the hard Mahalanobis gate; let appearance only re-rank spatially valid pairs | ARC-SORT (2610.22306) Tab. 4: hard gate 76.5 HOTA at best vs 78.0 adaptive, on sports data. |
| Defer the ID decision at near-tie crossings, apply at most one swap after 4+ frames of evidence | ARC-SORT Tab. 5: about +1.0 HOTA on both test sets. |
| Controlled test: every-frame ReID vs scheduled ReID | E22 gap of about 15 IDF1 points needs a clean comparison. |
| Try the tracker shipped in Ultralytics 8.4.244 as an extra baseline | 2612.14102, abstract only, vendor-reported: 64% fewer ID switches than BoT-SORT at near-ByteTrack cost. |

Not worth more effort: gating gallery updates on "clean" crops. Deep OC-SORT's
own ablation gives its confidence-weighted EMA +0.06 HOTA on MOT17, matching
the failed E22 clean-gallery arm.

**Exit condition:** one frozen tracker policy beats ByteTrack-alone on MOT17-09
in both HOTA (46.3) and ID switches (36). **Result:** HOTA 49.8, switches 39, so
half met.

### Phase 1 — Detector recall

- Fine-tune YOLO26s on thousands of in-domain frames; the E29 attempt used 94.
- Data, in order of fit:
  - own camera frames, labeled with the existing review tool;
  - PRCV Labs multiview-retail-tracking (real overhead retail, CC-BY-NC-4.0);
  - Physical AI Smart Spaces 2D boxes (synthetic, retail scenes, CC-BY-4.0);
  - LOAF (42,942 images, CC BY-NC-SA 4.0) and WEPDTOF for true top-down views;
  - CrowdHuman for occlusion (non-commercial research only *(snippet)*).
- Use rotation augmentation and dense mosaic/mixup. LOAF Tab. 6: rotation
  augmentation 43.1 → 45.6 mAP. DEIM (2412.04234) Tab. 3: small-object AP
  29.0 → 33.2 on CrowdHuman.
- Train and test at 640 and 960; export the winner to TensorRT FP16 with the
  existing `scripts/trt_phase*` scripts.
- Expect a real but partial gain. WEPDTOF Tab. 3: fine-tuning on about 40,000
  fisheye frames moved recall from 0.51–0.65 to 0.68 in the wild.

**Exit condition:** at least 80% recall at 85% precision on an overhead
sequence not used for training or model selection.

### Phase 2 — A benchmark that can close Gate C

| Dataset | Why | Access |
|---|---|---|
| MTMMC (CVPR 2024) | Real, 16 cameras, overlapping and non-overlapping, 3,669 identities. Both closest prior-art papers report on it. | Signed licence agreement by email *(snippet; project page did not load)*. |
| CHIRLA | Real indoor, 7 cameras, 22 people, manually verified cross-camera identities, 30 fps. | CC-BY-4.0, gated on Hugging Face (login and accepting conditions). No calibration mentioned. |
| Physical AI Smart Spaces | Synthetic, 139 scenes incl. retail, calibration and homographies, official HOTA evaluator. | CC-BY-4.0 on Hugging Face. Not for biometric use on real people. |
| MMPTRACK | Real indoor incl. a retail room, calibrated. Every camera overlaps another, so overlap tests only. | Research only; signed terms by email. |
| Own recording | 2–3 fixed cameras, 10–20 min, 5+ people, shared sync event. One recording for development, one kept untouched. | — |

Requesting access and accepting terms are steps for the project owner.

### Phase 3 — Cross-camera identity

**Non-overlapping views (`transit_memory.py`).** ReWorld-Track (2609.36677)
Tab. 2 on MTMMC:

- an explicit "keep waiting" option: false matches 12.74% → 4.90%;
- next-camera, arrival-time and entry-region prior: 40.02 → 45.36 HOTA;
- a fixed transition-frequency and travel-time prior reaches 63.94 vs 65.19
  for the learned one on CityFlowV2, so a non-learned prior gets most of it.

Add to `TransitMemory`: a null/wait hypothesis, entry-region and arrival-time
priors on top of the existing route windows, acceptance only on threshold plus
margin over two consecutive updates, and a penalty for a route when the person
is not seen in an available camera.

**Overlapping views (`overlap_memory.py`, `ground_link.py`).**

- Local-ID-set consistency with a split rule (2509.09946, Tab. 1):
  HOTA 48.63 → 69.23 on AI City 2025 validation, synthetic data.
- Newborn recovery with a search radius that grows with time lost
  (2609.18363, Tab. 4).
- Asynchronous homography refinement from high-precision ReID pairs
  (2609.18582, Tab. I): alignment error 42 → 14 cm gave IDF1 0.717 → 0.892 on
  proprietary retail data.

**ReID.**

- Make SOLIDER-S the default after a TensorRT latency check.
- Evaluate PersonViT (Apache-2.0); MSMT17→Market mAP 80.1 vs 72.1 for SOLIDER
  *(snippet)*.
- Fine-tune in-domain once Phase 2 gives labeled identities. CLIP-FGDI
  (2501.16065) Tab. II: the best cross-domain method read still reaches only
  31.1 mAP with MSMT17 as an unseen target.
- Add occlusion augmentation (pasting other people over crops). KPR
  (2407.18112) Tab. 3: 73.8 → 79.8 Rank-1 on Occluded-Duke.
- Keep per-identity prototypes as a small circular buffer of confident crops
  (MICRO-TRACK, 2409.03879).

**Exit condition (Gate C):** frozen thresholds meet handoff coverage and
false-merge limits on a benchmark from Phase 2 that was not used for tuning.

### Phase 4 — Interaction and custody

- Replace the single-frame 65 px rule with proximity intervals: hand point
  extended along the forearm, distance normalised by bone length, held for
  about 0.3 s or more (Grab, 2001.01033).
- Run a small video classifier (take / put / touch / none) only on those
  intervals, pre-trained on RetailAction (21,000 two-view clips). Best
  baseline there is 41.7 mAP, and 97.2% of labels are "take".
- Commit a custody change only when two cues agree, for example the classifier
  and a visible shelf change. Grab reached about 94% recall only with shelf
  weight sensors and RFID; vision alone was its weakest sensor.
- Feed item tracks and floor positions into the visit engine from
  `pipeline.py`.
- Do not use pose-only shoplifting detectors for alerts. PoseLift, Shopformer
  and RetailS report 61–69 AUC-ROC and an equal error rate near 0.4 on real
  footage.
- Put-backs and oblique views need the project's own labeled footage.

### Phase 5 — Research claim

CoWeave (2611.38993, 28 November 2026) already claims memory with "revisable
identity ownership" and abstention, reporting global IDF1 72.9 → 80.5 over
causal GMT on MTMMC. ReWorld-Track and OmniGlimpse (2610.36785) cover waiting
beliefs and verified-only memory updates. The current hypothesis in
`PROJECT_LOG.md` overlaps with these.

Narrow the claim to what they do not state: how an identity revision
propagates into item custody and exit review, training-free operation, an
8 GB real-time budget, and non-overlapping overhead retail views. Read CoWeave
in full before Gate F.

## 3. Licences to keep in view

- Ultralytics and BoxMOT are AGPL-3.0; Roboflow `trackers` is Apache-2.0
  *(snippet)*.
- LOAF, PRCV retail, CrowdHuman, PANDA and MMPTRACK are non-commercial or
  research-only.
- CEPDOF's two pages state conflicting licences *(snippet)*.

## 4. Order of work

1. Phase 0 — can start now with cached data.
2. Phase 2 access requests and own recording — start in parallel; these have
   waiting time.
3. Phase 1 — as soon as overhead frames are available.
4. Phase 3 — after Phases 0–2, since handoff cannot be measured before then.
5. Phases 4 and 5 — after Gate C.
