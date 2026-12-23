# SELFWATCH

**Follow each person across several cameras with one stable ID, live, on a laptop GPU.**

SELFWATCH is a research system for multi-camera person tracking in shops. It detects
people, keeps a steady track inside each camera, recognises the same person in other
cameras, and is growing toward knowing who holds which item and whether it was paid
for. Everything runs locally and is operated from a browser page.

![The SELFWATCH monitor page showing two camera views, tracked people and per-frame timing](docs/images/portal-monitor.png)

<sub>Footage in the screenshot: RetailAction dataset by Standard Cognition, used under the Standard.ai Dataset License. Faces are blurred in the source.</sub>

> **Research prototype.** Person tracking is measured on public benchmarks. Item
> custody and payment checking are working code tested on simulations, not on a real
> shop. Nothing here is validated for accusing anyone of theft.

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Measured results](#measured-results)
- [Project status](#project-status)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Limits](#limits)
- [Data and credits](#data-and-credits)

## What it does

| | |
|---|---|
| **Live tracking** | Up to three cameras or video files at once, about 40 frames per second in total on an RTX 4060 laptop. |
| **One ID per person** | The same person keeps the same number across overlapping cameras, and across separate cameras when walking routes are configured. |
| **Continuous recording** | Runs until stopped and keeps only the last 5, 10 or 30 minutes, so the disk does not fill. Old sessions can be cleared from the page. |
| **Body and hands** | Optional 133-point body, hand and face points, scheduled so they do not slow tracking. |
| **Items in hand** | Records who took an everyday object (bottle, bag, phone). When it is unclear who took it, every possible person is kept instead of guessing. |
| **Payment check** | Matches items to till transactions, including late, cancelled, group and partial payments. Tested on simulation only. |
| **Review** | Every session can be replayed frame by frame with its IDs and evidence. |

## Quick start

Needs Windows, Python 3.11 and an NVIDIA GPU with current drivers. A CPU-only run
works for the tests but is too slow for live video.

```powershell
git clone https://github.com/Cxen77/SELFWATCH.git
cd SELFWATCH
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v2-lock.txt
```

Model files are not stored in this repository. Place them under `weights/` as listed
in [docs/V2_IMPLEMENTATION.md](docs/V2_IMPLEMENTATION.md) (detector, OSNet
appearance model and, for body points, the RTMW model).

Start the monitor page:

```powershell
.\scripts\start-studio.ps1
```

It opens http://127.0.0.1:8766/. Choose **Demo**, **Cameras** or **Videos** on the
left, then press the blue button. [docs/PORTAL_CONTROLS.md](docs/PORTAL_CONTROLS.md)
explains every control.

Run the checks:

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
.\.venv\Scripts\python.exe -m pytest tests_v2 -q
```

## How it works

```mermaid
flowchart LR
    A[Cameras or videos] --> B[Person detector<br>YOLO26n-seg]
    B --> C[Per-camera tracker<br>motion, two stages]
    C --> D[Appearance model<br>OSNet, scheduled]
    D --> E[Shared identity<br>one ID across cameras]
    B --> F[Body and hand points<br>RTMW, optional]
    E --> G[Visit engine]
    F --> G
    G --> H[Custody ledger<br>who holds what]
    H --> I[Till matching<br>paid, review, unknown]
    E --> J[Monitor page and saved review]
    H --> J
```

- **Tracker.** Each camera follows people by motion first. Appearance is only used to
  decide hard cases, which keeps it fast.
- **Shared identity.** One component owns every global ID. It links tracks across
  cameras by appearance, and can be limited to real walking routes and travel times
  through `config/camera_routes.json`.
- **Custody ledger.** Takes, put-backs, till scans and exits are stored as evidence
  per camera track. If an identity is corrected later, ownership is recomputed from
  the evidence rather than patched.
- **Till matching.** Items scanned together form one till visit, and a visit is
  explained by one transaction that follows it. An unpaid basket cannot borrow the
  next customer's payment.

## Measured results

All numbers come from the retained runs described in
[docs/PROJECT_LOG.md](docs/PROJECT_LOG.md). The entry is given so each can be checked.

| What | Result | Source |
|---|---|---|
| Tracking on MOT17-09 (held out), new tracker against the original engine | ID switches 122 → 39, IDF1 55.0% → 64.6% | E32 |
| Live speed, three 15 FPS cameras for 150 s | 28–42 FPS total, memory and disk flat | E35 |
| Appearance model on a schedule instead of every frame | At most 3.0 IDF1 points lost using 13–36% of the work | E35 |
| Separate-camera handoff, simulated | Normal: 99.6% found, 99.3% correct. Crowded: 87.8% found, 93.1% correct | E34 |
| Payment matching, 20 simulated days, 12,669 items | All 9,517 paid items marked paid; no unpaid or cancelled item marked paid | E36 |
| Walk-outs in the same simulation | 766 of 1,002 sent to review, 131 weak matches, 105 unknown during a till outage | E36 |
| Cost of custody tracking per frame | 0.1 ms | E36 |

Simulated results check the rules, not what cameras see in a real shop.

## Project status

| Stage | Topic | State |
|---|---|---|
| 0–3 | Replay, perception pilot, camera geometry | Done |
| 4 | Identity across cameras | In progress. Needs a labelled recording with separate cameras |
| 5 | Item and hand evidence | In progress. No product detector yet |
| 6 | Custody that can be corrected | In progress. Needs labelled evaluation |
| 7 | Exit and till integration | In progress. Simulation only |
| 8 | Detector fine-tuning | Pilot trained, not adopted |
| 9 | Movement forecast, depth | Baseline measured |
| 10–11 | Full evaluation, paper | Not started |

## Repository layout

| Path | Contents |
|---|---|
| `selfwatch_v2/` | The current system: tracker, identity, custody, till matching and the monitor page |
| `selfwatch_v2/studio_assets/` | The monitor page (`portal.html`, `portal.css`, `portal.js`) |
| `scripts/` | Start scripts, benchmarks, simulations and checks |
| `tests_v2/` | Unit tests for the current system |
| `docs/` | Project log, plans, studies and frozen protocols |
| `config/` | Optional site files such as camera routes |
| Other top-level folders | The original engine, kept for comparison |

`runs/`, `weights/` and `datasets/` are not stored in git.

## Documentation

- [Project log](docs/PROJECT_LOG.md): every experiment, with numbers, limits and commands to repeat it
- [Accuracy plan](docs/ACCURACY_PLAN.md): the research plan and the papers behind it
- [Portal controls](docs/PORTAL_CONTROLS.md): how to use the monitor page
- [Implementation notes](docs/V2_IMPLEMENTATION.md): models, files and command-line use
- [Identity study](docs/IDENTITY_STUDY.md) and [tracking stability](docs/TRACKING_STABILITY_AND_FPS.md)

## Limits

- No product detector. Items are everyday objects the general detector already knows,
  so a take in a real shop is mostly not seen yet.
- Identity across separate cameras has only been tested in simulation.
- The monitor page has no till or exit zones, so it shows "in hand" and "put back" only.
- Overhead and fisheye cameras reduce detection quality; the fine-tuned detector did
  not pass its checks and is not used.
- Built and measured on one Windows laptop. Other systems are untested.

## Data and credits

Public data used for development and measurement: MOT17, WILDTRACK and RetailAction
(Standard Cognition). Each keeps its own licence, and none of it is redistributed
here apart from the screenshot above. Models: Ultralytics YOLO, OSNet (torchreid),
RTMW (MMPose) and SOLIDER. No licence has been chosen for this repository yet.
