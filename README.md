# Human State Change Platform (Prototype)

## What this is
This repository demonstrates a **context-adaptive platform** that detects **state changes**
from visual signals **without diagnosing emotions or judging individuals**.

The same core “change detection engine” can be used in different contexts by switching
the **context adapter** (meaning + UI), for example:

- **Self-care mode**: helps a person notice when their state differs from their usual baseline
- **Security mode**: highlights unusual situation patterns to prompt human review (not automated judgment)

> Key idea: **detect change, not identity; support decisions, not replace them.**

---

## Motivation
Many systems try to classify emotions or label people. In real-world settings, this can be:
- unreliable (high individual/cultural variance),
- ethically risky (misinterpretation, stigma, bias),
- psychologically burdensome (being “judged” by a system).

This project takes a different approach:
**we avoid emotion labels and focus on baseline-relative change signals**.

---

## Core Design
### 1) Shared Engine (common across modes)
The platform computes:
- a **personal baseline** (initial calibration period)
- a **deviation score** from that baseline (smoothed over time)
- a **change level** (low / medium / high)

No emotion name, no “suspicious person” label, no diagnosis.

### 2) Context Adapters (mode-specific meaning)
The same change level is interpreted differently depending on the mode:

- **Self-care mode**
  - output: 🟢🟡🔴 state indicator for the user
  - goal: early awareness and gentle self-care decisions

- **Security mode**
  - output: “unusual state detected” cue for **human review**
  - goal: highlight *situational change patterns* (not identifying people)

---

## What this is NOT
- Not an emotion classifier
- Not a medical or clinical diagnostic tool
- Not an automated “suspicious person” detector
- Not a surveillance product for evaluating individuals

---

## Privacy & Ethics
- Designed for **local processing** (no external transmission by default)
- Avoids sensitive labeling and identity-based decisions
- Human-in-the-loop for any security-related interpretation
- Minimizes stored data; optional logging should store **numeric signals only**

---

## Repository Structure (current)
- `app.py`  
  Self-care MVP UI (prototype) using webcam input and baseline-relative change detection.
- `win_realtime_mediapipe_log.py` / other scripts  
  Earlier experiment and data-collection utilities.
- `wsl_plot_labeled.py` and analysis scripts  
  Visualization and threshold exploration (research/development tooling).

> Note: The platform concept is reflected in the README today.
> Implementation will be expanded from **Self-care** to **Security mode**
> in the next development step.

---

## How to Run (Prototype)
```bash
python app.py
