# Emotion Project – Self-care MVP

## Overview
This project is a **self-care support application prototype** designed for personal use.
It does **not** aim to estimate, classify, or diagnose emotions.

Instead, the system measures **changes from an individual’s own baseline state**
using webcam-based facial motion, and gently informs the user when their state
differs from usual.

The goal is to help users notice subtle changes in their condition
*before* they become overwhelming.

---

## Background
- People often notice stress or overload only after it becomes severe
- Some users find it difficult to verbalize or express their internal state
- Emotion classification systems can cause misunderstanding or psychological burden

To address these issues, this project intentionally avoids emotion prediction and
focuses only on **relative change**, not interpretation.

---

## Key Features
- No emotion classification or diagnosis
- Personalized baseline learned per user
- Simple three-level state display (🟢🟡🔴)
- Real-time processing using a webcam
- No video or image data is stored
- Runs locally on the user’s machine

---

## How It Works (Simplified)
1. Capture frames from the webcam
2. Detect the face region using OpenCV
3. Calculate motion magnitude between consecutive frames
4. Compare current motion with the user’s baseline state
5. Display the current state in three levels

---

## Intended Use
- Increase awareness of personal state changes
- Encourage early self-care actions (rest, pause, breathing, etc.)
- Reduce self-blame by externalizing “state” instead of “personality”

This application is designed to **support awareness**, not to provide instructions or judgments.

---

## Ethical Considerations
- No emotional or mental state diagnosis
- No automatic judgment or labeling
- Not intended for medical or clinical use
- Not designed for monitoring or evaluating others
- All processing is local; no data is transmitted externally

---

## How to Run
```bash
python app.py
