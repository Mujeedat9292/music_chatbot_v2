# 🎸 Music Instruments Expert Chatbot

A smart AI chatbot built for the AI module coursework, covering all three tasks
plus extra functionalities.

## Project Structure

```
music_chatbot/
├── music_chatbot.py       ← MAIN chatbot (run this)
├── train_cnn.py           ← CNN trainer (run once separately)
├── music_brain.aiml       ← AIML conversation patterns (Task A)
├── music_qa.csv           ← Q&A pairs for similarity matching (Task A)
├── music_kb.txt           ← First-Order Logic knowledge base (Task B)
├── requirements.txt       ← Python dependencies
├── model_output/          ← Created by train_cnn.py
│   ├── music_cnn_model.h5
│   ├── model_metadata.json
│   ├── training_history.png
│   ├── confusion_matrix.png
│   └── evaluation_report.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

NLTK data is downloaded automatically on first run.

## Step 1 — Train the CNN (Task C)

Place the `music_instruments/` dataset folder (from archive.zip) next to the
project, then run:

```bash
python train_cnn.py --data_dir ./music_instruments --output_dir ./model_output
```

This will:
- Load all 10 instrument classes (accordion, banjo, drum, flute, guitar,
  harmonica, saxophone, sitar, tabla, violin)
- Train a MobileNetV2-based CNN with two-phase training (head → fine-tune)
- Save the model as `model_output/music_cnn_model.h5`
- Save training plots and a classification report

## Step 2 — Run the Chatbot

```bash
python music_chatbot.py
```

---

## Feature Summary

### Task A — Conversational Capabilities
- **AIML patterns**: 40+ conversation patterns covering all 10 instruments,
  instrument families, general music questions
- **TF-IDF + Cosine Similarity**: Falls back to 25 Q&A pairs when AIML
  doesn't match, using lemmatisation + TF-IDF vectorisation

### Task A+ Extra — Sentiment Analysis
- NLTK VADER sentiment analyser runs on every user message
- Chatbot prefixes responses with empathetic phrasing for negative sentiment
  and enthusiasm acknowledgement for positive messages

### Task B — FOL Reasoning
- Knowledge base with 35 FOL facts and 10 rules about instruments
- Consistency checked on startup using NLTK's ResolutionProver
- User commands:
  - `I know that guitar is string` → adds fact (checks for contradictions)
  - `Check that violin is bowed`  → resolves to Correct / Incorrect / Unknown

### Task B+ Extra — Extended Logic Queries
- `What do you know about guitar` → lists all KB facts for that subject
- Supports `has` predicate in addition to `is`
- Richer predicate mapping covering family, origin, physical properties

### Task C — CNN Image Classification
- MobileNetV2 transfer learning with data augmentation
- Two-phase training: head training then fine-tuning
- Triggered by: `classify image` or `what is in this image`
- Opens Tkinter file dialog to select an image

### Task C+ Extra — Multi-label Confidence Display
- Shows top-3 predictions with visual confidence bars
- Distinguishes high confidence (≥60%), uncertain (≥35%), and very uncertain

---

## Example Conversations

```
You: Tell me about sitar
MusicBot: The sitar is a plucked string instrument from the Indian subcontinent...

You: I know that accordion is wind
MusicBot: OK, I will remember that accordion is wind.

You: Check that violin is string
MusicBot: ✅ Correct — violin is string.

You: Check that drum is wind
MusicBot: ❌ Incorrect — drum is not wind according to my knowledge.

You: What do you know about guitar
MusicBot: Facts I know about 'guitar':
  IsString(guitar)
  IsWestern(guitar)
  HasFrets(guitar)
  IsPlucked(guitar)

You: I really love playing music!
MusicBot: I can sense your enthusiasm! The guitar is widely considered...

You: classify image
MusicBot: [Opens file dialog]
          🎵 Instrument Classification Results:
          #1 Guitar       ████████████████████ 87.3%
          #2 Banjo        ████░░░░░░░░░░░░░░░░  8.1%
          #3 Sitar        ░░░░░░░░░░░░░░░░░░░░  2.4%
          ✅ Most likely: Guitar (87.3% confidence)
```
