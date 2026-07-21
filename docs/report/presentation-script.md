# Presentation script — Gemma 4 E4B harness (~3-4 min)

Read the **bold**. Each section maps to one slide.
Every number is verified against the 2026-06-24 Kaggle benchmark run (`docs/report/README.md`).

---

### 01 · Meet the model
> "We built a **complete local agent system**. The brain is a **Gemma 4 E4B** — a 4-bit quantized model fine-tuned on **73,000 examples** specifically to operate our custom harness."

### 02 · It's local
> "Here's the key: **it runs locally.** Your data stays on your device. It’s an efficient, private solution with no external API dependency."

### 03 · The thinking loop  →  `03-how-it-works.png`
> "The core of our work is this architecture. We built a **custom harness** and trained the model to run an inline loop: it reasons, acts, and waits for the harness to return tool states. **It solves problems one logical action at a time.**"

### 03b · Four reasoning modes  →  `03b-reasoning-modes.png`
> "It uses four dynamic reasoning modes—Fast, Think, Auto, and Plan. The model adapts its effort to the complexity of the prompt to **avoid over-analyzing simple tasks.**"

### 04 · How we trained it  →  `04-how-trained.png`
> "We proved you don't need a massive compute cluster. We trained our 4-bit LoRA adapter across **2 free Kaggle GPUs** using **DDP**. This gave us a **1.81x speedup**, letting us run multiple **38-hour sessions** to iterate rapidly and arrive at our current **v4 model**."

### 05 · The data  →  `05-the-data.png`
> "To make it learn the harness contract quickly, we engineered the training data. We used **73,000 examples** and boosted the loss-weight on tool tags by **8x**, forcing the model to strictly learn our routing format."

### 06 · How it runs  →  *(5-10s Sped-up Video Demo)*
> "Here is the model in action." *(Video plays)*
> "It parses prompts, loads skills, calls tools, and **explains results using real data—no hallucinations.**"

### 10 · Where it routes right (Confusion Matrix)
> "Here is exactly how the model makes decisions. This confusion matrix shows our validation set. The strong diagonal is our 88.7% accuracy. Notice the near-zero errors between 'load a skill' and 'call a tool'—it learned to perfectly separate those actions."

### 11 · Does the training help?  
> "So does the fine-tuning work? Yes. Overall routing accuracy jumped from **49.6% to 88.7%.** Crucially, the base model over-fired tools **55 times**; our adapter cut that to **7**. It learned restraint."

### 12 · Does it generalize?  
> "Most importantly, our training generalizes. On totally unseen domains like cooking or taxes, it hit **91.7% task completion** and **95% grounding**. It doesn't just play chess; **it learned how to use tools universally.**"

---

## Q&A Backup (Ready to answer if asked)

**Data & Generalization:**
- **"Did it just overfit to the training data?"** No. The 91.7% completion rate was on completely unseen, out-of-domain tasks (cooking, music, wellness, tax). It learned the *harness mechanics* generally, not just chess memorization.
- **"91.7% vs 88.7% — did accuracy drop?"** No, these are **different tests.** 88.7% is routing accuracy on chess validation (n=142). 91.7% is end-to-end task completion on unseen domains (n=60).
- **"What does grounded mean?"** The final output matches the exact numbers returned by the tools; the model doesn't hallucinate metrics.

**Training & Weights:**
- **"Why boost the loss-weight 8x on tags?"** The base model defaults to free-form text. Boosting the loss specifically on `<skill>` and `<tool>` tags forced the model to prioritize learning our strict XML structure, ensuring the harness parser doesn't break.
- **"Did it converge? Where is the loss curve?"** It converged incredibly fast. The loss floored out within 4% of a single pass because 85% of each training example is just repeating the rigid harness contract. (See slide: `06-floors-out.png`)
- **"How did you prevent overfitting and select the best model?"** While our training loss dropped extremely low (near 0.001), we only monitored **validation loss (`val_loss`)** to save our best checkpoint. Training loss just proves it's memorizing the training data. If training loss goes down but validation loss goes up, the model is overfitting. By saving the exact step where `val_loss` was lowest, we captured the model right before it started overfitting, ensuring it remained highly generalized.
- **"Why only ~50% baseline accuracy?"** The base model isn't inherently bad, it just lacks *restraint*. It fired tools 55 times when it shouldn't have. Our adapter cut that to 7. The fine-tune taught it *when not to act*.
- **"What sequence length did you train on?"** We optimized it with a sequence length of 1664 to prevent any reasoning cut-offs while fitting neatly into the Kaggle T4 VRAM.
- **"How much VRAM does it actually use?"** Because it's a 4-bit quantized 4B model, the total memory footprint is extremely small, meaning it runs comfortably on local consumer hardware without external APIs.
- **"How did you get exactly 73,000 examples?"** "Where data from?" We didn't grab it from nowhere, it's ours. We hand-wrote the underlying components (6 questions, 6 styles, 3 scenarios, 3 modes, 10 closers). The combination of these parts yields `3,240` examples for a single skill card. We use 20 General Code skill cards, plus 5 specialized Chess skills. For the chess scenarios, we used real board positions generated by having Stockfish play itself and randomly stopping at variable depths to capture realistic midway games. (See slide: `backup-data-factory.png`)
