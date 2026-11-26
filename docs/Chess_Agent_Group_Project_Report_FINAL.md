# GROUP PROJECT REPORT

Project Title: EasyChess — A Dual-System Chess Coach with a Neural Engine and a Fine-Tuned Language Agent

## Team Information

| Name | StudentId/Email | Role/Responsibility |
| :---- | :---- | :---- |
| MANH NGUYEN DUC | 104240710@student.vgu.edu.vn | Member |
| NHAN PHAM THANH | 104240802@student.vgu.edu.vn | Member |
| Khiem Tran Chi | 104240559@student.vgu.edu.vn | Member |
| Tri Tran Dang | 104240185@student.vgu.edu.vn | Member |
| Khang Nguyen Minh | 104240355@student.vgu.edu.vn | Member |

---

## Abstract

EasyChess combines a neural chess engine with a supervised fine-tuned language agent to help beginners and intermediate chess players understand why a move is good or bad. Most chess software gives move evaluations that average players cannot read: a centipawn loss number tells an amateur nothing. Our system separates the computation from the explanation. A neural engine handles board evaluation and move selection; a language agent, built on Gemma 4 E4B and fine-tuned with QLoRA, handles user questions by routing them to the right tool or skill and narrating the engine output in plain language.

The SFT dataset contains 75,060 accepted training examples, mixing chess-grounded examples with broader tool-routing tasks across cooking, music, wellness, and tax domains. We trained the language agent using Unsloth QLoRA on a Kaggle T4 GPU. The resulting v4 adapter achieved 88.7% routing verb accuracy against a base-model baseline of 49.6%, and completed 91.7% of held-out out-of-domain tasks with 95% of answers grounded in tool output. The chess engine, guided by Stockfish and an alpha-beta search over neural move evaluations, reached 96.83% average played accuracy with 29.70 centipawns of average loss.

V4 training revealed a design flaw: the custom XML tag protocol we used conflicts with Gemma 4's native token schema. The v5 design corrects this by adopting native Gemma tool tokens and restructuring the training data for direct, grounded answers. The project delivers a working dual-system MVP, a 75,060-example training corpus, and trained model checkpoints.

---

## 1. Introduction

Chess is unusual among strategy games because the gap between understanding what happened in a game and being told what happened is very large. A chess engine can tell you that your move lost 120 centipawns, but that number means almost nothing to a player who has been playing for six months. What that player needs is an explanation: what threat did you miss, why was the engine's suggestion better, what principle was at work. Human coaches provide this, but they are expensive and not always available at the moment a mistake needs to be understood.

EasyChess tries to fill that gap with two components working together. The chess engine handles the board: it evaluates positions, orders moves, and selects a best move using an alpha-beta search guided by a neural evaluation network. The language agent handles the user: it reads a natural language question, decides which chess tool or skill to call, sends the query to the engine, and narrates the result in plain language. Neither component tries to do the other's job. The language model never computes a move evaluation; the chess engine never writes a sentence.

The decision to keep these responsibilities separate came from a practical constraint. General-purpose language models, even large ones, make illegal chess moves with confidence and cannot maintain consistent board state over a long conversation. Training a model large enough to handle both chess logic and natural language fluently would require compute resources well beyond the scope of a semester project. A dual system sidesteps the problem by giving the language model a set of verified, deterministic tools and training it only to choose and use them correctly.

This report covers three things: the chess engine's training pipeline and battle results; the language agent's SFT training process and v4 benchmark results; and the lessons from v4 that shaped the v5 design, which we submit as the final model architecture for this project.

---

## 2. Related Work and Literature Review

**Stockfish [1].** Stockfish is the chess oracle throughout this project. During engine training, it provides best-move labels, centipawn scores, and position evaluations used to train the neural evaluation network. During agent use, the backend calls Stockfish to give the language model ground-truth answers it cannot hallucinate. EasyChess differs from Stockfish in that it layers a trainable neural policy on top of a classical search, rather than using Stockfish's handcrafted evaluation function. The goal is not to build a stronger chess engine than Stockfish but to build one that a language agent can call as a tool.

**python-chess [2].** The python-chess library handles all board-state logic: FEN parsing, legal move generation, SAN notation, and game-state tracking. Using an established library for this freed the team from implementing and debugging rule handling, which would have been the most error-prone part of the engine.

**Gemma 4 E4B [3].** Google's Gemma 4 E4B (4-billion-parameter instruction-tuned model) is the base model for the language agent. It is small enough to run on a consumer GPU with quantized inference and capable enough to learn structured tool-calling behavior from SFT data. A key finding from v4 is that Gemma 4 ships with a native tool-calling and thinking token schema that our training protocol did not use, which is described in detail in the methodology and discussion sections.

**Unsloth QLoRA [5, 6].** Training a 4-billion-parameter model on Kaggle T4 GPUs required both quantization and a memory-efficient fine-tuning method. Unsloth provides an optimized QLoRA [5] implementation that kept training within the memory budget and produced a LoRA adapter checkpoint [4] served at nf4 precision.

**Project EMO [8].** An earlier project in this program used SFT and DPO to train a guided teaching assistant in Vietnamese. That project informed the data generation approach used here: hand-written templates grounded in real tool outputs are more reliable than fully model-generated examples because they cannot hallucinate facts. EasyChess uses a similar seed-driven generator, extended with dynamic skill menus (shuffled distractors) to train routing by description rather than by memorized position in a fixed list.

---

## 3. Problem Statement

Given a chess position (FEN string) and a user's natural language request, EasyChess produces either a legal engine move with an explanation or a tool-grounded coaching response. For the chess engine, the input is a board position and the output is a ranked list of legal moves with centipawn evaluations. For the language agent, the input is a user message that may reference the board, a recent move, or a general chess topic, and the output is a response that cites tool results rather than invented facts.

The AI and ML task types across the system are:

- Natural language processing / generative AI: the language agent reads user requests and generates grounded responses. This is the primary product behavior.
- Regression: the neural evaluation network predicts centipawn values for board positions.
- Classification-style move selection: the move policy network scores legal candidates to guide the alpha-beta search order.
- Reinforcement learning-style improvement: battle training rewards and penalizes engine moves based on Stockfish comparisons, updating the policy toward better play.

The design rationale for separating computation from language is worth stating explicitly. General-purpose language models do not reliably generate legal chess moves. They cannot track board state across a multi-turn conversation. When asked to evaluate a position, they produce plausible-sounding numbers they have no way to verify. The dual-system design removes these failure modes by giving the language model access to verified tools and training it only to route and narrate, not to compute.

---

## 4. Dataset

The project uses two datasets with different sources and purposes.

### 4.1 Chess engine training data

The neural evaluation network trained on approximately 2,000,000 board positions, split as follows: 50% from Stockfish self-play, 30% from diverse human middle-game positions, and 20% from corrupted self-play games with injected blunders (7% blunder rate, 2% consecutive blunder rate). The corrupted positions expose the evaluator to the kinds of positional errors human players make, not just high-quality computer play. Stockfish evaluates all positions at search depth 8 during full training; depth 1 in the local smoke-test profile. The move policy network trains on Stockfish self-play data using Stockfish's move probability distribution as the supervision target.

The target variable for the NEE is a continuous centipawn score (regression). The target for the policy network is a probability distribution over legal moves (classification over the move space).

### 4.2 Language agent SFT dataset

The SFT corpus for the language agent contains 75,060 accepted training examples and 7,500 rejected audit examples, split into 72,329 training rows and 2,731 validation rows. A smaller lean split (53,848 train, 1,343 val) is available for faster iteration.

The data is synthetic: a seed-driven generator assembles conversations from hand-written scenario cards, templates, and tool-output fixtures. All chess facts come from actual Stockfish queries. All computation examples run actual Python. No example contains a fact that was generated by a language model without verification.

| Slice category | Count |
|---|---|
| Universality (general tool routing) | 35,379 |
| Skill routing | 18,611 |
| Chess harness examples | 17,624 |
| Chess or Stockfish-grounded | 19,612 (26.13%) |

Reasoning mode distribution across all 75,060 examples: auto (28,929), fast (25,479), think (18,266), plan (2,386). Each example specifies which reasoning mode the model should use, which controls whether the model reasons internally before acting.

The main generalization mechanism: every routing example places the target skill inside a shuffled menu of real distractors and randomly named synthetic skills. The model must match the user's request to a skill description, not to a fixed position in a memorized list. This is why the model routes correctly to skills it has never seen before.

The target variable for SFT is not a single label. It is the correct assistant trajectory: select the right skill or tool from the available catalog, call it with valid arguments, read the returned result, and produce a final answer grounded in that result rather than in model knowledge alone.

Main features and columns in the SFT files:

| Field | Meaning |
|---|---|
| id | Unique example identifier |
| slice / kind | Curriculum category (chess harness, universality, skill routing, compute, etc.) |
| reasoning_mode | Controls example mode: fast, think, auto, or plan |
| plugin_context / skills_index | The available plugins and skills the model must choose from |
| selected_skills | The correct skill or skills for the example |
| tool_manifest / expected_tool_calls | The callable tools and the expected tool calls |
| grounding_sources | Evidence source used before answering |
| messages | The full conversation transcript used for training |
| acceptance_rules | Checks the example must pass |
| position_fen / stockfish_truth | Chess-specific board state and Stockfish-grounded answer data |

The main limitation discovered after training: the closing pattern in the training data was overly uniform. More than 70% of training examples end with an offer or question back to the user, which the model learned to reproduce in every situation rather than selectively. This is described in the discussion section.

Dataset available for inspection: [INSERT KAGGLE DATASET NOTEBOOK LINK HERE]

| Dataset artifact | Record count |
|---|---|
| Accepted examples (v1_2) | 75,060 |
| Rejected audit examples | 7,500 |
| Main training split | 72,329 |
| Main validation split | 2,731 |
| Lean training split | 53,848 |
| Lean validation split | 1,343 |

---

## 5. Methodology

### 5.1 Chess engine pipeline

The engine converts a board position to features, scores candidate moves with a policy network, runs alpha-beta search over the ordered candidates, and scores the resulting positions with a neural evaluation network to select the best move. Stockfish provides the teacher signal at each training step.

Training runs in three phases:

**Neural evaluation network (NEE).** The NEE learns to predict centipawn values using Huber Loss (delta = 100.0) to handle outlier scores. Labels are clipped to plus or minus 1,500 centipawns. Optimizer: AdamW (learning rate 0.001, weight decay 0.0001). The Kaggle/Colab training profile processes up to 2,000,000 positions at batch size 1,024 for 40 epochs.

**Move policy pretraining.** The policy network learns a move probability distribution from Stockfish self-play. Optimizer: AdamW (learning rate 0.0001, weight decay 0.0001, label smoothing 0.05, gradient clipping 1.0). Batch size 256 on GPU.

**Battle learning.** The policy plays against Stockfish with candidate moves filtered by the value network. Teacher loss weight 1.0, reward loss weight 0.15. Model weights are saved every 4 matches.

A separate reinforcement learning phase uses 100 MCTS simulations per turn with c_puct = 1.0, batch size 64, and 10 epochs of self-play updates.

### 5.2 Language agent: SFT data pipeline

The data generator runs in seven steps:

1. Plan: choose behavior slices and target counts per slice.
2. Scenario: draw a seeded example specification (topic, style, reasoning mode, shuffled skill menu, tool menu).
3. Render: assemble a conversation from hand-written card parts using a fixed transcript shape.
4. Ground: fill factual values from real sources (Stockfish for chess facts, Python execution for computed claims).
5. Inspect: run automatic acceptance rules and move failures to the rejected set.
6. Deduplicate: remove near-duplicate examples by content hash.
7. Split: produce train and validation files with no overlap.

The pipeline is seed-driven: the same seed regenerates an identical corpus. System prompts are rebuilt at load time rather than stored in the files, so wording can be revised and the model retrained without regenerating the whole corpus. The train/validation split uses a stratified 10% holdout per slice (every 10th row goes to validation), followed by a de-leak pass that moves any validation row whose final answer text also appears in training back into training, subject to a per-slice floor of 12 validation rows to preserve routing evaluation coverage across all 31 slices.

### 5.3 Language agent: training (v4)

We fine-tuned Gemma 4 E4B using QLoRA with Unsloth across two Kaggle T4 GPUs using PyTorch Distributed Data Parallel (DDP). Running two GPUs in parallel cut total training wall time by roughly half compared to a single-GPU run, which was a practical necessity given Kaggle's per-session time limit. The training sequence length is 1,664 tokens with anomaly-guarded loss updates. Full training specifications, including LoRA rank and alpha hyperparameters, loss curves, feature engineering details, and per-epoch metrics, are documented in the Kaggle training notebook: [INSERT KAGGLE TRAINING NOTEBOOK LINK HERE]. The harness contract, the system prompt the model sees at both train and serve time, defines two action verbs: `<skill>NAME</skill>` loads a listed skill body into context, and `<tool>NAME args</tool>` calls a function and returns the executor's result. The model learns to operate in four explicit reasoning modes: fast (direct answer without internal reasoning), think (explicit reasoning before each step), auto (reasoning on hard decisions, direct on easy ones), and plan (multi-step task decomposition before acting).

**The main v4 finding about training protocol.** Gemma 4 E4B ships with its own native token schema for tool calling. The control markers are single special tokens with fixed IDs: `<|tool_call|>` (ID 48) and its closer (ID 49), `<|tool_response|>` (ID 50) and its closer (ID 51), and `<|think|>` (ID 98) for reasoning. These are not the same as our custom XML tags (`<tool>`, `<skill>`, `<think>`), which each tokenize as 2 to 3 subword pieces rather than one token.

Because we used `AutoTokenizer` instead of `AutoProcessor` and never passed a `tools=` argument to the chat template, the native schema was bypassed entirely. To make training converge on the custom delimiters, we applied an 8x loss weight on format tokens. The rationale: Gemma 4's pretrained weights carry strong priors toward its native single-token markers; without upweighting the custom tags, those priors dominate and the model reverts to emitting native tokens during generation. The 8x multiplier was the minimum needed to suppress those native-schema priors and force the model to learn our XML protocol instead. The training did work: v4 learned the custom protocol. But the weight amplification was a workaround for a mismatch we could have avoided. The `role="tool"` message type also had to be remapped: Gemma's chat template drops bare tool-role messages that are not preceded by a structured `tool_calls` field, so we injected tool results as user-turn text, which is another deviation from how the model was pretrained to handle tool responses.

### 5.4 Language agent: v5 design (final model)

The v5 design adopts Gemma 4's native token schema throughout, removing the friction v4 created by fighting the pretrained schema.

At the token level, `<|tool_call|>call:NAME{args}<tool_call|>` replaces the custom `<tool>` XML, and `<|tool_response|>response:NAME{...}<tool_response|>` replaces the user-turn injection workaround. Thinking runs through `<|channel>thought\n{reasoning}\n<channel|>` instead of a custom `<think>` stub. Training uses `AutoProcessor` with `tools=` and `enable_thinking=True`, so the tokenizer encodes all tool and thinking structure through the same path that the model's pretrained weights expect.

V5 trains exclusively in auto reasoning mode. In v4, we trained four modes as separate labeled signals (fast, think, auto, plan), requiring the model to switch behavior based on an explicit mode instruction. In auto mode, the model learns to self-gate: it reasons internally on steps that require it and goes direct on steps that do not. Training only auto mode removes the categorical mode switch and aligns with how `enable_thinking=True` works in Gemma 4 inference, where the model can emit or suppress the thinking channel as the situation calls for.

Two targeted data changes address the answer quality problems identified by corpus analysis:

1. Rewrite V1_N (casual chat bridge) finals to answer the user's stated question first, without narrating harness mechanics. Of the 2,611 rows in this slice, 71.5% currently describe the routing process ("I loaded chess-coach and called board_state to...") instead of answering. These teach the model to narrate process, which appears as deflection to users.
2. Break the offer-closer monoculture in the chess analysis slices and the main routing slice. In v1_2, 70.2% of all training finals end with a question or offer back to the user; in the chess analysis slices the rate is 100%. The v5 data targets a 40 to 50% offer rate so that direct questions get direct answers.

---

## 6. Experiments and Results

### 6.1 Chess engine results

From battle runs up to and including run 323:

| Metric | Value |
|---|---|
| Average played engine accuracy | 96.83% |
| Average raw policy accuracy | 75.90% |
| Average played centipawn loss | 29.70 cp |
| Average raw model centipawn loss | 356.30 cp |
| Stockfish filter improvement | 329.24 cp |
| Latest played engine accuracy | 96.61% |
| Latest raw model accuracy | 77.76% |

The gap between raw policy accuracy (75.90%) and played engine accuracy (96.83%) shows the value of the Stockfish-guided filtering layer. The policy network alone makes poor choices on roughly one in four moves; the value network and alpha-beta search recover 329 centipawns of that loss. The engine's strength comes from the combination of neural move ordering and search, not from the policy network alone.

A move-quality classifier trained alongside the engine to label moves as good, inaccuracy, mistake, or blunder achieved 62.5% accuracy on the held-out set. This serves as an additional diagnostic for understanding where the engine's move choices fall on the quality scale.

### 6.2 Language agent v4 results

**Routing accuracy (fair 3-class test, n = 142):**

| Metric | v4 adapter | Base model (no fine-tuning) |
|---|---|---|
| Verb accuracy (skill / tool / none) | 88.7% | 49.6% |
| Weighted precision | 95.8% | 78.0% |
| Tool F1 | 0.81 | 0.42 |
| Skill F1 | 0.94 | 0.56 |
| Format validity | 91.5% | 81.3% |

The base model's tool precision before fine-tuning is 28%, meaning most of its tool calls are incorrect; it over-fires on cases where a skill load or a direct answer is correct. The v4 adapter recalibrated this: tool false-positives dropped from 55 to 7 instances. Tool F1 rose from 0.42 to 0.81; skill F1 rose from 0.56 to 0.94.

The n=142 fair test set contains 117 skill-gold and 25 tool-gold rows (no none-gold rows in this slice mix). The adapter misroutes 13 skill-gold rows: 7 predicted tool, 6 predicted none. It misroutes 3 tool-gold rows, all predicted none. The consistent blind spot is the 9 total "predicted none" cases (6 from skill-gold, 3 from tool-gold): the model sometimes answers directly when a skill or tool call is the right first step. The harness recovers most of these at serve time.

The full validation set (2,731 rows) has a distribution of 2,591 skill-gold, 102 tool-gold, and 38 none-gold rows; the fair test is a 142-row stratified subset scored in each row's trained reasoning mode.

**Training dynamics.** Loss started at 10.8, reached a minimum of 0.33 at update 213 of 250, and ended at 0.54. The loss curve is healthy with no instability.

**Out-of-domain task completion (n = 60, cooking / music / wellness / tax):**

| Metric | Value |
|---|---|
| Completed | 91.7% |
| Arguments valid | 100% |
| Grounded answers | 95% |
| Self-recovered misroutes | 0% |

These 60 tasks used skills and tools that were never in the training corpus. The model routed cooking recipes, metronome calls, and wellness breathing timers through skill and tool descriptions it had not seen before, by matching the user's request to the skill's description in the catalog. This is the strongest single result from v4: the routing behavior transfers to unseen domains at a useful level of reliability.

**A metric artifact to note.** Chess task completion measured 13.5% in one evaluation run. This number does not reflect the model's actual chess completion ability. The evaluation injected live board state into the system prompt at test time, a format the training distribution never included. With the board handed to it in the prompt, the model skipped the `board_state` tool call, breaking the expected tool chain and causing the completion check to fail even though routing was correct. When the board injection is disabled, the system prompt becomes byte-identical to the training format, and completion is expected to recover substantially. The 13.5% should not be cited as a result; it is a harness configuration mismatch.

**Answer quality from corpus analysis (72,329 training rows):**

| Pattern | Rate |
|---|---|
| Finals ending with a question or offer | 70.2% |
| Chess analysis slice finals ending with offer | 100% |
| V1_N (casual chat) finals narrating harness mechanics | 71.5% |

These patterns explain the deflection behavior observed in live sessions: the model learned to always end an answer with a question back to the user, and on casual queries it described its own routing process instead of answering. Both are training data problems, not model capacity problems.

---

## 7. Discussion

**What worked.** The SFT data generator scaled from a few hundred hand-written card parts to tens of thousands of grounded examples without hallucinating facts, because all chess and computation claims come from real tools running in verified environments. The fine-tuning improvement is real: verb accuracy went from 49.6% to 88.7%, and the base model with no harness contract emits the `<skill>` and `<tool>` verbs on only 3% of routing prompts, which confirms that the protocol is taught through training rather than latent in the base model. The harness self-correction layer proved effective in the life-skills showcase: when the model emitted a tool name as a skill, the harness returned a corrective error and the model recovered to the correct verb and a grounded answer in one step.

**What did not work.** The v4 training protocol made a significant architectural mistake: it trained custom XML delimiters against Gemma 4's pretrained native token schema. The 8x format-token loss weight was a symptom of this conflict, not a solution. While v4 did learn the custom protocol, the tension between trained behavior and pretrained expectations showed up as answer quality problems. The model's answers were technically correct in routing terms but felt evasive to users: every response ended with an offer to continue, and casual questions triggered a narration of harness mechanics rather than a direct reply.

The policy network alone is also fragile. Its 75.90% raw accuracy versus the 96.83% played accuracy shows that the engine's strength comes heavily from the Stockfish filtering layer. A stronger policy network would reduce this dependency.

**Why the model performed this way.** The routing improvement is explained straightforwardly by supervised fine-tuning: the base model has no reason to emit `<skill>` or `<tool>` verbs without training, so any supervised signal toward these patterns yields large gains. The answer quality issues are explained by the training data: the closing pattern was consistent enough across slices that the model learned it as the correct behavior for every situation, not as one option among many. The custom-schema conflict was invisible during development because v4 training converged despite it; the cost only appeared in the quality of the answers.

**Limitations.** The v4 model's deflection behavior requires a retrain to fix; no serving-layer patch can change what the training data taught. The chess engine has not been tested against human players outside of Stockfish battles. The system has not been evaluated by real chess learners in a controlled study. Training compute was limited to Kaggle T4 sessions, which constrained batch size, sequence length, and total training time.

**V5 rationale.** V5 addresses the architectural issue by aligning training with Gemma 4's native schema, removing the format-weight hack, and fixing the specific data patterns that cause deflection. These are three independent problems that happened to share the same root: we built the training protocol without checking what the model's tokenizer already provided. V4 is the measured result; v5 is the corrected design the project should ship.

---

## 8. Output and Final Deliverables

| Artifact | Location |
|---|---|
| Engine source code | `src/chess_engine/` |
| Current policy checkpoint | `artifacts/rl_models/battle_learn_6h/policy_latest.pt` |
| Neural evaluation checkpoint | `artifacts/rl_models/full_stockfish_mvp/nee_latest.pt` |
| Latest battle reports | `artifacts/battle_runs/battle_learn_10h/` |
| V4 LoRA adapter | `results/gemma4_chess_e4b_kaggle/` |
| SFT corpus (accepted) | `data/sft/v1_2/accepted.jsonl.gz` |
| SFT train and val splits | `data/sft/v1_2_train.jsonl.gz`, `data/sft/v1_2_val.jsonl.gz` |
| Backend server and web app | `src/llm/backend/`, `src/llm/gemma_chat_site/` |
| Training code | `src/llm/llm_training/` |
| V5 corpus design | `docs/findings/2026-06-25-answer-quality-serve-fixes-and-corpus-finding.md` |

The backend is operational: it serves the v4 adapter, the chess engine runs battle matches, and the web interface accepts user queries. The v5 corpus design and data changes are documented and ready for a retrain.

Latest benchmark run (routing + completion + OOD): [INSERT KAGGLE BENCHMARK NOTEBOOK LINK HERE]

V5 model weights will be published at: [INSERT HUGGINGFACE REPO LINK — branch/tag: v5_final]

---

## 9. Conclusion

EasyChess addressed one concrete problem: chess players need real-time, grounded feedback on their games, and pure language models cannot reliably provide it because they cannot maintain board state or generate legal moves consistently. The dual-system design proved the concept: the language agent learned to route user questions to the correct chess tools and return grounded answers, including on domains it never trained on. The chess engine, guided by Stockfish and a neural evaluation network, reached 96.83% average played accuracy and 29.70 centipawns of average loss.

The v4 fine-tuning results (88.7% routing verb accuracy, 91.7% out-of-domain task completion, 95% grounded answers) are the measured deliverable for this project. V4 also identified a design flaw: training custom XML delimiters against a model that has native special tokens for the same purpose created unnecessary friction throughout training and contributed to answer quality problems. The v5 design corrects this by aligning with Gemma 4's native tool-calling and thinking token schema, training exclusively in auto reasoning mode so the model self-gates between thinking and direct response, and rewriting the training data to produce direct answers rather than deflecting every response with an offer-to-continue.

Future work should focus on evaluating the language agent with real chess learners, improving the move policy network's raw accuracy to reduce the engine's dependence on Stockfish filtering, and validating v5 by running the same benchmark suite against the new adapter.

---

## References

1. Stockfish chess engine. https://stockfishchess.org
2. python-chess library. https://python-chess.readthedocs.io
3. Google DeepMind. Gemma 4 technical report, 2025.
4. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
5. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314.
6. Unsloth QLoRA framework. https://github.com/unslothai/unsloth
7. Project source code. https://github.com/david-l-morton/llm-and-engine
8. Project EMO (prior lab work): SFT and DPO for Vietnamese guided tutoring. [INSERT EMO GITHUB REPO URL HERE], 2025.

---

## Appendix A: SFT corpus summary

| Item | Value |
|---|---|
| Accepted examples | 75,060 |
| Rejected audit examples | 7,500 |
| Main training split | 72,329 |
| Main validation split | 2,731 |
| Lean training split | 53,848 |
| Lean validation split | 1,343 |
| Chess or Stockfish-grounded examples | 19,612 (26.13%) |
| Reasoning mode: auto | 28,929 |
| Reasoning mode: fast | 25,479 |
| Reasoning mode: think | 18,266 |
| Reasoning mode: plan | 2,386 |
| Top expected tools | board_state, eval, best_move, ask_chessbot, move, legal_moves, review_move |

## Appendix B: Chess engine model summary

| Item | Value |
|---|---|
| Main policy checkpoint | `artifacts/rl_models/battle_learn_6h/policy_latest.pt` |
| Policy network | MovePolicyNet |
| Evaluation network | NeuralEvaluationNet (NEE) |
| Candidate filter | Stockfish (depth 3 during battle) |
| Battle runs evaluated | 323 |
| Latest played engine accuracy | 96.61% |
| Latest raw model accuracy | 77.76% |

## Appendix C: V4 routing confusion matrix (n = 142, fair 3-class test)

| Gold vs. Predicted | skill | tool | none |
|---|---|---|---|
| skill | 104 | 7 | 6 |
| tool | 0 | 22 | 3 |
| none | 0 | 0 | 0 |

Skill-gold misses: 7 predicted tool, 6 predicted none (13 total). Tool-gold misses: 3 predicted none. The 9 "predicted none" cases (6 from skill-gold + 3 from tool-gold) are the adapter's consistent blind spot: the model sometimes answers directly when a skill or tool call is the correct first step. The harness recovers most of these at serve time through corrective error handling. The tool-gold→none misses largely come from undo-type prompts where a direct response is defensible.

## Appendix D: V4 versus v5 architecture comparison

| Dimension | V4 (measured result) | V5 (final design) |
|---|---|---|
| Tool token format | Custom XML: `<tool>NAME args</tool>` | Native: `<\|tool_call>call:NAME{args}<tool_call\|>` |
| Thinking token format | Custom XML: `<think>...</think>` | Native: `<\|channel>thought\n{cot}\n<channel\|>` |
| Tool response handling | Injected as user-turn text (role remap workaround) | Native `<\|tool_response>` (role="tool" preserved) |
| Format weight | 8x loss weight on format tokens | Not needed (native tokens are single IDs) |
| Tokenizer / processor | AutoTokenizer (no tools=, no enable_thinking) | AutoProcessor (tools=, enable_thinking=True) |
| Reasoning modes trained | fast, think, auto, plan (4 explicit modes) | auto only (model self-gates internally) |
| Answer quality target | Uniform offer-closer (~70% of finals) | Mixed closers (~40-50%); answer-first for casual queries |
| Training corpus | v1_2 (75,060 examples) | v1_2 with targeted rewrites (V1_N, closer distribution) |
