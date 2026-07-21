# GROUP PROJECT REPORT

Project Title: EasyChess / Chess AI Agent \- Stockfish-Guided Chess Engine and Tool-Using Mentor Assistant

# **Team Information**

| Name | StudentId/Email | Role/Responsibility |
| :---- | :---- | :---- |
| MANH NGUYEN DUC | 104240710@student.vgu.edu.vn | Member |
| NHAN PHAM THANH | 104240802@student.vgu.edu.vn | Member |
| Khiem Tran Chi | 104240559@student.vgu.edu.vn | Member |
| Tri Tran Dang | 104240185@student.vgu.edu.vn | Member |
| Khang Nguyen Minh | 104240355@student.vgu.edu.vn | Member |

# **Abstract**

EasyChess is a dual-AI chess learning project for beginners and intermediate players. The problem is that many learners can play games but do not receive clear, patient feedback about why a move is good or bad. The project uses two main data groups: chess engine data for move evaluation and a supervised fine-tuning dataset for a Mentor Agent that learns how to use skills and tools. The SFT dataset contains 75,060 accepted training examples, including chess-grounded examples with Stockfish information and broader tool-routing examples for general assistant behavior. The main AI methods are neural move prediction, position evaluation,alpha-beta search guided by a neural evaluation network (NEE), trained using Stockfish-evaluated position data, and supervised fine-tuning for tool-use conversations. The current engine MVP can play legal moves, battle Stockfish, save checkpoints, and report accuracy, centipawn loss, mistakes, and blunders. The final contribution is a working project folder containing source code, trained model checkpoints, battle reports, and compressed SFT data artifacts.

# **Introduction**

EasyChess is designed to help chess players around the world play chess in a more *fun* way, incorporating the latest AI stacks and methodology. The Chess Engine handles board evaluation and move selection, while the Mentor Agent is meant to explain engine outputs which are unreadable for normal players, in natural language.

The problem is important because beginners often quit when they cannot understand what is happening during a game and will waste time searching for the “why”, while we provide the answer within the same interface. A combined engine and tool-using mentor can give immediate feedback, suggest moves, review mistakes, and reduce the need for a human coach. The goal is to produce a working MVP that proves this workflow is possible.

# **Related Work/Literature Review**

| Source or system | Connection to EasyChess | Similarity or difference |
| :---- | :---- | :---- |
| Stockfish | Used as the chess oracle for best moves, centipawn evaluation, and battle learning. | Similar use of centipawn and best-move outputs; different because EasyChess also trains neural components and a mentor interface. |
| python-chess | Provides legal move generation, board state handling, FEN, SAN, PGN, and game rules. | EasyChess uses it to avoid custom rule bugs and focus on model behavior. |
| Simple chess AI tutorials | Provide background for board evaluation and move search. | EasyChess extends the idea with neural models, Stockfish-guided training, and tool-use data. |
| Tool-using assistant training | The SFT dataset teaches the Mentor Agent to load skills, call tools, read results, and answer from evidence. | EasyChess uses a generated dataset factory rather than writing every conversation manually. |
| Past Project EMO  (Teacher Model fluent in Vietnamese)  | Both use SFT training to fine tune the procedures and methods the AI model learns to emit.  | While EMO uses SFT to train guided learning(never give students the answers to a question but guide them to it), and DPO to train it to speak naturally as we desired it to (friendly, natural and encouraging); EasyChess uses SFT to guide the AI model to do agentic works more fluently (i.e. working with our harness system that includes tools, skills, plugins, etc.) with upgraded interleaved thinking (reasons internally when needed, be direct when does not) in combination with Gemma 4’s already capable reasoning ability via `enable_thinking=True` |

# **Problem statement**

Given a chess position and a user request, EasyChess aims to produce either a legal engine move, a board evaluation, a move review, or a tool-grounded coaching response. The Chess Engine *receives* board positions (FEN) and outputs legal moves, centipawn scores, best-move comparisons, and move quality labels per agent’s query. The Mentor Agent receives user requests and must choose the correct skill or tool before giving an explanation.

Now that bears a question: “Why don’t you just use the AI agent, an LLM model, for explaining purely- but incorporate both instead?”  
	

That is because LLMs nowadays are trained to deal with languages, instructions, etc. not playing, and interpreting chess. For instance: If you let chatgpt plays chess for you against stockfish, ten out of ten times chatgpt will loss, commit illegal moves and confidently say “it’s the right move”, or just simply teleporting its queen and announce himself as winner. 

With that being said, we’re not saying there aren’t models trained specifically for playing chess. But in order to assure that’s a possibility, you have to spend a huge amount of capital. For one, the model has to be big enough to process both the language, and the chess logic. Of all that, context and memory handling is probably the biggest problem of all. Which means the longer a session goes, the worse the model will perform. This is already a reality in big models like Opus, Gemini, and Chatgpt. 

As such, our proposed dual-brain AI method is more cost-effective and doable for a project of just around more than one month. The effectiveness is not within our expectation yet, but still worth noting for future improvements. 

AI/ML task types used in this project:

* Regression: position evaluation uses centipawn values.  
* Prediction/classification-style move selection: the Neural Move Ordering component scores legal moves to prioritize the Alpha-Beta search order.   
* Reinforcement-learning-style improvement: battle learning rewards or punishes engine moves based on Stockfish comparison.  
* Natural Language Processing / Generative AI: the Mentor Agent SFT data teaches tool-use conversations and grounded explanations.

* Generalization mechanism: each skill is presented with distractor options in a shuffled menu. This forces the model to match requests to descriptions rather than memorizing a fixed skill list.

# **Dataset**

The project now has a clear data section from Data.docx and sft.zip. The main uploaded dataset is the EasyChess supervised fine-tuning dataset for the Mentor Agent. It teaches a general assistant how to choose skills, call tools, read tool results, and answer honestly. Chess is the flagship demonstration, but the data also includes general tool-routing tasks so the assistant learns a reusable process instead of memorizing chess only.

| Dataset artifact | Description | Record count |
| :---- | :---- | :---- |
| sft/v1\_2/accepted.jsonl.gz | Full accepted SFT examples after inspection and deduplication. | 75,060 |
| sft/v1\_2/rejected.jsonl.gz | Rejected or deliberately bad audit examples used to test failure handling. | 7,500 |
| sft/v1\_2\_train.jsonl.gz | Main training split. | 72,329 |
| sft/v1\_2\_val.jsonl.gz | Main validation split. | 2,731 |
| sft/v1\_2\_lean\_train.jsonl.gz | Smaller lean training split. | 53,848 |
| sft/v1\_2\_lean\_val.jsonl.gz | Smaller lean validation split. | 1,343 |

Data sources and construction:

* Synthetic / generated data: the dataset is manufactured by a generator from hand-written cards, templates, styles, scenarios, modes, and closers.  
* Collected manually: the seed cards, instructions, sample questions, tool outputs, and answer patterns were hand-written and human checked.  
* Knowledge distillation**:** Stockfish acts as the teacher model during training by providing high-quality board evaluation.  
* Code-grounded data: compute/verification examples use actual Python runs instead of guessed facts.

* Generalization mechanism: every routing example places the right skill inside a shuffled menu of distractors and randomly-named synthetic skills, forcing the model to match by description rather than memorize a fixed list. This is the main reason routing is expected to transfer to unseen skills.

Main features / columns in the SFT files:

| Field | Meaning |
| :---- | :---- |
| id | Unique example identifier. |
| slice / kind | Curriculum category, such as chess harness, universality, skill routing, compute, compound plan, or audited plan. |
| reasoning\_mode | Controls whether the example is fast, think, auto, or plan style. |
| plugin\_context / skills\_index | The available plugins and skills the model must choose from. |
| selected\_skills | The correct skill or skills for the example. |
| tool\_manifest / expected\_tool\_calls | The tools available and the tool calls the assistant should make. |
| grounding\_sources | Evidence source used before answering. |
| messages | The conversation transcript used for training. |
| acceptance\_rules | Checks the example must satisfy. |
| position\_fen / stockfish\_truth | Chess-specific board state and Stockfish-grounded answer data. |

The target output is not a single numeric label. The target is the correct assistant trajectory: choose the correct skill, call the correct tool with valid arguments, read the result, and produce a grounded final response. In the chess slices, the assistant also learns how to ask the engine for board state, evaluation, legal moves, best move, review move, threats, and piece lists.

| Distribution | Count / value |
| :---- | :---- |
| Accepted examples | 75,060 |
| Chess or Stockfish-grounded examples | 19,612 (26.13%) |
| Universality examples | 35,379 |
| Skill-routing examples | 18,611 |
| Harness chess examples | 17,624 |
| Reasoning modes | auto: 28,929; fast: 25,479; think: 18,266; plan: 2,386 |
| Recorded slice labels | 31 |

# **Methodology**

The project is implemented as a dual system. The Chess Engine handles chess calculation, while the Mentor Agent training data teaches how to route user requests to skills and tools. The two systems communicate through tool outputs such as board state, best move, centipawn score, and move review.

## **Data pipeline**

1. Plan: choose the behavior slices and how many examples each slice should produce.  
2. Scenario: draw a seeded example specification, including topic, style, reasoning mode, skill menu, and tool menu.  
3. Render: assemble the conversation from hand-written parts using a fixed transcript shape.  
4. Ground: fill factual values from real sources, such as Stockfish for chess and Python execution for computed claims.  
5. Inspect: run automatic rules and move failed examples to the rejected set.  
6. Deduplicate: remove near-duplicate examples.  
7. Split: create train and validation files with no exact overlap.

8. Reproducibility: the pipeline is seed-driven, so the same seed always regenerates an identical dataset. System prompts are rebuilt at load time rather than stored in the files, so wording can be edited and the model retrained without regenerating the corpus.

## **Engine pipeline**

1. Convert board positions into high-dimensional tensor features.  
2. Policy Network suggests promising moves, which is used for move ordering.  
3. Neural Move Ordering will rank candidate moves.  
4. Run Alpha-Beta search over the ordered moves, pruning branches that cannot improve the result.  
5. Score the resulting positions with the Neural Evaluation Network (NEE) to select the best move.  
6. Record battle reports with accuracy, centipawn loss, best-move match rate, mistakes, and blunders.

This method is suitable because chess decisions require exact legal move handling, while the Mentor Agent requires reliable tool selection and grounded language. The SFT dataset trains the language side to use tools correctly; the engine code provides the chess facts that the language side should not invent.

The training process is divided into three key phrases: Neural Evaluation Engine training, Move Policy pre-training, and Battle / Reinforcement Learning. The system defines standard environment profiles to govern resource constraints, alongside specific hyperparameters for optimization:

- Environment Profiles (src/chess\_engine/config/[training.py](http://training.py)):  
* Local Profile (CPU/Smoke Test): Designed for quick smoke tests. It uses CPU, limits training to a maximum of 2,048 positions, a batch size of 32, 1 epoch, and Stockfish search depth of 1\.  
* Colab/Kaggle Profile (GPU/Full Training): Designed for production training. It uses CUDA (GPU), processes up to 2,000,000 positions, a batch size of 1,024, 40 epochs, and Stockfish search depth of 8\.  
- Neural Evaluation Engine (NEE) Regressor Hyperparameters:  
* Objective: Predicts position evaluation in raw centipawns using Huber Loss (delta \= 100.0) to handle outlier scores, with labels clipped to plus/minus 1500\.  
* Optimization: AdamW optimizer with a learning rate of 0.001 (1e-3) and weight decay of 0.0001 (1e-4).  
* Dataset Splits: Trained on 2,000,000 unique boards (50% Stockfish self-play, 30% Diverse Human middle-games, 20% Corrupted self-play games containing a 7% blunder injection rate and a 2% consecutive blunder rate).  
- Move Policy Pretraining Hyperparameters:  
* Objective: Learns a move-probability distribution from Stockfish self-play data.  
* Optimization: AdamW optimizer with a learning rate of 0.0001 (1e-4), weight decay of 0.0001 (1e-4), label smoothing of 0.05, and gradient clipping threshold of 1.0.  
* Batching: Batch size of 256 on GPU (16 on CPU), using a validation fraction of 5%.  
- Battle Learning & Reinforcement Learning Hyperparameters:  
* Stockfish Battle Learning (Supervised \+ Policy-Gradient): Policy battles Stockfish with candidate moves filtered by the value network. Configured with a candidate count of 12, search depth of 2, teacher loss weight of 1.0, and reward loss weight of 0.15. Model weights are trained and saved every 4 matches.  
* Reinforcement Learning (MCTS self-play): Uses 100 MCTS simulations per turn, c\_puct \= 1.0, a learning rate of 0.001 (1e-3), batch size of 64, and trains for 10 epochs.

# **Experiments and Results**

The project results are reported from both the data artifact and the current engine artifact.

| Parameter / Setting | Local Profile | Colab / Kaggle Profile | RL / Battle Settings |
| :---- | :---- | :---- | :---- |
| Device Hint | CPU | CUDA (GPU) | CUDA / CPU |
| Max Positions | 2,048 | 2,000,000 | N/A (Self-play) |
| Batch Size | 32 | 1,024 (NEE) / 256 (Policy) | 128 (Battle) / 64 (RL) |
| Epochs | 1 | 40 (NEE) / 1 (Policy) | 1 epoch per match update |
| Stockfish Depth | 1 | 8 | 3 |
| Huber Loss Delta | 100.0 | 100.0 | N/A |
| Learning Rate (LR) | 0.001 (1e-3) | 0.001 (NEE) / 0.0001 (Policy) | 0.0001 (Battle) / 0.001 (RL) |
| Weight Decay | 0.0001 (1e-4) | 0.0001 (1e-4) | 0.0001 (1e-4) |
| MCTS Simulations | N/A | N/A | 100 |
| c\_puct | N/A | N/A | 1.0 |
| Teacher Weight | N/A | N/A | 1.0 |
| Reward Weight | N/A | N/A | 0.15 |

| Metric | Result |
| :---- | :---- |
| Accepted SFT examples | 75,060 |
| Rejected audit examples | 7,500 |
| Main train / validation split | 72,329 / 2,731 |
| Lean train / validation split | 53,848 / 1,343 |
| Chess or Stockfish-grounded examples | 19,612 (26.13%) |
| Latest engine battle reports checked | 323 |
| Average played engine accuracy | 96.83% |
| Average raw policy accuracy | 75.90% |
| Average played centipawn loss | 29.70 cp |
| Average raw model centipawn loss | 356.30 cp |
| Average Stockfish filter improvement | 329.24 cp |
| Move-quality classifier accuracy  | 62.5%  |

The SFT dataset result shows that the project has a structured training corpus rather than a small manual list of prompts. The rejected set also shows that the generator includes quality control and negative audit cases. For the engine, the final played engine is much stronger than the raw policy model because Stockfish-guided filtering prevents many weak raw model choices

Sample:

{

  "component": "engine\_selfplay",

  "game\_index": 0,

  "ply": 0,

  "fen": "rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq \- 0 1",

  "fen\_key": "cbf03f260e5dc9c71ae5e7d17545192c04ace86826c4d67b4bcaec28da689562",

  "cp": 33,

  "best\_move\_uci": "d1d4",

  "best\_move\_san": "Qxd4",

  "played\_move\_uci": "d1d4",

  "played\_move\_san": "Qxd4"

}

# **Discussion**

What worked well: the data pipeline can expand a few hundred hand-written parts into tens of thousands of examples, while still grounding chess and compute facts through real tools. The engine pipeline can play games, record match reports, and use Stockfish to improve final move quality.

What did not work well: the test results showed that the policy network alone was fragile due to the heavy reliance on the Stockfish’s filtering. This means both sides require further testing: the engine needs more strength improvement, and the Mentor Agent data needs real conversation evaluation.

The system performs this way because the project separates calculation from explanation. Stockfish and the engine provide chess facts, while the SFT dataset teaches the assistant how to request and explain those facts. This reduces hallucination risk, but the final quality still depends on both the engine output and the tool-routing model behaving correctly.

Future work should focus on improving Neural Evaluation Network quality, search efficiency, move ordering, balancing the speed and quality of the engine; and testing the Mentor Agent with real users, adding more chess-specific coaching examples, and connecting the engine outputs to the final web interface.

# **Output/Final output**

The project produced source code, trained model files, battle reports, and SFT dataset artifacts. The Chess Engine MVP can play legal moves, battle Stockfish, save checkpoints, and report move quality. The Mentor Agent data package provides the training examples needed for skill and tool routing.

| Output | Location |
| :---- | :---- |
| Engine source code | src/chess\_engine/ |
| Current policy model | artifacts/rl\_models/battle\_learn\_6h/policy\_latest.pt |
| Supporting evaluation model | artifacts/rl\_models/full\_stockfish\_mvp/nee\_latest.pt |
| Latest battle reports | artifacts/battle\_runs/battle\_learn\_10h/ |
| Exported engine package | exports/current\_engine\_model\_20260619\_112041.zip |
| Data explanation document | C:/Users/Admin/Downloads/Data.docx |
| SFT dataset package | C:/Users/Admin/Downloads/sft.zip |

# **Conclusion**

EasyChess addresses the problem of helping chess learners play and understand games with support from a chess engine and a tool-using mentor assistant. The method combines a Stockfish-guided engine pipeline with a search engine utilizing the Alpha-Beta search, Neural Evaluation Network, Neural Move Ordering, and Stockfish for training. The current project has a usable engine MVP, detailed battle metrics, and a 75,060-example accepted SFT dataset. Future work should improve raw engine strength, train and evaluate the Mentor Agent, and connect both parts into the final interactive platform.

# **References**

9. Project proposal Google Doc: EasyChess / Chess AI Agent proposal.  
10. Data.docx: explanation of the SFT data factory and dataset design.  
11. sft.zip: compressed SFT data files, train/validation splits, accepted examples, and rejected audit examples.  
12. Stockfish official engine: https://stockfishchess.org  
13. python-chess library used for board state, legal moves, FEN, SAN, and PGN handling.  
14. Local engine source: src/chess\_engine/  
15. Current engine metrics: artifacts/battle\_runs/battle\_learn\_10h/  
16. Current model metadata: artifacts/rl\_models/battle\_learn\_6h/policy\_latest.json

# **Appendix**

## **A. SFT data artifact summary**

| Item | Value |
| :---- | :---- |
| Accepted records | 75,060 |
| Rejected records | 7,500 |
| Main training split | 72,329 |
| Main validation split | 2,731 |
| Lean training split | 53,848 |
| Lean validation split | 1,343 |
| Chess / Stockfish-grounded records | 19,612 |
| Top expected tools | board\_state, eval, best\_move, ask\_chessbot, move, legal\_moves, review\_move |

## **B. Engine model summary**

| Item | Value |
| :---- | :---- |
| Main policy checkpoint | artifacts/rl\_models/battle\_learn\_6h/policy\_latest.pt |
| Policy model | MovePolicyNet |
| Supporting evaluator | NeuralEvaluationNet |
| Candidate evaluator | Stockfish |
| Latest checked battle run | artifacts/battle\_runs/battle\_learn\_10h |
| Latest checked match | 323 |
| Latest played engine accuracy | 96.61% |
| Latest raw model accuracy | 77.76% |

