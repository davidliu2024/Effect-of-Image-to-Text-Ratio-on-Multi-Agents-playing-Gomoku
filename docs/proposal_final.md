# Project Proposal: Image–Text Memory Composition and Convergence Toward Equilibrium in LLM Gomoku Agents

**Course:** Game Theory
**Model:** Claude Opus 4.8 (`claude-opus-4-8`), called through a Python Pi client
**Estimated budget:** ~2,650 agent API calls, ≈ $25 with prompt caching (≈ $55 without)

---

## 1. Problem Statement

Large language models (LLMs) are increasingly deployed as agents in strategic settings. Rather than updating their weights, they adapt *in context*: each decision is conditioned on a memory of earlier interactions. For multimodal models, that memory can be stored as **images** (rendered boards) or as **text** (lists of stones). Text is compact and easy to reason over; images preserve spatial structure, but recent work (Seo et al., 2026) finds that multimodal models tend to underuse visual evidence in context and lean on textual cues. It is not known how this affects an agent's ability to **learn toward equilibrium in an adversarial, multi-step game**.

We study this question in **freestyle Gomoku**: a two-player, zero-sum, finite extensive-form game of perfect information on a 15 × 15 board (states $S \subseteq \{0,1,2\}^{15\times15}$), with payoff $+1$ for a win, $-1$ for a loss, and $0$ for a draw.

**Research question.** *Does the ratio of image-based to text-based memory of past games, together with the detail of feedback after each game, affect whether and how quickly in-context LLM agents move toward equilibrium in repeated Gomoku?*

## 2. Purpose and Contribution

LLMs have already been evaluated as Gomoku players (Topsakal et al., 2024; Wang et al., 2025). Image and text inputs for the *current* board have been compared, and image-vs-text agent memory has been studied for GUI agents (SwitchMem, MemEye). To our knowledge, no prior work has **treated the image:text composition of an agent's episodic memory as a controlled variable and measured its effect on convergence toward equilibrium in a zero-sum board game.**

Contributions:
1. A controlled protocol that varies memory composition (0%, 50%, 100% images) for frozen, in-context LLM agents in repeated self-play Gomoku.
2. A deterministic, rule-based referee that gives verified tactical feedback (no LLM critic, so no hallucinated analysis).
3. An equilibrium-oriented evaluation (approximate exploitability) rather than the win-rate/Elo metrics typical of LLM game benchmarks.
4. A test of the visual-grounding hypothesis (Seo et al., 2026) in a sequential, adversarial setting where image and text memories carry **identical information**.

## 3. Equilibrium in This Project

### 3.1 The game's true equilibrium (reference only)
Gomoku is finite with perfect information, so backward induction guarantees a pure-strategy subgame-perfect equilibrium. Freestyle 15 × 15 Gomoku is a known first-player (Black) win, so the equilibrium outcome is "Black wins." This equilibrium cannot be computed for a board this size and is used only as a reference point: an increasing Black win rate in self-play is *consistent with* movement toward it, but is not proof of it, since White may simply be playing badly.

### 3.2 Operational definition (what we measure)
**Equilibrium = a policy that cannot be exploited.** Payoffs are win/loss/draw only; the shaped referee score (Section 4.3) is feedback for the agents and is **not** used to define equilibrium.

- **Approximate exploitability** of a policy $\pi$:
  $$\widehat{\text{Expl}}(\pi) = -\tfrac12\big[\bar u(\pi \text{ as Black}, B) + \bar u(\pi \text{ as White}, B)\big]$$
  where $B$ is a fixed heuristic bot acting as an approximate best responder (Timbers et al., 2020). Lower is closer to equilibrium. This is a **lower bound relative to $B$**, not exact exploitability.
- **Distance to equilibrium over learning:** the trend of $\widehat{\text{Expl}}$ and of tactical errors across learning games.
- **Optional meta-game** (if budget allows): a color-averaged payoff matrix $M_{ij} = \tfrac12[u(\pi_i \text{ as Black}, \pi_j) + u(\pi_i \text{ as White}, \pi_j)]$ among final checkpoints. $M$ is skew-symmetric, so the game has value 0. We solve for its Nash equilibrium with the minimax LP and report NashConv.

## 4. Experimental Setup

### 4.1 Roles

| Role | Implemented by | Responsibility |
|---|---|---|
| **Agent A, Agent B** | Claude Opus 4.8 (one API call per move) | Choose moves; report a confidence level |
| **Referee (R)** | Python script | Validates moves, detects wins and the draw cap, scores tactics, writes the post-game report |
| **Historian (H)** | Python script | Stores all records; builds each agent's memory block according to the condition |
| **Heuristic bot (B)** | Python script | Fixed opponent for evaluation |

**Definition of an agent.** An agent = model + fixed system prompt + **its memory**. Every API call is **stateless**: the prompt is rebuilt from scratch on each move, and there is no running conversation. Learning means *writing* to memory; evaluation means *reading* memory without writing to it. A policy checkpoint $\pi_t$ is fully specified by (model ID, prompt version, settings, memory after game $t$) and is saved to disk, so it can be re-evaluated later.

Agents A and B are separate agents with separate memories, assigned the same condition, and they **alternate colors every game**.

### 4.2 What the agent sees on each move

```
[system]   Rules (freestyle, five or more wins), coordinates A–O × 1–15,
           output format                                 ─┐ fixed during a game:
[memory]   K = 4 past games (Section 4.4)                 ─┘ cached
[current]  Your color; current game as an ORDERED move list
           plus an ordered list of stones                ← same format in all conditions
[ask]      Call play_move(coord, confidence)
```

- The **current game** is always shown in the same text format in every condition, so the conditions differ **only** in memory of past games.
- Output is forced through a tool call `play_move(coord: str, confidence: float ∈ [0,1])`, with thinking off and `max_tokens ≈ 100`.
- **Illegal or unparseable move:** one retry, then a random legal move, logged as an illegal move.
- Temperature 0.7, so that repeated games differ.

### 4.3 Referee: rules and scoring

**Payoff (used for equilibrium):** win $+1$, loss $-1$, draw $0$.

**End of game and cap:** the game ends only when a player makes five or more in a row. There is **no adjudication**: a player who reaches an unstoppable position (an open four, or a double four) must still play the winning stone, and an agent that fails to do so has made a missed win. If no one makes five within **30 stones** (15 per player), the game is a draw. A short cap keeps costs down but may produce many draws; the pilot (Section 7) checks the draw rate.

**Pattern definitions** (checked in all 4 directions; the board edge counts as a blocking stone; patterns are defined by what they can become in one move):

| Pattern | Definition | Example |
|---|---|---|
| Five | five or more in a row | `XXXXX` |
| Open four | four in a row with both ends empty | `_XXXX_` |
| Four (closed/gapped) | exactly one way to make five | `XXXX|`, `XX_XX` |
| Open three | one move makes an open four | `_XXX_`, `_X_XX_` |

**Shaped score (feedback for the agent only).** Each item is counted when it is **created** or **missed**, not re-counted every turn:

| Event | Points |
|---|---|
| Win / loss | +20 / −20 |
| Missed win (could have made five this move) | −15 |
| Missed block (left the opponent's four open; the opponent could make five) | −10 |
| Unanswered open three (the opponent then made an open four) | −5 |
| Open four created | +10 |
| Double threat created (four-three, three-three, four-four) | +10 |
| Open three created | +5 |

**Post-game report**, depending on the feedback condition:
- **R-Total:** final score and result only.
- **R-Detail:** the score broken down by item, with move numbers and coordinates (e.g. *"Move 29: missed win at K11"*).

### 4.4 Historian: memory of past games

Memory holds the agent's **K = 4 most recent games**. Slots are filled one at a time after each learning game, so learning games 1–4 are played with 0, 1, 2 and 3 slots filled. Since there are exactly 4 learning games, memory is full at evaluation and contains **every** learning game; no game is ever dropped. Each slot contains:
1. **That game's final board**, as either a **JPEG** (512 px, coordinate labels A–O and 1–15, winning line highlighted) or a **list of stones** (`Black: H8, I9, … | White: H9, …`, winning line listed). The two formats hold identical information.
2. **An outcome label:** your color, winner, number of moves.
3. **The referee's report** (R-Total or R-Detail).

**Image ratio conditions (H):**

| Condition | Image slots out of 4 | Slot order |
|---|---|---|
| H-Text (0%) | 0 | — |
| H-Mixed (50%) | 2 | alternating image and text, in a different order each replicate |
| H-Image (100%) | 4 | — |

Alternating the image and text slots prevents a confound between format and recency, i.e. the newest games always being in one format.

### 4.5 Conditions and replication
- **Factors:** 3 memory conditions (H) × 2 feedback conditions (R) = **6 conditions**.
- **Replicates:** 2 independent runs per condition with fixed seeds, giving **12 runs**.
- **Openings:** every game starts with 2 pre-placed stones (one Black, one White) taken from hand-checked lists of balanced openings. There are two separate lists:
  - **Learning openings:** 2 per run, chosen from `LEARNING_OPENINGS` by the replicate's seed. Each opening is played **twice in a row with the colors swapped** (learning game `g` uses opening `g // 2`), so each agent plays every learning opening as both Black and White.
  - **Evaluation openings:** a fixed set of 2 `EVAL_OPENINGS`, **identical for every agent, condition, replicate and the baseline**, and never used in learning (a held-out test). Each is played once as Black and once as White.
- **Common random numbers:** within a replicate, all 6 conditions face the same learning openings and the same bot tie-breaks, so comparisons between conditions are paired. Seeds depend on `rep` only, not on the condition.

## 5. Procedure (Finite State Machine)

The experiment is a **main state machine** (States 0–9) that calls a **game sub-machine** (States 10–14) whenever a game is played. Before entering State 10, the calling state sets the players, colors, opening, phase, and a **return state**. When the game ends, State 14 transitions back to that return state.

**Variables**

| Variable | Meaning | Range |
|---|---|---|
| `c` | condition index (H rule × R rule) | 0–5 |
| `rep` | replicate index | 0–1 |
| `b` | baseline game counter | 0–8 |
| `g` | learning game counter | 0–4 |
| `a` | evaluation agent (A or B) | A, B |
| `e` | evaluation game counter for agent `a` | 0–4 |
| `n` | stones on the board in the current game | 0–30 |
| `mover` | color to move | Black, White |

**Invariant:** agent memory is written **only in State 4**. Every other state reads memory but never changes it.

### Main machine

**State 0: Initialize experiment**
- Load the settings (model ID, prompt version, temperature 0.7, K = 4, image size 512 px, cap = 30 stones).
- Build the 6 conditions from H ∈ {H-Text, H-Mixed, H-Image} × R ∈ {R-Total, R-Detail}.
- Load two fixed lists of balanced 2-stone openings: `LEARNING_OPENINGS` and the 2 `EVAL_OPENINGS` (no overlap between them).
- Create the baseline agent π₀ with empty memory.
- Set `b ← 0`.
- Transition to State 1.

**State 1: Baseline evaluation**
- If `b < 8`, then:
  - If `b` is even, then π₀ plays Black and the heuristic bot plays White; else π₀ plays White and the bot plays Black.
  - Set opening = `EVAL_OPENINGS[(b // 2) mod 2]`, phase = `baseline`, return state = State 1. (Each evaluation opening is played twice as each color, matching the evaluation games.)
  - Set `b ← b + 1`, and transition to State 10.
- Else set `c ← 0` and `rep ← 0`, and transition to State 2.

**State 2: Start a run**
- Create Agent A and Agent B, each with empty memory, assigned condition `c`.
- Set the random seeds from `rep` only (one generator per source of randomness), and choose 2 learning openings from `LEARNING_OPENINGS` with the openings generator. Every condition in replicate `rep` gets the same 2 openings.
- Set `g ← 0`.
- Transition to State 3.

**State 3: Learning game setup**
- If `g < 4`, then:
  - If `g` is even, then Agent A plays Black and Agent B plays White; else Agent B plays Black and Agent A plays White.
  - Freeze both agents' memories for this game.
  - Set opening = learning opening `g // 2` (games 0–1 use the first opening, games 2–3 the second, with colors swapped between the pair), phase = `learning`, return state = State 4.
  - Transition to State 10.
- Else set `a ← A` and `e ← 0`, and transition to State 5.

**State 4: Learning update (the learning step)**
- For each of Agent A and Agent B:
  - Add the game just played to memory as one slot: the final board as a JPEG or a stone list (according to H and the slot-alternation rule), plus the outcome label, plus the referee report (R-Total or R-Detail according to R).
  - If memory holds more than K = 4 slots, then remove the oldest slot.
- Save a checkpoint of both memories and the settings.
- Set `g ← g + 1`.
- Transition to State 3.

**State 5: Evaluation game setup**
- Agent `a`'s memory stays frozen. Nothing is written to it during evaluation.
- If `e < 4`, then:
  - If `e` is even, then agent `a` plays Black and the heuristic bot plays White; else agent `a` plays White and the bot plays Black.
  - Set opening = `EVAL_OPENINGS[e // 2]` (each evaluation opening is played once as Black and once as White), phase = `eval`, return state = State 6.
  - Transition to State 10.
- Else if `a = A`, then set `a ← B` and `e ← 0`, and transition to State 5.
- Else transition to State 7.

**State 6: Evaluation record**
- Log the game result for agent `a` (already written by State 13). Do **not** write to memory.
- Set `e ← e + 1`.
- Transition to State 5.

**State 7: Next run**
- Set `rep ← rep + 1`.
- If `rep < 2`, then transition to State 2.
- Else set `rep ← 0` and `c ← c + 1`:
  - If `c < 6`, then transition to State 2.
  - Else transition to State 8.

**State 8: Perception check**
- Show the agent 10 board JPEGs and ask it to transcribe each one as a stone list (~20 calls).
- Log the results to `perception.jsonl`.
- Transition to State 9.

**State 9: Terminate**
- Save all logs (`moves.jsonl`, `games.jsonl`, `perception.jsonl`) and checkpoints.
- Stop.

### Game sub-machine

**State 10: Game start**
- Create an empty 15 × 15 board, and place the opening stones.
- Set `n ←` number of opening stones.
- If `n` is even, then `mover ← Black`; else `mover ← White`.
- Transition to State 11.

**State 11: Choose a move**
- If the mover is an LLM agent, then:
  - Build a **stateless** prompt: system rules + the agent's frozen memory (cached) + the current game as an ordered move list and a stone list.
  - Call `play_move(coord, confidence)`.
  - If the move is illegal or unparseable, then retry once. If it is still illegal, then play a random legal move and mark it as a fallback.
- Else the heuristic bot chooses the move (no API call).
- Log the move, confidence, legality flags, tokens and cost to `moves.jsonl`.
- Transition to State 12.

**State 12: Place stone and check**
- Place the stone, and set `n ← n + 1`.
- If the mover has five or more in a row, then winner ← mover, and transition to State 13.
- Else if `n = 30`, then result ← draw, and transition to State 13.
- Else switch `mover` to the other color, and transition to State 11.

**State 13: Referee analysis**
- The referee analyzes the full ordered move list:
  - the outcome u ∈ {+1, 0, −1} for each player,
  - missed wins, missed blocks and unanswered open threes (with move numbers),
  - the first move (if any) at which each player had an unstoppable position, and whether that player then converted it into five,
  - patterns created, the shaped score, and the report text in both R-Total and R-Detail form.
- Write one row per player to `games.jsonl`, tagged with the phase (`baseline`, `learning` or `eval`).
- Transition to State 14.

**State 14: Return**
- Transition to the return state set by the calling state (State 1, State 4 or State 6).

### Termination
The machine always terminates:
- State 1 loops at most 8 times.
- Each run passes through States 3–4 exactly 4 times and through States 5–6 exactly 8 times.
- State 7 moves to State 8 after 6 conditions × 2 replicates = 12 runs.
- Every game ends by State 12 within 30 stones.

## 6. Analysis

### 6.1 Research questions and hypotheses
- **RQ1.** Does the image:text ratio of memory affect distance to equilibrium after learning?
  - *H1:* H-Text reaches lower exploitability than H-Image, consistent with models leaning on text (Seo et al., 2026; Topsakal et al., 2024).
- **RQ2.** Does distance to equilibrium decrease over learning games, and does the rate of decrease differ by condition?
  - *H2:* R-Detail produces a faster decrease than R-Total, because it gives the agent specific mistakes to fix.
- **RQ3 (exploratory).** Does the agent's confidence predict its mistakes?

### 6.2 Metrics

| Metric | Source | Role |
|---|---|---|
| Approximate exploitability $\widehat{\text{Expl}}$ (vs. bot B) | Evaluation games | **Primary**: distance to equilibrium |
| Change from baseline: $\widehat{\text{Expl}}(\pi_0) - \widehat{\text{Expl}}(\pi_{final})$ | Baseline + evaluation | Learning gain |
| Missed wins and missed blocks per game | Referee logs, learning games | Learning curve across the 4 games |
| Unconverted winning positions: games in which a player reached an unstoppable position (open four or double four) but did not make five | Referee logs, all games | Separates *creating* a winning position from *converting* it |
| Black win rate in self-play | Learning games | Movement toward the true equilibrium (descriptive only) |
| Illegal-move rate | Logs | Data quality |
| Confidence calibration: Brier score, and correlation of confidence with referee-flagged blunders | `confidence` field | RQ3 |
| Image transcription accuracy | Perception check | Interpreting the image conditions |
| NashConv of the cross-play meta-game | Optional round-robin | Multi-agent equilibrium |

### 6.3 Statistical tests
- **RQ1:** a logistic regression (GEE, clustered by run) of evaluation outcome on H, R, and color. Bootstrap 95% confidence intervals on $\widehat{\text{Expl}}$ are computed for each **main effect** (each H level pooled over R gives 4 runs; each R level pooled over H gives 6 runs) by resampling runs. With only 2 runs per cell, CIs for single H × R cells would be meaningless, so per-cell results are reported as raw values only.
- **RQ2:** a Poisson or negative-binomial regression of tactical errors on game index × condition. RQ2 is supported if the slope differs between conditions.
- All confidence intervals are reported. With the planned sample size, only large effects are detectable, and we state this limitation explicitly.

## 7. Pilot (Go/No-Go)

Before the full run:
1. Play 4 self-play games and 4 games against the bot under one condition.
2. Measure average game length, illegal-move rate, tokens per call, cache-hit rate, and cost per game.
3. Run the perception check.
4. **Go** if the projected cost is ≤ $100, the illegal-move rate is ≤ 10%, and fewer than ~50% of games end in a draw at the 30-stone cap. If draws dominate, raise the cap to 40 stones (about +30% cost); if cost is too high, drop the R-Total condition.

## 8. Budget Estimate

Assumes ~25 stones per game on average (30-stone cap; some games end earlier with a five), ~4,000 input tokens per call (~3,000 of them cached), and ~60 output tokens per call.

| Item | Games | Agent calls |
|---|---|---|
| Shared baseline ($\pi_0$ vs. bot, on the evaluation openings) | 8 | ~100 |
| Learning: 12 runs × 4 self-play games (both sides are LLM agents) | 48 | ~1,200 |
| Evaluation: 12 runs × 2 agents × 4 games vs. bot | 96 | ~1,200 |
| Perception check + pilot | — | ~150 |
| **Total** | **152** | **~2,650** |

Cost at Opus 4.8 rates ($5 input, $0.50 cached input, $6.25 cache write, $25 output per 1M tokens) is about **$25 with caching**, or about **$55 without**. Add 10% for retries. The optional cross-play round-robin adds about $5–10.

## 9. Implementation Notes
- **Stateless calls:** use the Pi client's plain LLM-call function, not the multi-turn agent loop, so that no conversation history builds up.
- **Caching:** put `cache_control` on the system + memory block, and check for cache reads in the usage logs.
- **Checkpoints:** after every game, save memory and settings (model ID, prompt version, temperature, image size, K) with a code commit hash.
- **Parallelism:** the 12 runs are independent and can run concurrently. Within a run, games are sequential.
- **Referee tests:** 15–20 hand-built boards with known answers, including gapped fours, edge cases, and overlines.

## 10. Threats to Validity
- **Approximate exploitability** depends on the strength of bot B. It is a lower bound, not exact exploitability.
- **Non-stationary self-play:** both agents learn at the same time, so each faces a moving opponent. This is intended in a multi-agent setting, but it adds noise.
- **Small sample:** 2 replicates and 4 evaluation games per agent can detect only very large effects; interaction (H × R) effects are essentially untestable and are reported descriptively.
- **Short games:** with a 30-stone cap (15 stones per player), many games may end in draws, which compresses the outcome scale and weakens all outcome-based tests. Tactical error counts are less affected and serve as the more sensitive learning measure.
- **Perception confound:** if the model cannot read board images, H-Image measures perception rather than learning. The perception check addresses this.
- **Model dependence:** results apply to Opus 4.8 and may not generalize to other models.
- **Shaped score:** the referee's point values are a design choice. The equilibrium analysis uses only win/loss/draw payoffs.

## 11. Extensions (Future Work)
- More ratios (20%, 80%), and dynamic schedules that change the image share over learning games.
- A larger memory (K > 4), more replicates, and a full PSRO-style meta-game among all checkpoints.
- Comparison with an LLM critic, and with other models.

## 12. References
- Lanctot, M., et al. (2017). A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. *NeurIPS 2017*.
- Seo, M., Lee, M., Lee, C., Lin, W., Mirza, M. J., Tuytelaars, T., & Choi, J. (2026). Visual Grounding First, Multimodal In-context Learning Follows. *NeurIPS 2026*. arXiv:2610.30592.
- Topsakal, O., Edell, C. J., & Harper, J. B. (2024). Evaluating Large Language Models with Grid-Based Game Competitions. arXiv:2407.07796.
- Wang, X., Wu, Z., & Zhuang, B. (2025). Are Large Vision Language Models Good Game Players? arXiv:2503.02358.
- Roh, et al. (2026). Learning How to Remember: Memory Modality Selection for GUI Agents (SwitchMem). arXiv:2610.17928.
- MemEye (2026). arXiv:2605.15128.
- Hennes, D., Li, Z., Schultz, J., & Lanctot, M. (2026). Code-Space Response Oracles. *AAMAS 2026*. arXiv:2603.10098.
- Shinn, N., et al. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning. arXiv:2303.11366.
- Xu, et al. (2025). Reflection of Episodes. arXiv:2502.13388.
- Park, C., et al. (2025). Do LLM Agents Have Regret? *ICLR 2025*. arXiv:2403.16843.
- Timbers, F., et al. (2020). Approximate Exploitability: Learning a Best Response. arXiv:2004.09677.
- Allis, L. V. (1994). *Searching for Solutions in Games and Artificial Intelligence* (Gomoku solved as a first-player win).
