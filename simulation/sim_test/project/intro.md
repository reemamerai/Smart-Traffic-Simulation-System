# Smart Traffic Signal Control System

## Project Overview

This is a graduation project that combines **computer vision** with **traffic simulation** to build a smart, adaptive traffic signal control system.

The system has two independent parts that connect through a shared data format:

1. **Video Analysis / YOLO Module** — counts vehicles in real traffic footage and maps them to intersection directions.
2. **Traffic Simulation / Smart Control Module** — simulates a 4-way intersection in discrete time and evaluates four different signal control strategies.

---

## Part 1: Video Analysis / YOLO Module

### Input
- A video file of a real intersection filmed from above or at an angle.
- The video should clearly show all four approach directions.

### Processing Steps
1. Each frame is passed through a **YOLOv8** object detection model.
2. YOLO detects all vehicles (cars, trucks, buses, motorcycles) in the frame.
3. Each detected vehicle is assigned a **bounding box** and a class label.
4. Vehicles are mapped to one of four zones based on their position in the frame.

### Zone Division (N / S / E / W)
The frame is divided into four spatial regions corresponding to the four road approaches:
- **North (N)** — top portion of the frame
- **South (S)** — bottom portion of the frame
- **East (E)** — right portion of the frame
- **West (W)** — left portion of the frame

Each bounding box center is checked against these regions to determine which lane the vehicle belongs to.

### Output JSON Format
After processing, the module outputs vehicle counts per direction in a structured JSON format:

```json
{
  "N": 5,
  "S": 2,
  "E": 9,
  "W": 3
}
```

This JSON can feed directly into the simulation module as arrival rates or initial queue lengths.

### Main Libraries Used
| Library | Purpose |
|---|---|
| `ultralytics` | YOLOv8 inference |
| `opencv-python` | Frame extraction, zone drawing |
| `numpy` | Array operations |
| `json` | Output serialisation |

---

## Part 2: Traffic Simulation / Smart Traffic Control Module

### Intersection Model

The simulation models a **single 4-way intersection** operating in discrete time (each step = one time unit). The intersection has:
- **Four approach queues** (N, S, E, W) — FIFO, one car departs per green step.
- **Four traffic lights** — N/S always paired together, E/W always paired together.
- **One active axis at a time** — either NS is green and EW is red, or vice versa.
- A **yellow transition phase** between every green flip.

### Queue-Based Logic

Each simulation timestep runs this sequence:

1. New cars **arrive** stochastically (Bernoulli trial per direction).
2. New cars are **enqueued** in their lane's FIFO queue.
3. The active **controller** decides whether to keep or switch the green axis.
4. The intersection **ticks**: one car departs from each green lane (if the queue is non-empty).
5. **Metrics** are recorded: queue lengths, departures, wait times.

### Controllers

Four signal control strategies are implemented, all sharing the same interface (`update(intersection, time)`):

#### 1. Fixed Controller (`FixedController`)
- Cycles through four phases on a strict timer: NS green → NS yellow → EW green → EW yellow.
- **Ignores queues entirely.** Green time is split equally regardless of traffic.
- Acts as the **baseline** for comparison.
- Parameters: `green_duration`, `yellow_duration`.

#### 2. Rule-Based Controller (`RuleBasedSmartController`)
- Monitors NS and EW queue lengths every step.
- Applies three rules in order:
  1. If `green_timer < min_green` → keep green (prevents flickering).
  2. If `green_timer >= max_green` → force switch (prevents starvation).
  3. If `other_queue − current_queue >= switch_threshold` → switch (relieve pressure).
- Otherwise → keep green.
- Parameters: `min_green`, `max_green`, `yellow_duration`, `switch_threshold`.

#### 3. Fuzzy Logic Controller (`FuzzyLogicTrafficController`)
- Maps queue lengths to linguistic levels: **LOW** (0–3), **MEDIUM** (4–8), **HIGH** (9+).
- Uses a **rule table** indexed by `(current_level, other_level)` to compute a fraction of `max_green`:
  - HIGH vs LOW → extend by 1.4×
  - LOW vs HIGH → cut to 0.4× (switch quickly)
  - Balanced → use default duration
- This produces **proportional, smooth** decisions rather than hard binary switches.
- Parameters: `min_green`, `max_green`, `yellow_duration`.

#### 4. Q-Learning Controller (`QLearningTrafficController`)
- Uses **tabular Q-learning** (reinforcement learning) — no neural networks needed.
- **State space**: (ns_level, ew_level) — 3 × 3 = 9 states.
- **Actions**: `SET_NS` or `SET_EW` (absolute axis selection, not relative keep/switch).
- **Q-table**: 9 states × 2 actions = 18 entries.

### How Q-Learning Works in This Project

The agent interacts with the simulation over many training episodes:

1. At each eligible step (when `green_timer >= min_green`), the agent **observes the state** (discretised NS and EW queue levels).
2. It **chooses an action** via **epsilon-greedy**: explore randomly with probability ε, or exploit the best known Q-value.
3. The intersection executes the action.
4. The training loop **computes the reward** and calls `update_q_value()`.

The Bellman update rule:

```
Q(s, a) ← Q(s, a) + α · [r + γ · max Q(s', a') - Q(s, a)]
```

Where:
- `α` (alpha) = learning rate — how fast Q-values change.
- `γ` (gamma) = discount factor — how much future rewards matter.
- `r` = reward for this step.
- `s'` = next observed state.

### Reward Function

```
reward = -total_queue + 2 × cars_cleared_this_step
```

- **Queue penalty** (`-total_queue`): discourages idle waiting.
- **Throughput bonus** (`+2 × cleared`): rewards actually moving cars. The ×2 coefficient means clearing one car matters more than removing two cars from the queue passively.

### How Training Works

Training is handled by `experiments/train_q_learning.py`:

- **Episodes**: 3000 training episodes, each 200 steps.
- **Multi-scenario**: each episode randomly picks from four traffic patterns (balanced, heavy-EW, heavy-NS, low traffic). This forces the agent to visit all 9 states and learn a general policy.
- **Epsilon decay**: starts at 0.9 (mostly random) and decays exponentially to 0.05 (mostly greedy) using:
  ```
  ε(ep) = ε_end + (ε_start − ε_end) × exp(−rate × ep)
  ```
- After training, the Q-table is saved to `experiments/q_table.json` and loaded at run-time.

### Metrics Measured

For every simulation run, the following metrics are collected:

| Metric | Description |
|---|---|
| Average wait time | Mean timesteps a car spends waiting before departing |
| Max wait time | Worst single wait time across all cars |
| Throughput | Cars cleared per simulation step |
| Average queue length | Mean total cars waiting across all timesteps |
| Queue per direction | Per-direction breakdown (N, S, E, W) |
| Cars left in queue | Cars still waiting when simulation ends |

---

## Database

### What Is Stored

Results from every simulation run are stored in **SQLite** (`experiments/results/traffic_simulation.db`) across three tables:

| Table | Contents |
|---|---|
| `simulation_runs` | One row per run: timestamp, scenario name, controller names |
| `summary_metrics` | Final aggregate metrics per run (avg wait, throughput, etc.) |
| `timeseries_metrics` | Per-timestep queue data for every controller in that run |

### Why SQLite

- Zero setup — no database server needed, just a single `.db` file.
- Supports multiple runs accumulating in the same file.
- Results can be queried by `run_id` or `controller` for selective plotting.
- Works cross-platform without any extra dependencies.

---

## Graphs

### What Graphs Are Generated

`experiments/plot_results.py` generates two figures from the SQLite database:

**Figure 1 — Summary Bar Charts (2×2 grid):**
- Average wait time per controller
- Average queue length per controller
- Throughput (cars/step) per controller
- Cars left in queue per controller

**Figure 2 — Time-Series Line Charts (2×2 grid):**
- Total queue over simulation time
- North-South axis queue over time
- East-West axis queue over time
- Cumulative cars passed over time

Saved as PNG files in `experiments/results/plots/`.

### How Graphs Help Compare Controllers

- **Bar charts** give an immediate summary: which controller cleared more cars, which had shorter waits.
- **Line charts** reveal behaviour over time: does a controller let queues build up early? Does it stabilise? Does one axis get starved?
- Controller colours are consistent across all charts (amber = Fixed, blue = Fuzzy, green = Rule-based, purple = Q-learning).

---

## File / Folder Structure

```
project/
│
├── simulation/                  # Core simulation objects
│   ├── car.py                   # Car dataclass (arrival/departure tracking)
│   ├── traffic_light.py         # TrafficLight state machine (RED/YELLOW/GREEN)
│   ├── intersection.py          # 4-way intersection with queues and lights
│   ├── generator.py             # Stochastic car arrival generator
│   ├── metrics.py               # Statistics collector
│   └── simulator.py             # Main simulation loop (assembles all components)
│
├── controllers/                 # Pluggable signal control strategies
│   ├── fixed_controller.py      # Blind fixed-timer controller
│   ├── rule_based_controller.py # Queue-aware threshold controller
│   ├── fuzzy_controller.py      # Fuzzy logic controller
│   └── q_learning_controller.py # Q-learning RL controller
│
├── experiments/                 # Runners, training, analysis, and data
│   ├── run_fixed_simulation.py        # Run fixed controller on 3 scenarios
│   ├── run_smart_simulation.py        # Run rule-based controller
│   ├── run_compare_fixed_vs_smart.py  # Side-by-side comparison
│   ├── train_q_learning.py            # Q-table training pipeline
│   ├── run_visual_simulation.py       # Pygame interactive visualiser
│   ├── csv_export.py                  # Export results to CSV
│   ├── db.py                          # SQLite interface
│   ├── plot_results.py                # Matplotlib chart generator
│   ├── q_table.json                   # Saved Q-table (loaded at runtime)
│   └── results/
│       ├── traffic_simulation.db
│       ├── results_summary.csv
│       ├── results_timeseries.csv
│       └── plots/
│
└── intro.md                     # This file
```

---

## How to Run the Project

### 1. Install Dependencies

```bash
pip install pygame matplotlib ultralytics opencv-python
```

### 2. Run a Quick Fixed vs Smart Comparison (no display needed)

```bash
python -m experiments.run_compare_fixed_vs_smart
```

### 3. Train the Q-Learning Agent

```bash
python -m experiments.train_q_learning
```

This saves the learned Q-table to `experiments/q_table.json`.

### 4. Launch the Interactive Visualiser

```bash
python -m experiments.run_visual_simulation
```

Controls: `SPACE` pause, arrow keys adjust speed, `R` restart, `G` show graphs, `ESC` quit.

### 5. Generate Charts from Saved Results

```bash
python -m experiments.plot_results
```

Charts are saved to `experiments/results/plots/`.

---

## Future Improvements

- **Multi-intersection network**: extend from a single intersection to a grid of coordinated lights.
- **Real-time YOLO integration**: pipe live detection counts directly into the simulation as arrival rates.
- **Deep Q-Network (DQN)**: replace the tabular Q-table with a neural network to handle larger, continuous state spaces.
- **Pedestrian modelling**: add pedestrian crossing phases to the traffic light cycle.
- **Accident/event scenarios**: model blocked lanes and test how each controller adapts.
- **Web dashboard**: replace the Pygame visualiser with a browser-based dashboard for easier deployment and sharing.
