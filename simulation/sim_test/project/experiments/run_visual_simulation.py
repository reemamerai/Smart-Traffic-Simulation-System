# run_visual_simulation.py — عرض مرئي تفاعلي مع مقارنة المتحكمات
# وضع split-screen: left=Q/Rule/Fixed  right=Fuzzy/Rule/Q  بنفس البذرة
# تشغيل: python -m experiments.run_visual_simulation
# مفاتيح: SPACE=إيقاف/تشغيل  →=خطوة  ↑/↓=سرعة  R=إعادة  ESC=خروج

import os
import sys
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Tuple, Optional

import pygame

from simulation.generator import CarGenerator
from simulation.intersection import Intersection
from simulation.metrics import Metrics
from simulation.simulator import Simulator
from simulation.traffic_light import LightState
from controllers.fixed_controller import FixedController
from controllers.rule_based_controller import RuleBasedSmartController
from controllers.fuzzy_controller import FuzzyLogicTrafficController, get_membership
from controllers.q_learning_controller import QLearningTrafficController
from experiments.train_q_learning import load_q_table
from experiments.csv_export import export_run_results
from experiments.db import init_db, insert_run, insert_summary, insert_timeseries_batch
from experiments import plot_results as _plot_module


# =============================================================================
# GRAPH HELPER
# =============================================================================

def show_graphs_for_latest_run() -> None:
    """رسم مخططات آخر تشغيل محفوظ في قاعدة البيانات (G عند شاشة المقارنة)."""
    print("[Graphs] Generating graphs for latest run...")
    try:
        import matplotlib.pyplot as plt

        # Re-use plot_results helpers directly — no subprocess needed.
        run_id = _plot_module.resolve_run_id(None)   # None → latest
        print(f"[Graphs] Using run_id={run_id}")

        summary = _plot_module.load_summary_data(run_id)
        ts_data = _plot_module.load_timeseries_data(run_id, summary["scenario_name"])

        _plot_module._apply_presentation_style()
        plots_dir = _plot_module._ensure_plots_dir()

        _plot_module.plot_summary_bars(summary, plots_dir)
        if ts_data:
            _plot_module.plot_timeseries_lines(ts_data, plots_dir)

        print(f"[Graphs] Plots saved to: {plots_dir}")
        plt.show()   # opens the matplotlib window; blocks until closed

    except SystemExit:
        # resolve_run_id() calls sys.exit() when the DB is empty — catch it
        # so the simulation window stays open.
        print("[Graphs] No runs found in the database. "
              "Run a simulation first, then press G again.")
    except Exception as _graph_err:
        print(f"[Graphs] Error generating graphs: {_graph_err}")


# =============================================================================
# CONFIGURATION  ← edit this block to configure your demo
# =============================================================================

# ── Controller and scenario ───────────────────────────────────────────────────
MODE              = "fuzzy"   # starting mode when DEMO_SEQUENCE_MODE = False
PRESENTATION_MODE = True      # True → start at slow cinematic speed

ARRIVAL_RATES = {"N": 0.2, "S": 0.2, "E": 0.5, "W": 0.5}   # heavy E/W
SEED          = 42
TOTAL_STEPS   = 200

# ── Demo sequence ─────────────────────────────────────────────────────────────
#
# When True: automatically runs Fixed → Smart → comparison screen.
# When False: single-controller mode with M key toggling.
#
DEMO_SEQUENCE_MODE = True

# ── Smart Decision Pause ───────────────────────────────────────────────────────
#
# When True: the simulation auto-pauses whenever the smart controller decides
# to switch phase.  A large overlay explains WHY the switch happened.
# Press SPACE to dismiss the overlay and resume.
# Set to False to run without interruptions.
#
SMART_DECISION_PAUSE = True

# ── Split-screen mode ─────────────────────────────────────────────────────────
#
# When True: open a side-by-side window running Fixed (left) and Smart (right)
# simultaneously with the SAME seed so the comparison is perfectly fair.
# The regular demo sequence is skipped in this mode.
#
SPLIT_SCREEN_MODE = True

# Scale factor: each panel is drawn at SIM_W × SIM_H then shrunk by this ratio.
# 0.65 gives 520 × 373 px per panel — fits on a 1366-px wide screen.
_SPLIT_SCALE     = 0.65
SIM_W = 800
SIM_H = 800
_SPLIT_PANEL_W   = int(SIM_W  * _SPLIT_SCALE)          # 520
_SPLIT_PANEL_H   = int(SIM_H  * _SPLIT_SCALE)          # 373
_SPLIT_LABEL_H   = 42    # header bar height ("FIXED CONTROLLER" / "SMART CONTROLLER")
_SPLIT_GAP       = 4     # pixel gap / divider between the two panels
_SPLIT_METRICS_H = 88    # bottom metrics bar height (simplified — fewer rows)
_SPLIT_WIN_W     = _SPLIT_PANEL_W * 2 + _SPLIT_GAP     # 1044
_SPLIT_WIN_H     = _SPLIT_LABEL_H + _SPLIT_PANEL_H + _SPLIT_METRICS_H  # 521

# Frames to show the "Switching to Smart…" transition screen (30 FPS × 3 s)
TRANSITION_FRAMES = 90

# ── Timing ────────────────────────────────────────────────────────────────────
RENDER_FPS         = 30
STEP_FRAMES_SLOW   = 75     # presentation mode default (0.4 steps/sec — readable pace)
STEP_FRAMES_NORMAL = 20     # normal mode default       (1.5 steps/sec)
STEP_FRAMES_MIN    =  5     # ↑ key ceiling
STEP_FRAMES_MAX    = 120    # ↓ key floor
STEP_FRAMES_DELTA  =  5     # increment per key press

# ── Sub-phase boundaries (fraction of one step cycle) ────────────────────────
PHASE_MOVE_END  = 0.65   # MOVE  : 0 % → 65 %
PHASE_QUEUE_END = 0.82   # QUEUE : 65 % → 82 %
                          # LIGHT : 82 % → 100%

# ── Light glow ────────────────────────────────────────────────────────────────
GLOW_FRAMES       = 28
GLOW_RADIUS_OUTER = 26
GLOW_RADIUS_INNER = 10

# ── Congestion and overflow ───────────────────────────────────────────────────
CONGESTION_THRESHOLD  = 5   # cars in one direction to show the banner
OVERFLOW_LABEL_MINQ   = MAX_DRAW_CARS = 8   # show "+N more" label above this

# ── Passing car speed ─────────────────────────────────────────────────────────
PASSING_PX_PER_FRAME = 3.5

# ── Controller parameters ─────────────────────────────────────────────────────
FIXED_GREEN       = 10
FIXED_YELLOW      = 3
SMART_MIN_GREEN   = 6
SMART_MAX_GREEN   = 18
SMART_YELLOW      = 3
SMART_THRESHOLD   = 3
FUZZY_MIN_GREEN   = 5
FUZZY_MAX_GREEN   = 20
FUZZY_YELLOW      = 3
Q_MIN_GREEN       = 5
Q_MAX_GREEN       = 20
Q_YELLOW          = 3

# Path to the best trained Q-table produced by run_experiments.py.
# Visual simulation always loads this file — no training happens at runtime.
Q_TABLE_PATH = os.path.join(os.path.dirname(__file__), "q_table_best.json")

# ── اختيار المتحكمَين في split-screen ────────────────────────────────────────
# LEFT_CONTROLLER  : "fixed" | "rule" | "q"
# RIGHT_CONTROLLER : "rule"  | "fuzzy" | "q"
LEFT_CONTROLLER  = "fixed"       # options: "fixed", "rule", "q"
RIGHT_CONTROLLER = "rule"   # options: "rule", "fuzzy", "q"

# ── سيناريو الحادث ────────────────────────────────────────────────────────────
# ENABLE_ACCIDENT_SCENARIO: False = تشغيل نظيف، True = تفعيل منطق الحادث.
# SCENARIO_MODE: "normal" = تشغيل تفاعلي (مفتاح A)، "accident" = سيناريو مبرمج.
ENABLE_ACCIDENT_SCENARIO = False

SCENARIO_MODE       = "normal"    # "normal" | "accident"  (only used when ENABLE=True)
ACCIDENT_DIRECTION  = "E"         # road arm where the crash occurs ("N","S","E","W")
ACCIDENT_START_STEP = 25          # simulation step at which accident begins
SNAPSHOT_DIR        = "snapshots" # folder where the auto-captured screenshot is saved

# ── Scripted scenario timing (frames at RENDER_FPS = 30) ─────────────────────
# Each constant controls exactly one phase of the cinematic accident sequence.
# Adjust these numbers to tune the pacing for your presentation.
_FLASH_FRAMES     = 20    # 0.67 s — red screen flash at the moment of impact
_HANDLING_FRAMES  = 90    # 3 s   — ambulance dwells at crash (snapshot here)
_EMAIL_FRAMES     = 120   # 4 s   — simulated email alert overlay is visible
_RECOVERY_FRAMES  = 90    # 3 s   — "traffic restored" message duration


# =============================================================================
# LAYOUT CONSTANTS
# =============================================================================

SIM_W,  SIM_H = 800, 575
STATUS_W       = 248
SCREEN_W       = SIM_W + STATUS_W + 4
SCREEN_H       = 700

CX, CY    = 400, 275
ROAD_HALF = 60
LANE_HALF = ROAD_HALF // 4   # 15 px

LANE_CX: Dict[str, int] = {
    "N": CX + LANE_HALF,
    "S": CX - LANE_HALF,
    "E": CY + LANE_HALF,
    "W": CY - LANE_HALF,
}

CAR_LONG  = 28
CAR_SHORT = 16
CAR_GAP   = 8
STOP_GAP  = 14
REMOVE_THRESHOLD = -(ROAD_HALF + 45)

# Traffic light geometry — larger bulbs, placed further from the intersection
LIGHT_R        = 12           # bulb radius: larger for visibility (was 10)
LIGHT_SP       = LIGHT_R * 2 + 4
# How far each light sits along its road arm, measured from the stop line.
# LIGHT_ARM_DIST = distance from stop line going outward along the road.
# LIGHT_SIDE_OFF = distance from road edge to mount the light on the shoulder.
LIGHT_ARM_DIST = 75           # px beyond stop line (was 34 — much more visible now)
LIGHT_SIDE_OFF = 15           # px beyond road edge

STATUS_X   = SIM_W + 8
STATUS_PAD = 6
STATUS_CX  = STATUS_X + (STATUS_W - STATUS_PAD) // 2

BAR_MAX_W  = STATUS_W - STATUS_PAD * 2 - 44
BAR_SCALE  = 15
WRAP_CHARS = 30

# Timer box geometry (top-left of sim area) — taller to fit big countdown number
TIMER_X, TIMER_Y = 10, 10
TIMER_W, TIMER_H = 230, 115

# مواضع تسميات الطابور — الكتف المعاكس للإشارة لتجنب التداخل.
_QUEUE_LABEL_POS: Dict[str, Tuple[int, int]] = {
    "N": (CX - ROAD_HALF - 5,  CY - ROAD_HALF - 18),   # (335, 197) left of N road
    "S": (CX + ROAD_HALF + 6,  CY + ROAD_HALF + 14),   # (466, 349) right of S road
    "E": (CX + ROAD_HALF + 6,  CY - ROAD_HALF + 10),   # (466, 225) upper E arm
    "W": (CX - ROAD_HALF - 62, CY + ROAD_HALF - 26),   # (278, 309) lower W arm
}


# =============================================================================
# COLOURS
# =============================================================================

C_BG          = ( 20,  22,  36)
C_ROAD        = ( 55,  58,  70)
C_INTERSECT   = ( 48,  50,  62)
C_CENTER_LINE = (200, 180,  40)
C_EDGE_LINE   = (170, 170, 185)
C_STOP_LINE   = (210, 210, 215)

C_CAR: Dict[str, tuple] = {
    "N": ( 70, 160, 255),
    "S": (255, 135,  55),
    "E": ( 65, 200, 100),
    "W": (200,  80, 195),
}
C_CAR_BORDER: Dict[str, tuple] = {
    "N": ( 30,  85, 170),
    "S": (175,  65,  10),
    "E": ( 20, 130,  50),
    "W": (140,  30, 140),
}

_BRIGHT: Dict[LightState, tuple] = {
    LightState.RED:    (225,  45,  45),
    LightState.YELLOW: (235, 195,  30),
    LightState.GREEN:  ( 45, 200,  75),
}
_DIM: Dict[LightState, tuple] = {
    LightState.RED:    ( 75,  15,  15),
    LightState.YELLOW: ( 75,  65,  12),
    LightState.GREEN:  ( 12,  60,  20),
}
_GLOW_COLOR: Dict[LightState, Tuple[int, int, int]] = {
    LightState.RED:    (255,  60,  60),
    LightState.YELLOW: (255, 220,  50),
    LightState.GREEN:  ( 60, 230, 100),
}
C_LIGHT_BOX = ( 28,  28,  38)

C_TEXT        = (225, 225, 230)
C_TEXT_DIM    = (115, 115, 135)
C_PANEL_BG    = ( 14,  14,  24)
C_STATUS_BG   = ( 18,  20,  32)
C_DIVIDER     = ( 45,  45,  65)
C_LABEL       = (165, 165, 185)
C_SMART_MODE  = ( 90, 210,  90)
C_FUZZY_MODE  = (110, 160, 245)   # blue-ish accent for Fuzzy Controller
C_Q_MODE      = (185, 100, 245)   # purple accent for Q-Learning Controller

# ألوان مستويات الضبابية: LOW=أخضر، MEDIUM=عنبري، HIGH=أحمر
_C_FUZZY_LOW    = ( 80, 185,  80)
_C_FUZZY_MEDIUM = (230, 190,  50)
_C_FUZZY_HIGH   = (210,  75,  75)

# ألوان الإجراء: extend=أخضر، keep=أبيض، switch=عنبري
_C_ACTION_EXTEND = ( 50, 215,  80)
_C_ACTION_KEEP   = (200, 200, 215)
_C_ACTION_SWITCH = (230, 190,  50)
C_FIXED_MODE  = (210, 160,  70)
C_AXIS_ACTIVE = ( 50, 215,  80)
C_AXIS_IDLE   = ( 50,  50,  68)
C_RUNNING     = ( 75, 205,  75)
C_PAUSED      = (245, 200,  50)
C_DONE        = (100, 225, 100)

C_PHASE_MOVE  = ( 80, 140, 240)
C_PHASE_QUEUE = (230, 190,  50)
C_PHASE_LIGHT = (220, 220, 220)
C_PHASE_DIM   = ( 40,  40,  58)

C_CONGESTION_TEXT = (255, 240, 100)

# Timer box
C_TIMER_BG    = ( 10,  12,  22, 200)   # RGBA — drawn on SRCALPHA surface
C_TIMER_BORDER= ( 60,  65,  90)
C_TIMER_GREEN = ( 50, 215,  80)
C_TIMER_YELLOW= (235, 195,  30)
C_TIMER_BAR   = ( 38,  42,  62)        # unfilled bar track

# Comparison screen
C_COMP_BG       = (  8,   9,  18, 235)
C_COMP_PANEL    = ( 22,  24,  40)
C_COMP_HEADER   = ( 28,  30,  50)
C_COMP_ROW_ALT  = ( 18,  20,  34)
C_COMP_FIXED    = (210, 160,  70)
C_COMP_SMART    = ( 90, 210,  90)
C_COMP_WINNER   = ( 60, 220, 100)
C_COMP_LOSER    = (180,  60,  60)
C_COMP_TIE      = (150, 150, 170)
C_COMP_VERDICT  = (255, 230,  80)

# Transition screen
C_TRANS_BG  = ( 12,  14,  28)
C_TRANS_TEXT= (180, 230, 180)


# =============================================================================
# STEP PHASE
# =============================================================================

class StepPhase(Enum):
    """المراحل الفرعية لدورة الرسوم: MOVE=تحريك السيارات  QUEUE=نبض الطوابير  LIGHT=توهج الإشارة."""
    MOVE  = auto()
    QUEUE = auto()
    LIGHT = auto()


def current_phase(step_t: float) -> StepPhase:
    """Return the StepPhase for normalised step progress step_t ∈ [0, 1]."""
    if step_t < PHASE_MOVE_END:
        return StepPhase.MOVE
    elif step_t < PHASE_QUEUE_END:
        return StepPhase.QUEUE
    else:
        return StepPhase.LIGHT


# =============================================================================
# DEMO STATE
# =============================================================================

class DemoState(Enum):
    """حالة تسلسل العرض: RUNNING=وحيد  DEMO_FIXED/TRANS/SMART/COMPARE=تسلسل كامل."""
    RUNNING      = auto()
    DEMO_FIXED   = auto()
    DEMO_TRANS   = auto()
    DEMO_SMART   = auto()
    DEMO_COMPARE = auto()


# =============================================================================
# ACCIDENT SCENARIO STATE  (used only when SCENARIO_MODE = "accident")
# =============================================================================

class AccidentPhase(Enum):
    """آلة حالات الحادث الـ8: PRE→FLASH→APPROACHING→HANDLING→EMAIL→LEAVING→RECOVERY→DONE."""
    PRE        = auto()
    FLASH      = auto()
    APPROACHING= auto()
    HANDLING   = auto()
    EMAIL      = auto()
    LEAVING    = auto()
    RECOVERY   = auto()
    DONE       = auto()


@dataclass
class ScenarioState:
    """حالة سيناريو الحادث: المرحلة، عداد الإطارات، مسار لقطة الشاشة."""
    phase:          AccidentPhase = AccidentPhase.PRE  # starts before accident
    phase_frames:   int           = 0                  # frames in current phase
    snapshot_taken: bool          = False              # True once PNG saved
    snapshot_path:  str           = ""                 # absolute path of saved PNG


# =============================================================================
# VISUAL CAR
# =============================================================================

@dataclass
class VisualCar:
    """سيارة مرئية فقط: pos=موضع حالي، start_pos=نقطة انطلاق lerp، passing=في العبور."""
    direction: str
    pos:       float
    start_pos: float = field(default=0.0)
    passing:   bool  = field(default=False)


# =============================================================================
# AMBULANCE VEHICLE  (visual-only — no traffic physics)
# =============================================================================

@dataclass
class AmbulanceVehicle:
    """سيارة إسعاف مرئية فقط على محور الطوارئ.
    target_pos=None → حلقة مستمرة، target_pos=float → وقف عند الحادث، exiting=True → خروج."""
    axis:       str
    pos:        float
    speed:      float           = 2.8    # ~84 px/s at 30 FPS
    target_pos: Optional[float] = None   # None = loop, float = stop-here
    exiting:    bool            = False  # True → drive off-screen, no wrap


def create_ambulance(accident_direction: str) -> AmbulanceVehicle:
    """إسعاف تفاعلي: يدور على المحور الآمن حتى الإعادة (target_pos=None)."""
    axis = _EMERGENCY_ROUTE[accident_direction]
    return AmbulanceVehicle(axis=axis, pos=-50.0, target_pos=None)


def create_scenario_ambulance(accident_direction: str) -> AmbulanceVehicle:
    """إسعاف مبرمج: يتجه مباشرة إلى موقع الحادث ويتوقف (directed mode).

    Target position:
        NS axis (E/W accident) → ambulance stops at CY (intersection centre row)
        EW axis (N/S accident) → ambulance stops at CX (intersection centre col)

    Args:
        accident_direction: The blocked road arm ("N", "S", "E", or "W").

    Returns:
        AmbulanceVehicle in directed mode (target_pos set to crash-adjacent px).
    """
    axis = _EMERGENCY_ROUTE[accident_direction]
    if axis == "NS":
        # Approaching from North (top of panel), stopping at intersection row.
        target = float(CY)
    else:  # "EW"
        # Approaching from West (left of panel), stopping at intersection column.
        target = float(CX)
    return AmbulanceVehicle(axis=axis, pos=-50.0, target_pos=target)


def ambulance_has_arrived(amb: AmbulanceVehicle) -> bool:
    """True إذا وصل الإسعاف إلى target_pos؛ دائماً False في وضع الحلقة."""
    if amb.target_pos is None:
        return False
    return amb.pos >= amb.target_pos


def _crash_pixel_pos(accident_direction: str) -> Tuple[int, int]:
    """مركز موقع الحادث على السطح كاملاً (70 px خارج خط التوقف)."""
    OFFSET = 70   # px from stop line into the road arm
    if accident_direction == "E":
        return (CX + ROAD_HALF + OFFSET, CY)
    elif accident_direction == "W":
        return (CX - ROAD_HALF - OFFSET, CY)
    elif accident_direction == "N":
        return (CX, CY - ROAD_HALF - OFFSET)
    else:  # "S"
        return (CX, CY + ROAD_HALF + OFFSET)


def update_ambulance(amb: AmbulanceVehicle) -> None:
    """تقدم الإسعاف إطاراً واحداً: exiting=خروج حر، directed=توقف عند الهدف، loop=تكرار."""
    if amb.exiting:
        # Exiting: drive past the target and off the far edge — no wrap.
        amb.pos += amb.speed
    elif amb.target_pos is not None:
        # Directed: advance toward target, clamp so we never overshoot.
        if amb.pos < amb.target_pos:
            amb.pos = min(amb.pos + amb.speed, amb.target_pos)
        # Already at target — stationary, nothing to do.
    else:
        # Loop: advance freely, wrap back to near edge when off far edge.
        amb.pos += amb.speed
        limit = SIM_H if amb.axis == "NS" else SIM_W
        if amb.pos > limit + 50:
            amb.pos = -50.0


# =============================================================================
# SPLIT-SCREEN SIMULATION STATE
# =============================================================================

@dataclass
class SimState:
    """حالة تشغيل واحد في split-screen: المحاكاة والتقاطع والمقاييس والمتحكم والسيارات المرئية."""
    sim:             object                         # Simulator
    intersection:    Intersection
    metrics:         object                         # Metrics
    controller:      object                         # FixedController | Smart
    ctrl_name:       str
    visual_cars:     Dict[str, List[VisualCar]]
    mode:            str
    glow_timers:     Dict[str, int] = field(
                         default_factory=lambda: {"N": 0, "S": 0, "E": 0, "W": 0})
    congestion_dirs: List[str]      = field(default_factory=list)


# =============================================================================
# MATH HELPERS
# =============================================================================

def ease_out(t: float) -> float:
    """Quadratic ease-out: fast start, smooth deceleration. Input/output ∈ [0,1]."""
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 2


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation: a at t=0, b at t=1."""
    return a + (b - a) * t


# =============================================================================
# SIMULATION SETUP
# =============================================================================

def build_simulation(mode: str):
    """بناء مكونات المحاكاة للوضع المحدد؛ يُرجع (sim, intersection, metrics, controller, name)."""
    intersection = Intersection()
    generator    = CarGenerator(arrival_rates=ARRIVAL_RATES, seed=SEED)
    metrics      = Metrics()

    if mode == "fixed":
        controller = FixedController(
            green_duration=FIXED_GREEN, yellow_duration=FIXED_YELLOW)
        name = "Fixed Controller"
    elif mode == "fuzzy":
        # FuzzyLogicTrafficController uses the same interface as the others.
        # verbose=False suppresses per-step console prints during visual mode.
        controller = FuzzyLogicTrafficController(
            min_green=FUZZY_MIN_GREEN, max_green=FUZZY_MAX_GREEN,
            yellow_duration=FUZZY_YELLOW, verbose=False)
        name = "Fuzzy Logic"
    elif mode == "q":
        # Load the best pre-trained Q-table (q_table_best.json) produced by
        # run_experiments.py.  training=False / epsilon=0.0 → pure exploitation:
        # the agent always picks the highest Q-value action, never explores,
        # and never updates the table during the visual simulation.
        if not os.path.exists(Q_TABLE_PATH):
            print(f"[ERROR] Q-table not found: {Q_TABLE_PATH}")
            print("  Run:  python -m experiments.run_experiments")
            print("  to train all configurations and save the best Q-table.")
            sys.exit(1)
        controller = QLearningTrafficController(
            min_green=Q_MIN_GREEN, max_green=Q_MAX_GREEN,
            yellow_duration=Q_YELLOW, training=False, epsilon=0.0)
        load_q_table(controller, Q_TABLE_PATH)
        name = "Q-Learning"
    else:   # "rule" or legacy "smart"
        controller = RuleBasedSmartController(
            min_green=SMART_MIN_GREEN, max_green=SMART_MAX_GREEN,
            yellow_duration=SMART_YELLOW, switch_threshold=SMART_THRESHOLD)
        name = "Rule-Based Smart"

    sim = Simulator(intersection=intersection, generator=generator,
                    controller=controller, metrics=metrics)
    return sim, intersection, metrics, controller, name


# =============================================================================
# VISUAL CAR MANAGEMENT
# =============================================================================

def _target_pos(slot: int) -> float:
    """Target resting position for queue slot `slot` (0 = front car)."""
    return STOP_GAP + slot * (CAR_LONG + CAR_GAP)


def snapshot_car_positions(visual_cars: Dict[str, List[VisualCar]]) -> None:
    """تسجيل الموضع الحالي كنقطة انطلاق lerp قبل خطوة المحاكاة."""
    for cars in visual_cars.values():
        for car in cars:
            car.start_pos = car.pos


def sync_visual_cars(
    visual_cars: Dict[str, List[VisualCar]],
    prev_queue:  Dict[str, int],
    new_queue:   Dict[str, int],
) -> None:
    """مزامنة قوائم السيارات المرئية مع أطوال الطابور الجديدة."""
    for d in ("N", "S", "E", "W"):
        queued = [c for c in visual_cars[d] if not c.passing]
        delta  = new_queue[d] - prev_queue[d]

        if delta < 0:
            for car in queued[:min(-delta, len(queued))]:
                car.passing = True
        elif delta > 0:
            for k in range(delta):
                slot = len(queued) + k
                if slot >= MAX_DRAW_CARS:
                    break
                sp = _target_pos(slot) + CAR_LONG + 14
                visual_cars[d].append(VisualCar(direction=d, pos=sp, start_pos=sp))


def update_car_positions(
    visual_cars: Dict[str, List[VisualCar]],
    lights:      dict,
    step_t:      float,
    phase:       StepPhase,
) -> None:
    """تحريك السيارات إطاراً واحداً: lerp في MOVE، ثبات في باقي المراحل، عبور بسرعة ثابتة."""
    t_eased = ease_out(min(1.0, step_t / PHASE_MOVE_END) if PHASE_MOVE_END > 0 else 1.0)

    for d in ("N", "S", "E", "W"):
        visual_cars[d] = [
            c for c in visual_cars[d]
            if not (c.passing and c.pos < REMOVE_THRESHOLD)
        ]
        queued = [c for c in visual_cars[d] if not c.passing]

        for i, car in enumerate(queued):
            target = _target_pos(i)
            if phase == StepPhase.MOVE:
                car.pos = lerp(car.start_pos, target, t_eased)
            else:
                car.pos = target

        for car in visual_cars[d]:
            if car.passing:
                car.pos -= PASSING_PX_PER_FRAME


# =============================================================================
# CAR PIXEL RECTANGLE
# =============================================================================

def pos_to_rect(direction: str, pos: float) -> pygame.Rect:
    """Convert VisualCar pos to screen Rect. Positive pos = behind stop line."""
    lc = LANE_CX[direction]
    if direction == "N":
        ly = (CY - ROAD_HALF) - pos
        return pygame.Rect(lc - CAR_SHORT // 2, int(ly) - CAR_LONG, CAR_SHORT, CAR_LONG)
    if direction == "S":
        ly = (CY + ROAD_HALF) + pos
        return pygame.Rect(lc - CAR_SHORT // 2, int(ly), CAR_SHORT, CAR_LONG)
    if direction == "E":
        lx = (CX + ROAD_HALF) + pos
        return pygame.Rect(int(lx), lc - CAR_SHORT // 2, CAR_LONG, CAR_SHORT)
    lx = (CX - ROAD_HALF) - pos
    return pygame.Rect(int(lx) - CAR_LONG, lc - CAR_SHORT // 2, CAR_LONG, CAR_SHORT)


# =============================================================================
# DRAWING — ROADS
# =============================================================================

def draw_roads(surface: pygame.Surface) -> None:
    """Draw road cross, intersection box, centre dividers, edge lines, stop lines."""
    pygame.draw.rect(surface, C_ROAD, (CX - ROAD_HALF, 0, ROAD_HALF * 2, SIM_H))
    pygame.draw.rect(surface, C_ROAD, (0, CY - ROAD_HALF, SIM_W, ROAD_HALF * 2))
    pygame.draw.rect(surface, C_INTERSECT,
                     (CX - ROAD_HALF, CY - ROAD_HALF, ROAD_HALF * 2, ROAD_HALF * 2))

    lw = 2
    pygame.draw.line(surface, C_CENTER_LINE, (CX, 0),              (CX, CY - ROAD_HALF), lw)
    pygame.draw.line(surface, C_CENTER_LINE, (CX, CY + ROAD_HALF), (CX, SIM_H),          lw)
    pygame.draw.line(surface, C_CENTER_LINE, (0,  CY),             (CX - ROAD_HALF, CY), lw)
    pygame.draw.line(surface, C_CENTER_LINE, (CX + ROAD_HALF, CY), (SIM_W, CY),          lw)

    for ex in (CX - ROAD_HALF, CX + ROAD_HALF):
        pygame.draw.line(surface, C_EDGE_LINE, (ex, 0),              (ex, CY - ROAD_HALF), lw)
        pygame.draw.line(surface, C_EDGE_LINE, (ex, CY + ROAD_HALF), (ex, SIM_H),          lw)
    for ey in (CY - ROAD_HALF, CY + ROAD_HALF):
        pygame.draw.line(surface, C_EDGE_LINE, (0,  ey),             (CX - ROAD_HALF, ey), lw)
        pygame.draw.line(surface, C_EDGE_LINE, (CX + ROAD_HALF, ey), (SIM_W, ey),          lw)

    sl = 3
    pygame.draw.line(surface, C_STOP_LINE,
                     (CX, CY - ROAD_HALF), (CX + ROAD_HALF, CY - ROAD_HALF), sl)
    pygame.draw.line(surface, C_STOP_LINE,
                     (CX - ROAD_HALF, CY + ROAD_HALF), (CX, CY + ROAD_HALF), sl)
    pygame.draw.line(surface, C_STOP_LINE,
                     (CX + ROAD_HALF, CY), (CX + ROAD_HALF, CY + ROAD_HALF), sl)
    pygame.draw.line(surface, C_STOP_LINE,
                     (CX - ROAD_HALF, CY - ROAD_HALF), (CX - ROAD_HALF, CY), sl)


def draw_active_axis_highlight(surface: pygame.Surface, green_axis: str) -> None:
    """تظليل أخضر خفيف على الذراعَين الخضراوتين — لا يغطي مربع التقاطع."""
    TINT_RGB   = (60, 220, 90)
    TINT_ALPHA = 32

    if green_axis == "NS":
        north_h = CY - ROAD_HALF
        if north_h > 0:
            north = pygame.Surface((ROAD_HALF * 2, north_h), pygame.SRCALPHA)
            north.fill((*TINT_RGB, TINT_ALPHA))
            surface.blit(north, (CX - ROAD_HALF, 0))
        south_h = SIM_H - (CY + ROAD_HALF)
        if south_h > 0:
            south = pygame.Surface((ROAD_HALF * 2, south_h), pygame.SRCALPHA)
            south.fill((*TINT_RGB, TINT_ALPHA))
            surface.blit(south, (CX - ROAD_HALF, CY + ROAD_HALF))
    else:  # "EW"
        west_w = CX - ROAD_HALF
        if west_w > 0:
            west = pygame.Surface((west_w, ROAD_HALF * 2), pygame.SRCALPHA)
            west.fill((*TINT_RGB, TINT_ALPHA))
            surface.blit(west, (0, CY - ROAD_HALF))
        east_w = SIM_W - (CX + ROAD_HALF)
        if east_w > 0:
            east = pygame.Surface((east_w, ROAD_HALF * 2), pygame.SRCALPHA)
            east.fill((*TINT_RGB, TINT_ALPHA))
            surface.blit(east, (CX + ROAD_HALF, CY - ROAD_HALF))


def draw_direction_labels(surface: pygame.Surface, font: pygame.font.Font) -> None:
    """Draw N/S/E/W compass labels at the end of each road arm."""
    for text, pos in [("N", (CX, 18)), ("S", (CX, SIM_H - 18)),
                      ("E", (SIM_W - 18, CY)), ("W", (18, CY))]:
        surf = font.render(text, True, C_LABEL)
        surface.blit(surf, surf.get_rect(center=pos))


# =============================================================================
# DRAWING — CARS
# =============================================================================

def _draw_windshield(surface: pygame.Surface, direction: str,
                     rect: pygame.Rect, base_color: tuple) -> None:
    """Bright strip on the leading face of each car (windshield highlight)."""
    ws     = 4
    bright = tuple(min(255, c + 90) for c in base_color)
    if   direction == "N": r = pygame.Rect(rect.x+2, rect.bottom-ws-1, rect.width-4, ws)
    elif direction == "S": r = pygame.Rect(rect.x+2, rect.top+1,       rect.width-4, ws)
    elif direction == "E": r = pygame.Rect(rect.left+1, rect.y+2,      ws, rect.height-4)
    else:                  r = pygame.Rect(rect.right-ws-1, rect.y+2,  ws, rect.height-4)
    if r.width > 0 and r.height > 0:
        pygame.draw.rect(surface, bright, r)


def draw_cars(
    surface:         pygame.Surface,
    visual_cars:     Dict[str, List[VisualCar]],
    congestion_dirs: Optional[List[str]] = None,
) -> None:
    """رسم السيارات كمستطيلات ملونة؛ الاتجاهات المزدحمة تأخذ تدرجاً أحمر."""
    sim_area  = pygame.Rect(0, 0, SIM_W, SIM_H)
    congested = set(congestion_dirs or [])

    for d, cars in visual_cars.items():
        # Blend base colour towards dark red (160, 30, 30) for congested lanes.
        if d in congested:
            base   = tuple(int(c * 0.65 + r * 0.35)
                           for c, r in zip(C_CAR[d], (160, 30, 30)))
            border = tuple(int(c * 0.65 + r * 0.35)
                           for c, r in zip(C_CAR_BORDER[d], (110, 15, 15)))
        else:
            base, border = C_CAR[d], C_CAR_BORDER[d]

        for car in cars:
            rect = pos_to_rect(d, car.pos)
            if not sim_area.colliderect(rect):
                continue
            clipped = rect.clip(sim_area)
            pygame.draw.rect(surface, base,   clipped, border_radius=3)
            pygame.draw.rect(surface, border, clipped, 1, border_radius=3)
            _draw_windshield(surface, d, rect, base)


# =============================================================================
# DRAWING — QUEUE OVERFLOW LABELS
# =============================================================================

def draw_queue_labels(
    surface:      pygame.Surface,
    font:         pygame.font.Font,
    intersection: Intersection,
) -> None:
    """عرض تسمية Q:N على كتف كل طريق للطوابير التي تتجاوز الحد."""
    ql = intersection.queue_lengths()

    for d, (lx, ly) in _QUEUE_LABEL_POS.items():
        count = ql[d]
        # Only show when the queue is large enough to matter visually.
        # Low queues are already clear from the number of cars on-screen.
        if count < CONGESTION_THRESHOLD:
            continue
        suffix = "+" if count > MAX_DRAW_CARS else ""
        label  = f"Q: {count}{suffix}"
        surf   = font.render(label, True, C_CAR[d])

        # Dark backing rectangle so the label is readable over road markings
        pad = 4
        bg  = pygame.Rect(lx - pad, ly - pad,
                          surf.get_width() + pad * 2,
                          surf.get_height() + pad * 2)
        pygame.draw.rect(surface, (10, 12, 22), bg, border_radius=3)
        pygame.draw.rect(surface, C_CAR[d], bg, 1, border_radius=3)
        surface.blit(surf, (lx, ly))


# =============================================================================
# DRAWING — PHASE BADGE  (compact axis+state indicator for split panels)
# =============================================================================

def draw_phase_badge(
    surface: pygame.Surface,
    font:    pygame.font.Font,
    controller,
    cx:      int,
    y:       int,
) -> None:
    """شارة مضغوطة "NS  GREEN" داخل لوحة split-screen (cx=مركز أفقي، y=حافة علوية)."""
    info  = _get_timer_info(controller)
    color = C_TIMER_YELLOW if info["is_yellow"] else C_TIMER_GREEN
    text  = f"{info['axis']}   {info['state']}"
    surf  = font.render(text, True, color)

    pad = 6
    w, h = surf.get_size()
    bx = cx - w // 2 - pad
    pygame.draw.rect(surface, (10, 12, 22),
                     (bx, y - pad, w + pad * 2, h + pad * 2), border_radius=5)
    pygame.draw.rect(surface, color,
                     (bx, y - pad, w + pad * 2, h + pad * 2), 1, border_radius=5)
    surface.blit(surf, (cx - w // 2, y))


# =============================================================================
# DRAWING — TRAFFIC LIGHTS  (with glow on state change)
# =============================================================================

def _draw_glow(surface: pygame.Surface, cx: int, cy: int,
               color: Tuple[int, int, int], intensity: float) -> None:
    """توهج دائري حول (cx,cy) بشفافية متدرجة."""
    for radius in range(GLOW_RADIUS_OUTER, GLOW_RADIUS_INNER - 1, -4):
        alpha = int(intensity * 170 * (1.0 - radius / (GLOW_RADIUS_OUTER + 1)))
        alpha = max(0, min(255, alpha))
        if alpha == 0:
            continue
        size      = radius * 2
        glow_surf = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (*color, alpha), (radius, radius), radius)
        surface.blit(glow_surf, (cx - radius, cy - radius))


def _draw_one_light(surface: pygame.Surface, cx: int, cy: int,
                    state: LightState, horizontal: bool) -> None:
    """Draw a 3-bulb traffic light housing; active bulb bright, others dim."""
    r, sp = LIGHT_R, LIGHT_SP
    if horizontal:
        housing = pygame.Rect(cx-sp-r-3, cy-r-4, sp*2+r*2+6, r*2+8)
        dots = {LightState.RED: (cx-sp, cy), LightState.YELLOW: (cx, cy),
                LightState.GREEN: (cx+sp, cy)}
    else:
        housing = pygame.Rect(cx-r-4, cy-sp-r-3, r*2+8, sp*2+r*2+6)
        dots = {LightState.RED: (cx, cy-sp), LightState.YELLOW: (cx, cy),
                LightState.GREEN: (cx, cy+sp)}
    pygame.draw.rect(surface, C_LIGHT_BOX, housing, border_radius=5)
    for ls, pos in dots.items():
        pygame.draw.circle(surface, _BRIGHT[ls] if ls == state else _DIM[ls], pos, r)


# (cx, cy, horizontal) — False=إطار عمودي (N/S)، True=إطار أفقي (E/W)
_LIGHT_POS: Dict[str, Tuple[int, int, bool]] = {
    "N": (CX + ROAD_HALF + LIGHT_SIDE_OFF, CY - ROAD_HALF - LIGHT_ARM_DIST, False),
    "S": (CX - ROAD_HALF - LIGHT_SIDE_OFF, CY + ROAD_HALF + LIGHT_ARM_DIST, False),
    "E": (CX + ROAD_HALF + LIGHT_ARM_DIST, CY - ROAD_HALF - LIGHT_SIDE_OFF, True),
    "W": (CX - ROAD_HALF - LIGHT_ARM_DIST, CY + ROAD_HALF + LIGHT_SIDE_OFF, True),
}

# مسافة من مركز الإشارة إلى نقطة ارتساء العداد
_LIGHT_TIMER_GAP: int = LIGHT_SP + LIGHT_R + 3 + 14   # = 51 px

# (x, y, محاذاة) لتسمية العداد بجانب كل إشارة
_LIGHT_TIMER_POS: Dict[str, Tuple[int, int, str]] = {
    "N": (_LIGHT_POS["N"][0], _LIGHT_POS["N"][1] - _LIGHT_TIMER_GAP, "center"),
    "S": (_LIGHT_POS["S"][0], _LIGHT_POS["S"][1] + _LIGHT_TIMER_GAP, "center"),
    "E": (_LIGHT_POS["E"][0] + _LIGHT_TIMER_GAP, _LIGHT_POS["E"][1], "left"),
    "W": (_LIGHT_POS["W"][0] - _LIGHT_TIMER_GAP, _LIGHT_POS["W"][1], "right"),
}


def draw_lights(surface: pygame.Surface,
                lights: dict,
                glow_timers: Dict[str, int]) -> None:
    """Draw all four traffic light heads; add glow if the state recently changed."""
    for d, (cx, cy, horiz) in _LIGHT_POS.items():
        state = lights[d].state
        if glow_timers.get(d, 0) > 0:
            _draw_glow(surface, cx, cy, _GLOW_COLOR[state], glow_timers[d] / GLOW_FRAMES)
        _draw_one_light(surface, cx, cy, state, horiz)


# =============================================================================
# DRAWING — PER-SIGNAL TIMERS
# =============================================================================

# Dim grey used for inactive (red) lights — not counted down, just waiting.
_C_TIMER_RED_DIM: Tuple[int, int, int] = (85, 85, 105)


def _get_per_light_timer(
    controller,
    direction: str,
) -> Tuple[str, Tuple[int, int, int]]:
    """نص العداد ولونه لإشارة واحدة: GREEN=خطوات متبقية، YELLOW=خطوات متبقية، RED="—"."""
    # Map each direction to its traffic axis.
    dir_axis: str = "NS" if direction in ("N", "S") else "EW"

    try:
        if hasattr(controller, "_phase"):
            # FixedController — 4 أطوار: 0=NS أخضر، 1=NS أصفر، 2=EW أخضر، 3=EW أصفر
            ph        = controller._phase
            active    = "NS" if ph < 2 else "EW"
            is_yellow = (ph % 2 == 1)
            remaining = max(0, controller._phase_duration(ph) - controller._phase_timer)

            if dir_axis != active:
                return ("—", _C_TIMER_RED_DIM)

            color = C_TIMER_YELLOW if is_yellow else C_TIMER_GREEN
            return (str(remaining), color)

        elif hasattr(controller, "_green_axis"):
            # RuleBasedSmartController
            active = controller._green_axis

            if dir_axis != active:
                return ("—", _C_TIMER_RED_DIM)

            if controller._in_yellow:
                remaining = max(0, controller.yellow_duration - controller._yellow_timer)
                return (str(remaining), C_TIMER_YELLOW)
            else:
                remaining = max(0, controller.max_green - controller._green_timer)
                return (str(remaining), C_TIMER_GREEN)

    except AttributeError:
        pass

    return ("?", C_TEXT_DIM)


def draw_lights_with_timers(
    surface:      pygame.Surface,
    lights:       dict,
    glow_timers:  Dict[str, int],
    controller,
    font:         pygame.font.Font,
) -> None:
    """رسم الإشارات الأربع مع عداد تنازلي مجاور لكل إشارة."""
    for d, (cx, cy, horiz) in _LIGHT_POS.items():
        state = lights[d].state

        if glow_timers.get(d, 0) > 0:
            _draw_glow(surface, cx, cy, _GLOW_COLOR[state],
                       glow_timers[d] / GLOW_FRAMES)

        _draw_one_light(surface, cx, cy, state, horiz)

        text, color = _get_per_light_timer(controller, d)
        ax, ay, align = _LIGHT_TIMER_POS[d]

        timer_surf    = font.render(text, True, color)
        tw, th        = timer_surf.get_size()

        if align == "center":
            draw_x = ax - tw // 2
        elif align == "right":
            draw_x = ax - tw
        else:
            draw_x = ax
        draw_y = ay - th // 2

        pad     = 5
        bg_rect = pygame.Rect(draw_x - pad, draw_y - pad,
                              tw + pad * 2, th + pad * 2)
        bg_surf = pygame.Surface((bg_rect.width, bg_rect.height), pygame.SRCALPHA)
        bg_surf.fill((10, 12, 22, 200))
        surface.blit(bg_surf, bg_rect.topleft)
        pygame.draw.rect(surface, color, bg_rect, 1, border_radius=5)

        surface.blit(timer_surf, (draw_x, draw_y))


# =============================================================================
# DRAWING — PHASE TIMER  (top-left overlay on the sim area)
# =============================================================================

def _get_timer_info(controller) -> dict:
    """استخراج بيانات المرحلة والعداد من أي نوع متحكم (axis, state, elapsed, total...)."""
    info: dict = {"axis": "?", "state": "?", "elapsed": 0,
                  "total": 1, "min_green": None, "is_yellow": False}
    try:
        if hasattr(controller, "_phase"):
            # FixedController: 4 phases (0=NS green, 1=NS yellow, 2=EW green, 3=EW yellow)
            ph   = controller._phase
            info["axis"]      = "NS" if ph < 2 else "EW"
            info["state"]     = "YELLOW" if ph % 2 == 1 else "GREEN"
            info["elapsed"]   = controller._phase_timer
            info["total"]     = controller._phase_duration(ph)
            info["is_yellow"] = (ph % 2 == 1)
        elif hasattr(controller, "_green_axis"):
            # RuleBasedSmartController
            info["axis"] = controller._green_axis
            if controller._in_yellow:
                info["state"]     = "YELLOW"
                info["elapsed"]   = controller._yellow_timer
                info["total"]     = controller.yellow_duration
                info["is_yellow"] = True
            else:
                info["state"]     = "GREEN"
                info["elapsed"]   = controller._green_timer
                info["total"]     = controller.max_green
                info["min_green"] = controller.min_green
    except AttributeError:
        pass
    return info


def draw_timer(
    surface:  pygame.Surface,
    fonts:    dict,
    controller,
    metrics:  Metrics,
) -> None:
    """عداد المرحلة في الزاوية العلوية اليسرى: محور + حالة + رقم كبير + شريط تقدم."""
    info      = _get_timer_info(controller)
    axis      = info["axis"]
    state     = info["state"]
    elapsed   = info["elapsed"]
    total     = info["total"]
    min_green = info["min_green"]
    is_yellow = info["is_yellow"]

    if is_yellow or not hasattr(controller, "_green_axis"):
        big_num  = max(0, total - elapsed)
        big_note = "steps remaining"
    else:
        big_num  = elapsed
        big_note = f"of max {total}"

    color_accent = C_TIMER_YELLOW if is_yellow else C_TIMER_GREEN

    bg_surf = pygame.Surface((TIMER_W, TIMER_H), pygame.SRCALPHA)
    bg_surf.fill((10, 12, 22, 215))
    surface.blit(bg_surf, (TIMER_X, TIMER_Y))
    pygame.draw.rect(surface, color_accent,
                     (TIMER_X, TIMER_Y, TIMER_W, TIMER_H), 1, border_radius=6)

    tx  = TIMER_X + 10
    ty  = TIMER_Y + 8
    bw  = TIMER_W - 20    # usable inner width

    pygame.draw.circle(surface, color_accent, (tx + 5, ty + 7), 5)
    surf_a = fonts["label"].render(axis,  True, C_TEXT)
    surf_s = fonts["label"].render(state, True, color_accent)
    surface.blit(surf_a, (tx + 14, ty))
    surface.blit(surf_s, (tx + 14 + surf_a.get_width() + 8, ty))
    ty += 20

    # ── Row 2: BIG countdown / elapsed number (centered) ─────────────────────
    big_surf = fonts["timer_big"].render(str(big_num), True, color_accent)
    surface.blit(big_surf, (tx + (bw - big_surf.get_width()) // 2, ty))
    ty += big_surf.get_height() + 2

    # Context label below the big number
    note_surf = fonts["small"].render(big_note, True, C_TEXT_DIM)
    surface.blit(note_surf, (tx + (bw - note_surf.get_width()) // 2, ty))
    ty += note_surf.get_height() + 6

    # ── Row 3: progress bar ───────────────────────────────────────────────────
    bar_h    = 8
    progress = min(1.0, elapsed / max(total, 1))

    pygame.draw.rect(surface, C_TIMER_BAR, (tx, ty, bw, bar_h), border_radius=3)
    fill_w = int(bw * progress)
    if fill_w > 0:
        pygame.draw.rect(surface, color_accent, (tx, ty, fill_w, bar_h), border_radius=3)

    # Tick mark at min_green position (Smart green mode only)
    if min_green is not None and total > 0:
        tick_x = tx + int(bw * min_green / total)
        pygame.draw.line(surface, (230, 220, 90),
                         (tick_x, ty - 3), (tick_x, ty + bar_h + 3), 2)

    ty += bar_h + 5

    if min_green is not None:
        detail = f"elapsed {elapsed}/{total}  min={min_green}"
    else:
        detail = f"elapsed {elapsed} / {total} steps"
    surface.blit(fonts["small"].render(detail, True, C_TEXT_DIM), (tx, ty))


# =============================================================================
# DRAWING — PHASE LABEL  (large centered banner on the sim area)
# =============================================================================

def draw_phase_label(
    surface:    pygame.Surface,
    font:       pygame.font.Font,
    controller,
) -> None:
    """تسمية كبيرة في وسط أعلى منطقة المحاكاة مثل "NS  GREEN"."""
    info  = _get_timer_info(controller)
    axis  = info["axis"]
    state = info["state"]

    color = C_TIMER_YELLOW if info["is_yellow"] else C_TIMER_GREEN

    label = f"{axis}   {state}"
    surf  = font.render(label, True, color)

    lw, lh = surf.get_size()
    lx = (SIM_W - lw) // 2
    ly = TIMER_Y + TIMER_H + 8

    pad = 6
    bg = pygame.Surface((lw + pad * 2, lh + pad * 2), pygame.SRCALPHA)
    bg.fill((10, 12, 22, 185))
    surface.blit(bg, (lx - pad, ly - pad))
    pygame.draw.rect(surface, color,
                     (lx - pad, ly - pad, lw + pad * 2, lh + pad * 2), 1,
                     border_radius=5)
    surface.blit(surf, (lx, ly))


# =============================================================================
# DRAWING — CONTROLLER EXPLANATION  (smart-decision text on sim area)
# =============================================================================

def draw_controller_explanation(
    surface:    pygame.Surface,
    font:       pygame.font.Font,
    controller,
    current_mode: str,
) -> None:
    """شرح موجز لقرار المتحكم في أسفل منطقة المحاكاة."""
    if current_mode == "smart":
        try:
            msg = controller.status_message()
        except Exception:
            msg = "Smart controller active"
        prefix = "SMART: "
        color  = C_SMART_MODE
    else:
        msg    = "Fixed-time schedule — pre-set phase durations"
        prefix = "FIXED: "
        color  = C_FIXED_MODE

    full_text = prefix + msg
    surf      = font.render(full_text, True, color)

    lw, lh = surf.get_size()
    lx = (SIM_W - lw) // 2
    ly = SIM_H - 50           # above the congestion banner zone

    pad = 5
    bg = pygame.Surface((lw + pad * 2, lh + pad * 2), pygame.SRCALPHA)
    bg.fill((10, 12, 22, 175))
    surface.blit(bg, (lx - pad, ly - pad))
    pygame.draw.rect(surface, color,
                     (lx - pad, ly - pad, lw + pad * 2, lh + pad * 2), 1,
                     border_radius=4)
    surface.blit(surf, (lx, ly))


# =============================================================================
# DRAWING — DECISION PANEL  (replaces old controller explanation + phase label)
# =============================================================================

def _get_decision_lines(
    controller,
    intersection: Intersection,
    current_mode: str,
) -> List[Tuple[str, Tuple[int, int, int], bool]]:
    """بناء قائمة أسطر (text, color, bold) للوحة القرار حسب نوع المتحكم."""
    lines: List[Tuple[str, Tuple[int, int, int], bool]] = []

    # ── Fuzzy controller ──────────────────────────────────────────────────────
    if current_mode == "fuzzy" and hasattr(controller, "_last_reason"):
        lines.append(("FUZZY DECISION", C_FUZZY_MODE, True))

        if not getattr(controller, "_initialized", True):
            lines.append(("Initializing...", C_TEXT_DIM, False))
            return lines

        if controller._in_yellow:
            other     = "EW" if controller._green_axis == "NS" else "NS"
            remaining = max(0, controller.yellow_duration - controller._yellow_timer)
            lines.append((f"Yellow: {controller._green_axis} -> {other}",
                           C_TIMER_YELLOW, False))
            lines.append((f"{remaining} step(s) left",
                           C_TIMER_YELLOW, False))
            return lines

        # Show fuzzy categories for both axes
        ql     = intersection.queue_lengths()
        ns_q   = ql["N"] + ql["S"]
        ew_q   = ql["E"] + ql["W"]
        ns_lvl = get_membership(ns_q)
        ew_lvl = get_membership(ew_q)
        lines.append((f"NS={ns_lvl}({ns_q})  EW={ew_lvl}({ew_q})", C_TEXT, False))

        # Extract the action phrase from _last_reason
        # Format: "Fuzzy: NS=..., EW=... -- <action> [timer=...]"
        reason = controller._last_reason
        if " -- " in reason:
            action = reason.split(" -- ", 1)[1].split(" [")[0].strip()
        else:
            action = reason
        # Truncate to fit the panel width
        if len(action) > 36:
            action = action[:33] + "..."
        lines.append((action, C_FUZZY_MODE, False))
        lines.append((f"Green {controller._green_timer} / max {controller.max_green}",
                       C_TEXT_DIM, False))
        return lines

    # ── Smart controller ──────────────────────────────────────────────────────
    if current_mode == "smart" and hasattr(controller, "_green_axis"):
        lines.append(("SMART DECISION", C_SMART_MODE, True))

        # Edge case: controller not yet initialised (step 0)
        if not getattr(controller, "_initialized", True):
            lines.append(("Initializing...", C_TEXT_DIM, False))
            return lines

        # Yellow transition phase
        if controller._in_yellow:
            other     = "EW" if controller._green_axis == "NS" else "NS"
            remaining = max(0, controller.yellow_duration - controller._yellow_timer)
            lines.append((f"Transitioning  {controller._green_axis} → {other}",
                           C_TIMER_YELLOW, False))
            lines.append((f"Yellow phase: {remaining} step(s) left",
                           C_TIMER_YELLOW, False))
            return lines

        # Green phase — compute queue pressures for the explanation
        ql       = intersection.queue_lengths()
        ns_q     = ql["N"] + ql["S"]
        ew_q     = ql["E"] + ql["W"]
        cur_q    = ns_q if controller._green_axis == "NS" else ew_q
        other_q  = ew_q if controller._green_axis == "NS" else ns_q
        other_ax = "EW" if controller._green_axis == "NS" else "NS"
        elapsed  = controller._green_timer

        # Identify which decision rule is currently active
        if elapsed < controller.min_green:
            reason = f"Min green not reached ({elapsed}/{controller.min_green} steps)"
            reason_color = C_TEXT
        elif elapsed >= controller.max_green:
            reason = f"Max time reached — switching to {other_ax}"
            reason_color = C_TIMER_YELLOW
        elif other_q - cur_q >= controller.switch_threshold:
            reason = (f"High {other_ax} traffic "
                      f"({other_ax[0]}={other_q} vs {controller._green_axis[0]}={cur_q})")
            reason_color = C_TIMER_YELLOW
        else:
            reason = (f"Balanced queues "
                      f"({controller._green_axis}={cur_q}, {other_ax}={other_q})")
            reason_color = C_TIMER_GREEN

        axis_long = "North-South" if controller._green_axis == "NS" else "East-West"
        lines.append((f"Priority: {controller._green_axis}  ({axis_long})",
                       C_TIMER_GREEN, False))
        lines.append((reason,                               reason_color, False))
        lines.append((f"Green timer: {elapsed} / max {controller.max_green} steps",
                       C_TEXT_DIM, False))

    # ── Fixed controller ──────────────────────────────────────────────────────
    else:
        lines.append(("FIXED CONTROLLER", C_FIXED_MODE, True))

        if hasattr(controller, "_phase"):
            ph          = controller._phase
            phase_names = ["NS Green", "NS Yellow", "EW Green", "EW Yellow"]
            remaining   = max(0, controller._phase_duration(ph) - controller._phase_timer)
            color       = C_TIMER_YELLOW if ph % 2 == 1 else C_TIMER_GREEN
            lines.append((f"Phase: {phase_names[ph]}", color, False))
            lines.append((f"Countdown: {remaining} step(s) remaining", color, False))
            lines.append(("Preset schedule — ignores live queues", C_TEXT_DIM, False))
        else:
            lines.append(("Using preset timing schedule", C_TEXT_DIM, False))

    return lines


# Width of the decision panel (matches STATUS_W so it feels part of the layout)
_DECISION_PANEL_W: int = 250
_DECISION_PANEL_X: int = 10
_DECISION_PANEL_Y: int = 10
_DECISION_LINE_H:  int = 18   # vertical step per text row inside the panel


def draw_decision_panel(
    surface:      pygame.Surface,
    fonts:        dict,
    controller,
    intersection: Intersection,
    current_mode: str,
) -> None:
    """لوحة القرار الرئيسية في الزاوية العلوية اليسرى: العنوان + سبب القرار + العداد."""
    lines = _get_decision_lines(controller, intersection, current_mode)
    if not lines:
        return

    pad     = 10
    panel_h = pad + len(lines) * _DECISION_LINE_H + pad + 4  # +4 for separator gap
    panel_w = _DECISION_PANEL_W

    bg = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    bg.fill((10, 12, 22, 215))
    surface.blit(bg, (_DECISION_PANEL_X, _DECISION_PANEL_Y))

    border_col = lines[0][1]
    pygame.draw.rect(surface, border_col,
                     (_DECISION_PANEL_X, _DECISION_PANEL_Y, panel_w, panel_h),
                     2, border_radius=6)

    ty = _DECISION_PANEL_Y + pad
    for i, (text, color, bold) in enumerate(lines):
        font = fonts["label"] if bold else fonts["small"]
        surf = font.render(text, True, color)
        surface.blit(surf, (_DECISION_PANEL_X + pad, ty))
        ty += _DECISION_LINE_H

        # Thin separator line after the header row
        if i == 0:
            pygame.draw.line(
                surface, (50, 55, 80),
                (_DECISION_PANEL_X + 6,          ty - 5),
                (_DECISION_PANEL_X + panel_w - 6, ty - 5),
                1,
            )


# =============================================================================
# SMART DECISION PAUSE — message builder + overlay
# =============================================================================

def _build_decision_message(
    controller,
    intersection: Intersection,
) -> List[str]:
    """بناء رسالة توقف القرار: سبب التبديل، أطوال الطوابير، "Press SPACE to continue"."""
    ql     = intersection.queue_lengths()
    ns_q   = ql["N"] + ql["S"]
    ew_q   = ql["E"] + ql["W"]

    old_axis = controller._green_axis
    new_axis = "EW" if old_axis == "NS" else "NS"
    elapsed  = controller._green_timer   # how long the old axis was green
    cur_q    = ns_q if old_axis == "NS" else ew_q
    other_q  = ew_q if old_axis == "NS" else ns_q

    switch_threshold = getattr(controller, "switch_threshold", None)

    if elapsed >= controller.max_green:
        trigger = f"Max green time reached ({elapsed} / {controller.max_green} steps)"
    elif switch_threshold is not None and other_q - cur_q >= switch_threshold:
        new_long = "North-South" if new_axis == "NS" else "East-West"
        trigger  = f"Higher queue on {new_long} (diff = {other_q - cur_q})"
    elif hasattr(controller, "_last_reason"):
        reason = controller._last_reason
        if " -- " in reason:
            trigger = reason.split(" -- ", 1)[1].split(" [")[0].strip()
        else:
            trigger = reason
    else:
        trigger = "Phase ended normally"

    new_long = "NORTH-SOUTH" if new_axis == "NS" else "EAST-WEST"

    header = "FUZZY DECISION" if switch_threshold is None else "SMART DECISION"

    return [
        header,
        f"Switching to  {new_long}",
        "",
        "Reason:",
        trigger,
        "",
        f"NS queue = {ns_q}   (N={ql['N']}, S={ql['S']})",
        f"EW queue = {ew_q}   (E={ql['E']}, W={ql['W']})",
        "",
        "Press SPACE to continue",
    ]


def draw_decision_overlay(
    surface:       pygame.Surface,
    fonts:         dict,
    message_lines: List[str],
) -> None:
    """طبقة تشرح قرار المتحكم الذكي فوق منطقة المحاكاة بالكامل."""
    veil = pygame.Surface((SIM_W, SIM_H), pygame.SRCALPHA)
    veil.fill((5, 8, 20, 185))
    surface.blit(veil, (0, 0))

    panel_w = 480
    line_h  = 22
    panel_h = 30 + len(message_lines) * line_h + 20
    panel_x = (SIM_W - panel_w) // 2
    panel_y = (SIM_H - panel_h) // 2

    panel_bg = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    panel_bg.fill((14, 18, 38, 230))
    surface.blit(panel_bg, (panel_x, panel_y))
    pygame.draw.rect(surface, C_SMART_MODE,
                     (panel_x, panel_y, panel_w, panel_h), 2, border_radius=10)

    ty = panel_y + 18
    for i, line in enumerate(message_lines):
        if not line:
            ty += line_h // 2
            continue

        if i == 0:
            surf = fonts["phase_big"].render(line, True, C_SMART_MODE)
            surface.blit(surf, surf.get_rect(center=(panel_x + panel_w // 2, ty + 11)))
            ty += line_h + 4
            # Thin separator below header
            pygame.draw.line(surface, (50, 80, 50),
                             (panel_x + 14, ty - 2),
                             (panel_x + panel_w - 14, ty - 2), 1)
            continue

        if i == 1:
            surf = fonts["hud_large"].render(line, True, C_TEXT)
            surface.blit(surf, surf.get_rect(center=(panel_x + panel_w // 2, ty + 8)))
            ty += line_h
            continue

        if line == "Reason:":
            surf = fonts["label"].render(line, True, C_TEXT_DIM)
            surface.blit(surf, (panel_x + 24, ty))
            ty += line_h
            continue

        if "SPACE" in line:
            surf = fonts["label"].render(line, True, C_PAUSED)
            surface.blit(surf, surf.get_rect(center=(panel_x + panel_w // 2, ty + 6)))
            ty += line_h
            continue

        if line.startswith("NS"):
            color = C_CAR["N"]
        elif line.startswith("EW"):
            color = C_CAR["E"]
        else:
            color = C_TEXT

        surf = fonts["small"].render(line, True, color)
        surface.blit(surf, (panel_x + 24, ty))
        ty += line_h


# =============================================================================
# DRAWING — CONGESTION BANNER
# =============================================================================

def draw_congestion_banner(surface: pygame.Surface,
                           font: pygame.font.Font,
                           congestion_dirs: List[str]) -> None:
    """شريط تحذير أحمر شبه شفاف أسفل منطقة المحاكاة عند تجاوز حد الازدحام."""
    if not congestion_dirs:
        return
    dirs_set = set(congestion_dirs)
    if dirs_set <= {"E", "W"}:
        axis = "East-West"
    elif dirs_set <= {"N", "S"}:
        axis = "North-South"
    else:
        axis = " & ".join(sorted(congestion_dirs))

    banner = pygame.Surface((SIM_W, 30), pygame.SRCALPHA)
    banner.fill((150, 20, 20, 190))
    surface.blit(banner, (0, SIM_H - 34))
    txt = font.render(f"  Heavy congestion: {axis}  ", True, C_CONGESTION_TEXT)
    surface.blit(txt, txt.get_rect(center=(SIM_W // 2, SIM_H - 19)))


# =============================================================================
# DRAWING — TRANSITION SCREEN
# =============================================================================

def draw_transition_screen(surface: pygame.Surface,
                           fonts: dict,
                           frames_left: int) -> None:
    """شاشة انتقال بين تشغيل Fixed وSmart مع شريط تقدم."""
    surface.fill(C_TRANS_BG)

    cx = SCREEN_W // 2
    cy = SCREEN_H // 2

    _blit_c(surface, fonts["hud_large"],
            "PHASE 1 COMPLETE", cx, cy - 90, (180, 230, 180))
    _blit_c(surface, fonts["hud_large"],
            "Fixed Controller results recorded.", cx, cy - 60, C_TEXT)

    _blit_c(surface, fonts["hud_large"],
            "Preparing Smart Controller...", cx, cy - 10, C_TRANS_TEXT)

    # Progress bar (fills as frames_left decreases)
    progress  = 1.0 - frames_left / max(TRANSITION_FRAMES, 1)
    bar_total = 400
    bar_x     = cx - bar_total // 2
    bar_y     = cy + 30
    pygame.draw.rect(surface, (40, 42, 60), (bar_x, bar_y, bar_total, 14), border_radius=6)
    fill = int(bar_total * progress)
    if fill > 0:
        pygame.draw.rect(surface, C_COMP_SMART, (bar_x, bar_y, fill, 14), border_radius=6)

    _blit_c(surface, fonts["small"],
            "Starting automatically...", cx, cy + 60, C_TEXT_DIM)


# =============================================================================
# DRAWING — FINAL COMPARISON SCREEN
# =============================================================================

def _metric_winner(fixed_val: Optional[float],
                   smart_val: Optional[float],
                   lower_is_better: bool) -> str:
    """Return 'Fixed', 'Smart', or 'Tie' for one metric."""
    if fixed_val is None or smart_val is None:
        return "N/A"
    if lower_is_better:
        if smart_val < fixed_val:   return "Smart"
        if fixed_val < smart_val:   return "Fixed"
    else:
        if smart_val > fixed_val:   return "Smart"
        if fixed_val > smart_val:   return "Fixed"
    return "Tie"


def draw_final_comparison(
    surface:       pygame.Surface,
    fonts:         dict,
    metrics_fixed: Metrics,
    metrics_smart: Metrics,
) -> None:
    """شاشة مقارنة كاملة بعد الانتهاء: جدول مقاييس Fixed/Smart والحكم النهائي."""
    overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
    overlay.fill(C_COMP_BG)
    surface.blit(overlay, (0, 0))

    panel_w, panel_h = 880, 520
    panel_x = (SCREEN_W - panel_w) // 2
    panel_y = (SCREEN_H - panel_h) // 2
    pygame.draw.rect(surface, C_COMP_PANEL,
                     (panel_x, panel_y, panel_w, panel_h), border_radius=10)
    pygame.draw.rect(surface, (60, 65, 100),
                     (panel_x, panel_y, panel_w, panel_h), 2, border_radius=10)

    pygame.draw.rect(surface, C_COMP_HEADER,
                     (panel_x, panel_y, panel_w, 40), border_radius=10)
    _blit_c(surface, fonts["hud_large"],
            "SIMULATION COMPLETE  —  FINAL COMPARISON",
            panel_x + panel_w // 2, panel_y + 20, C_TEXT)

    subtitle = (f"Scenario: seed={SEED}  |  {TOTAL_STEPS} steps  |  "
                f"rates N={ARRIVAL_RATES['N']} S={ARRIVAL_RATES['S']} "
                f"E={ARRIVAL_RATES['E']} W={ARRIVAL_RATES['W']}")
    _blit_c(surface, fonts["small"], subtitle,
            panel_x + panel_w // 2, panel_y + 54, C_TEXT_DIM)

    COL_METRIC = panel_x + 18
    COL_FIXED  = panel_x + 360
    COL_SMART  = panel_x + 560
    COL_WINNER = panel_x + 750

    header_y = panel_y + 74
    pygame.draw.line(surface, C_DIVIDER,
                     (panel_x + 10, header_y + 18),
                     (panel_x + panel_w - 10, header_y + 18), 1)
    surface.blit(fonts["label"].render("Metric",         True, C_TEXT_DIM), (COL_METRIC, header_y))
    surface.blit(fonts["label"].render("Fixed Ctrl",     True, C_COMP_FIXED), (COL_FIXED,  header_y))
    surface.blit(fonts["label"].render("Smart Ctrl",     True, C_COMP_SMART), (COL_SMART,  header_y))
    surface.blit(fonts["label"].render("Winner",         True, C_TEXT_DIM), (COL_WINNER, header_y))

    avg_f  = metrics_fixed.average_wait_time()
    avg_s  = metrics_smart.average_wait_time()
    mwf    = metrics_fixed.max_wait_time()
    mws    = metrics_smart.max_wait_time()
    aql_f  = metrics_fixed.average_queue_length()
    aql_s  = metrics_smart.average_queue_length()
    thr_f  = metrics_fixed.throughput()
    thr_s  = metrics_smart.throughput()

    rows = [
        ("Cars generated",
         float(metrics_fixed.total_generated), float(metrics_smart.total_generated),
         "", False, True),
        ("Cars passed",
         float(metrics_fixed.total_passed), float(metrics_smart.total_passed),
         "", False, False),
        ("Cars left in queue",
         float(metrics_fixed.cars_left_in_queue), float(metrics_smart.cars_left_in_queue),
         "", True, False),
        ("Avg wait time",
         avg_f, avg_s, "steps", True, False),
        ("Max wait time",
         float(mwf) if mwf else None, float(mws) if mws else None,
         "steps", True, False),
        ("Avg queue length",
         aql_f, aql_s, "cars", True, False),
        ("Throughput rate",
         thr_f, thr_s, "cars/step", False, False),
    ]

    row_h   = 30
    row_y   = header_y + 26
    winners = []

    for idx, (label, fv, sv, unit, lower_better, skip_w) in enumerate(rows):
        if idx % 2 == 1:
            pygame.draw.rect(surface, C_COMP_ROW_ALT,
                             (panel_x + 10, row_y - 3, panel_w - 20, row_h - 2),
                             border_radius=3)

        winner = "N/A" if skip_w else _metric_winner(fv, sv, lower_better)
        if not skip_w:
            winners.append(winner)

        def fmt(v: Optional[float], u: str) -> str:
            if v is None:
                return "N/A"
            if u == "cars/step":
                return f"{v:.4f} {u}"
            if u == "steps" or u == "cars":
                return f"{v:.1f} {u}"
            return f"{int(v)}"

        def vcol(side: str) -> tuple:
            if winner in ("N/A", "Tie") or skip_w:
                return C_TEXT
            return C_COMP_WINNER if winner == side else C_COMP_LOSER

        surface.blit(fonts["small"].render(label,    True, C_TEXT),       (COL_METRIC, row_y))
        surface.blit(fonts["small"].render(fmt(fv, unit), True, vcol("Fixed")), (COL_FIXED, row_y))
        surface.blit(fonts["small"].render(fmt(sv, unit), True, vcol("Smart")), (COL_SMART, row_y))

        if skip_w:
            w_text, w_color = "(same seed)", C_COMP_TIE
        elif winner == "Tie":
            w_text, w_color = "Tie", C_COMP_TIE
        elif winner == "N/A":
            w_text, w_color = "N/A", C_COMP_TIE
        elif winner == "Smart":
            w_text, w_color = "Smart  ✓", C_COMP_SMART
        else:
            w_text, w_color = "Fixed  ✓", C_COMP_FIXED
        surface.blit(fonts["small"].render(w_text, True, w_color), (COL_WINNER, row_y))
        row_y += row_h

    pygame.draw.line(surface, C_DIVIDER,
                     (panel_x + 10, row_y + 2), (panel_x + panel_w - 10, row_y + 2), 1)
    row_y += 12

    smart_wins = winners.count("Smart")
    fixed_wins = winners.count("Fixed")
    total_w    = len(winners)
    if smart_wins > fixed_wins:
        verdict      = f"WINNER: Smart Controller  ({smart_wins}/{total_w} metrics)"
        verdict_col  = C_COMP_SMART
    elif fixed_wins > smart_wins:
        verdict      = f"WINNER: Fixed Controller  ({fixed_wins}/{total_w} metrics)"
        verdict_col  = C_COMP_FIXED
    else:
        verdict      = f"TIE — both controllers equal  ({smart_wins}/{total_w} each)"
        verdict_col  = C_COMP_VERDICT

    _blit_c(surface, fonts["hud_large"], verdict,
            panel_x + panel_w // 2, row_y + 16, C_COMP_VERDICT)

    _blit_c(surface, fonts["small"],
            "Press SPACE or R to run the demo again",
            panel_x + panel_w // 2, panel_y + panel_h - 18, C_TEXT_DIM)


# =============================================================================
# DRAWING — SPLIT-SCREEN FINAL COMPARISON  (shown at end of split-screen run)
# =============================================================================

def draw_split_final_comparison(
    surface:       pygame.Surface,
    fonts:         dict,
    metrics_fixed: Metrics,
    metrics_smart: Metrics,
    left_name:     str   = "Fixed",
    left_color:    tuple = C_COMP_FIXED,
    right_name:    str   = "Smart",
    right_color:   tuple = C_COMP_SMART,
) -> None:
    """شاشة مقارنة نهائية لـsplit-screen: جدول 6 مقاييس، تمييز الفائز، حكم ملون."""
    W   = _SPLIT_WIN_W
    H   = _SPLIT_WIN_H
    MID = W // 2

    COL_LABEL  = 24
    COL_LEFT   = 348
    COL_RIGHT  = 618
    COL_WINNER = 870

    COL_LEFT_W  = COL_RIGHT  - COL_LEFT  - 6
    COL_RIGHT_W = COL_WINNER - COL_RIGHT - 6

    surface.fill(C_BG)

    TITLE_H = 76
    pygame.draw.rect(surface, C_COMP_HEADER, (0, 0, W, TITLE_H))
    pygame.draw.line(surface, (70, 80, 130), (0, TITLE_H), (W, TITLE_H), 2)

    _blit_c(surface, fonts["phase_big"],
            "FINAL COMPARISON  --  SIMULATION COMPLETE",
            MID, 20, C_TEXT)
    _blit_c(surface, fonts["small"],
            f"Scenario: seed={SEED}   {TOTAL_STEPS} steps   "
            f"arrival rates  N={ARRIVAL_RATES['N']}  S={ARRIVAL_RATES['S']}  "
            f"E={ARRIVAL_RATES['E']}  W={ARRIVAL_RATES['W']}",
            MID, 50, C_TEXT_DIM)

    y = TITLE_H + 6

    HDR_H = 34
    pygame.draw.rect(surface, C_COMP_PANEL, (0, y, W, HDR_H))

    surface.blit(fonts["label"].render("Metric",    True, C_TEXT_DIM),   (COL_LABEL,  y + 10))
    surface.blit(fonts["label"].render(left_name,   True, left_color),   (COL_LEFT,   y + 10))
    surface.blit(fonts["label"].render(right_name,  True, right_color),  (COL_RIGHT,  y + 10))
    surface.blit(fonts["label"].render("Better",    True, C_TEXT_DIM),   (COL_WINNER, y + 10))

    pygame.draw.line(surface, C_DIVIDER,
                     (COL_LABEL, y + HDR_H), (W - COL_LABEL, y + HDR_H), 1)
    y += HDR_H + 2

    avg_f = metrics_fixed.average_wait_time()
    avg_s = metrics_smart.average_wait_time()
    mwf   = metrics_fixed.max_wait_time()
    mws   = metrics_smart.max_wait_time()
    aql_f = metrics_fixed.average_queue_length()
    aql_s = metrics_smart.average_queue_length()
    thr_f = metrics_fixed.throughput()
    thr_s = metrics_smart.throughput()

    rows = [
        ("Cars passed",
         float(metrics_fixed.total_passed),       float(metrics_smart.total_passed),
         "",           False),
        ("Cars left in queue",
         float(metrics_fixed.cars_left_in_queue), float(metrics_smart.cars_left_in_queue),
         "",           True),
        ("Avg wait time",
         avg_f,                                   avg_s,
         "steps",      True),
        ("Max wait time",
         float(mwf) if mwf else None,             float(mws) if mws else None,
         "steps",      True),
        ("Avg queue length",
         aql_f,                                   aql_s,
         "cars",       True),
        ("Throughput rate",
         thr_f,                                   thr_s,
         "cars/step",  False),
    ]

    def _fmt_val(v: Optional[float], unit: str) -> str:
        if v is None:
            return "N/A"
        if unit == "cars/step":
            return f"{v:.4f}"
        if unit in ("steps", "cars"):
            return f"{v:.1f} {unit}"
        return str(int(v))

    def _vcol(winner: str, side: str) -> tuple:
        if winner in ("Tie", "N/A"):
            return C_TEXT
        return C_COMP_WINNER if winner == side else C_COMP_LOSER

    ROW_H   = 40
    winners: List[str] = []

    for idx, (label, fv, sv, unit, lower) in enumerate(rows):
        if idx % 2 == 1:
            pygame.draw.rect(surface, C_COMP_ROW_ALT, (0, y, W, ROW_H))

        winner = _metric_winner(fv, sv, lower)
        winners.append(winner)

        if winner == "Fixed":
            cell_bg = pygame.Surface((COL_LEFT_W, ROW_H - 2), pygame.SRCALPHA)
            cell_bg.fill((*left_color, 22))
            surface.blit(cell_bg, (COL_LEFT, y + 1))
        elif winner == "Smart":
            cell_bg = pygame.Surface((COL_RIGHT_W, ROW_H - 2), pygame.SRCALPHA)
            cell_bg.fill((*right_color, 22))
            surface.blit(cell_bg, (COL_RIGHT, y + 1))

        ry = y + (ROW_H - 14) // 2

        surface.blit(fonts["label"].render(label, True, C_TEXT), (COL_LABEL, ry))

        surface.blit(fonts["label"].render(
            _fmt_val(fv, unit), True, _vcol(winner, "Fixed")),  (COL_LEFT,  ry))
        surface.blit(fonts["label"].render(
            _fmt_val(sv, unit), True, _vcol(winner, "Smart")),  (COL_RIGHT, ry))

        if winner == "Smart":
            badge_txt, badge_col = f"{right_name} wins", right_color
        elif winner == "Fixed":
            badge_txt, badge_col = f"{left_name} wins",  left_color
        elif winner == "Tie":
            badge_txt, badge_col = "Tie", C_COMP_TIE
        else:
            badge_txt, badge_col = "N/A", C_COMP_TIE
        surface.blit(fonts["label"].render(badge_txt, True, badge_col), (COL_WINNER, ry))

        y += ROW_H

    pygame.draw.line(surface, (60, 65, 100),
                     (COL_LABEL, y + 10), (W - COL_LABEL, y + 10), 1)
    y += 24

    smart_wins = winners.count("Smart")
    fixed_wins = winners.count("Fixed")
    total_w    = len(winners)

    if smart_wins > fixed_wins:
        verdict    = f"WINNER: {right_name}  ({smart_wins} / {total_w} metrics)"
        conclusion = f"{right_name} controller achieves better traffic flow overall"
        verd_col   = right_color
    elif fixed_wins > smart_wins:
        verdict    = f"WINNER: {left_name}  ({fixed_wins} / {total_w} metrics)"
        conclusion = f"{left_name} controller performed better on this scenario"
        verd_col   = left_color
    else:
        verdict    = f"TIE  --  both controllers equal  ({smart_wins} / {total_w} each)"
        conclusion = "Both controllers performed similarly on this scenario"
        verd_col   = C_COMP_VERDICT

    BOX_H   = 60
    BOX_X   = 24
    BOX_W   = W - 48
    vbox_bg = pygame.Surface((BOX_W, BOX_H), pygame.SRCALPHA)
    vbox_bg.fill((*[c // 5 for c in verd_col], 200))
    surface.blit(vbox_bg, (BOX_X, y))
    pygame.draw.rect(surface, verd_col,
                     (BOX_X, y, BOX_W, BOX_H), 2, border_radius=8)

    _blit_c(surface, fonts["phase_big"], verdict,    MID, y + 14, verd_col)
    _blit_c(surface, fonts["small"],    conclusion,  MID, y + 42, C_TEXT_DIM)
    y += BOX_H + 14

    _blit_c(surface, fonts["label"],
            "Press G to show graphs   |   Press R to restart   |   Press ESC to exit",
            MID, H - 20, C_PAUSED)


# =============================================================================
# DRAWING — STATUS PANEL
# =============================================================================

def _blit_c(surface: pygame.Surface, font: pygame.font.Font,
            text: str, cx: int, cy: int, color: tuple) -> None:
    """Blit text centred at pixel (cx, cy)."""
    surf = font.render(text, True, color)
    surface.blit(surf, surf.get_rect(center=(cx, cy)))


def wrap_text(text: str, max_chars: int) -> List[str]:
    """Split text into lines of at most max_chars characters, breaking at spaces."""
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + (1 if current else 0) <= max_chars:
            current += (" " if current else "") + word
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text[:max_chars]]


def draw_status_panel(
    surface:         pygame.Surface,
    fonts:           dict,
    controller,
    intersection:    Intersection,
    metrics:         Metrics,
    current_mode:    str,
    step_frames:     int,
    step:            int,
    paused:          bool,
    done:            bool,
    phase:           StepPhase,
    step_t:          float,
    congestion_dirs: List[str],
    demo_state:      DemoState,
) -> None:
    """لوحة الحالة على اليمين: المتحكم، الخطوة، المرحلة، المحور، الطوابير، القرار، المفاتيح."""
    px = STATUS_X
    pw = STATUS_W - STATUS_PAD * 2

    pygame.draw.rect(surface, C_STATUS_BG, (SIM_W, 0, STATUS_W + 4, SIM_H))
    pygame.draw.line(surface, C_DIVIDER,   (SIM_W, 0), (SIM_W, SIM_H), 2)

    y = 8

    # ── 0. Demo sequence run indicator ───────────────────────────────────────
    if DEMO_SEQUENCE_MODE:
        if demo_state == DemoState.DEMO_FIXED:
            run_text  = "Run 1 / 2 : FIXED"
            run_color = C_COMP_FIXED
        elif demo_state == DemoState.DEMO_SMART:
            run_text  = "Run 2 / 2 : SMART"
            run_color = C_COMP_SMART
        else:
            run_text  = "Demo Complete"
            run_color = C_TEXT_DIM

        run_surf = fonts["small"].render(run_text, True, run_color)
        bg_rect  = pygame.Rect(px - 2, y - 1,
                               pw + 4, run_surf.get_height() + 4)
        pygame.draw.rect(surface, (28, 30, 50), bg_rect, border_radius=3)
        pygame.draw.rect(surface, run_color, bg_rect, 1, border_radius=3)
        surface.blit(run_surf, (px + (pw - run_surf.get_width()) // 2, y + 1))
        y += run_surf.get_height() + 8

    # ── 1. Controller mode ────────────────────────────────────────────────────
    if current_mode == "fuzzy":
        mode_color, mode_text = C_FUZZY_MODE, "FUZZY"
    elif current_mode == "q":
        mode_color, mode_text = C_Q_MODE, "Q-LEARN"
    elif current_mode == "smart":
        mode_color, mode_text = C_SMART_MODE, "SMART"
    else:
        mode_color, mode_text = C_FIXED_MODE, "FIXED"
    _blit_c(surface, fonts["mode"], mode_text, STATUS_CX, y + 8, mode_color)
    y += 22
    _blit_c(surface, fonts["small"], "CONTROLLER", STATUS_CX, y, C_TEXT_DIM)
    y += 18

    # ── 2. Step / Speed / State ───────────────────────────────────────────────
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    steps_per_sec = RENDER_FPS / step_frames
    surface.blit(fonts["small"].render(f"Step : {step} / {TOTAL_STEPS}", True, C_TEXT), (px, y))
    y += 17
    surface.blit(fonts["small"].render(
        f"Speed: {steps_per_sec:.2f} steps/sec", True, C_TEXT_DIM), (px, y))
    y += 17

    state_text, state_color = (
        ("DONE",    C_DONE)    if done   else
        ("PAUSED",  C_PAUSED)  if paused else
        ("RUNNING", C_RUNNING)
    )
    surface.blit(fonts["small"].render(f"State: {state_text}", True, state_color), (px, y))
    y += 20

    # ── 3. Step phase indicator ───────────────────────────────────────────────
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    surface.blit(fonts["label"].render("STEP PHASE", True, C_TEXT_DIM), (px, y))
    y += 15

    box_w = (pw - 4) // 3
    for k, (ph, lbl, col) in enumerate([(StepPhase.MOVE,  "MOVE",  C_PHASE_MOVE),
                                         (StepPhase.QUEUE, "QUEUE", C_PHASE_QUEUE),
                                         (StepPhase.LIGHT, "LIGHT", C_PHASE_LIGHT)]):
        bx        = px + k * (box_w + 2)
        is_active = (ph == phase) and not paused
        bg = col        if is_active else C_PHASE_DIM
        tc = (10,10,10) if is_active else (70,70,90)
        box = pygame.Rect(bx, y, box_w, 20)
        pygame.draw.rect(surface, bg, box, border_radius=4)
        _blit_c(surface, fonts["key"], lbl, box.centerx, box.centery, tc)
    y += 26

    # Step-progress bar
    pygame.draw.rect(surface, (38, 40, 54), (px, y, pw, 5), border_radius=2)
    bar_w = int(pw * step_t)
    if bar_w > 0:
        bc = C_PHASE_MOVE if phase == StepPhase.MOVE else (
             C_PHASE_QUEUE if phase == StepPhase.QUEUE else C_PHASE_LIGHT)
        pygame.draw.rect(surface, bc, (px, y, bar_w, 5), border_radius=2)
    y += 13

    # ── 4. Active axis ────────────────────────────────────────────────────────
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    surface.blit(fonts["label"].render("ACTIVE AXIS", True, C_TEXT_DIM), (px, y))
    y += 16

    try:
        active_axis = controller.green_axis
    except AttributeError:
        active_axis = "?"

    half_w = pw // 2 - 4
    for i, axis in enumerate(("NS", "EW")):
        is_active = (axis == active_axis)
        bx        = px + i * (half_w + 8)
        bg_c      = C_AXIS_ACTIVE if is_active else C_AXIS_IDLE
        tc        = (255, 255, 255) if is_active else (80, 80, 100)
        box = pygame.Rect(bx, y, half_w, 22)
        pygame.draw.rect(surface, bg_c, box, border_radius=5)
        if is_active:
            pygame.draw.rect(surface, C_AXIS_ACTIVE, box, 1, border_radius=5)
        _blit_c(surface, fonts["small"], axis, box.centerx, box.centery, tc)
    y += 28

    # ── 5. Queue bars ─────────────────────────────────────────────────────────
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    pulse = 1.25 if (phase == StepPhase.QUEUE and not paused) else 1.0
    surface.blit(fonts["label"].render("QUEUES", True, C_TEXT_DIM), (px, y))
    y += 15

    ql = intersection.queue_lengths()
    for d in ("N", "S", "E", "W"):
        count  = ql[d]
        fill_w = min(BAR_MAX_W, int(BAR_MAX_W * min(count, BAR_SCALE) / BAR_SCALE * pulse))
        bc     = tuple(min(255, int(c * pulse)) for c in C_CAR[d])
        surface.blit(fonts["small"].render(f"{d}:", True, C_CAR[d]), (px, y))
        pygame.draw.rect(surface, (38,40,54), (px+22, y+3, BAR_MAX_W, 12), border_radius=2)
        if fill_w > 0:
            pygame.draw.rect(surface, bc, (px+22, y+3, fill_w, 12), border_radius=2)
        # Show real count, mark overflow
        count_str = f"{count}" if count <= BAR_SCALE else f"{count}!"
        surface.blit(fonts["small"].render(count_str, True, C_TEXT),
                     (px + 22 + BAR_MAX_W + 4, y))
        y += 20

    # ── 6. Traffic volume ─────────────────────────────────────────────────────
    y += 2
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    surface.blit(fonts["small"].render(f"Passed  : {metrics.total_passed}", True, C_TEXT), (px, y))
    y += 17
    avg = metrics.average_wait_time()
    if avg is not None:
        surface.blit(fonts["small"].render(
            f"Avg wait: {avg:.1f} steps", True, C_TEXT_DIM), (px, y))
        y += 17

    # ── 7. Controller decision ────────────────────────────────────────────────
    y += 2
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    surface.blit(fonts["label"].render("DECISION", True, C_TEXT_DIM), (px, y))
    y += 14

    try:
        msg = controller.status_message(intersection)
    except Exception:
        msg = "No status available"
    for line in wrap_text(msg, WRAP_CHARS)[:4]:
        surface.blit(fonts["decision"].render(line, True, (195, 220, 195)), (px, y))
        y += 14

    # ── 8. Keyboard controls ──────────────────────────────────────────────────
    y += 4
    pygame.draw.line(surface, C_DIVIDER, (px, y), (px + pw, y), 1)
    y += 7
    surface.blit(fonts["label"].render("CONTROLS", True, C_TEXT_DIM), (px, y))
    y += 13
    controls = [
        ("SPACE",      "pause / resume"),
        ("\u2192",     "step  (paused)"),
        ("\u2191/\u2193", "speed up/down"),
        ("R",          "restart demo"),
        ("ESC",        "quit"),
    ]
    if not DEMO_SEQUENCE_MODE:
        controls.insert(3, ("M", "switch mode"))
    for key, action in controls:
        if y > SIM_H - 12:
            break
        surface.blit(fonts["key"].render(key,    True, (175,175,200)), (px, y))
        surface.blit(fonts["key"].render(action, True, C_TEXT_DIM),    (px+54, y))
        y += 13


# =============================================================================
# DRAWING — HUD  (bottom strip)
# =============================================================================

def draw_hud(surface: pygame.Surface,
             font_large: pygame.font.Font,
             font_small: pygame.font.Font,
             step: int,
             ctrl_name: str,
             metrics: Metrics,
             queue_lengths: dict,
             paused: bool,
             done: bool) -> None:
    """Draw the information strip at the very bottom of the window."""
    hy = SIM_H
    pygame.draw.rect(surface, C_PANEL_BG, (0, hy, SCREEN_W, SCREEN_H - hy))
    pygame.draw.line(surface, C_DIVIDER,  (0, hy), (SCREEN_W, hy), 2)

    r1, r2, r3, r4 = hy+12, hy+34, hy+56, hy+82

    surface.blit(font_large.render(f"Step: {step} / {TOTAL_STEPS}", True, C_TEXT), (20, r1))
    surface.blit(font_large.render(f"Controller: {ctrl_name}", True, C_TEXT), (310, r1))

    surface.blit(font_small.render(f"Generated : {metrics.total_generated}", True, C_TEXT_DIM), (20,  r2))
    surface.blit(font_small.render(f"Passed : {metrics.total_passed}",        True, C_TEXT_DIM), (215, r2))
    surface.blit(font_small.render(f"In queue : {metrics.cars_left_in_queue}",True, C_TEXT_DIM), (385, r2))

    surface.blit(font_small.render("Queues:", True, C_TEXT_DIM), (20, r3))
    x = 112
    for d in ("N", "S", "E", "W"):
        surface.blit(font_small.render(f"{d}: {queue_lengths.get(d,0)}", True, C_CAR[d]), (x, r3))
        x += 88

    avg_wait = metrics.average_wait_time()
    if avg_wait is not None:
        surface.blit(font_small.render(
            f"Avg wait: {avg_wait:.1f} steps   Max: {metrics.max_wait_time()} steps",
            True, C_TEXT_DIM), (20, r4))

    if paused and not done:
        msg = font_large.render(
            "  PAUSED — SPACE to resume  \u00b7  \u2192 to step once  ", True, C_PAUSED)
        surface.blit(msg, msg.get_rect(center=(SIM_W//2, r4+6)))
    if done:
        txt = (f"  DONE — avg wait: {avg_wait:.1f} steps   passed: {metrics.total_passed}  "
               if avg_wait else "  SIMULATION COMPLETE  ")
        surface.blit(font_large.render(txt, True, C_DONE),
                     font_large.render(txt, True, C_DONE).get_rect(center=(SIM_W//2, r4+6)))


# =============================================================================
# SPLIT-SCREEN — HELPERS
# =============================================================================

def _build_sim_state(mode: str) -> SimState:
    """بناء SimState جديد لـsplit-screen بنفس البذرة ومعدلات الوصول لضمان العدالة."""
    sim, inter, met, ctrl, name = build_simulation(mode)
    return SimState(
        sim          = sim,
        intersection = inter,
        metrics      = met,
        controller   = ctrl,
        ctrl_name    = name,
        visual_cars  = {"N": [], "S": [], "E": [], "W": []},
        mode         = mode,
    )


def _build_panel_fonts(scale: float) -> dict:
    """خطوط مضخمة بمعامل 1/scale لتعويض تصغير اللوحة عند العرض."""
    def sz(px: int) -> int:
        return max(8, round(px / scale))

    return {
        "compass":     pygame.font.SysFont("monospace", sz(22), bold=True),
        "light_timer": pygame.font.SysFont("monospace", sz(18), bold=True),
        "queue_label": pygame.font.SysFont("monospace", sz(12), bold=True),
        "banner":      pygame.font.SysFont("monospace", sz(14), bold=True),
        "label":       pygame.font.SysFont("monospace", sz(13), bold=True),
        "small":       pygame.font.SysFont("monospace", sz(13)),
        "hud_large":   pygame.font.SysFont("monospace", sz(17), bold=True),
        "phase_big":   pygame.font.SysFont("monospace", sz(22), bold=True),
        "decision":    pygame.font.SysFont("monospace", sz(12)),
        "key":         pygame.font.SysFont("monospace", sz(12)),
    }


def _step_sim_state(state: SimState) -> None:
    """تقدم خطوة محاكاة لـSimState واحد مع تحديث السيارات المرئية والتوهج والازدحام."""
    prev_states = {d: lr.state for d, lr in state.intersection.lights.items()}
    snapshot_car_positions(state.visual_cars)
    prev_queue = state.intersection.queue_lengths()

    state.sim.step()

    new_queue = state.intersection.queue_lengths()
    sync_visual_cars(state.visual_cars, prev_queue, new_queue)

    for d, lr in state.intersection.lights.items():
        if lr.state != prev_states[d]:
            state.glow_timers[d] = GLOW_FRAMES

    state.congestion_dirs = [
        d for d, q in new_queue.items() if q >= CONGESTION_THRESHOLD
    ]


# =============================================================================
# FUZZY EXPLANATION PANEL
# =============================================================================

# وصف القواعد الضبابية: (مستوى_الحالي, مستوى_الآخر) → (تسمية، نتيجة)
_FUZZY_RULE_DESCRIPTIONS: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("HIGH",   "LOW"):    ("HIGH vs LOW",    "heavy demand now, other idle  ->  extend"),
    ("HIGH",   "MEDIUM"): ("HIGH vs MED",    "current leads                 ->  slight ext"),
    ("HIGH",   "HIGH"):   ("HIGH vs HIGH",   "both axes busy                ->  alternate"),
    ("MEDIUM", "LOW"):    ("MED  vs LOW",    "moderate now, other quiet     ->  hold"),
    ("MEDIUM", "MEDIUM"): ("MED  vs MED",    "equal traffic on both axes    ->  keep"),
    ("MEDIUM", "HIGH"):   ("MED  vs HIGH",   "other axis building up        ->  switch soon"),
    ("LOW",    "LOW"):    ("LOW  vs LOW",    "both axes quiet               ->  brief hold"),
    ("LOW",    "MEDIUM"): ("LOW  vs MED",    "other has moderate pressure   ->  switch"),
    ("LOW",    "HIGH"):   ("LOW  vs HIGH",   "other axis urgent             ->  switch ASAP"),
}


def draw_rule_explanation_panel(
    surface:      pygame.Surface,
    fonts:        dict,
    controller,
    intersection: Intersection,
) -> None:
    """لوحة شرح قرار المتحكم القاعدي: الطوابير، الحد، الفرق، الشرط، الإجراء (حدود خضراء)."""
    if not getattr(controller, "_initialized", False):
        return

    ql   = intersection.queue_lengths()
    ns_q = ql["N"] + ql["S"]
    ew_q = ql["E"] + ql["W"]

    def _q_color(q: int) -> tuple:
        lvl = get_membership(q)
        if lvl == "HIGH":   return _C_FUZZY_HIGH
        if lvl == "MEDIUM": return _C_FUZZY_MEDIUM
        return _C_FUZZY_LOW

    lines: List = []

    if controller._in_yellow:
        other     = "EW" if controller._green_axis == "NS" else "NS"
        remaining = max(0, controller.yellow_duration - controller._yellow_timer)
        lines = [
            ("RULE DECISION",                                    C_SMART_MODE,    True),
            None,
            (f"YELLOW  {controller._green_axis} -> {other}",    C_TIMER_YELLOW,  True),
            (f"{remaining} step(s) remaining",                   C_TIMER_YELLOW,  False),
        ]

    else:
        cur_ax   = controller._green_axis
        other_ax = "EW" if cur_ax == "NS" else "NS"
        cur_q    = ns_q if cur_ax == "NS" else ew_q
        other_q  = ew_q if cur_ax == "NS" else ns_q
        diff     = other_q - cur_q
        thresh   = controller.switch_threshold

        ns_txt = f"{ns_q} car" + ("s" if ns_q != 1 else "")
        ew_txt = f"{ew_q} car" + ("s" if ew_q != 1 else "")

        if controller._green_timer < controller.min_green:
            lines = [
                ("RULE DECISION",                                        C_SMART_MODE,    True),
                None,
                (f"NS queue = {ns_txt}",                                 _q_color(ns_q),  False),
                (f"EW queue = {ew_txt}",                                 _q_color(ew_q),  False),
                None,
                (f"Timer: {controller._green_timer} / {controller.min_green}", C_TEXT,   False),
                (f"Rule: minimum green not reached",                     C_TEXT_DIM,      False),
                None,
                (f"Action:  HOLD {cur_ax} GREEN",                        _C_ACTION_KEEP,  True),
            ]

        elif controller._green_timer >= controller.max_green:
            lines = [
                ("RULE DECISION",                                        C_SMART_MODE,    True),
                None,
                (f"NS queue = {ns_txt}",                                 _q_color(ns_q),  False),
                (f"EW queue = {ew_txt}",                                 _q_color(ew_q),  False),
                None,
                (f"Timer: {controller._green_timer} / {controller.max_green}  (MAX)", C_TEXT, False),
                (f"Rule: maximum green exceeded",                        C_TEXT_DIM,      False),
                None,
                (f"Action:  FORCE SWITCH to {other_ax}",                 _C_ACTION_SWITCH, True),
            ]

        elif diff >= thresh:
            lines = [
                ("RULE DECISION",                                        C_SMART_MODE,    True),
                None,
                (f"NS queue = {ns_txt}",                                 _q_color(ns_q),  False),
                (f"EW queue = {ew_txt}",                                 _q_color(ew_q),  False),
                (f"Threshold = {thresh}",                                C_TEXT,          False),
                None,
                (f"Diff ({other_ax} - {cur_ax}) = {diff}",              C_TEXT,          False),
                (f"Condition: {diff} >= {thresh}  ->  TRUE",             _C_ACTION_SWITCH, False),
                None,
                (f"Action:  SWITCH TO {other_ax}",                       _C_ACTION_SWITCH, True),
            ]

        else:
            lines = [
                ("RULE DECISION",                                        C_SMART_MODE,    True),
                None,
                (f"NS queue = {ns_txt}",                                 _q_color(ns_q),  False),
                (f"EW queue = {ew_txt}",                                 _q_color(ew_q),  False),
                (f"Threshold = {thresh}",                                C_TEXT,          False),
                None,
                (f"Diff ({other_ax} - {cur_ax}) = {diff}",              C_TEXT,          False),
                (f"Condition: {diff} >= {thresh}  ->  FALSE",            _C_ACTION_KEEP,  False),
                None,
                (f"Action:  KEEP {cur_ax} GREEN",                        _C_ACTION_EXTEND, True),
            ]

    PX      = 8
    PY      = 8
    LINE_H  = 20
    SEP_H   = 10
    PAD     = 9
    PANEL_W = 290

    panel_h = PAD
    for item in lines:
        panel_h += SEP_H if item is None else LINE_H
    panel_h += PAD

    bg = pygame.Surface((PANEL_W, panel_h), pygame.SRCALPHA)
    bg.fill((10, 12, 22, 225))
    surface.blit(bg, (PX, PY))
    pygame.draw.rect(surface, C_SMART_MODE,
                     (PX, PY, PANEL_W, panel_h), 2, border_radius=6)

    tx = PX + PAD
    ty = PY + PAD

    for item in lines:
        if item is None:
            sep_y = ty + SEP_H // 2
            pygame.draw.line(surface, (50, 55, 85),
                             (PX + 6, sep_y), (PX + PANEL_W - 6, sep_y), 1)
            ty += SEP_H
        else:
            text, color, bold = item
            font = fonts["label"] if bold else fonts["small"]
            surf = font.render(text, True, color)
            surface.blit(surf, (tx, ty))
            ty += LINE_H


def draw_fuzzy_explanation_panel(
    surface:      pygame.Surface,
    fonts:        dict,
    controller,
    intersection: Intersection,
) -> None:
    """لوحة شرح قرار المتحكم الضبابي: مستوى NS/EW، القاعدة المنتقاة، الإجراء (حدود زرقاء)."""
    if not getattr(controller, "_initialized", False):
        return

    ql     = intersection.queue_lengths()
    ns_q   = ql["N"] + ql["S"]
    ew_q   = ql["E"] + ql["W"]
    ns_lvl = get_membership(ns_q)
    ew_lvl = get_membership(ew_q)

    def _lvl_color(lvl: str) -> tuple:
        if lvl == "HIGH":   return _C_FUZZY_HIGH
        if lvl == "MEDIUM": return _C_FUZZY_MEDIUM
        return _C_FUZZY_LOW

    lines: List = []

    if controller._in_yellow:
        other     = "EW" if controller._green_axis == "NS" else "NS"
        remaining = max(0, controller.yellow_duration - controller._yellow_timer)
        lines = [
            ("FUZZY DECISION",                          C_FUZZY_MODE,    True),
            None,
            (f"YELLOW  {controller._green_axis} -> {other}", C_TIMER_YELLOW, True),
            (f"{remaining} step(s) remaining",          C_TIMER_YELLOW,  False),
        ]

    else:
        cur_axis  = controller._green_axis
        other_ax  = "EW" if cur_axis == "NS" else "NS"
        cur_lvl   = ns_lvl if cur_axis == "NS" else ew_lvl
        other_lvl = ew_lvl if cur_axis == "NS" else ns_lvl

        fraction      = controller._RULE_TABLE[(cur_lvl, other_lvl)]
        effective_max = int(controller.max_green * fraction)
        effective_max = max(effective_max, controller.min_green)
        effective_max = min(effective_max,
                            int(controller.max_green * controller._MAX_EXTENSION_FACTOR))

        if controller._green_timer < controller.min_green:
            action       = f"HOLD  (min {controller.min_green} not reached)"
            action_color = _C_ACTION_KEEP
        elif controller._green_timer >= effective_max:
            action       = f"SWITCHING TO  {other_ax}"
            action_color = _C_ACTION_SWITCH
        elif fraction > 1.0:
            action       = f"EXTEND  {cur_axis} GREEN"
            action_color = _C_ACTION_EXTEND
        elif fraction < 1.0:
            action       = f"SWITCH SOONER  (favor {other_ax})"
            action_color = _C_ACTION_SWITCH
        else:
            action       = f"KEEP  {cur_axis} GREEN"
            action_color = _C_ACTION_KEEP

        rule_label, rule_consequence = _FUZZY_RULE_DESCRIPTIONS.get(
            (cur_lvl, other_lvl), ("unknown rule", "no description available"))

        ns_txt = f"{ns_q} car" + ("s" if ns_q != 1 else "")
        ew_txt = f"{ew_q} car" + ("s" if ew_q != 1 else "")

        lines = [
            ("FUZZY DECISION",                              C_FUZZY_MODE,        True),
            None,
            (f"NS  =  {ns_lvl:<6}  ({ns_txt})",            _lvl_color(ns_lvl),  False),
            (f"EW  =  {ew_lvl:<6}  ({ew_txt})",            _lvl_color(ew_lvl),  False),
            None,
            (f"Rule:  {rule_label}",                        C_TEXT,              False),
            (f"  {rule_consequence}",                       C_TEXT_DIM,          False),
            None,
            (f"Action:  {action}",                          action_color,        True),
        ]

    PX      = 8
    PY      = 8
    LINE_H  = 20
    SEP_H   = 10
    PAD     = 9
    PANEL_W = 290

    panel_h = PAD
    for item in lines:
        panel_h += SEP_H if item is None else LINE_H
    panel_h += PAD

    bg = pygame.Surface((PANEL_W, panel_h), pygame.SRCALPHA)
    bg.fill((10, 12, 22, 225))
    surface.blit(bg, (PX, PY))
    pygame.draw.rect(surface, C_FUZZY_MODE,
                     (PX, PY, PANEL_W, panel_h), 2, border_radius=6)

    tx = PX + PAD
    ty = PY + PAD

    for item in lines:
        if item is None:
            sep_y = ty + SEP_H // 2
            pygame.draw.line(surface, (50, 55, 85),
                             (PX + 6, sep_y), (PX + PANEL_W - 6, sep_y), 1)
            ty += SEP_H
        else:
            text, color, bold = item
            font = fonts["label"] if bold else fonts["small"]
            surf = font.render(text, True, color)
            surface.blit(surf, (tx, ty))
            ty += LINE_H


# =============================================================================
# Q-LEARNING EXPLANATION HELPERS
# =============================================================================

def _q_natural_language_reason(
    ns_lvl:      str,
    ew_lvl:      str,
    q_ns:        float,
    q_ew:        float,
    active_axis: str,
) -> str:
    """جملة بسيطة تشرح سبب اختيار Q-agent للمحور الحالي (مستوى الازدحام أولاً ثم Q-value)."""
    _RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    ns_rank = _RANK[ns_lvl]
    ew_rank = _RANK[ew_lvl]

    if ns_rank > ew_rank:
        verb = "keeping" if active_axis == "NS" else "switching to"
        return f"N-S congestion higher -- {verb} N-S green"
    elif ew_rank > ns_rank:
        verb = "keeping" if active_axis == "EW" else "switching to"
        return f"E-W congestion higher -- {verb} E-W green"
    else:
        # Equal congestion levels: the learned Q-values break the tie.
        if q_ns > q_ew:
            verb = "keeping" if active_axis == "NS" else "choosing"
            return f"N-S learned value higher -- {verb} N-S green"
        elif q_ew > q_ns:
            verb = "keeping" if active_axis == "EW" else "choosing"
            return f"E-W learned value higher -- {verb} E-W green"
        else:
            axis_label = "N-S" if active_axis == "NS" else "E-W"
            return f"Traffic balanced -- holding {axis_label} green"


# =============================================================================
# Q-LEARNING EXPLANATION PANEL
# =============================================================================

def draw_q_explanation_panel(
    surface:      pygame.Surface,
    fonts:        dict,
    controller:   QLearningTrafficController,
    intersection: "Intersection",
) -> None:
    """لوحة شرح Q-learning: السبب، حالة الطوابير، قيم Q المتعلمة، المرحلة (حدود بنفسجية)."""
    def _level_color(level: str) -> tuple:
        """Colour-code a traffic level: green=LOW, amber=MEDIUM, red=HIGH."""
        if level == "LOW":    return _C_FUZZY_LOW
        if level == "HIGH":   return _C_FUZZY_HIGH
        return _C_FUZZY_MEDIUM

    ql       = intersection.queue_lengths()
    ns_q     = ql["N"] + ql["S"]
    ew_q     = ql["E"] + ql["W"]
    state    = controller.get_state(intersection)
    ns_lvl, ew_lvl = state
    q_ns     = controller.get_q_value(state, "SET_NS")
    q_ew     = controller.get_q_value(state, "SET_EW")

    active_axis = (
        controller._target_axis if controller._in_yellow
        else controller._green_axis
    )

    reason = _q_natural_language_reason(ns_lvl, ew_lvl, q_ns, q_ew, active_axis)

    PX      = 8
    PY      = 8
    PANEL_W = 262
    LINE_H  = 22
    SEP_H   = 10
    PAD     = 8

    panel_h = PAD + LINE_H + 4 + 2 * LINE_H + SEP_H + 2 * LINE_H + SEP_H + 2 * LINE_H + PAD

    bg_rect = pygame.Rect(PX, PY, PANEL_W, panel_h)
    bg_surf = pygame.Surface((PANEL_W, panel_h), pygame.SRCALPHA)
    bg_surf.fill((10, 12, 28, 210))
    surface.blit(bg_surf, (PX, PY))
    pygame.draw.rect(surface, C_Q_MODE, bg_rect, 2, border_radius=6)

    tx = PX + 6
    ty = PY + PAD

    hdr = fonts["label"].render("Q-LEARNING DECISION", True, C_Q_MODE)
    surface.blit(hdr, (tx, ty))
    ty += LINE_H
    pygame.draw.line(surface, C_Q_MODE,
                     (PX + 4, ty - 2), (PX + PANEL_W - 4, ty - 2), 1)
    ty += 4

    if " -- " in reason:
        part1, part2 = reason.split(" -- ", 1)
        surface.blit(fonts["label"].render(part1, True, C_TEXT), (tx, ty))
        ty += LINE_H
        surface.blit(fonts["label"].render(f"  -> {part2}", True, C_TEXT), (tx, ty))
        ty += LINE_H
    else:
        surface.blit(fonts["label"].render(reason, True, C_TEXT), (tx, ty))
        ty += LINE_H * 2   # keep spacing consistent with the two-line case

    pygame.draw.line(surface, (50, 55, 85),
                     (PX + 6, ty + 3), (PX + PANEL_W - 6, ty + 3), 1)
    ty += SEP_H

    ns_cars = f"{ns_q} car" + ("s" if ns_q != 1 else "")
    ew_cars = f"{ew_q} car" + ("s" if ew_q != 1 else "")
    surface.blit(fonts["small"].render(
        f"N-S: {ns_cars}  [{ns_lvl}]", True, _level_color(ns_lvl)), (tx, ty))
    ty += LINE_H
    surface.blit(fonts["small"].render(
        f"E-W: {ew_cars}  [{ew_lvl}]", True, _level_color(ew_lvl)), (tx, ty))
    ty += LINE_H

    pygame.draw.line(surface, (50, 55, 85),
                     (PX + 6, ty + 3), (PX + PANEL_W - 6, ty + 3), 1)
    ty += SEP_H

    preferred_ns = q_ns >= q_ew
    ns_mark  = "  [preferred]" if preferred_ns     else ""
    ew_mark  = "  [preferred]" if not preferred_ns else ""
    ns_col   = C_Q_MODE        if preferred_ns     else C_TEXT_DIM
    ew_col   = C_Q_MODE        if not preferred_ns else C_TEXT_DIM

    surface.blit(fonts["small"].render(
        f"N-S score: {q_ns:+.2f}{ns_mark}", True, ns_col), (tx, ty))
    ty += LINE_H
    surface.blit(fonts["small"].render(
        f"E-W score: {q_ew:+.2f}{ew_mark}", True, ew_col), (tx, ty))
    ty += LINE_H

    if controller._in_yellow:
        tgt_label  = "N-S" if controller._target_axis == "NS" else "E-W"
        phase_txt  = f"Switching to {tgt_label} (yellow)"
        phase_col  = _C_FUZZY_MEDIUM
        timer_val  = controller._yellow_timer
        timer_max  = controller.yellow_duration
    else:
        axis_label = "N-S" if controller._green_axis == "NS" else "E-W"
        phase_txt  = f"{axis_label} is GREEN"
        phase_col  = _C_FUZZY_LOW
        timer_val  = controller._green_timer
        timer_max  = controller.max_green

    surface.blit(fonts["small"].render(
        f"{phase_txt}  [{timer_val}/{timer_max}]", True, phase_col), (tx, ty))


# =============================================================================
# SPLIT-SCREEN PANEL
# =============================================================================

def _draw_split_panel(state: SimState, panel_fonts: dict) -> pygame.Surface:
    """رسم لوحة محاكاة كاملة (دقة كاملة) جاهزة للتصغير: الطرق، السيارات، الإشارات، لوحة القرار."""
    surf = pygame.Surface((SIM_W, SIM_H))
    surf.fill(C_BG)
    draw_roads(surf)
    _active_axis = getattr(state.controller, "green_axis", None)
    if _active_axis in ("NS", "EW"):
        draw_active_axis_highlight(surf, _active_axis)
    draw_cars(surf, state.visual_cars, state.congestion_dirs)
    draw_lights_with_timers(
        surf, state.intersection.lights, state.glow_timers,
        state.controller, panel_fonts["light_timer"])
    draw_direction_labels(surf, panel_fonts["compass"])
    # Queue labels appear only for significant queues (threshold in draw_queue_labels).
    draw_queue_labels(surf, panel_fonts["queue_label"], state.intersection)
    draw_congestion_banner(surf, panel_fonts["banner"], state.congestion_dirs)

    if state.mode == "fuzzy":
        draw_fuzzy_explanation_panel(
            surf, panel_fonts, state.controller, state.intersection)
    elif state.mode == "rule":
        draw_rule_explanation_panel(
            surf, panel_fonts, state.controller, state.intersection)
    elif state.mode == "q":
        draw_q_explanation_panel(
            surf, panel_fonts, state.controller, state.intersection)
    else:
        draw_phase_badge(surf, panel_fonts["label"], state.controller, SIM_W // 2, 10)

    return surf


def draw_split_metrics_bar(
    surface:      pygame.Surface,
    fonts:        dict,
    fixed:        SimState,
    smart:        SimState,
    step:         int,
    paused:       bool,
    step_frames:  int,
) -> None:
    """شريط المقاييس السفلي: يقارن المتحكمَين جنباً إلى جنب (passed، avg wait، عداد الخطوات)."""
    bar_y = _SPLIT_LABEL_H + _SPLIT_PANEL_H
    mid   = _SPLIT_WIN_W // 2

    pygame.draw.rect(surface, C_STATUS_BG, (0, bar_y, _SPLIT_WIN_W, _SPLIT_METRICS_H))
    pygame.draw.line(surface, C_DIVIDER, (0, bar_y), (_SPLIT_WIN_W, bar_y), 2)
    pygame.draw.line(surface, C_DIVIDER, (mid, bar_y), (mid, bar_y + _SPLIT_METRICS_H), 1)

    spd   = RENDER_FPS / max(step_frames, 1)
    steps = fonts["small"].render(
        f"Step: {step} / {TOTAL_STEPS}   ({spd:.1f} steps/sec)", True, C_TEXT_DIM)
    surface.blit(steps, steps.get_rect(center=(mid, bar_y + 11)))

    def _bar_color(mode: str) -> tuple:
        if mode == "fuzzy":  return C_FUZZY_MODE
        if mode == "fixed":  return C_FIXED_MODE
        if mode == "q":      return C_Q_MODE
        return C_SMART_MODE   # "rule" / "smart"

    for i, (state, color) in enumerate(
            [(fixed, _bar_color(fixed.mode)), (smart, _bar_color(smart.mode))]):
        bx  = 22 if i == 0 else mid + 22
        avg = state.metrics.average_wait_time()

        y = bar_y + 28
        surface.blit(
            fonts["label"].render(f"Cars passed:  {state.metrics.total_passed}", True, color),
            (bx, y))
        y += 22
        avg_text = f"{avg:.1f} steps" if avg is not None else "—"
        surface.blit(
            fonts["small"].render(f"Avg wait:     {avg_text}", True, C_TEXT_DIM),
            (bx, y))

    if paused:
        p = fonts["label"].render("PAUSED — SPACE to resume", True, C_PAUSED)
        surface.blit(p, p.get_rect(center=(mid, bar_y + _SPLIT_METRICS_H - 28)))

    hint = fonts["key"].render(
        "SPACE pause  |  \u2192 step  |  \u2191/\u2193 speed  |  R restart  |  A accident  |  ESC quit",
        True, C_TEXT_DIM)
    surface.blit(hint, hint.get_rect(center=(mid, bar_y + _SPLIT_METRICS_H - 12)))


def _draw_split_decision_overlay(
    surface:       pygame.Surface,
    fonts:         dict,
    message_lines: List[str],
    accent_color:  tuple = C_SMART_MODE,
) -> None:
    """طبقة إيقاف القرار على لوحة الذكي (يمين) فقط — اللوحة اليسرى تبقى مرئية للمقارنة."""
    panel_x = _SPLIT_PANEL_W + _SPLIT_GAP
    panel_y = _SPLIT_LABEL_H

    veil = pygame.Surface((_SPLIT_PANEL_W, _SPLIT_PANEL_H), pygame.SRCALPHA)
    veil.fill((5, 8, 20, 195))
    surface.blit(veil, (panel_x, panel_y))

    pw     = min(460, _SPLIT_PANEL_W - 16)
    line_h = 24
    ph     = 28 + len(message_lines) * line_h + 18
    ppx    = panel_x + (_SPLIT_PANEL_W - pw) // 2
    ppy    = panel_y + (_SPLIT_PANEL_H - ph) // 2

    bg = pygame.Surface((pw, ph), pygame.SRCALPHA)
    bg.fill((12, 16, 36, 242))
    surface.blit(bg, (ppx, ppy))
    pygame.draw.rect(surface, (30, 50, 30), (ppx - 1, ppy - 1, pw + 2, ph + 2), 1, border_radius=10)
    pygame.draw.rect(surface, accent_color, (ppx, ppy, pw, ph), 2, border_radius=10)

    ty = ppy + 16
    for i, line in enumerate(message_lines):
        if not line:
            ty += line_h // 2    # blank line = half-height spacer
            continue

        if i == 0:
            s = fonts["phase_big"].render(line, True, accent_color)
            surface.blit(s, s.get_rect(center=(ppx + pw // 2, ty + s.get_height() // 2)))
            ty += s.get_height() + 4
            pygame.draw.line(surface, (40, 80, 40),
                             (ppx + 12, ty), (ppx + pw - 12, ty), 1)
            ty += 6
            continue

        if i == 1:
            s = fonts["phase_big"].render(line, True, C_TEXT)
            surface.blit(s, s.get_rect(center=(ppx + pw // 2, ty + s.get_height() // 2)))
            ty += s.get_height() + 2
            continue

        if "SPACE" in line:
            s = fonts["label"].render(line, True, C_PAUSED)
            surface.blit(s, s.get_rect(center=(ppx + pw // 2, ty + s.get_height() // 2)))
            ty += line_h
            continue

        if line == "Reason:":
            s = fonts["label"].render(line, True, C_TEXT_DIM)
            surface.blit(s, (ppx + 18, ty))
        elif line.startswith("NS"):
            s = fonts["label"].render(line, True, C_CAR["N"])
            surface.blit(s, (ppx + 18, ty))
        elif line.startswith("EW"):
            s = fonts["label"].render(line, True, C_CAR["E"])
            surface.blit(s, (ppx + 18, ty))
        else:
            s = fonts["label"].render(line, True, C_TEXT)
            surface.blit(s, (ppx + 18, ty))
        ty += line_h


def draw_panel_decision_overlay(
    surface:      pygame.Surface,
    fonts:        dict,
    lines:        List[str],
    panel_x:      int,
    panel_y:      int,
    panel_w:      int,
    panel_h:      int,
    accent_color: tuple = C_SMART_MODE,
) -> None:
    """طبقة قرار مرئية مركزة فوق لوحة محددة: header + شرح + "Press SPACE" (حدود ملونة)."""
    if not lines:
        return

    veil = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    veil.fill((5, 8, 20, 200))
    surface.blit(veil, (panel_x, panel_y))

    display_lines = list(lines) + ["", "Press  SPACE  to continue"]

    HEADER_H = 36
    LINE_H   = 24
    PAD_V    = 14
    box_w    = min(440, panel_w - 20)
    box_h    = PAD_V + HEADER_H + (len(display_lines) - 1) * LINE_H + PAD_V

    box_x = panel_x + (panel_w - box_w) // 2
    box_y = panel_y + (panel_h - box_h) // 2

    bg = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    bg.fill((10, 14, 30, 248))
    surface.blit(bg, (box_x, box_y))
    pygame.draw.rect(surface, (25, 35, 25),
                     (box_x - 1, box_y - 1, box_w + 2, box_h + 2), 1, border_radius=10)
    pygame.draw.rect(surface, accent_color,
                     (box_x, box_y, box_w, box_h), 2, border_radius=10)

    cx = box_x + box_w // 2
    ty = box_y + PAD_V

    for i, line in enumerate(display_lines):
        if i == 0:
            s = fonts["phase_big"].render(line, True, accent_color)
            surface.blit(s, s.get_rect(center=(cx, ty + s.get_height() // 2)))
            ty += HEADER_H
            # Thin separator below header
            pygame.draw.line(surface, (40, 70, 40),
                             (box_x + 14, ty - 4), (box_x + box_w - 14, ty - 4), 1)

        elif not line:
            ty += LINE_H // 2

        elif "SPACE" in line:
            s = fonts["label"].render(line, True, C_PAUSED)
            surface.blit(s, s.get_rect(center=(cx, ty + s.get_height() // 2)))
            ty += LINE_H

        elif "Action" in line:
            s = fonts["label"].render(line, True, accent_color)
            surface.blit(s, (box_x + 18, ty))
            ty += LINE_H

        else:
            s = fonts["label"].render(line, True, C_TEXT)
            surface.blit(s, (box_x + 18, ty))
            ty += LINE_H


# =============================================================================
# EMERGENCY MODE — ACCIDENT SCENARIO
# =============================================================================

# المحور الآمن للطوارئ لكل اتجاه حادث
_EMERGENCY_ROUTE: Dict[str, str] = {
    "N": "EW",
    "S": "EW",
    "E": "NS",
    "W": "NS",
}

_DIR_LABEL: Dict[str, str] = {
    "N": "NORTH ROAD",
    "S": "SOUTH ROAD",
    "E": "EAST ROAD",
    "W": "WEST ROAD",
}

_AXIS_LABEL: Dict[str, str] = {
    "NS": "North-South",
    "EW": "East-West",
}


def _apply_emergency_lights(
    intersection:       "Intersection",
    accident_direction: str,
) -> None:
    """إجبار إشارات التقاطع على وضع الطوارئ: المحور المقابل للحادث أخضر، الباقي أحمر."""
    emergency_axis = _EMERGENCY_ROUTE[accident_direction]

    if emergency_axis == "NS":
        light_states = {
            "N": LightState.GREEN, "S": LightState.GREEN,
            "E": LightState.RED,   "W": LightState.RED,
        }
    else:  # "EW"
        light_states = {
            "N": LightState.RED,   "S": LightState.RED,
            "E": LightState.GREEN, "W": LightState.GREEN,
        }

    for direction, ls in light_states.items():
        intersection.lights[direction].set_state(ls)


def draw_accident_overlay(
    surface:            pygame.Surface,
    fonts:              dict,
    accident_direction: str,
) -> None:
    """نافذة إشعار الحادث: موقع الحادث + مسار الطوارئ + "Press SPACE to activate"."""
    W = _SPLIT_WIN_W
    H = _SPLIT_WIN_H

    dir_label    = _DIR_LABEL[accident_direction]
    route_axis   = _EMERGENCY_ROUTE[accident_direction]
    route_label  = _AXIS_LABEL[route_axis]
    C_ACCIDENT   = (230, 60, 60)

    veil = pygame.Surface((W, H), pygame.SRCALPHA)
    veil.fill((5, 5, 15, 210))
    surface.blit(veil, (0, 0))

    HEADER_H = 40
    LINE_H   = 28
    PAD_V    = 20
    box_w    = min(560, W - 40)
    # Rows: header + sep + blank + location + route + note + blank + instruction
    box_h    = PAD_V + HEADER_H + 8 + 6 * LINE_H + PAD_V
    box_x    = (W - box_w) // 2
    box_y    = (H - box_h) // 2

    bg = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    bg.fill((18, 6, 6, 252))
    surface.blit(bg, (box_x, box_y))
    pygame.draw.rect(surface, (80, 20, 20),
                     (box_x - 2, box_y - 2, box_w + 4, box_h + 4), 2, border_radius=10)
    pygame.draw.rect(surface, C_ACCIDENT,
                     (box_x, box_y, box_w, box_h), 2, border_radius=10)

    cx = box_x + box_w // 2
    ty = box_y + PAD_V

    hdr = fonts["phase_big"].render("[!]  TRAFFIC ACCIDENT DETECTED", True, C_ACCIDENT)
    surface.blit(hdr, hdr.get_rect(center=(cx, ty + hdr.get_height() // 2)))
    ty += HEADER_H
    pygame.draw.line(surface, C_ACCIDENT,
                     (box_x + 14, ty - 2), (box_x + box_w - 14, ty - 2), 1)
    ty += 8

    body = [
        ("",                                                     C_TEXT,          False),
        (f"Location:        {dir_label}",                        C_TEXT,          False),
        (f"Emergency route: {route_label} axis is clear",        (90, 210, 90),   False),
        ("Both simulations will switch to emergency mode",        C_TEXT_DIM,      False),
        ("",                                                     C_TEXT,          False),
        ("Press  SPACE  to activate emergency mode",              C_PAUSED,        True),
    ]
    for text, colour, centred in body:
        if not text:
            ty += LINE_H // 2
            continue
        s = fonts["label"].render(text, True, colour)
        if centred:
            surface.blit(s, s.get_rect(center=(cx, ty + s.get_height() // 2)))
        else:
            surface.blit(s, (box_x + 22, ty))
        ty += LINE_H


def draw_emergency_hud(
    surface:            pygame.Surface,
    fonts:              dict,
    accident_direction: str,
) -> None:
    """شريط طوارئ أحمر في رأس الشاشة: الطريق المغلق + المحور الآمن (يُعرض كل إطار)."""
    W           = _SPLIT_WIN_W
    C_EMERG     = (210, 50, 50)
    BANNER_H    = _SPLIT_LABEL_H

    dir_label   = _DIR_LABEL[accident_direction]
    route_axis  = _EMERGENCY_ROUTE[accident_direction]
    route_label = _AXIS_LABEL[route_axis].upper()

    banner_bg = pygame.Surface((W, BANNER_H), pygame.SRCALPHA)
    banner_bg.fill((70, 8, 8, 235))
    surface.blit(banner_bg, (0, 0))
    pygame.draw.line(surface, C_EMERG, (0, BANNER_H - 2), (W, BANNER_H - 2), 2)

    msg = (f"[!] EMERGENCY MODE ACTIVE"
           f"  |  {dir_label} BLOCKED"
           f"  |  {route_label} AXIS: CLEAR")
    s = fonts["phase_big"].render(msg, True, C_EMERG)
    surface.blit(s, s.get_rect(center=(W // 2, BANNER_H // 2)))


# =============================================================================
# ACCIDENT SCENARIO — DRAWING AND CAPTURE HELPERS
# =============================================================================

# Crash-car colours — distinct from normal traffic cars so they pop visually.
_C_CRASH_CAR   = (200,  55,  55)   # bright red body — "damaged" look
_C_CRASH_BORD  = (120,  15,  15)   # darker red border
_C_WARN_FILL   = (255, 215,   0)   # yellow warning triangle fill
_C_WARN_EDGE   = (180, 130,   0)   # amber warning triangle border
_C_WARN_MARK   = ( 40,  30,   0)   # dark mark inside the warning symbol


def draw_crash_scene(
    surface:            pygame.Surface,
    accident_direction: str,
    font:               Optional[pygame.font.Font] = None,
) -> None:
    """رسم مشهد الحادث: سيارتان حمراوان + مثلث تحذيري في الطريق المغلق (70 px خارج خط التوقف)."""
    cx, cy = _crash_pixel_pos(accident_direction)
    horizontal = accident_direction in ("E", "W")

    if horizontal:
        car1 = pygame.Rect(cx - 32, cy - 14, 30, 16)
        car2 = pygame.Rect(cx +  4, cy -  6, 30, 16)
        tri_cx = cx - 8
        tri_top_y = cy - 38
        tri = [
            (tri_cx,      tri_top_y),
            (tri_cx - 14, tri_top_y + 22),
            (tri_cx + 14, tri_top_y + 22),
        ]
        mark_cx, mark_cy = tri_cx, tri_top_y + 14
    else:
        car1 = pygame.Rect(cx - 14, cy - 32, 16, 30)
        car2 = pygame.Rect(cx -  6, cy +  4, 16, 30)
        tri_cx = cx + 32
        tri_top_y = cy - 12
        tri = [
            (tri_cx,      tri_top_y),
            (tri_cx - 14, tri_top_y + 22),
            (tri_cx + 14, tri_top_y + 22),
        ]
        mark_cx, mark_cy = tri_cx, tri_top_y + 14

    for car in (car1, car2):
        pygame.draw.rect(surface, _C_CRASH_CAR,  car, border_radius=3)
        pygame.draw.rect(surface, _C_CRASH_BORD, car, 2, border_radius=3)

    pygame.draw.polygon(surface, _C_WARN_FILL, tri)
    pygame.draw.polygon(surface, _C_WARN_EDGE, tri, 2)

    pygame.draw.rect(surface, _C_WARN_MARK,
                     pygame.Rect(mark_cx - 2, mark_cy - 9, 4, 10))
    pygame.draw.circle(surface, _C_WARN_MARK, (mark_cx, mark_cy + 4), 2)

    if font is not None:
        label = font.render("CRASH", True, _C_WARN_FILL)
        if horizontal:
            surface.blit(label, label.get_rect(center=(cx - 8, cy - 52)))
        else:
            surface.blit(label, label.get_rect(center=(cx + 52, cy)))


def capture_snapshot(screen: pygame.Surface, directory: str) -> str:
    """حفظ لقطة PNG للنافذة باسم ثابت accident_snapshot.png؛ يُنشئ المجلد إن لزم."""
    os.makedirs(directory, exist_ok=True)
    filename = "accident_snapshot.png"
    filepath = os.path.join(os.path.abspath(directory), filename)
    pygame.image.save(screen, filepath)
    return filepath


def draw_email_alert_overlay(
    surface:            pygame.Surface,
    fonts:              dict,
    accident_direction: str,
    snapshot_path:      str,
) -> None:
    """طبقة بريد إلكتروني تجريبي: To/Cc/Subject/Body/مرفق لقطة الشاشة (بصري فقط)."""
    W = _SPLIT_WIN_W
    H = _SPLIT_WIN_H

    dir_label   = _DIR_LABEL[accident_direction]
    route_axis  = _EMERGENCY_ROUTE[accident_direction]
    route_label = _AXIS_LABEL[route_axis]

    C_EMAIL_HDR  = ( 60, 200,  90)    # green header — "sent successfully"
    C_EMAIL_BODY = (200, 210, 220)    # light body text
    C_EMAIL_DIM  = (120, 130, 150)    # dim label colour
    C_EMAIL_ATT  = (140, 170, 230)    # blue-ish attachment filename

    LINE_H  = 26
    PAD     = 20
    BOX_W   = min(600, W - 60)

    # Count lines dynamically
    body_lines = [
        f"A traffic accident has been detected on {dir_label}.",
        f"Emergency services have been dispatched.",
        f"{route_label} axis is clear for emergency vehicles.",
    ]
    n_lines = 3 + 2 + len(body_lines) + 2 + 1   # headers + sep + body + sep + attach
    BOX_H   = PAD + 38 + 8 + n_lines * LINE_H + PAD

    box_x = (W - BOX_W) // 2
    box_y = (H - BOX_H) // 2

    # ── Semi-transparent dark veil ────────────────────────────────────────────
    veil = pygame.Surface((W, H), pygame.SRCALPHA)
    veil.fill((5, 10, 20, 190))
    surface.blit(veil, (0, 0))

    # ── Panel background ──────────────────────────────────────────────────────
    panel = pygame.Surface((BOX_W, BOX_H), pygame.SRCALPHA)
    panel.fill((12, 18, 30, 252))
    surface.blit(panel, (box_x, box_y))
    # Border: dim outer then coloured accent
    pygame.draw.rect(surface, (30, 55, 30),
                     (box_x - 2, box_y - 2, BOX_W + 4, BOX_H + 4), 2,
                     border_radius=10)
    pygame.draw.rect(surface, C_EMAIL_HDR,
                     (box_x, box_y, BOX_W, BOX_H), 2, border_radius=10)

    tx  = box_x + PAD
    cx  = box_x + BOX_W // 2
    ty  = box_y + PAD

    # ── Header ────────────────────────────────────────────────────────────────
    hdr_surf = fonts["phase_big"].render("\u2709  ALERT EMAIL SENT", True, C_EMAIL_HDR)
    surface.blit(hdr_surf, hdr_surf.get_rect(center=(cx, ty + hdr_surf.get_height() // 2)))
    ty += 38
    pygame.draw.line(surface, C_EMAIL_HDR,
                     (box_x + 14, ty), (box_x + BOX_W - 14, ty), 1)
    ty += 8

    # ── Address fields ────────────────────────────────────────────────────────
    snap_name = os.path.basename(snapshot_path) if snapshot_path else "accident_snapshot.png"
    fields = [
        ("To:",      "hospital@example.com",    C_EMAIL_BODY),
        ("Cc:",      "police@example.com",       C_EMAIL_BODY),
        ("Subject:", "Traffic Accident Detected", C_EMAIL_BODY),
    ]
    for label, value, col in fields:
        lbl_s = fonts["label"].render(label, True, C_EMAIL_DIM)
        val_s = fonts["label"].render(value, True, col)
        surface.blit(lbl_s, (tx, ty))
        surface.blit(val_s, (tx + 90, ty))
        ty += LINE_H

    pygame.draw.line(surface, C_EMAIL_DIM,
                     (box_x + 14, ty + 4), (box_x + BOX_W - 14, ty + 4), 1)
    ty += 14

    # ── Body ──────────────────────────────────────────────────────────────────
    body_lbl = fonts["label"].render("Message:", True, C_EMAIL_DIM)
    surface.blit(body_lbl, (tx, ty))
    ty += LINE_H
    for line in body_lines:
        s = fonts["small"].render(line, True, C_EMAIL_BODY)
        surface.blit(s, (tx + 12, ty))
        ty += LINE_H

    pygame.draw.line(surface, C_EMAIL_DIM,
                     (box_x + 14, ty + 4), (box_x + BOX_W - 14, ty + 4), 1)
    ty += 14

    # ── Attachment ────────────────────────────────────────────────────────────
    att_label = fonts["label"].render("[Attachment]", True, C_EMAIL_DIM)
    att_name  = fonts["label"].render(snap_name, True, C_EMAIL_ATT)
    surface.blit(att_label, (tx, ty))
    surface.blit(att_name,  (tx + att_label.get_width() + 10, ty))


def draw_accident_flash(
    surface:      pygame.Surface,
    fonts:        dict,
    phase_frames: int,
) -> None:
    """وميض أحمر بملء الشاشة في مرحلة FLASH: يتلاشى تدريجياً مع عنوان "ACCIDENT DETECTED"."""
    W, H = _SPLIT_WIN_W, _SPLIT_WIN_H

    half   = max(_FLASH_FRAMES // 2, 1)
    if phase_frames <= half:
        alpha = int(200 * phase_frames / half)       # 0 → 200
    else:
        t     = (phase_frames - half) / max(half, 1)
        alpha = int(200 * (1.0 - t))                 # 200 → 0
    alpha = max(0, min(255, alpha))

    veil = pygame.Surface((W, H), pygame.SRCALPHA)
    veil.fill((180, 20, 20, alpha))
    surface.blit(veil, (0, 0))

    if alpha < 30:
        return

    C_FLASH_HDR = (255, 255, 255)
    C_FLASH_SUB = (255, 210, 100)

    hdr = fonts["phase_big"].render("ACCIDENT DETECTED", True, C_FLASH_HDR)
    sub = fonts["label"].render(
        f"Location: {_DIR_LABEL[ACCIDENT_DIRECTION]}  —  Emergency services notified",
        True, C_FLASH_SUB)

    cx, cy = W // 2, H // 2
    surface.blit(hdr, hdr.get_rect(center=(cx, cy - 18)))
    surface.blit(sub, sub.get_rect(center=(cx, cy + 18)))


def draw_ambulance_status(
    surface: pygame.Surface,
    fonts:   dict,
) -> None:
    """شريط حالة صغير في مرحلة HANDLING: "Ambulance handling the situation..." (أصفر)."""
    W      = _SPLIT_WIN_W
    panel_mid_y = _SPLIT_LABEL_H + _SPLIT_PANEL_H - 28   # bottom of panel area

    C_AMB_TEXT = (255, 210,  60)   # amber — urgent but not alarming
    C_AMB_BG   = ( 35,  28,   8, 210)

    msg  = fonts["phase_big"].render(
        "Ambulance handling the situation...", True, C_AMB_TEXT)
    pad  = 14
    bw   = msg.get_width()  + pad * 2
    bh   = msg.get_height() + pad
    bx   = (W - bw) // 2
    by   = panel_mid_y - bh // 2

    bg = pygame.Surface((bw, bh), pygame.SRCALPHA)
    bg.fill(C_AMB_BG)
    surface.blit(bg, (bx, by))
    pygame.draw.rect(surface, C_AMB_TEXT, (bx, by, bw, bh), 2, border_radius=6)
    surface.blit(msg, msg.get_rect(center=(W // 2, by + bh // 2)))


def draw_recovery_message(
    surface:      pygame.Surface,
    fonts:        dict,
    phase_frames: int,
) -> None:
    """طبقة "Traffic restored" باللون الأخضر خلال مرحلة RECOVERY — يتلاشى تدريجياً."""
    W, H = _SPLIT_WIN_W, _SPLIT_WIN_H

    alpha = min(255, int(255 * phase_frames / 15))

    C_REC_VEIL = (  8,  40,  12, int(160 * alpha / 255))
    C_REC_HDR  = ( 80, 225, 100)
    C_REC_SUB  = (160, 220, 170)
    C_REC_BDR  = ( 50, 180,  70)

    veil = pygame.Surface((W, H), pygame.SRCALPHA)
    veil.fill(C_REC_VEIL)
    surface.blit(veil, (0, 0))

    hdr_s = fonts["phase_big"].render(
        "Traffic restored to normal operation", True, C_REC_HDR)
    sub_s = fonts["label"].render(
        "All signals operating normally  |  Emergency cleared", True, C_REC_SUB)

    PAD  = 22
    bw   = max(hdr_s.get_width(), sub_s.get_width()) + PAD * 2
    bh   = hdr_s.get_height() + sub_s.get_height() + PAD * 2 + 8
    bx   = (W - bw) // 2
    by   = (H - bh) // 2

    box_surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
    box_surf.fill((10, 35, 14, int(240 * alpha / 255)))
    surface.blit(box_surf, (bx, by))
    pygame.draw.rect(surface, C_REC_BDR, (bx, by, bw, bh), 2, border_radius=10)

    cx = W // 2
    ty = by + PAD
    surface.blit(hdr_s, hdr_s.get_rect(center=(cx, ty + hdr_s.get_height() // 2)))
    ty += hdr_s.get_height() + 8
    surface.blit(sub_s, sub_s.get_rect(center=(cx, ty + sub_s.get_height() // 2)))


# Ambulance body dimensions on the full 800 × 800 panel surface.
# These will be automatically scaled down with the rest of the panel.
_AMB_LONG  = 38    # length along the direction of travel (px)
_AMB_SHORT = 22    # width across the direction of travel (px)

# Colours
_AMB_BODY    = (238, 240, 245)   # near-white vehicle body
_AMB_BORDER  = ( 70,  75,  95)   # dark outline
_AMB_CROSS   = (210,  35,  35)   # red cross marking
_AMB_STRIPE  = (210,  35,  35)   # red side stripe (same red)
_AMB_WINDOWS = (160, 200, 230)   # light-blue windscreen tint


def draw_ambulance(
    surface:    pygame.Surface,
    amb:        AmbulanceVehicle,
    panel_font: Optional[pygame.font.Font] = None,
) -> None:
    """رسم الإسعاف على السطح كامل الدقة (800×800) قبل التصغير. NS=عمودي، EW=أفقي."""
    half_l = _AMB_LONG  // 2
    half_s = _AMB_SHORT // 2

    if amb.axis == "NS":
        cx = CX - LANE_HALF
        cy = int(amb.pos)

        body    = pygame.Rect(cx - half_s, cy - half_l, _AMB_SHORT, _AMB_LONG)
        stripe  = pygame.Rect(cx + half_s - 5, cy - half_l + 2, 3, _AMB_LONG - 4)
        wind    = pygame.Rect(cx - half_s + 3, cy - half_l + 3, _AMB_SHORT - 6, _AMB_LONG // 3)
        cross_h = pygame.Rect(cx - half_s + 3, cy - 4, _AMB_SHORT - 6, 8)
        cross_v = pygame.Rect(cx - 4, cy - half_l + _AMB_LONG // 3 + 2,
                              8, _AMB_LONG - _AMB_LONG // 3 - 8)

    else:  # "EW"
        cx = int(amb.pos)
        cy = CY - LANE_HALF

        body    = pygame.Rect(cx - half_l, cy - half_s, _AMB_LONG, _AMB_SHORT)
        stripe  = pygame.Rect(cx - half_l + 2, cy + half_s - 5, _AMB_LONG - 4, 3)
        wind    = pygame.Rect(cx - half_l + 3, cy - half_s + 3, _AMB_LONG // 3, _AMB_SHORT - 6)
        cross_h = pygame.Rect(cx - half_l + _AMB_LONG // 3 + 2, cy - 4,
                              _AMB_LONG - _AMB_LONG // 3 - 8, 8)
        cross_v = pygame.Rect(cx - 4, cy - half_s + 3, 8, _AMB_SHORT - 6)

    pygame.draw.rect(surface, _AMB_BODY,    body,   border_radius=3)
    pygame.draw.rect(surface, _AMB_BORDER,  body, 2, border_radius=3)
    pygame.draw.rect(surface, _AMB_STRIPE,  stripe)
    pygame.draw.rect(surface, _AMB_WINDOWS, wind, border_radius=2)
    pygame.draw.rect(surface, _AMB_CROSS,   cross_h, border_radius=1)
    pygame.draw.rect(surface, _AMB_CROSS,   cross_v, border_radius=1)

    if panel_font is not None:
        label_surf = panel_font.render("AMB", True, _AMB_CROSS)
        label_rect = label_surf.get_rect(center=(body.centerx, body.centery))
        surface.blit(label_surf, label_rect)


def run_split_screen() -> None:
    """الحلقة الرئيسية لوضع split-screen: تشغيل متحكمَين بنفس البذرة جنباً إلى جنب.
    SPACE=إيقاف/تشغيل  →=خطوة  ↑/↓=سرعة  R=إعادة  A=حادث  G=رسوم  ESC=خروج.
    """
    if LEFT_CONTROLLER == "rule":
        _left_label      = "RULE-BASED CONTROLLER"
        _left_color      = C_SMART_MODE
        _left_comp_name  = "Rule"
        _left_comp_color = C_COMP_SMART
    elif LEFT_CONTROLLER == "q":
        _left_label      = "Q-LEARNING CONTROLLER"
        _left_color      = C_Q_MODE
        _left_comp_name  = "Q-Learn"
        _left_comp_color = C_COMP_SMART
    else:   # "fixed"
        _left_label      = "FIXED CONTROLLER"
        _left_color      = C_FIXED_MODE
        _left_comp_name  = "Fixed"
        _left_comp_color = C_COMP_FIXED

    if RIGHT_CONTROLLER == "fuzzy":
        _right_label      = "FUZZY LOGIC CONTROLLER"
        _right_color      = C_FUZZY_MODE
        _right_comp_name  = "Fuzzy"
        _right_comp_color = C_COMP_SMART   # reuse green in the comparison table
    elif RIGHT_CONTROLLER == "q":
        _right_label      = "Q-LEARNING CONTROLLER"
        _right_color      = C_Q_MODE
        _right_comp_name  = "Q-Learn"
        _right_comp_color = C_COMP_SMART
    else:   # "rule"
        _right_label      = "SMART CONTROLLER"
        _right_color      = C_SMART_MODE
        _right_comp_name  = "Smart"
        _right_comp_color = C_COMP_SMART

    screen = pygame.display.set_mode((_SPLIT_WIN_W, _SPLIT_WIN_H))
    pygame.display.set_caption(
        f"Traffic Simulation — {_left_comp_name} vs {_right_comp_name} (Split-Screen)")
    clock = pygame.time.Clock()

    fonts = {
        "label":     pygame.font.SysFont("monospace", 13, bold=True),
        "small":     pygame.font.SysFont("monospace", 13),
        "key":       pygame.font.SysFont("monospace", 11),
        "hud_large": pygame.font.SysFont("monospace", 16, bold=True),
        "phase_big": pygame.font.SysFont("monospace", 20, bold=True),
        "mode":      pygame.font.SysFont("monospace", 17, bold=True),
        "decision":  pygame.font.SysFont("monospace", 12),
        "compass":   pygame.font.SysFont("monospace", 22, bold=True),
        "banner":    pygame.font.SysFont("monospace", 14, bold=True),
        "overflow":  pygame.font.SysFont("monospace", 12, bold=True),
        "timer_big": pygame.font.SysFont("monospace", 30, bold=True),
        "queue_label": pygame.font.SysFont("monospace", 12, bold=True),
        "light_timer": pygame.font.SysFont("monospace", 18, bold=True),
        "explanation": pygame.font.SysFont("monospace", 13, bold=True),
    }
    panel_fonts = _build_panel_fonts(_SPLIT_SCALE)

    step_frames = STEP_FRAMES_SLOW if PRESENTATION_MODE else STEP_FRAMES_NORMAL

    def _fresh_states():
        return _build_sim_state(LEFT_CONTROLLER), _build_sim_state(RIGHT_CONTROLLER)

    fixed_state, smart_state = _fresh_states()

    frame_acc              = 0
    paused                 = False
    done                   = False
    left_overlay_active    = False
    right_overlay_active   = False
    showing_end_screen     = False

    accident_active    = False
    emergency_mode     = False
    accident_direction = ACCIDENT_DIRECTION   # default comes from config
    ambulance: Optional[AmbulanceVehicle] = None

    scenario: Optional[ScenarioState] = (
        ScenarioState()
        if ENABLE_ACCIDENT_SCENARIO and SCENARIO_MODE == "accident"
        else None
    )

    def _do_step() -> None:
        """تقدم كلا المحاكيَين خطوة واحدة بالتزامن مع معالجة الطوارئ وتوقف القرار."""
        nonlocal done, left_overlay_active, right_overlay_active, paused

        _step_sim_state(fixed_state)
        _step_sim_state(smart_state)

        if emergency_mode:
            _apply_emergency_lights(fixed_state.intersection, accident_direction)
            _apply_emergency_lights(smart_state.intersection, accident_direction)

        if fixed_state.sim.current_time >= TOTAL_STEPS:
            done = True

        if SMART_DECISION_PAUSE and not done and not emergency_mode:
            if getattr(fixed_state.controller, "made_notable_decision", False):
                fixed_state.controller.made_notable_decision = False
                left_overlay_active  = True
                paused               = True
            if getattr(smart_state.controller, "made_notable_decision", False):
                smart_state.controller.made_notable_decision = False
                right_overlay_active = True
                paused               = True

    def _restart() -> None:
        """إعادة تعيين كل الحالة وإعادة تشغيل كلا المحاكيَين من الخطوة 0."""
        nonlocal fixed_state, smart_state, frame_acc, paused, done
        nonlocal left_overlay_active, right_overlay_active, showing_end_screen
        nonlocal accident_active, emergency_mode, accident_direction
        nonlocal ambulance, scenario

        fixed_state, smart_state  = _fresh_states()
        frame_acc                 = 0
        paused                    = False
        done                      = False
        left_overlay_active       = False
        right_overlay_active      = False
        showing_end_screen        = False
        accident_active    = False
        emergency_mode     = False
        accident_direction = ACCIDENT_DIRECTION
        ambulance          = None
        scenario = (
            ScenarioState()
            if ENABLE_ACCIDENT_SCENARIO and SCENARIO_MODE == "accident"
            else None
        )
        pygame.display.set_caption(
            f"Traffic Simulation — {_left_comp_name} vs {_right_comp_name} (Split-Screen)")

    def _tick_scenario() -> None:
        """آلة حالات السيناريو المبرمج — تُستدعى كل إطار قبل الرسم."""
        nonlocal accident_active, emergency_mode, accident_direction, ambulance

        if scenario is None or done:
            return

        scenario.phase_frames += 1          # count every frame in current phase
        step = fixed_state.sim.current_time  # read current simulation step

        # ── PRE ── normal simulation, waiting for the accident step ───────────
        if scenario.phase == AccidentPhase.PRE:
            if step >= ACCIDENT_START_STEP:
                scenario.phase        = AccidentPhase.FLASH
                scenario.phase_frames = 0
                accident_active       = True          # crash cars now visible
                accident_direction    = ACCIDENT_DIRECTION
                # emergency_mode stays False — flash first, then activate

        # ── FLASH ── dramatic impact moment ───────────────────────────────────
        elif scenario.phase == AccidentPhase.FLASH:
            if scenario.phase_frames >= _FLASH_FRAMES:
                scenario.phase        = AccidentPhase.APPROACHING
                scenario.phase_frames = 0
                emergency_mode        = True          # override lights
                ambulance = create_scenario_ambulance(ACCIDENT_DIRECTION)

        # ── APPROACHING ── ambulance moving toward crash ──────────────────────
        elif scenario.phase == AccidentPhase.APPROACHING:
            if ambulance is not None and ambulance_has_arrived(ambulance):
                scenario.phase        = AccidentPhase.HANDLING
                scenario.phase_frames = 0
                # Snapshot is taken by the draw section on this first frame.

        # ── HANDLING ── ambulance at crash, "handling situation" text shown ───
        elif scenario.phase == AccidentPhase.HANDLING:
            if scenario.phase_frames >= _HANDLING_FRAMES:
                scenario.phase        = AccidentPhase.EMAIL
                scenario.phase_frames = 0

        # ── EMAIL ── simulated alert email overlay visible ─────────────────────
        elif scenario.phase == AccidentPhase.EMAIL:
            if scenario.phase_frames >= _EMAIL_FRAMES:
                scenario.phase        = AccidentPhase.LEAVING
                scenario.phase_frames = 0
                emergency_mode        = False         # restore normal lights
                # Put the ambulance into exiting mode — it drives off-screen.
                if ambulance is not None:
                    ambulance.target_pos = None
                    ambulance.exiting    = True

        # ── LEAVING ── ambulance driving off the far edge ─────────────────────
        elif scenario.phase == AccidentPhase.LEAVING:
            # Check whether the ambulance has fully left the panel.
            off_screen = False
            if ambulance is None:
                off_screen = True
            else:
                limit = SIM_H if ambulance.axis == "NS" else SIM_W
                if ambulance.pos > limit + 60:
                    ambulance  = None          # remove from scene
                    off_screen = True
            if off_screen:
                scenario.phase        = AccidentPhase.RECOVERY
                scenario.phase_frames = 0
                accident_active       = False  # crash cars now removed

        # ── RECOVERY ── normal operation, recovery message visible ────────────
        elif scenario.phase == AccidentPhase.RECOVERY:
            if scenario.phase_frames >= _RECOVERY_FRAMES:
                scenario.phase        = AccidentPhase.DONE
                scenario.phase_frames = 0

        # ── DONE ── scenario fully complete; sim runs normally ────────────────
        # (Nothing to do; normal controller runs for the rest of TOTAL_STEPS.)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()

                elif event.key == pygame.K_SPACE:
                    if done:
                        _restart()
                    elif accident_active and not emergency_mode:
                        emergency_mode = True
                        paused         = False
                        ambulance = create_ambulance(accident_direction)
                    elif left_overlay_active or right_overlay_active:
                        left_overlay_active  = False
                        right_overlay_active = False
                        paused               = False
                    else:
                        paused = not paused

                elif event.key == pygame.K_RIGHT:
                    if (not done and paused
                            and not accident_active
                            and not (left_overlay_active or right_overlay_active)):
                        _do_step()
                        frame_acc = 0

                elif event.key == pygame.K_UP:
                    step_frames = max(STEP_FRAMES_MIN, step_frames - STEP_FRAMES_DELTA)

                elif event.key == pygame.K_DOWN:
                    step_frames = min(STEP_FRAMES_MAX, step_frames + STEP_FRAMES_DELTA)

                elif event.key == pygame.K_r:
                    _restart()

                elif event.key == pygame.K_g:
                    # G key: generate and display graphs for the latest run.
                    # Only active on the final comparison screen (done=True).
                    if done:
                        show_graphs_for_latest_run()

                elif event.key == pygame.K_a:
                    # ── Interactive accident trigger ───────────────────────────
                    # Only active when ENABLE_ACCIDENT_SCENARIO = True and
                    # SCENARIO_MODE = "normal".  Both flags must agree.
                    if ENABLE_ACCIDENT_SCENARIO and SCENARIO_MODE == "normal":
                        if (not done
                                and not emergency_mode
                                and not accident_active
                                and not left_overlay_active
                                and not right_overlay_active):
                            accident_active    = True
                            accident_direction = ACCIDENT_DIRECTION
                            paused             = True  # pause while overlay shown

        # ── Scripted scenario tick ─────────────────────────────────────────────
        # Runs every frame so phase-frame counters are not stretched by pauses.
        # Skipped entirely when ENABLE_ACCIDENT_SCENARIO = False.
        if ENABLE_ACCIDENT_SCENARIO and SCENARIO_MODE == "accident":
            _tick_scenario()

        # Advance simulation
        if not paused and not done:
            frame_acc += 1
            if frame_acc >= step_frames:
                _do_step()
                frame_acc = 0

        step_t = frame_acc / max(step_frames, 1)
        phase  = current_phase(step_t)

        # Decay glow timers
        for state in (fixed_state, smart_state):
            for d in state.glow_timers:
                if state.glow_timers[d] > 0:
                    state.glow_timers[d] -= 1

        # Animate cars
        if not paused:
            update_car_positions(fixed_state.visual_cars,
                                 fixed_state.intersection.lights, step_t, phase)
            update_car_positions(smart_state.visual_cars,
                                 smart_state.intersection.lights, step_t, phase)

        # ── Draw ──────────────────────────────────────────────────────────────

        if done and not showing_end_screen:
            # Simulation finished — switch to comparison view.
            # No window resize needed: draw_split_final_comparison() fits
            # within the existing _SPLIT_WIN_W × _SPLIT_WIN_H window.
            showing_end_screen = True
            pygame.display.set_caption("Traffic Simulation — Final Comparison")

            # ── Export results to CSV (runs exactly once per completed run) ───
            # Both summary and time-series files are written here.
            # The call is silent on success; errors are printed but do not
            # crash the display so the comparison screen still appears.
            try:
                export_run_results(
                    scenario_name = f"{_left_comp_name}_vs_{_right_comp_name}",
                    left_name     = _left_comp_name,
                    right_name    = _right_comp_name,
                    left_metrics  = fixed_state.metrics,
                    right_metrics = smart_state.metrics,
                )
            except Exception as _csv_err:
                print(f"[CSV export] warning: {_csv_err}")

            # ── Save results to SQLite database ──────────────────────────────
            try:
                from datetime import datetime

                init_db()

                run_id = insert_run(
                    run_timestamp    = datetime.now().isoformat(sep=" ", timespec="seconds"),
                    scenario_name    = f"{_left_comp_name}_vs_{_right_comp_name}",
                    left_controller  = _left_comp_name,
                    right_controller = _right_comp_name,
                )

                lm = fixed_state.metrics
                rm = smart_state.metrics

                insert_summary(
                    run_id            = run_id,
                    left_avg_wait     = lm.average_wait_time(),
                    right_avg_wait    = rm.average_wait_time(),
                    left_avg_queue    = lm.average_queue_length(),
                    right_avg_queue   = rm.average_queue_length(),
                    left_throughput   = lm.throughput(),
                    right_throughput  = rm.throughput(),
                    left_cars_passed  = lm.total_passed,
                    right_cars_passed = rm.total_passed,
                    left_cars_left    = lm.cars_left_in_queue,
                    right_cars_left   = rm.cars_left_in_queue,
                )

                def _build_timeseries_rows(metrics, controller_name):
                    """Convert queue snapshots + departed cars into DB row dicts."""
                    from simulation.car import Car
                    departed_sorted = sorted(
                        (c for c in metrics._departed_cars if c.departure_time is not None),
                        key=lambda c: c.departure_time,
                    )
                    passed_so_far = 0
                    dep_pointer   = 0
                    rows = []
                    for snap in metrics._queue_snapshots:
                        t = snap["timestep"]
                        n = snap.get("N", 0)
                        s = snap.get("S", 0)
                        e = snap.get("E", 0)
                        w = snap.get("W", 0)
                        while (dep_pointer < len(departed_sorted)
                               and departed_sorted[dep_pointer].departure_time <= t):
                            passed_so_far += 1
                            dep_pointer   += 1
                        rows.append({
                            "timestep":    t,
                            "total_queue": n + s + e + w,
                            "ns_queue":    n + s,
                            "ew_queue":    e + w,
                            "passed_cars": passed_so_far,
                        })
                    return rows

                insert_timeseries_batch(run_id, _left_comp_name,  _build_timeseries_rows(lm, _left_comp_name))
                insert_timeseries_batch(run_id, _right_comp_name, _build_timeseries_rows(rm, _right_comp_name))

                print(f"[DB] Saved run to database: run_id={run_id}")

            except Exception as _db_err:
                print(f"[DB] warning: {_db_err}")

        if showing_end_screen:
            # Draw the comparison screen every frame until the user restarts.
            screen.fill(C_BG)
            draw_split_final_comparison(
                screen, fonts, fixed_state.metrics, smart_state.metrics,
                left_name=_left_comp_name,   left_color=_left_comp_color,
                right_name=_right_comp_name, right_color=_right_comp_color)
            pygame.display.flip()
            clock.tick(RENDER_FPS)
            continue

        # Normal split-screen view
        screen.fill(C_BG)

        # Draw and scale each panel
        fixed_surf  = _draw_split_panel(fixed_state,  panel_fonts)
        smart_surf  = _draw_split_panel(smart_state,  panel_fonts)

        # ── Crash scene (scripted mode, on full-res panel BEFORE scaling) ──────
        # Visible from FLASH phase through LEAVING.  Removed in RECOVERY/DONE
        # because accident_active becomes False there, which is what we test.
        # accident_active is also True during the interactive A-key flow, so
        # both modes are covered by a single check.
        if accident_active:
            draw_crash_scene(fixed_surf, ACCIDENT_DIRECTION,
                             panel_fonts.get("queue_label"))
            draw_crash_scene(smart_surf, ACCIDENT_DIRECTION,
                             panel_fonts.get("queue_label"))

        # ── Ambulance (on full-res panel BEFORE scaling) ──────────────────────
        # Present during APPROACHING (moving), HANDLING (stopped), EMAIL
        # (stopped), and LEAVING (exiting).  None in all other phases.
        # update_ambulance() is a no-op when the ambulance is stationary
        # (directed mode, already at target_pos).
        if ambulance is not None:
            if not paused:
                update_ambulance(ambulance)
            draw_ambulance(fixed_surf, ambulance, panel_fonts.get("tiny"))
            draw_ambulance(smart_surf, ambulance, panel_fonts.get("tiny"))

        fixed_scaled = pygame.transform.smoothscale(
            fixed_surf,  (_SPLIT_PANEL_W, _SPLIT_PANEL_H))
        smart_scaled = pygame.transform.smoothscale(
            smart_surf,  (_SPLIT_PANEL_W, _SPLIT_PANEL_H))

        panel_y = _SPLIT_LABEL_H
        fixed_x = 0
        smart_x = _SPLIT_PANEL_W + _SPLIT_GAP

        screen.blit(fixed_scaled, (fixed_x, panel_y))
        screen.blit(smart_scaled, (smart_x, panel_y))

        # Panel header bars — tinted background + large label for each side.
        for lbl, lx, panel_cx, col in [
            (_left_label,  fixed_x, fixed_x + _SPLIT_PANEL_W // 2, _left_color),
            (_right_label, smart_x, smart_x + _SPLIT_PANEL_W // 2, _right_color),
        ]:
            # Dark tinted background strip
            hdr_bg = pygame.Surface((_SPLIT_PANEL_W, _SPLIT_LABEL_H), pygame.SRCALPHA)
            hdr_bg.fill((*[c // 6 for c in col], 230))
            screen.blit(hdr_bg, (lx, 0))
            # Bottom accent line
            pygame.draw.line(screen, col,
                             (lx, _SPLIT_LABEL_H - 2),
                             (lx + _SPLIT_PANEL_W, _SPLIT_LABEL_H - 2), 2)
            # Label text — use the larger phase_big font for visibility
            s = fonts["phase_big"].render(lbl, True, col)
            screen.blit(s, s.get_rect(center=(panel_cx, _SPLIT_LABEL_H // 2)))

        # Centre divider line
        div_x = _SPLIT_PANEL_W + _SPLIT_GAP // 2
        pygame.draw.line(screen, C_DIVIDER,
                         (div_x, 0), (div_x, panel_y + _SPLIT_PANEL_H), 2)

        # Metrics bar
        draw_split_metrics_bar(
            screen, fonts, fixed_state, smart_state,
            fixed_state.sim.current_time, paused, step_frames)

        # Decision pause overlays — one per panel, shown independently.
        # Each overlay appears over whichever controller made a notable decision.
        if left_overlay_active:
            draw_panel_decision_overlay(
                screen, fonts,
                fixed_state.controller.last_decision_explanation,
                fixed_x, panel_y, _SPLIT_PANEL_W, _SPLIT_PANEL_H,
                _left_color)
        if right_overlay_active:
            draw_panel_decision_overlay(
                screen, fonts,
                smart_state.controller.last_decision_explanation,
                smart_x, panel_y, _SPLIT_PANEL_W, _SPLIT_PANEL_H,
                _right_color)

        # ══════════════════════════════════════════════════════════════════════
        # SCREEN-SPACE OVERLAYS  (drawn after panel blitting — topmost layer)
        # Order matters: each overlay is drawn on top of everything below it.
        # ══════════════════════════════════════════════════════════════════════

        # ── Interactive mode: accident confirmation modal ─────────────────────
        # Shown only in SCENARIO_MODE = "normal" when the user pressed A but
        # has not yet pressed SPACE to confirm the emergency.
        if SCENARIO_MODE == "normal" and accident_active and not emergency_mode:
            draw_accident_overlay(screen, fonts, accident_direction)

        # ── Emergency HUD banner (replaces header bar) ────────────────────────
        # Active whenever emergency_mode is True — covers both interactive mode
        # (after SPACE) and scripted APPROACHING / HANDLING / EMAIL phases.
        if emergency_mode:
            draw_emergency_hud(screen, fonts, accident_direction)

        # ─────────────────────────── SCRIPTED MODE ONLY ───────────────────────
        if SCENARIO_MODE == "accident" and scenario is not None:
            if scenario.phase == AccidentPhase.FLASH:
                draw_accident_flash(screen, fonts, scenario.phase_frames)
            elif scenario.phase == AccidentPhase.HANDLING:
                draw_ambulance_status(screen, fonts)

            if (scenario.phase == AccidentPhase.HANDLING
                    and not scenario.snapshot_taken):
                path = capture_snapshot(screen, SNAPSHOT_DIR)
                scenario.snapshot_taken = True
                scenario.snapshot_path  = path
            elif scenario.phase == AccidentPhase.EMAIL:
                draw_email_alert_overlay(
                    screen, fonts, ACCIDENT_DIRECTION, scenario.snapshot_path)
            elif scenario.phase == AccidentPhase.RECOVERY:
                draw_recovery_message(screen, fonts, scenario.phase_frames)

        pygame.display.flip()
        clock.tick(RENDER_FPS)


# =============================================================================
# MAIN LOOP
# =============================================================================

def main() -> None:
    """تهيئة Pygame وتشغيل الحلقة الرئيسية — split-screen أو تسلسل العرض التلقائي."""
    pygame.init()
    if SPLIT_SCREEN_MODE:
        run_split_screen()
        return
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Smart Traffic — Graduation Project Demo")
    clock = pygame.time.Clock()

    fonts = {
        "mode":        pygame.font.SysFont("monospace", 17, bold=True),
        "label":       pygame.font.SysFont("monospace", 13, bold=True),
        "small":       pygame.font.SysFont("monospace", 13),
        "decision":    pygame.font.SysFont("monospace", 12),
        "key":         pygame.font.SysFont("monospace", 12),
        "hud_large":   pygame.font.SysFont("monospace", 17, bold=True),
        "hud_small":   pygame.font.SysFont("monospace", 15),
        "compass":     pygame.font.SysFont("monospace", 22, bold=True),
        "banner":      pygame.font.SysFont("monospace", 14, bold=True),
        "overflow":    pygame.font.SysFont("monospace", 12, bold=True),
        "timer_big":   pygame.font.SysFont("monospace", 30, bold=True),
        "phase_big":   pygame.font.SysFont("monospace", 22, bold=True),
        "queue_label": pygame.font.SysFont("monospace", 12, bold=True),
        "explanation": pygame.font.SysFont("monospace", 13, bold=True),
        "light_timer": pygame.font.SysFont("monospace", 18, bold=True),
    }

    current_mode = "fixed" if DEMO_SEQUENCE_MODE else MODE
    step_frames  = STEP_FRAMES_SLOW if PRESENTATION_MODE else STEP_FRAMES_NORMAL

    def _build(mode: str = current_mode):
        """Create a fresh simulation and reset all visual state."""
        s, inter, met, ctrl, name = build_simulation(mode)
        vc: Dict[str, List[VisualCar]] = {"N": [], "S": [], "E": [], "W": []}
        return s, inter, met, ctrl, name, vc

    sim, intersection, metrics, controller, ctrl_name, visual_cars = _build()

    frame_acc          = 0
    manual_frames_left = 0
    paused             = False
    done               = False
    glow_timers: Dict[str, int] = {"N": 0, "S": 0, "E": 0, "W": 0}
    congestion_dirs: List[str]  = []

    demo_state              = DemoState.DEMO_FIXED if DEMO_SEQUENCE_MODE else DemoState.RUNNING
    metrics_fixed:  Optional[Metrics] = None
    metrics_smart:  Optional[Metrics] = None
    transition_frames_left  = 0
    demo_done_handled       = False

    decision_pause_active:  bool       = False
    decision_pause_message: List[str]  = []

    # ──────────────────────────────────────────────────────────────────────────
    def _run_one_step() -> None:
        """تقدم خطوة واحدة وتحديث كامل الحالة المرئية (سيارات، توهج، ازدحام، توقف قرار)."""
        nonlocal done, congestion_dirs
        nonlocal decision_pause_active, decision_pause_message, paused

        prev_states = {d: lr.state for d, lr in intersection.lights.items()}

        was_in_yellow: bool = (
            current_mode in ("smart", "fuzzy")
            and hasattr(controller, "_in_yellow")
            and controller._in_yellow
        )

        snapshot_car_positions(visual_cars)
        prev_queue = intersection.queue_lengths()

        sim.step()

        new_queue = intersection.queue_lengths()
        sync_visual_cars(visual_cars, prev_queue, new_queue)

        for d, lr in intersection.lights.items():
            if lr.state != prev_states[d]:
                glow_timers[d] = GLOW_FRAMES

        congestion_dirs = [d for d, q in new_queue.items() if q >= CONGESTION_THRESHOLD]

        if sim.current_time >= TOTAL_STEPS:
            done = True

        if (SMART_DECISION_PAUSE
                and current_mode in ("smart", "fuzzy")
                and not was_in_yellow
                and hasattr(controller, "_in_yellow")
                and controller._in_yellow):
            decision_pause_message = _build_decision_message(controller, intersection)
            decision_pause_active  = True
            paused                 = True

    def _full_restart() -> None:
        """Restart the entire demo sequence from the beginning."""
        nonlocal sim, intersection, metrics, controller, ctrl_name, visual_cars
        nonlocal frame_acc, manual_frames_left, paused, done
        nonlocal glow_timers, congestion_dirs
        nonlocal demo_state, metrics_fixed, metrics_smart
        nonlocal transition_frames_left, demo_done_handled, current_mode
        nonlocal decision_pause_active, decision_pause_message

        current_mode = "fixed" if DEMO_SEQUENCE_MODE else MODE
        sim, intersection, metrics, controller, ctrl_name, visual_cars = _build(current_mode)
        frame_acc             = 0
        manual_frames_left    = 0
        paused                = False
        done                  = False
        glow_timers           = {"N": 0, "S": 0, "E": 0, "W": 0}
        congestion_dirs       = []
        decision_pause_active  = False
        decision_pause_message = []
        demo_state            = DemoState.DEMO_FIXED if DEMO_SEQUENCE_MODE else DemoState.RUNNING
        metrics_fixed         = None
        metrics_smart         = None
        transition_frames_left= 0
        demo_done_handled     = False

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()

                elif event.key == pygame.K_SPACE:
                    if demo_state == DemoState.DEMO_COMPARE:
                        _full_restart()
                    elif decision_pause_active:
                        decision_pause_active = False
                        paused = False
                    else:
                        paused = not paused

                elif event.key == pygame.K_RIGHT:
                    if not done and demo_state not in (
                            DemoState.DEMO_TRANS, DemoState.DEMO_COMPARE):
                        _run_one_step()
                        frame_acc          = 0
                        manual_frames_left = step_frames

                elif event.key == pygame.K_UP:
                    step_frames = max(STEP_FRAMES_MIN, step_frames - STEP_FRAMES_DELTA)

                elif event.key == pygame.K_DOWN:
                    step_frames = min(STEP_FRAMES_MAX, step_frames + STEP_FRAMES_DELTA)

                elif event.key == pygame.K_r:
                    _full_restart()

                elif event.key == pygame.K_m:
                    if not DEMO_SEQUENCE_MODE:
                        current_mode = RIGHT_CONTROLLER if current_mode == "fixed" else "fixed"
                        sim, intersection, metrics, controller, ctrl_name, visual_cars = _build(current_mode)
                        frame_acc = 0; manual_frames_left = 0
                        paused = False; done = False
                        glow_timers = {"N": 0, "S": 0, "E": 0, "W": 0}
                        congestion_dirs = []

        if done and not demo_done_handled:
            demo_done_handled = True
            if demo_state == DemoState.DEMO_FIXED:
                metrics_fixed          = metrics
                demo_state             = DemoState.DEMO_TRANS
                transition_frames_left = TRANSITION_FRAMES

            elif demo_state == DemoState.DEMO_SMART:
                metrics_smart = metrics
                demo_state    = DemoState.DEMO_COMPARE

        if demo_state == DemoState.DEMO_TRANS:
            transition_frames_left -= 1
            if transition_frames_left <= 0:
                current_mode = RIGHT_CONTROLLER
                sim, intersection, metrics, controller, ctrl_name, visual_cars = _build(RIGHT_CONTROLLER)
                frame_acc             = 0
                manual_frames_left    = 0
                paused                = False
                done                  = False
                demo_done_handled     = False
                glow_timers           = {"N": 0, "S": 0, "E": 0, "W": 0}
                congestion_dirs       = []
                demo_state            = DemoState.DEMO_SMART

        is_live = demo_state in (DemoState.RUNNING, DemoState.DEMO_FIXED,
                                 DemoState.DEMO_SMART)

        if not paused and not done and is_live:
            frame_acc += 1
            if frame_acc >= step_frames:
                _run_one_step()
                frame_acc = 0

        elif paused and manual_frames_left > 0:
            frame_acc = min(step_frames - 1, frame_acc + 1)
            manual_frames_left -= 1

        step_t = frame_acc / max(step_frames, 1)
        phase  = current_phase(step_t)

        for d in glow_timers:
            if glow_timers[d] > 0:
                glow_timers[d] -= 1

        if (not paused or manual_frames_left > 0) and is_live:
            update_car_positions(visual_cars, intersection.lights, step_t, phase)

        if demo_state == DemoState.DEMO_TRANS:
            draw_transition_screen(screen, fonts, transition_frames_left)
            pygame.display.flip()
            clock.tick(RENDER_FPS)
            continue

        if demo_state == DemoState.DEMO_COMPARE:
            screen.fill(C_BG)
            if metrics_fixed and metrics_smart:
                draw_final_comparison(screen, fonts, metrics_fixed, metrics_smart)
            pygame.display.flip()
            clock.tick(RENDER_FPS)
            continue

        # Normal simulation view
        screen.fill(C_BG)
        draw_roads(screen)
        draw_cars(screen, visual_cars, congestion_dirs)
        draw_lights_with_timers(screen, intersection.lights, glow_timers,
                                controller, fonts["light_timer"])
        draw_direction_labels(screen, fonts["compass"])
        draw_queue_labels(screen, fonts["queue_label"], intersection)
        draw_congestion_banner(screen, fonts["banner"], congestion_dirs)
        draw_decision_panel(screen, fonts, controller, intersection, current_mode)

        # Decision overlay sits on top of everything — drawn last so it is
        # never obscured by roads, cars, or the status panel.
        if decision_pause_active:
            draw_decision_overlay(screen, fonts, decision_pause_message)

        draw_status_panel(
            screen, fonts,
            controller      = controller,
            intersection    = intersection,
            metrics         = metrics,
            current_mode    = current_mode,
            step_frames     = step_frames,
            step            = sim.current_time,
            paused          = paused,
            done            = done,
            phase           = phase,
            step_t          = step_t,
            congestion_dirs = congestion_dirs,
            demo_state      = demo_state,
        )

        pygame.display.flip()
        clock.tick(RENDER_FPS)


if __name__ == "__main__":
    main()
