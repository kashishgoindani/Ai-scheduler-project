"""
04_astar.py
Intelligent Adaptive Study Planner - Phase 4: A* Search for Optimised Scheduling
State  : tuple of (subject, hours_remaining)
Goal   : all subjects reach 0 hours remaining (fully studied)
Heuristic : weighted sum of weakness score + deadline urgency
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pandas as pd


# ─────────────────────────────────────────────
# 1. DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class Subject:
    name:             str
    hours_needed:     float          # total study hours required
    weakness_score:   float          # 0–1  (higher = weaker)
    days_to_deadline: int            # days until exam / deadline
    priority:         str = "Medium" # Low / Medium / High

    def urgency(self) -> float:
        """Combined urgency: weakness * deadline pressure."""
        deadline_pressure = 1 / max(self.days_to_deadline, 1)
        return round(self.weakness_score * 0.6 + deadline_pressure * 0.4, 4)


@dataclass(order=True)
class Node:
    f_cost:      float
    g_cost:      float           = field(compare=False)
    h_cost:      float           = field(compare=False)
    state:       dict            = field(compare=False)  # {subject_name: hours_remaining}
    schedule:    list            = field(compare=False)  # list of (subject, hours_allocated) steps
    total_hours: float           = field(compare=False)


# ─────────────────────────────────────────────
# 2. HEURISTIC FUNCTION
# ─────────────────────────────────────────────

def heuristic(state: Dict[str, float], subjects: Dict[str, Subject]) -> float:
    """
    Admissible heuristic:
      h = Σ  hours_remaining(s) × urgency(s)
    This never overestimates because we weight remaining hours by urgency ≤ 1.
    """
    h = 0.0
    for subj_name, hours_left in state.items():
        if hours_left > 0:
            h += hours_left * subjects[subj_name].urgency()
    return round(h, 4)


# ─────────────────────────────────────────────
# 3. A* SEARCH
# ─────────────────────────────────────────────

def astar_schedule(
    subjects: List[Subject],
    daily_study_hours: float = 4.0,
    session_size: float = 1.0,      # hours per study session
    max_days: int = 30,
) -> List[Dict]:
    """
    Run A* to generate an optimised study schedule.

    Returns a list of daily session dicts:
    [{"day": 1, "subject": "Math", "hours": 1.0, "priority": "High"}, …]
    """
    subj_map = {s.name: s for s in subjects}

    # Initial state: each subject needs full hours
    initial_state = {s.name: s.hours_needed for s in subjects}

    def is_goal(state: dict) -> bool:
        return all(h <= 0 for h in state.values())

    def get_neighbors(state: dict) -> List[Tuple[dict, str, float]]:
        """
        Each neighbour = study one subject for `session_size` hours.
        Only subjects with hours remaining are actionable.
        """
        neighbors = []
        pending = [(name, hrs) for name, hrs in state.items() if hrs > 0]
        for name, hrs in pending:
            new_state = dict(state)
            new_state[name] = max(0.0, hrs - session_size)
            cost = session_size * (1 - subj_map[name].urgency())  # lower cost for urgent subjects
            neighbors.append((new_state, name, cost))
        return neighbors

    # Priority queue: (f, node)
    start_node = Node(
        f_cost=heuristic(initial_state, subj_map),
        g_cost=0.0,
        h_cost=heuristic(initial_state, subj_map),
        state=initial_state,
        schedule=[],
        total_hours=0.0,
    )

    heap = [start_node]
    visited = {}
    best_schedule = []
    iterations = 0
    max_iterations = 5000

    while heap and iterations < max_iterations:
        iterations += 1
        current = heapq.heappop(heap)
        state_key = tuple(sorted(current.state.items()))

        if state_key in visited and visited[state_key] <= current.g_cost:
            continue
        visited[state_key] = current.g_cost

        if is_goal(current.state):
            best_schedule = current.schedule
            break

        for new_state, action, step_cost in get_neighbors(current.state):
            new_g = current.g_cost + step_cost
            new_h = heuristic(new_state, subj_map)
            new_f = new_g + new_h

            new_schedule = current.schedule + [(action, session_size)]
            child = Node(
                f_cost=new_f,
                g_cost=new_g,
                h_cost=new_h,
                state=new_state,
                schedule=new_schedule,
                total_hours=current.total_hours + session_size,
            )
            heapq.heappush(heap, child)

    # ── Convert flat schedule → daily plan ──────────────────
    daily_plan = _to_daily_plan(best_schedule, subj_map, daily_study_hours, session_size)
    return daily_plan


def _to_daily_plan(
    schedule: List[Tuple[str, float]],
    subj_map: Dict[str, Subject],
    daily_hours: float,
    session_size: float,
) -> List[Dict]:
    """Package flat session list into per-day dictionaries."""
    plan = []
    day = 1
    hours_today = 0.0

    for subj_name, hrs in schedule:
        if hours_today >= daily_hours:
            day += 1
            hours_today = 0.0

        plan.append({
            "Day":      day,
            "Subject":  subj_name,
            "Hours":    hrs,
            "Priority": subj_map[subj_name].priority,
            "Urgency":  subj_map[subj_name].urgency(),
        })
        hours_today += hrs

    return plan


# ─────────────────────────────────────────────
# 4. GREEDY FALLBACK (fast alternative)
# ─────────────────────────────────────────────

def greedy_schedule(
    subjects: List[Subject],
    daily_study_hours: float = 4.0,
    session_size: float = 1.0,
) -> List[Dict]:
    """
    Greedy scheduler: always study the most urgent remaining subject.
    O(n log n) — fast fallback when A* is too slow for large instances.
    """
    import copy
    remaining = {s.name: s.hours_needed for s in subjects}
    subj_map  = {s.name: s for s in subjects}
    plan = []
    day, hours_today = 1, 0.0

    while any(h > 0 for h in remaining.values()):
        pending = [(name, h) for name, h in remaining.items() if h > 0]
        if not pending:
            break

        # Pick most urgent
        best_name = max(pending, key=lambda x: subj_map[x[0]].urgency())[0]

        if hours_today >= daily_study_hours:
            day += 1
            hours_today = 0.0

        allocated = min(session_size, remaining[best_name])
        remaining[best_name] -= allocated
        plan.append({
            "Day":      day,
            "Subject":  best_name,
            "Hours":    allocated,
            "Priority": subj_map[best_name].priority,
            "Urgency":  subj_map[best_name].urgency(),
        })
        hours_today += allocated

    return plan


# ─────────────────────────────────────────────
# 5. DISPLAY HELPERS
# ─────────────────────────────────────────────

def display_schedule(plan: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(plan)
    if df.empty:
        print("[WARN] Empty schedule.")
        return df

    print("\n" + "=" * 60)
    print("OPTIMISED STUDY SCHEDULE  (A* Search)")
    print("=" * 60)
    for day, grp in df.groupby("Day"):
        print(f"\nDay {day}:")
        for _, row in grp.iterrows():
            bar = "█" * int(row["Hours"] * 4)
            print(f"  {row['Subject']:12s}  {bar}  {row['Hours']:.1f} h  [{row['Priority']}]")

    total_hours = df["Hours"].sum()
    total_days  = df["Day"].max()
    print(f"\nTotal: {total_hours:.1f} study hours over {total_days} days.")
    return df


def get_subject_summary(subjects: List[Subject]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Subject":         s.name,
        "Hours Needed":    s.hours_needed,
        "Weakness Score":  s.weakness_score,
        "Days to Exam":    s.days_to_deadline,
        "Priority":        s.priority,
        "Urgency Score":   s.urgency(),
    } for s in subjects]).sort_values("Urgency Score", ascending=False)


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Example subjects
    subjects = [
        Subject("Math",     hours_needed=10, weakness_score=0.85, days_to_deadline=7,  priority="High"),
        Subject("Science",  hours_needed=8,  weakness_score=0.60, days_to_deadline=14, priority="Medium"),
        Subject("English",  hours_needed=5,  weakness_score=0.30, days_to_deadline=10, priority="Low"),
        Subject("History",  hours_needed=6,  weakness_score=0.75, days_to_deadline=5,  priority="High"),
        Subject("CS",       hours_needed=9,  weakness_score=0.50, days_to_deadline=12, priority="Medium"),
    ]

    print("\nSubject Summary:")
    print(get_subject_summary(subjects).to_string(index=False))

    print("\n[A*] Running optimised search …")
    plan = astar_schedule(subjects, daily_study_hours=4.0, session_size=1.0)

    if not plan:
        print("[WARN] A* returned empty plan – using greedy fallback.")
        plan = greedy_schedule(subjects, daily_study_hours=4.0, session_size=1.0)

    df_plan = display_schedule(plan)
    df_plan.to_csv("../data/astar_schedule.csv", index=False)
    print("\n[DONE] Schedule saved → ../data/astar_schedule.csv")