# AA274A — Principles of Robot Autonomy I (Homework Solutions)

Homework solutions from **Stanford AA274A: Principles of Robot Autonomy I**, covering the core autonomy stack: trajectory generation and control, motion planning, computer vision for robotics, and state estimation (EKF and particle filtering) on a TurtleBot platform.

Part of my Stanford Graduate Certificate in Robotics and Autonomous Systems (in progress, expected June 2027). The course final project — an autonomous food-delivery robot — lives in its own repository, linked here as a submodule: [`AA274A_Stanford_final_project`](https://github.com/ricardpaschoeto/AA274A_Stanford_final_project). This course is also collected, with AA203 and Principles of Robot Autonomy II, in the [Robotics and Autonomous Systems Graduate Certificate](https://github.com/ricardpaschoeto/Robotics-and-Autonomous-Systems-Graduate-Certificate) repository.

## What is inside

### HW1 — Trajectory generation and control (`AA274A_HW1`)
- Differential flatness for a quadrotor-style system, pose stabilization, trajectory tracking, and optimal control (parking maneuver), with simulation notebooks and closed/open-loop result plots.
- Code: `P1_differential_flatness.py` … `P4_optimal_control.py`, tests included.

### HW2 — Motion planning (`AA274A_HW2`)
- **A\*** search, **RRT** and **bidirectional RRT** with path shortcutting, and trajectory planning, each with simulation notebooks, tests, and result figures.

### HW3 — Computer vision (`AA274A_HW3`)
- Camera calibration, line extraction from range data, linear filtering and image pyramids, and template matching (stop-sign detection) with scaled templates.
- Extra problem: hardware-accelerated filtering applications.

### HW4 — State estimation (`AA274A_HW4`)
- **Extended Kalman Filter (EKF)** and **particle filter** localization for a TurtleBot in a Gazebo maze, with validation scripts and write-up.

Each homework folder contains the assignment statement, my written solution (PDF), code, and figures.

## Methods and tools

- **Planning & control:** differential flatness, optimal control, A\*, RRT/bidirectional RRT, trajectory tracking
- **Perception:** camera calibration, feature/line extraction, template matching, image pyramids
- **Estimation:** EKF, particle filtering, TurtleBot/Gazebo simulation
- **Stack:** Python (NumPy, Matplotlib), Jupyter notebooks

## How to run

```bash
pip install numpy matplotlib
cd AA274A_HW2 && python P1_astar.py   # example
```

Simulation notebooks (`sim_*.ipynb` in each folder) reproduce the figures in the write-ups. This is coursework: some folders include starter code provided by the course staff, completed as part of the assignments.

## Author

**Ricardo Paschoeto** — Electronic & Computer Engineer; machine learning and instrumentation & control for safety-critical industrial systems.
[LinkedIn](https://www.linkedin.com/in/ricardo-paschoeto-719a9824/) · [GitHub](https://github.com/ricardpaschoeto)
