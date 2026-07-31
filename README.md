# hex_assist_drive

Assistive omni-chassis driving: local occupancy sim + MPPI shared control.

## Layout

```
map/     map generators + generated occupancy maps (.npz / .png)
sim/     ego-centric occupancy simulator + pygame renderer
ctrl/    MPPI controller (cost interface ready to plug in)
main.py  demo loop
```

## Setup

```bash
./venv.sh
source .venv/bin/activate
```

## Generate maps

```bash
python -m map.generate
```

Writes `map/maps/{room,corridor,obstacles,maze}.npz` and preview PNGs.

## Run

```bash
python main.py --help
python main.py                          # obstacles map, render 60 Hz, k=2
python main.py --map map/maps/maze.npz --k 5 --no-inflate
python main.py --axis-rx 2              # if right-stick X is axis 2 on your pad
python main.py --headless --steps 20    # smoke test (no gamepad required)
```

Controls (gamepad): left stick = translation `(vx, vy)`, right stick X = yaw rate `wz`. `Esc` quit.
If yaw does nothing, try `--axis-rx 2` (pad axis layouts differ).

## Frequencies

- Render rate `render_hz` ≤ 60
- Control rate = `render_hz / k`, `k ∈ {1,2,3,5,6,10}`
- Each action is shape `(action_steps, 3)` with `action_steps = round(render_hz)` (1 second plan)
- Each control step executes only the first `k` entries; the rest are overwritten next control

## State / action

- **state**: local occupancy (chassis-centered, heading up; optionally inflated) + held joystick + velocity + collision
- **action**: 1s body-frame velocity sequence; sim applies the leading `k` ticks per control period
- Visualization draws the raw (non-inflated) local grid; collision turns the body red
