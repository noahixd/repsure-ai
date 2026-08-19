# RepSure AI

Real-time exercise rep counter that runs from a laptop webcam. RepSure uses MediaPipe Pose landmarks and an explainable state machine to count Squats, Lunges, and Jumping Jacks without sending video to an external service.

## Features

- Smooth native webcam preview with browser-side frame sampling
- Full-body visibility validation before analysis
- Squat, Lunge, and Jumping Jack rep counting
- Joint-angle feedback, confidence, phase, and latency display
- Protection against false Squat counts caused by simply bending the torso
- SQLite session summaries and bounded server-side sessions

## Run on Windows

Python 3.12 is recommended because of MediaPipe compatibility.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe app.py
```

Open `http://localhost:7860` and allow camera access. Keep your shoulders, hips, knees, and ankles visible. Begin from a straight standing pose; a repetition is counted after returning to the standing phase.

## Tests

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover landmark normalization, joint angles, session storage, API input validation, state transitions, and the regression where bowing forward must not count as a Squat.

## Project structure

```text
app.py                 Application entry point
src/movesense/         Pose extraction, counting logic, API, storage, and UI
tests/                 Unit and regression tests
requirements.txt       Runtime dependencies
```

## Limitations

- Counting thresholds are geometric heuristics and can vary with camera angle.
- This is a fitness demonstration, not medical or rehabilitation advice.
- Best results require adequate lighting and a full-body camera view.
