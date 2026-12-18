# Runs in vla_testing that the ledgers do not describe

Draft, 2026-12-18. These five groups of run folders are named nowhere in
`TESTING_LEDGER.md`, `DEVELOPMENT_LEDGER.md`, `RESEARCH.md` or `README.md`.
Each entry gives what the folder holds, the headline numbers as the files
state them, and what was not read.

Reading limits: the JSON files of the gap-step runs are too long to read in
full. For those, this draft uses the header fields and the `summary` blocks.
Per-test rows were not read. Each number below comes from a file read for
this draft.

Git: this file sits next to the ledgers, so git tracks it. None of the run
folders it describes is tracked by git (checked with `git ls-files`). The
folder `vla_testing/` is ignored by `workshops/SO-101_SmolVLA_SAM3/.gitignore`
(line 10), so new files there stay out of git. Some files already in
`vla_testing/` are tracked (197 at commit `bb3cdee`).

## 1. Stacking replay of training episode 33 (2026-11-19)

Folder: `vla_testing/stack-training-replay-episode33-20261119-101144/episode-00033/`
(`result.json`).

- Simulator: SAPIEN, task `SO101Stack2Training-v1`, physics `physx_cpu`.
- Instruction: "Stack the smaller cube on the larger one". Command given to
  the model: "put red cube on blue cube".
- Environment seed 33, policy seed 0, 300 steps per command.
- Checkpoint revision `7d9501d2b82c54849fbf98b5e8fa79c3470eb916`.
- Result: `success` false, `failure_stage` "no lift". The gripper released
  (`released` true) but the cube was not lifted (`lifted` false).

Not read: the frame-level data in the same folder.

## 2. Gemma call-list trials (2026-12-01)

Question these runs answer: does Gemma, the local language model that turns
a spoken or typed sentence into a robot command, return the right command
for each sentence? "Typed" means the sentence was sent as text. "Synthetic
voice" means the sentence was played as synthetic speech; the log's "heard"
field is the transcript. "Two steps, each said in full" means a sentence
with two commands. Run logs are in `vla_testing/gemma-call-lists-logs/`. The
script `gemma_call_lists.py` is not in this workshop's `vla_testing/diagnostics/`.
The logs cite `workshops/so101-smolvla/vla_testing/diagnostics/gemma_call_lists.py`,
and no folder of that name exists now. This draft does not locate the script.

Results. Each `result.json` lists its own settings:

| Folder | Runtime and model | Context | Today's sentences, typed | Today's sentences, synthetic voice | Lists, typed | Lists, synthetic voice |
|---|---|---:|---|---|---|---|
| `gemma-call-lists-igpu-trial-125122` (complete) | llama-server 0.6.0-dev on the iGPU, `gemma-4-E4B-it-Q4_0.gguf`, temperature 0.0 | 4096 | 4 of 4 | 3 of 4 | 8 of 8 | 7 of 8 |
| `gemma-call-lists-npu-std-trial-124947` (complete) | FastFlowLM 1.0.13 on the NPU, `gemma4-it:e4b`, mode turbo | 2048 | 4 of 4 | 3 of 4 | 8 of 8 | 7 of 8 |

Times: each command answer came after 0.22 to 0.54 s on the iGPU run and
after 0.92 to 2.05 s on the NPU run (values from the `call after` lines).
On the NPU run, the one miss in the synthetic voice ("put the blue ball in the
box", answered "none") is also in the NPU trial 124750 (below).
The iGPU run's individual misses were not read for this draft.

Runs that did not produce a result:

- `gemma-call-lists-npu-trial-124750`: stopped with a traceback after eight
  sentences. The Gemma server answered 400: "Prompt does not fit in the
  context window: 1132 new prompt tokens ... context length of 1024 tokens".
  This is a setup failure (context too small for the prompt), not a model
  result. No `result.json`.
- `gemma-call-lists-npu-std-125206`: the log stops at line 254 with no
  `ended` line. There is no `.exit` file and no `result.json`. The run did
  not finish.
- `gemma-call-lists-logs/gcl-ready-124726.log` and `check-1.log`: pre-run
  checks, quoted as printed: "21 of today's sentences and 28 new ones; every
  expected answer is in the shape"; "no new sentence is quoted in the
  instructions; 9 of today's sentences are, in both ways of asking";
  "pattern 1452 characters (today's 207); instructions 4020 characters
  (today's 3112)". This draft does not say what "in both ways of asking"
  measures. Two further 54-byte logs, `gcl-true-124726.log` and
  `gcl-false-124726.log`, were not opened.

Script `job.sh` (in `gemma-call-lists-logs/`) runs a command in tmux, writes
its output to a log, writes the exit status to a `.exit` file, and then
signals tmux. It was last changed 2026-12-09.

## 3. Gap-step runs (2026-12-03)

Purpose: not stated in the folders. The names `gap-step0` to `gap-step3`
suggest a series of steps that close a gap between the simulated arm and
the real arm. Confirm the purpose with the author before citing these runs.
Scene: task `stack2-recording-rig`. Where a seed list is given, it is
environment seeds 0 to 19. The files name run
`random-stacking-recording-rig-sapien-20261120-180023` as the stored run.
Robot model: the SO-101 URDF named in the files (under
`third_party/Xbotics-SO101-Sim`). Package versions named in the files:
lerobot 0.7.0, placo 0.9.15, numpy 2.2.6, scipy 1.18.1.

### gap-step0 (09:09 to 09:40)

- `arm-poses.json`: replay of test seed 3 from
  `random-stacking-recording-rig-sapien-20261120-110153`, which stacks in that
  run. 285 steps, 4.6 s. The replay matches the test (0.0 mm difference). The
  simulator's arm model matches the scene at the gripper frame to 0.0002 mm
  in place and 0.0417 degrees in turn.
- `lerobot-ik-3.json`: inverse kinematics (solving for joint angles from a
  target gripper pose). Height targets: red cube on the table 5.5 mm, red cube
  on the blue cube 45.5 mm, carried above the blue cube 115.5 mm. Of 300
  targets, 109 were reached in one call with orientation weight 0.01. A
  search over starting poses found a pose for 15 of the 148 targets not
  reached. Of 500 arm poses drawn, 224 were reached as drawn with weight 0.01
  and 259 with weight 1.0.
- `sam3-on-the-stacking-scene.json`: SAM 3 (Segment Anything Model 3, which
  outlines objects in a picture) on the 20 test scenes. Top camera: the red
  cube's centre lies in the picture in 20 of 20; an outline is named for it
  in 20 of 20. Wrist camera: the red cube's centre lies in the picture in 9
  of 20. SAM 3 time per picture: median 0.198 s top, 0.207 s wrist.
  Largest single top-picture time: 6.693 s.

### gap-step1 (09:56)

`cube-places-from-sam3.json`: 20 tests replayed, one sample every 25 steps,
411 samples. Field names are `distance_mm` and `mean_error_x_y_mm`. The file
does not say what they are measured against; this draft does not confirm
it. At the start of a test, SAM 3 named the red cube in 50 of 50 samples
(median distance 0.74 mm, 95th percentile 1.14 mm) and the blue cube in 50
of 50 (median 1.23 mm). While the red cube lay on the table, median 1.51 mm,
95th percentile 11.01 mm.

### gap-step2 (10:26 to 11:33)

- `moves-on-the-twin.json`: 150 targets asked, 75 had a plan, and all 75
  arrived at rest. No move moved a cube.
- `moves-on-the-twin-carried.json`: the same 150 targets, with the red cube
  held in the gripper. Same counts: 75 with a plan, 75 at rest, no cube moved.
- `held-cube-moves-on-the-twin.json`: 20 stored tests. 12 reached the
  hand-over, 7 had no hand-over in the stored test, and 1 did not hold the
  cube at rest after the hand-over. The control rows (file role "control")
  and the cube rows (role "cube") are close at hand-over: median distance of
  the frame from its commanded place 17.4 mm (cube) and 17.1 mm (control).
  The blue cube moved in 1 cube move and in 0 control moves.

### gap-step3 (12:08 to 15:10)

Baseline: SmolVLA alone on the 20 stored tests (the same in every file)
stacked the cubes in 10 of 20. Failures: no lift 5, dropped cube 3, cube
displaced without grasp 2. Median steps before the scene first reported a
stack: 300.

Program variants: a scripted program places the held cube, after SmolVLA
has carried it to the hand-over. The files use the labels "known" and
"fixed" for two settings; this draft does not check what each label means.
Results as the files state them:

| File | Variant (as the file names it) | Placed | Stacked by the scene's rule | Still stacked at the end | Against SmolVLA alone (both / program only / SmolVLA only / neither) |
|---|---|---:|---:|---:|---|
| `stack-a-held-cube-on-the-twin.json` (also `-filmed.json`) | known | 13 of 20 | 13 | 13 | 10 / 3 / 0 / 7 |
| same | fixed | 13 of 20 | 13 | 13 | 10 / 3 / 0 / 7 |
| `stack-a-held-cube-on-the-twin-blue-from-sam3.json` (also `-filmed.json`) | known, blue place from SAM 3 at the take-over picture | 12 of 20 | 12 | 12 | 9 / 3 / 1 / 7 |
| same | known, blue place from SAM 3, last picture with a whole outline | 13 of 20 | 13 | 13 | 10 / 3 / 0 / 7 |
| `stack-a-held-cube-on-the-twin-blue-after-going-up.json` (also `-filmed.json`) | known, blue place from SAM 3 after going straight up | 8 of 20 (5 stopped: blue outline not whole) | 8 | 8 | 5 / 3 / 5 / 7 |

The "blue from SAM 3" variants also list one test in which SAM 3 named no
blue cube at the take-over picture. The `-filmed` files add video folders
(`top.mp4` and `wrist.mp4` per test); their numbers match the unfilmed files.

Not read: the per-test rows, the step-by-step arm data, and the video
folders' contents.

## 4. Status

- Not yet in any ledger. `RESEARCH.md` links to this file (added 2026-12-18).
- Open questions for the author: the purpose of the gap-step series and
  what the "known" and "fixed" labels mean; whether the NPU run that did not
  finish should be re-run or marked as abandoned.
