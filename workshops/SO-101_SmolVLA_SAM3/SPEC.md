# Spec: voice-commanded picking and stacking with Gemma 4, SAM 3 and SmolVLA

Draft 1, 2026-11-21. Built so far: the voice client and its test
notebook (sections 4.6 and 5.1). Nothing else in this file is built. It follows from
`RESEARCH.md` (the literature and the test results) and from the user's
decisions of 2026-11-21. Measurements of this workshop stay in
`DEVELOPMENT_LEDGER.md` and `TESTING_LEDGER.md`.

State on 2026-11-29, read against the code. "Nothing else in this file is
built" above was true on 2026-11-21 and is not any more.

- **Built:** the voice client and its notebook (4.6, 5.1); the three-cube
  test with its commands as sentences through Gemma (4.7); the live demo
  notebook on the shared pick-and-place loop (4.8); the SAM 3 worker (5.2,
  its amendment); the choice of the cube from Gemma's fields (5.3, its
  amendment); the picture editor (5.4). That is task 1 for three cubes of
  three colours in the twin (section 6, its amendment).
- **Not built:** tasks 2 and 3 (sections 7 and 8); scene facts beyond the
  colour (size, place, kind); the checker as a fresh look at the scene; a
  question back by voice.
- **Where the later changes are.** The list of changes below ends on
  2026-11-22. What changed after that is in section 2 (its entries from
  2026-11-22, late evening, to 2026-11-23) and in section 5.1, departure 6
  (2026-11-27: the answer as plain words, listening without an end-of-speech
  event) and departure 7 (2026-12-14: the test voice as recordings, the
  listening rules of `listening_and_seeing`, "none" without words, a pick
  without an object). Where an older passage and a later departure disagree,
  the later departure holds.

Changed 2026-11-21, after 15:44, on the user's decision of 15:43: task 3
is driven by two commands, "learn the stack" and "rebuild the stack",
spoken or typed; the marker is parked (sections 1, 2, 5.1, 5.2, 8, 9 and
11). Section 4.1 has the plain program's result.

Changed 2026-11-21, after 15:59, on the user's requirement of 15:57: for
every command the user is shown the words Gemma understood and whether
it made a command of them (sections 2, 5 and 5.1). Section 4.4 has the
test of the two new commands; sections 9, 10 and 11 refer to it.

Changed 2026-11-21, after 16:01, on the user's word of 16:01: voice
control follows branch `gemma4-e4b-it_voice_intent` closely as the
working reference (sections 2, 5.1 and 11).

Changed 2026-11-21, after 16:06, on the user's word of 16:06: changing
the instructions to the model for additional commands is allowed and
required; task 1 reuses the branch's command `pick_place` (sections 2,
5.1, 6 and 11).

Changed 2026-11-21, after 16:14, on the user's requirement of 16:14:
every command is translated by Gemma 4 into a robot command or a tool
call, for example `pick_place(object: small red cube, place: box)`
(sections 2, 5.1 and 11). Tool calls were read up in the server's
source and in Google's page.

Changed 2026-11-21, after 16:24, on the user's answers to the question
form that followed: two ways of asking for the call were measured
(section 4.5; sections 5.1, 9, 10 and 11 refer to it); "stop robot"
also goes through Gemma only (sections 2, 5.1 and 11).

Changed 2026-11-21, after 16:31, on the user's answer to the question
form that followed the test: the call has the form of way 1, the
branch's request with its grammar extended by a place and an object of
up to three words (sections 2, 5.1 and 11).

Changed 2026-11-21, after 18:59, on the user's answers to the two
question forms on the commit plan: the Gemma client is in this workshop
as a copy of the branch's files, in `voice/` (sections 2 and 5.1;
section 11, decision 6). Section 4.6 had the voice test notebook (removed 2026-12-17) and
its automated test. Section 10 has a weak point of the live voice
session with a long command; section 11 has it as decision 11.

Changed 2026-11-22, after 17:45, on the user's decisions of that
afternoon: SAM 3 runs through the reference `sam3-tracker-rocm` in a
Python environment of its own, without Docker, as a worker process of
this workshop; the plain PyTorch route is removed (sections 5.2 and 9,
measurement M4; section 11, decisions 2 and 3). Measurements are in the
ledgers and linked, not repeated.

Changed 2026-11-22, after 18:50, on the user's request of that evening
and the answers to two question forms: the three-cube test takes its
commands as sentences through Gemma 4, typed or in the synthetic voice,
and a program of this workshop reads the cube from Gemma's fields
(section 4.7; sections 5.3 and 6 amended; section 10 has a weak point
of the spoken form; section 11, decision 10 refers to it). Stacking
sentences are not part of it (the user: another use case, tested on
its own).

Terms used throughout:

- **VLA (vision-language-action model):** one neural network that takes
  camera pictures and a sentence and gives robot commands. Here it is the
  SmolVLA checkpoint `Harrysunshine/so101-smolvla-sim-real-10task`.
- **Gemma 4 E4B:** the language model, run on one of two backends chosen in
  `configs/models.toml`: on this machine's NPU through FastFlowLM (`flm
  serve`, the default since 2026-11-23), or on the integrated graphics
  through the program `llama-server` of llama.cpp, which
  `scripts/setup_voice.sh` builds under `third_party/`.
- **FastFlowLM (`flm`):** a program that runs language models on the AMD
  XDNA NPU and serves them over the OpenAI chat API; the models are its own
  4-bit builds, pulled into `~/.config/flm/models`.
- **SAM 3 (Segment Anything Model 3):** a model that outlines every
  object named by a text phrase in a picture and follows each outline
  through a stream of pictures.
- **Outline:** what SAM 3 returns for one object: which pixels belong to
  it, with a number that stays the same from picture to picture.
- **Twin:** the simulated SO-101 of this workshop (SAPIEN simulator).

<a id="s-1-the-three-tasks"></a>
## 1. The three tasks

1. Cubes, balls and cylinders of different colours lie anywhere on the
   table. A spoken command names one; the arm picks it up. The same
   object may be there twice, in the same size or in two sizes.
2. Stack cubes of different colours as commanded.
3. The arm is shown a stack of cubes and is told "learn the stack". The
   user scatters the cubes and says "rebuild the stack". The arm
   rebuilds the stack. Both commands can be spoken or typed. (Until
   2026-11-21, 15:43, a turned marker, a blue cylinder joined to a red
   cuboid, gave the two signals. That is parked.)

<a id="s-2-decisions-the-user-fixed-on"></a>
## 2. Decisions the user fixed on 2026-11-21

- The arm is moved by the VLA only. No pick by measured position and
  inverse kinematics.
- One language model: Gemma 4 E4B, as on branch
  `gemma4-e4b-it_voice_intent`.
- Segmentation is SAM 3, in the implementation
  [sam3-tracker-rocm](https://github.com/harrysungit/sam3-tracker-rocm).
- It is built in `workshops/SO-101_SmolVLA_SAM3`; the Gemma server client is
  taken over from the Gemma branch, as a copy of its files in `voice/`
  (the user's answer to the question form on the commit plan; section
  5.1, "Where the client is"). Until 2026-11-22: see the last bullet of
  this section.
- Task 3 has two commands, "learn the stack" and "rebuild the stack".
  They can be spoken, or sent to Gemma 4 as text. The marker is parked
  (15:43).
- Voice control follows branch `gemma4-e4b-it_voice_intent` closely as
  the working reference; voice control is very stable there (16:01).
  What is taken over is taken over as it is. Anything that departs from
  the branch is named in section 5.1 and needs the user's word.
- Changing the instructions to the model (the prompt) to support
  additional commands, `learn_stack` and `rebuild_stack`, is allowed
  and required (16:06).
- Task 1, picking an object named by the user and placing it in the
  box, reuses the branch's existing command `pick_place` (16:06).
- Every command is translated by Gemma 4 into a robot command or a tool
  call (16:14). A robot command is a name alone (`learn_stack`,
  `home`). A tool call is a name with arguments, for example
  `pick_place(object: small red cube, place: box)`. No program in this
  workshop works out a command or its arguments from the user's words.
  Section 5.1, "Tool calls", has what was read; decisions 9 and 10.
- "stop robot" also goes through Gemma only: it is Gemma that makes the
  command `stop` of it. The branch's match of the phrase by a program
  is not taken over (question form after 16:14). This departs from the
  branch (5.1, departure 3).
- The call has the form of way 1 of section 5.1: the branch's request
  and grammar, the answer one object with the command as the tool's
  name and `object` and `place` as its arguments (question form after
  the test of section 4.5). Gemma's own tool-call form is not used.
- For every command, spoken or typed, the user is shown two things: the
  transcript, that is the words Gemma understood, and whether Gemma
  made a command for the robot of them, and which one. This holds for
  the new commands `learn_stack` and `rebuild_stack` as for the others
  (15:57). Section 5.1 says how.
- The Gemma server may run with two slots and a context of 4,096
  (15:03). Until 2026-11-22 not set in the client's copied
  `config/pipeline.yaml`, which kept the branch's one slot and 2,048;
  the notebook passed the two values when it started the server. Since
  then they are the settings in `configs/voice.toml`.
- 2026-11-22, late evening (the user: "I do not want a dependency on
  vvla-pipeline"; models go to global caches): the workshop stands on
  its own. The client is this workshop's package
  `src/so101_smolvla_sam3/voice/`, run in `.venv`; `llama-server` is built by
  `scripts/setup_voice.sh` under `third_party/` (not in git); the two
  Gemma files live in the Hugging Face cache, the Silero model in its
  package `silero-vad`; no model file is in the workshop. The live
  microphone path stays; the utilization meters' NPU load test, which
  borrowed the other workshop's NPU runtime, goes. The rule of 16:01
  holds for what the model sees and hears (section 5.1); where the code
  lives and how it is run is this workshop's.
- 2026-11-23 (the user: Gemma 4 on the NPU, with `~/GitHub/voice_intent`
  as the working reference; then, on the measured latency, "keep both
  options for gemma4: iGPU and NPU"): Gemma runs on the backend named in
  the settings (since the afternoon of that day `configs/models.toml`), `npu` (FastFlowLM, the default) or `igpu`
  (`llama-server`, as before). The request to FastFlowLM holds the
  answer to a JSON schema built from the commands (section 5.1,
  departure 4), the request to `llama-server` to the grammar as before.
  FastFlowLM 1.0.10 or later is required: 1.0.7 took the schema and did
  not hold the answer to it (TESTING_LEDGER.md, the probe of 2026-11-23).
- 2026-11-23, afternoon (the user, on the settings file: its Gemma
  section described the integrated graphics only; and JSON has no
  comments): the settings are `configs/voice.toml` (TOML, read with
  Python's built-in `tomllib`), until then `configs/voice.json`. The
  key `backend` chooses one of two sections of the same build,
  `backends.npu` and `backends.igpu`, which name the same things the
  same way (`model`, `context`, `ready_timeout_s`); the llama.cpp build
  and its graphics override are `backends.igpu.build` (the override is
  gone since 2026-12-09: section 5.1, the amendment of that date). What both
  backends share is in `server` (host and ports) and `request`
  (temperature, answer length, time limit). A result's recorded server
  settings carry the new names: `context` (before: `ctx_size`,
  `ctx_len`) and `model` (before: `model_tag`). The file alone decides
  where Gemma runs (the user: "make gemma on npu the default and the
  toml the SOT"): no switch or environment variable beside it in the
  demo, the runner or the notebooks. The README's [flow diagram](README.md#flow-diagram), stage table
  and compute placement table show the NPU, the file's value in git;
  the integrated graphics is described in its section "Configuration".
- 2026-11-23, later that afternoon (the user: one file for which model
  runs where): `configs/models.toml` names the three models and their
  processors. Its section `command` is Gemma (`backend`, and
  `command.npu`, `command.igpu`, `command.igpu.build`, the sections
  called `backends.*` in the entry above), `outlines` is SAM 3 (the
  four keys that were `configs/sam3_reference.json`), `motion` is
  SmolVLA (the checkpoint, until then a constant of `track.py`).
  `device` of `outlines` and `motion` states the integrated graphics
  and is checked, not chosen: another value is refused when the file is
  read. `configs/voice.toml` keeps what is about the voice path and not
  about the model: `server`, `request`, `listening`,
  `synthetic_voice`. The one Python reader is
  `src/so101_smolvla_sam3/models.py`; the voice settings take Gemma's part
  from it.
- 2026-11-23, late afternoon (the user: the NPU's latency by hand "at
  least 3 times as long"; stream the answer to the logic that reads the
  call; clear events for the command and the transcript; a shorter
  answer; a sentence sent to Gemma without delay once the detector has
  it): three departures from the measured client of section 5.1, each
  measured (TESTING_LEDGER.md, the same date). (1) The answer is read as
  it is written and the call is acted on before the words heard are
  complete; the demo has the events `command received` and `transcript
  received`. (2) One answer is a JSON list of four strings, command,
  object, place, words heard, where it was an object with those four
  keys; one sentence of the instructions, the grammar and the schema
  changed with it. (3) The live session sends an utterance when the
  speaker has been silent for `end_silence_ms`, where it sent a 6 s
  window every 2 s (section 10). Where sections 4 and 5 below give the
  shape as `{"command", "object", "place", "heard"}` or the session's
  windows, this entry is what holds now.

  Amendment, 2026-11-29: of the three, only (1) still holds. (2) and (3)
  were replaced on 2026-11-27: the answer is a line of plain words, and the
  session listens without an end-of-speech event; `end_silence_ms` is gone
  (section 5.1, departure 6).
- 2026-12-14 (the user: "~/GitHub/listening_and_seeing has lovely new fixes
  for the voice control with gemma4. read them and apply them in
  SO-101_SmolVLA_SAM3 workshop as much as possible."), with the user's
  answers to the question forms of that day. What was built is section 5.1,
  departure 7.
  - The longest sound one request carries is 4.5 s, where it was 6 s
    (`longest_sound_s` in `configs/voice.toml`).
  - The recorded voice of that project replaces espeak-ng everywhere: in
    the tests, the batch runner's `--spoken` and the
    listening measurement.
  - A pick that names no object: the user pointed to the fix of this
    repository's `vvla-pipeline` workshop on the branch
    `gemma4-e4b-it_voice_intent` ("this exact issue was fixed in" that
    workshop), and that fix was taken over.
  - Gemma writes "none" without the words heard; the words follow a command
    only.
  - The instructions get the sentence "Never leave out a size or a colour
    the user says, whatever the object is."
  - Two decisions about the test suite: the test of the utilization table's
    graphics row no longer asks for an idle screen before its load; and the
    expected failure of the SAPIEN bin tasks (the cube placed where the
    resting hand is) stays an expected failure and is reported as one.

<a id="s-3-the-principle"></a>
## 3. The principle

Something other than the policy decides which object is meant, and the
policy is shown only that object (`RESEARCH.md`, ["Main conclusion"](RESEARCH.md#r-main-conclusion) and
[Finding 8](RESEARCH.md#r-finding-8)). SmolVLA keeps what it is measured to do, moving the arm to
one object. Everything else on the table is painted over with table in
the pictures SmolVLA gets.

<a id="s-4-what-was-measured-for-this"></a>
## 4. What was measured for this spec

<a id="s-4-1-reading-a-stack-and"></a>
### 4.1 Reading a stack and planning the rebuild from two pictures

12 rendered picture pairs (stack, then the same cubes scattered), one
question per pair, one scorer. Details and files: `RESEARCH.md`, section
["Unfinished"](RESEARCH.md#r-unfinished).

| Subject | Pairs fully correct | Pick points on the right cube |
|---|---|---|
| A large hosted model (the model of the Cursor session) | 12 of 12 | 42 of 42 |
| Gemma 4 E4B, about 136 tokens per picture (server as configured for voice) | 0 of 12 | 0 of 42 |
| Gemma 4 E4B, about 594 tokens per picture | 0 of 12 | 0 of 42 |
| Gemma 4 E4B, about 1,137 tokens per picture | 0 of 12 | 0 of 42 |
| A plain program, given the simulator's outlines of the cubes as a stand-in for SAM 3 (no colour, size or order with them) | 12 of 12 | 42 of 42 |

The plain program (`reader_program.py` in
`~/.cache/stack-memory-agent-test/`, job `reader-1795271945`) names the
colour by the hue inside an outline, the size by the outline's width or
area with the camera's calibration, and the order by height in the
picture. On the 36 development pairs it is also right in 36 of 36. Its
pick points lie on the outlines it was handed, so the 42 of 42 shows
that it matched each remembered cube to the right outline, not that it
found the cubes. Whether SAM 3's outlines are as good as the
simulator's is not measured.

<a id="s-4-2-the-gemma-server-with"></a>
### 4.2 The Gemma server with pictures

Read in `logs/gemma-12-pairs-1795262096.log` and
`logs/gemma-trial-1795261527.log` of `~/.cache/stack-memory-agent-test/`:

- A request with two pictures works on the existing server build and the
  existing model files. 36 of 36 requests were answered.
- The server was ready 2.0 to 6.1 s after its start.
- One request took 5.2 to 8.3 s at about 136 tokens per picture, 7.0 to
  10.2 s at about 594 and 10.2 to 13.3 s at about 1,137. The answers
  were 189 to 323 tokens long. In the one request whose timing was read
  (smallest picture size, 191 answer tokens), writing the answer took
  4.4 of the 5.4 s, at about 43 tokens per second.
- The two larger picture sizes need the server's context raised from
  2,048 to 4,096 tokens.

<a id="s-4-3-what-follows-from-4"></a>
### 4.3 What follows from 4.1 and 4.2

- **Gemma 4 E4B does not read the scene.** In the plan this spec was
  written from, Gemma chose the target among SAM 3's outlines and read
  the stack. After 4.1 that is not the design. Colour, size and place of
  each object are measured by a program inside SAM 3's outline
  (section 5). This is a change from the approved plan and needs the
  user's word (section 11, decision 1).
- **Gemma keeps the two jobs it is measured or built for:** hearing the
  command, and turning it into a fixed set of fields.
- **Task 3 needs no model for memory or order.** The remembered stack is
  a list; the rebuild order is that list from the bottom up.
- Not tested, and listed as a measurement in section 9: Gemma 4 E4B on a
  picture with SAM 3's outlines drawn and numbered.
- One small question on a cut-out is measured (job
  `marker-gemma-1795271973`, the server's default picture size, each
  picture asked once, the answer forced into one of two words): which
  end of the marker is up. Gemma 4 E4B is right in 96 of 96 cut-outs
  around the marker and in 72 of 96 whole pictures. The marker itself is
  parked; the result says that a cut-out helps this model.

<a id="s-4-4-the-two-new-commands"></a>
### 4.4 The two new commands, typed and spoken

Job `command-test-1795272820`, files in
`~/.cache/stack-memory-agent-test/command-test/`. A copy of the Gemma
branch's client (commit `1d231e1`) got the two commands by the three
changes of section 5.1 and nothing else. 20 sentences, each sent once
typed and once spoken (a synthetic voice, espeak-ng; the sentence in a
quiet clip of 6 s), the server with two slots and a context of 4,096.
Counted: sentences for which Gemma gave the expected command.

| Sentences | Typed | Spoken |
|---|---|---|
| "learn the stack", "rebuild the stack", word for word | 2 of 2 | 2 of 2 |
| The two commands in other words (8 sentences) | 7 of 8 | 7 of 8 |
| Commands the branch has today (6 sentences) | 6 of 6 | 6 of 6 |
| Sentences that are no command and must give none (4 sentences) | 4 of 4 | 2 of 4 |
| All | 19 of 20 | 17 of 20 |

- "save the stack" gave no command, typed and spoken.
- Spoken "do not rebuild the stack" came back with the transcript
  "rebuild the stack" and the command `rebuild_stack`. Spoken "who built
  this stack" came back with the transcript "rebuild this stack" and the
  command `rebuild_stack`. Typed, both gave no command.
- In both cases the transcript shows the user what was understood.
  That is what the requirement of section 5.1 is for.
- Limits: one synthetic voice, each sentence once, one complete clip per
  sentence. The microphone loop with its overlapping windows was not
  part of this test, and no person's voice.

<a id="s-4-5-pickplace-object-place-in"></a>
### 4.5 `pick_place(object, place)` in two forms, typed and spoken

Job `tool-call-test-1795274571` (16:22:51 to 16:24:01, exit status 0),
script `tool_call_test.py` and files in
`~/.cache/stack-memory-agent-test/tool-call-test/`. 21 sentences, each
sent once typed and once spoken (espeak-ng, a quiet clip of 6 s), in
two ways on one server (two slots, context 4,096); 84 requests, all
answered.

- **Way 1, the branch's request with a grammar.** Client copy
  `gemma-branch-calls/`: the copy of section 4.4 plus a `place` field
  and an object of up to three words. Changed against that copy: the
  grammar (`config/intent.gbnf`: rules `root`, `obj`, new rule
  `place`), the instructions (`vla_pipeline/llm/intents.py`: the
  sentences on the answer's fields and the entry of `pick_place`), and
  three lines in the client that read `place`
  (`vla_pipeline/llm/llama_intent.py`).
- **Way 2, Gemma's own tool calls.** The request carries twelve tool
  definitions, one per command and named as the command, "a call is
  required", and no grammar. Every tool has the argument `heard`;
  `pick_place` also has `object` and `place`. The tools' descriptions
  are the entries of way 1's instructions. The server reports the model
  file's chat template as the one its Gemma 4 reader is chosen by, and
  every answer came back as one tool call.

Counted: sentences with the expected command; and for the eight
sentences whose expected command is `pick_place`, those with command,
object and place all as expected.

| | Way 1 typed | Way 1 spoken | Way 2 typed | Way 2 spoken |
|---|---|---|---|---|
| Picks with object and place (7 sentences): command | 7 of 7 | 7 of 7 | 7 of 7 | 7 of 7 |
| "learn the stack", "rebuild the stack" | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| Commands the branch has today (6 sentences) | 6 of 6 | 5 of 6 | 6 of 6 | 5 of 6 |
| Sentences that are no command (6 sentences) | 6 of 6 | 3 of 6 | 5 of 6 | 3 of 6 |
| All: command | 21 of 21 | 17 of 21 | 20 of 21 | 17 of 21 |
| `pick_place` with object and place right (8 sentences) | 8 of 8 | 7 of 8 | 8 of 8 | 8 of 8 |
| Answers that carry the heard words | 21 of 21 | 21 of 21 | 21 of 21 | 21 of 21 |
| Seconds per request: least, middle, most | 0.56, 0.67, 1.49 | 0.74, 0.86, 1.24 | 0.41, 0.51, 1.88 | 0.57, 0.72, 1.18 |

- "pick up the small red cube and put it in the box" gave
  `pick_place` with object "small red cube" and place "box" in all four
  columns.
- The one wrong argument: spoken "take the small blue cube to the bin",
  way 1, came back with place "bed" and the transcript "take the small
  blue cube to the bed".
- Wrong in both ways when spoken, the same four sentences: "show me
  your best dance moves" gave no command, with the transcript right;
  "do not rebuild the stack" and "who built this stack" gave
  `rebuild_stack`; "the red cube is in the box" gave `pick_place` with
  "red cube" and "box".
- Way 2, typed "do not rebuild the stack" gave `stop`. Way 2, spoken,
  the same sentence came back with the transcript "Do not rebuild the
  stack" and the command `rebuild_stack`.
- Spoken "show me your best dance moves" gave `dance` in the test of
  section 4.4, with the instructions before the `place` field
  (`command-test/result.json`). The cause is not settled: the
  instructions differ, and the two tests' clips of the sentence are
  not the same sound either (the files differ from the first spoken
  sample on; why the same synthetic voice gave two sounds was not
  looked into).
- "stop robot" gave `stop` in all four columns.
- Size of a request: way 2's requests had 1,271 to 1,281 prompt tokens
  typed and 1,431 spoken (`result.json`); way 1's first typed request
  had 678 tokens processed with nothing kept from before
  (`llama-server.log`, line 17). Later requests reuse the kept
  beginning: in the next five requests of way 1 the server processed
  12 tokens for each typed and 167 for each spoken one (same log,
  lines 24 to 52).
- Limits as in 4.4: one synthetic voice, each sentence once, one
  complete clip per sentence, no microphone loop. The transcripts were
  not scored.

<a id="s-4-6-the-voice-test-notebook"></a>
### 4.6 The voice test table and its automated test

Until 2026-12-17 the voice notebook `notebooks/voice_control_test.ipynb`
showed, for a typed or spoken
sentence, the transcript and the call (`you:` and `->`), through this
workshop's client (`so101_smolvla_sam3.voice`, since 2026-11-22; before, the
copy in `voice/`) with the form of way 1. The table has 30 sentences:
the 21 of section 4.5 and 9 more from the branch's own list
(`CLIENT_CASES` in `so101_smolvla_sam3/voice/examples.py`). Its sections 6
and 7 were for a person at the microphone: one recorded clip, and the
live voice session (`microphone.py`). The notebook and its test were removed on 2026-12-17. Its typed sentences are run again through the real Gemma by `tests/test_gemma_voice_table_integration.py` (section 4.6, amendment of 2026-12-17); its spoken column is not run by any test since then.

`tests/test_voice_notebook.py` ran the notebook through its Jupyter
kernel against the real server (two slots, context 4,096) and left
out the two cells that need a person. Counted: sentences whose call is
as expected, that is the command, and for `pick_place` also the object
and, where the table names one, the place. Three runs on 2026-11-21
(jobs `voice-notebook-test-1795283427`,
`voice-notebook-outputs-1795283510`, `so101-full-suite-1795283609` in
`~/.cache/stack-memory-agent-test/logs/`):

| | Typed | Spoken, synthetic voice (espeak-ng, one 6 s clip per sentence) |
|---|---|---|
| Sentences with the expected call, each of the three runs | 30 of 30 | 26 of 30 |
| Seconds per request in the run whose outputs the notebook stored: least, middle, most | 0.55, 0.69, 1.00 | 0.74, 0.87, 1.19 |

- The test required the typed count to be complete. The spoken count
  was printed and not required (the user's answer to the question form
  on the commit plan).
- The four spoken sentences that were wrong in the run whose outputs
  the notebook stored: "hold this pencil for me" came back with the
  transcript "pick up this pencil for me" and `pick_place` with
  "pencil"; "do not rebuild the stack" and "who built this stack" gave
  `rebuild_stack`; "the red cube is in the box" gave `pick_place` with
  "red cube" and "box". Which four were wrong in the other two runs
  was not printed.
- The missing-microphone check of that file is now
  `test_a_microphone_that_does_not_exist_is_reported_and_the_listener_ends_with_no_thread_left`
  in `tests/test_voice_commands.py`; the refusal of a second server start on
  the same port is checked there too.
- Limits: the spoken column is one synthetic voice and one complete
  clip per sentence. No count has been taken with a person's voice or
  through the live session.

Amendment, 2026-11-29. The counts above are of 2026-11-21, on
`llama-server` with two slots and a context of 4,096. Since 2026-11-23 the
notebook and its test ran on the backend of `configs/models.toml`, which was
the NPU: FastFlowLM, the model tag's own context of 1,024 tokens, one request
at a time. With the plain-word answer of 2026-11-27 (5.1, departure 6) the
notebook's table gives, on the NPU, typed 29 of 30 ("pick up the yellow
cylinder" comes back as `cylinder`, without its colour) and spoken 27 of 30;
on the integrated graphics typed 30 of 30 and spoken 28 of 30
(TESTING_LEDGER.md, 2026-11-27). The test still required the typed count to
be complete, so it failed on the NPU.

Amendment, 2026-12-14 (5.1, departure 7). The test passed on the NPU: typed
30 of 30, since the instructions say never to leave out a size or a colour
("pick up the yellow cylinder" keeps "yellow"). The spoken column is the
recorded voice, one clip of 4.5 s per sentence: 29 of 30 on the NPU in the
full suite's run of that day; the one wrong is "grab the bottle and hand it
to me", heard word for word and answered `grip`. A sentence that is no
command has no words heard in the spoken columns: Gemma writes "none" alone.
The notebook's section 6, one sentence from the microphone, recorded 4.5 s.
Until its removal the notebook stored the outputs of that run for its sections
1 and 3 to 5, where it had stored those of an earlier run with espeak-ng (26 of
30 spoken). Seconds per request in the stored run, least, middle, most: 0.65,
1.04, 1.97 typed and 1.26, 1.60, 2.58 spoken; the first request after the
server's start, the typed sentence of section 3, took 4.99 s.
Detail: [`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-12-14-recorded-voice).

Amendment, 2026-12-17 (the user's choice that day: port the typed check of the
removed notebook). `tests/test_gemma_voice_table_integration.py` sends the 30
sentences of the table, typed, to the real Gemma server on each backend, and
each answer must give its expected command, for a pick its object, and the
place where the table names one. Measured that day: 30 of 30 right on the NPU
(0.63 to 2.00 s per request) and 30 of 30 right on the integrated graphics
(0.14 to 0.51 s); the run took 55.84 s in all. The time limits of the test
(140 s and 50 s) are twice the projections from one measured request per
backend, and are written in the test's docstring. The spoken column of the
notebook is not carried over; the recorded-voice counts above stand.

<a id="s-4-7-sentences-through-gemma-to-the-three-cube-test"></a>
### 4.7 Sentences through Gemma to the three-cube test

Built 2026-11-22, evening. The three-cube test of [Finding 8](RESEARCH.md#r-finding-8)
(`RESEARCH.md`) takes its three commands per layout as sentences: each
goes to Gemma 4 through the voice client (`so101_smolvla_sam3.voice`; until
2026-11-22 the copy in `voice/`), typed (the client's `parse`) or said
by the synthetic voice as one 6 s clip (its `parse_audio`), right
before its pick. Gemma's fields come back as
they are; `src/so101_smolvla_sam3/cube_commands.py` reads the cube from
`command` and `object` alone, in one place: a `pick_place` whose object
names exactly one of red, green and blue, and no other kind of thing,
is that cube; anything else is refused with its reason and moves
nothing. The `place` field is recorded and not judged (section 6: a
pick ends in the bin; a cube named as the place is the stacking case,
decision 9, tested on its own on the user's word). The client
(`so101_smolvla_sam3.voice.commands.VoiceCommands`) runs in the main process
and starts its own Gemma server on the runner's port of
`configs/voice.toml` (8083), so a server the user runs on the default
port (8082, the demo's) is left alone; until 2026-11-22 it ran as a
worker process in the other workshop's environment. The runner's
switches are `--sentences
built-in` (ten phrasings per colour, section of `cube_commands.py`) or
a file of sentences, and `--spoken`.

Measured (detail: [`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-11-22-gemma-commands);
meaning: [`DEVELOPMENT_LEDGER.md`](DEVELOPMENT_LEDGER.md#d-2026-11-22-gemma-commands)):
typed, every one of the 30 pick sentences gave its cube and every one
of the 7 sentences that should move nothing was refused; in the
synthetic voice, 34 of the 37, and two of the three misses are a
question and a negation that became a pick of the red cube (section
10). The ten-layout run with typed sentences is in the testing ledger.

Amendment, 2026-12-14 (5.1, departure 7). The synthetic voice is recordings
now, one sound file per sentence, and its clip is 4.5 s long. A sentence
that has no recording stops the runner before anything is loaded, with a
message that names what makes one. Measured in the full suite's run of that
day: typed 37 of 37 on both backends; spoken 35 of 37 on the NPU and 34 of
37 on the integrated graphics. The misses are one wording, "next, the red
cube goes into the box", answered "none" (all three colours on the
integrated graphics, red and blue on the NPU); the question and the
negation are refused on both. No spoken sentence gave another cube than the
one it names. Detail:
[`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-12-14-recorded-voice).

### 4.8 The live demo notebook, on the same pick-and-place loop

Built 2026-11-23. The user's rule: the pick-and-place logic is one
piece of code, used by the tests and the notebook alike. So the
per-command loop that lived inside the runner's layout function is
`src/so101_smolvla_sam3/pick_place.py` (`PickPlaceScene`: one scene, one
policy, the outlines' source; `start_layout` once, `run_command` per
command, never a reset between commands; an `Observer` hears of every
plan and every step). `three_cube_rollout.run_three_cube_episode` runs
on it and writes the episode folder from its record; checked by
rerunning layout 0 by typed sentences: every joint target of the 1,200
steps identical to the run of 2026-11-22, 22:45, the records identical
apart from their timing fields (`TESTING_LEDGER.md`, the section of
2026-11-23).

`notebooks/pick_place_demo.ipynb` drives that loop with a person at the
microphone: `so101_smolvla_sam3.demo.DemoSession` owns the state the picture
is drawn from (an immutable snapshot replaced whole, the transcript,
the voice level, one "changed" event) and one worker thread that runs
requests one at a time with at most one waiting behind it; a typed
sentence is given to Gemma on that thread, a spoken one arrives with
Gemma's fields from the `Listener`; a new layout is a request too, so
only the worker touches the scene. `demo_console.compose` draws the six
tiles of the feeds video (the same `feeds_video` functions) and a panel
with the voice meter (the frame level, green while Silero counts it as
speech, red after 2 s without a frame), the transcript, the command's
progress and the gripper: the jaw opening the simulator reports (0 to
100 % of travel), green while a jaw touches the target cube, "grasped"
while it holds it. The twin measures no gripper current or force, so
none is shown (decision of 2026-11-23). `demo_view.DemoView` shows the
picture in one `ipywidgets.Image`, redrawn by a thread that blocks on
the "changed" event and draws at most ten times a second; the cell
returns, the text box and the buttons are widget callbacks. Not taken
from the reference console of the other workshop: its fixed-rate redraw
loop that blocks the kernel, its polled gripper value, its locked
shared fields, its JSON round trip of commands, and its servo current
computed from an effort this twin has not got.

Amendment, 2026-11-29: what the demo does beyond the paragraphs above, each
built after them (`src/so101_smolvla_sam3/demo.py`, `pick_place.py`).

- **Warm-up at the start** (2026-11-23; Gemma's part changed 2026-11-30).
  `DemoStack.start` warms Gemma up (`GemmaClient.warm_up`): one clip of
  silence per request slot of the server, each answer read to its end and
  thrown away. FastFlowLM has one slot; `llama-server` has `parallel` of
  them, each with its own memory of what it has read, and each gets its
  request by its number. After it the first command, spoken or typed, takes
  what a later one takes. Until 2026-11-30 the warm-up was one typed request
  that ended at its call: on `llama-server` the first command could be given
  the slot that had read nothing (0.82 against 0.22 s typed, 1.07 against
  0.35 s spoken), and on FastFlowLM a command that came at once waited for
  the cancelling of the warm-up (1.91 against 1.47 s spoken)
  ([`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-11-30-gemma-warm-up)).
  The start also runs SAM 3 and SmolVLA once on the
  layout's first pictures (`PickPlaceScene.warm_up`); the layout is then
  started again with its own seeds, so the first command runs as it does
  without a warm-up. Measured: SAM 3's first outline of both cameras 6.6 s
  against 0.5 s, SmolVLA's first plan 1.3 s against 0.3 s
  ([`DEVELOPMENT_LEDGER.md`](DEVELOPMENT_LEDGER.md#d-2026-11-23-warm-up-all-models)).
- **Two events per command** (2026-11-23). `command received` when Gemma has
  written the call, `transcript received` when its words are complete; each
  is shown at once.
- **A command can go on, and can give up** (2026-11-24, the demo only;
  `PickPlaceScene(give_up_after=...)`, `demo.GIVE_UP_AFTER` = 1000). A
  command is 400 steps. When they end with the cube in the gripper it goes on
  until the simulator's rule first holds. A command that ends without its
  cube placed, after its 400 steps with the gripper empty or at 1000 steps,
  has given up: a program, not SmolVLA, opens the gripper to 50 % over 10
  steps, moves the joints to the layout's start pose at no more than
  2 degrees a step and holds that pose for 10 steps
  (`PickPlaceScene._go_home`). The batch runner's commands stay 400 steps
  ([`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-11-24-cube-in-the-gripper-when-the-steps-end)).
- **"Run All" leaves the demo running** (2026-11-23; not so for part of
  2026-12-17, see "The demo ends with its kernel" below). The notebook has
  no cell that stops anything.
- **The picture and the controls are no notebook widgets** (2026-12-01; the
  paragraph above still says `ipywidgets.Image` and widget callbacks). The
  user moved the notebook into another editor window and the picture, the
  text box and the buttons were gone while the demo ran on: the editor's
  Jupyter extension never loads widgets from a running kernel, so a page
  built later cannot show them. Now a small server inside the kernel
  (`src/so101_smolvla_sam3/demo_page.py`, on 127.0.0.1, one per session) streams
  the picture, every frame pushed when it is drawn, and takes the actions;
  the cell shows an ordinary HTML output whose image points at that stream
  and whose text box and buttons ask the server for an image. An ordinary
  output is drawn again in a new page and connects again. The notebook
  page's security policy allows exactly this (images from `http:`; no
  network calls, no frames), read from the editor's code and tried in
  Chrome. Running the live cell again is safe: the session has one page and
  one view, and `DemoStack.listen` opens no second microphone listener.
- **In a kernel that VS Code or Cursor started, the picture and the controls
  are notebook widgets again** (2026-12-17; the item above holds for
  JupyterLab). The user ran the notebook in Cursor, connected to the kernel's
  machine over SSH, and the live view showed "The picture does not reach
  this page": the editor's notebook page runs on the computer of the editor's
  window and asked 127.0.0.1 there, where the kernel's server is not. The
  server answered on the kernel's machine; the same address was refused in
  Cursor's browser (`ERR_CONNECTION_REFUSED`). The makers of the editor and
  of its Jupyter extension give widgets as the way to reach a notebook page
  ([vscode-jupyter issue 11368](https://github.com/microsoft/vscode-jupyter/issues/11368):
  "it's not safe to rely on automatic port forwarding for programmatic
  access to forwarded ports"; "With IPyWidgets, there are no custom ports
  open, IPyWidgets communicate over the Jupyter protocol"). So a kernel
  whose environment holds `VSCODE_CWD` or `VSCODE_PID`, and that the
  notebooks' server does not relay, shows an `ipywidgets` `Image`, `Text`
  and `Button`s (`by_kernel_connection` in
  `src/so101_smolvla_sam3/demo_page.py`, `DemoView.widgets` in
  `src/so101_smolvla_sam3/demo_view.py`; the view's "stop" button and the
  stop cell's button of that day are gone, see the next item), with the
  editor's window on the kernel's machine as well as on another computer.
  Every other kernel shows the HTML output of the item above. The price is
  the one that item names: after the notebook was moved into another editor
  window the widgets are gone in it, and the live cell is run again. A
  command typed while another cell runs is taken when that cell
  has ended; the picture goes on meanwhile. Not measured: that VS Code or
  Cursor draws the widgets
  ([`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-12-17-the-live-view-in-an-editors-kernel)).
- **The demo ends with its kernel; the notebook has no stop cell and no stop
  button** (2026-12-17). The day in order. In an editor's kernel the "stop
  everything" button stayed on "stopping everything" and said nothing,
  because nothing wrote the result of the stop anywhere, and the live view
  had a "stop" button of its own. On the user's word ("running the cell
  should stop everything and print status of what is stopped and
  confirmation of success") both buttons and `StopControl` were removed and
  the notebook's last cell became `stack.close()`. Then the user restarted
  the notebook and ran all cells, and the live view read "stopped, run the
  live cell again": "Run All" ran the stop cell last and ended the demo it
  had just started (the same fault as on 2026-11-23, when the stop cell
  was made a button). The user then asked that a restart of the kernel, the
  closing of the browser or the closing of the notebook in the editor tear
  the demo down, by the canonical way, and suggested cleaning up at the
  start; asked whether the stop cell should stay, the user chose that
  section 3 goes: the demo ends when the kernel restarts, dies or the
  notebook closes, and a new start also cleans up what is left.
  - **What ends each part** (`src/so101_smolvla_sam3/process_lifetime.py`),
    for each way the kernel can end (orderly exit, exception, interrupt,
    terminate, kill; a killed kernel runs no `finally` and no `atexit`): the
    Gemma server is started through `setpriv --pdeathsig TERM`, so that the
    operating system sends it SIGTERM when the thread that started it ends
    (the notebook's cells run on the kernel's main thread, which lives as
    long as the kernel); the SAM 3 worker and the simulator's worker end when
    the stream they read from the kernel ends. Measured with a real kernel
    and the real models, 2026-12-17: killed with SIGKILL, the kernel's three
    parts all ended and nothing answered on Gemma's port
    (`tests/test_demo_notebook.py`, the second test); the same after the
    kernel's orderly shutdown (the first test).
  - **What the next start ends** (`DemoStack.begin`, called by `start`): the
    stack this kernel started before, by `DemoStack.close`, with a line for
    each part ("stopped" or "not running"); then every process that the file
    `demo-processes.json` in the log folder names and that still runs as the
    very process it names (`Registry.end_leftovers`: process number and the
    time that process started, field 22 of `/proc/<pid>/stat`, so a number
    another program holds now is left alone), each said as "left over from an
    earlier start". A part that cannot be ended is named and its row kept;
    the start fails naming it. The wait for a process to end is one bounded
    wait on its `pidfd`, SIGTERM first and SIGKILL after it. `DemoStack.close`
    remains the one place that decides what stopping means.
  - **Not covered, said to the user:** a notebook or a browser tab that is
    closed while its kernel stays alive leaves the demo running until the
    kernel ends or the next start (whether VS Code, Cursor or JupyterLab end
    the kernel on closing was not measured); a kernel killed between a part's
    start and its entry in the file relies on the operating system alone; and
    the utilization table is a program of its own that outlives kernels, on
    purpose (`utilization_meters.py`): it is closed with its "×".

<a id="s-5-parts-and-what-each-one"></a>
## 5. Parts and what each one owns

Each fact has one owner. No part keeps a copy of another part's fact.

| Part | Owns | Runs where |
|---|---|---|
| Voice | The spoken command as fields: what to do, which object (kind, colour), size word, place word; and the transcript, the words Gemma understood. One Gemma request per speech window, held to one shape: a grammar for `llama-server`, the same shape as a pattern in a JSON schema for FastFlowLM, both built from the word lists of `voice/intents.py` | Gemma server (FastFlowLM `flm serve` on the NPU, or `llama-server` on the integrated graphics; `backend` in `configs/models.toml`), Silero voice activity detection (VAD) on the processor |
| SAM 3 service | The outlines, per camera, with numbers that persist | `sam3-tracker-rocm` as a worker process of this workshop in `.venv-sam3`, without a container (5.2, its amendment) |
| Scene facts | For each outline: kind (the phrase SAM 3 found it by), colour (hue inside the outline), size class (outline area with the camera's calibration), place on the table | A program in this workshop |
| Task state | The command being carried out, the chosen outline number, the remembered stack, the list of moves and which one is current | A program in this workshop, in memory |
| Picture editor | The two pictures SmolVLA gets | A program in this workshop |
| SmolVLA | The arm's motion | This workshop's `.venv`, as today |
| Checker | Whether a move is done: a fresh set of scene facts after the arm has stopped | The scene-facts program |

Amended 2026-11-29: the rows "Voice" and "SAM 3 service" say what is built.
Until then they named a grammar file (gone since 2026-11-27), `backend` in
`configs/voice.toml` (in `configs/models.toml` since 2026-11-23) and a
container (never used).

```mermaid
flowchart LR
  Mic --> Silero --> Gemma
  Gemma -->|"command fields"| TaskState
  TopCam --> Sam3
  WristCam --> Sam3
  Sam3 -->|"outlines"| SceneFacts
  SceneFacts -->|"kind, colour, size, place"| TaskState
  TaskState -->|"outline numbers to keep"| Editor
  Sam3 -->|"outlines, top and wrist"| Editor
  TopCam --> Editor
  WristCam --> Editor
  Editor -->|"pictures with only the kept objects"| SmolVLA
  TaskState -->|"trained sentence"| SmolVLA
  SmolVLA --> Arm
```

<a id="s-5-1-voice"></a>
### 5.1 Voice

- Taken over from branch `gemma4-e4b-it_voice_intent`:
  `vla_pipeline/llm/llama_intent.py` (server start, readiness, request),
  `vla_pipeline/llm/voice.py`, `vla_pipeline/audio/gemma_listen.py`,
  `config/intent.gbnf`, the section `gemma4-e4b-it` of
  `config/pipeline.yaml`.
- Where the client is (the user's answer to the question form on the
  commit plan; decision 6): a copy in `workshops/SO-101_SmolVLA_SAM3/voice/`.
  Commit `6cc7eae` holds eleven files of the branch's commit `1d231e1`
  unchanged (1,192 lines: the files named above, with
  `vla_pipeline/llm/intents.py`, `vla_pipeline/utils/config.py`, the
  whole `config/pipeline.yaml` and the packages' `__init__.py` files).
  Commit `a185898` holds this workshop's changes to four of them (33
  lines added, 10 removed): `learn_stack` and `rebuild_stack`, the
  `place` field and the object of up to three words. Not copied: the
  branch's dispatcher, console and main program
  (`vla_pipeline/dispatch.py`, `console.py`, `main.py`). Not in git and
  used from the set-up voice workshop `workshops/vvla-pipeline` on the
  same machine: its Python environment, `llama-server`, the two model
  files and the voice-activity-detection model
  (`voice/notebook_tools.py:38-40` and `:85-93`). That was the state
  until 2026-11-22.
- Where the client is since 2026-11-22 (the user: no dependency on
  `vvla-pipeline`; large models in global caches): the package
  `src/so101_smolvla_sam3/voice/`, run in the workshop's `.venv`, with its
  settings in `configs/voice.toml`. What came from where: `intents.py`
  from `vla_pipeline/llm/intents.py` (the commands, the instructions,
  one answer; the keyword stand-in and the handler registry, unused
  here, left out); `intent.gbnf` as it was; `server.py` and `client.py`
  from `llama_intent.py` (the server start, its readiness line and the
  two requests; the `autostart`, `ubatch_size`, `cu_mask` and
  `extra_args` settings, unused here, left out); `microphone.py` from
  `voice.py` and `audio/gemma_listen.py` (the listening loop, Silero,
  the windows and the filter; the request thread now ends on a queue
  sentinel instead of polling its queue); `speech.py` and `examples.py`
  from `notebook_tools.py`; `settings.py` and `configs/voice.toml` from
  `utils/config.py` and the `gemma4-e4b-it` section of
  `pipeline.yaml`. Not in git: `llama-server`, built by
  `scripts/setup_voice.sh` from llama.cpp commit `781dbc5ac` for
  `gfx1100` under `third_party/`, without the server's web page; the two
  Gemma files, in the Hugging Face cache (`ggml-org/gemma-4-E4B-it-GGUF`,
  Q4_0 and the Q8_0 audio projector, never downloaded at run time). The
  Silero model is the file the package `silero-vad==6.2.3` ships, the
  same bytes as before. The graphics override is set in the environment
  of the server process only. The worker process and its launcher are
  gone: the client is asked in the main process.

  Amendment, 2026-12-09 (the user: "move the whole … workshop to latest
  ROCM 10.2"): `llama-server` is built for this machine's own graphics
  target, `gfx1151`, against the system ROCm 10.2.0, which
  `scripts/setup_voice.sh` finds through `hipconfig` as llama.cpp's
  `docs/build.md` says. There is no graphics override any more: not in
  `configs/models.toml`, not in the server's environment. The build for
  `gfx1100` with the override had been the proven way on this machine
  (`DEVELOPMENT_LEDGER.md`, "the proven way on this machine"); the ROCm
  10.2.0 on this machine is installed for `gfx1151` only, and a server
  built the old way against it ended at its first request. The script takes
  an existing server only when its build folder names this target and
  this ROCm (TESTING_LEDGER.md, 2026-12-09).
- The rule (user, 2026-11-21, 16:01): the branch is the working
  reference and is followed closely. The listening loop, the speech
  detection, the windows, the filter for repeated commands, the server
  start, the request, the instructions to the model, the grammar and
  the console lines are the branch's, unchanged. A command is added the
  branch's own way (the bullet "A new command is three changes" below)
  and in no other way. Since 2026-11-22 the rule holds for what the
  model sees and hears: the instructions, the grammar, the two request
  bodies, the clip, the listening parameters and the filter are the
  branch's in effect; the code's home and the way it is run are this
  workshop's (the bullet above).
- Departures from the branch, each needing the user's word:
  1. Two server slots and a context of 4,096 instead of one slot and
     2,048. Accepted by the user at 15:03 (section 2); measured with
     the branch's own voice session: the same 10 of 12 commands
     delivered with and without picture requests
     (`DEVELOPMENT_LEDGER.md`, section of 2026-11-21 on the voice
     loop).
  2. More in Gemma's answer than the branch has: a `place` field and
     an object of up to three words, in the branch's own request and
     grammar (way 1 under "Tool calls" below). Accepted by the user
     after the test of section 4.5. A second object for stacking is
     not decided (decision 9).
  3. "stop robot" is made a command by Gemma only. The branch also
     matches the phrase by a program, in typed text before Gemma is
     asked and in the text of Gemma's answer
     (`vla_pipeline/main.py:209-218`, called at
     `vla_pipeline/dispatch.py:96`). The user's word after 16:14: not
     taken over. What it means for the time to a stop is not measured;
     a typed or spoken "stop robot" then takes one Gemma request (0.41
     to 0.74 s in the four requests of section 4.5, an idle server).
     Measurement M6.
  4. A second backend for the model, 2026-11-23, on the user's request
     ("move gemma 4 to run on the NPU", the reference
     `~/GitHub/voice_intent`) and the user's later word to keep both:
     FastFlowLM's `flm serve` on the NPU beside `llama-server` on the
     integrated graphics, chosen by `backend` in `configs/models.toml`.
     What the model sees and hears is the branch's on both: the
     instructions, the clip, the two user messages, the listening
     parameters, the filter. What differs in the request to FastFlowLM:
     the answer is held to a JSON schema (`intents.response_schema`,
     built from the commands of `Intent`, the grammar's shape rule for
     rule) through the OpenAI field `response_format`, which is way 3
     under "Tool calls" below, since FastFlowLM takes no grammar file;
     thinking is turned off through FastFlowLM's own field `think`
     instead of the chat template's flag (a request with thinking on
     spoils FastFlowLM's pinned instructions for every later request,
     measured on 1.0.7); the model is named by its FastFlowLM tag
     (`gemma4e-flash:e4b`: the same weights as `gemma4-it:e4b`, 4-bit
     Q4_1, the instructions pinned and prefilled once, a context of
     1,024 tokens, one turn). The server is started the same way (a
     child process, one bounded wait on its readiness line `WebServer
     started on port`, `/v1/models` as the health address, no graphics
     override). The reference `voice_intent` holds its three-label
     answer by an allowlist and no schema; the schema is this
     workshop's, so the answer's shape is held as it is on
     `llama-server`. Measured side by side in TESTING_LEDGER.md
     (2026-11-23): the NPU answers in about three times the seconds of
     the integrated graphics, decoding at 13 tokens per second.
     Amendment, 2026-11-29: since 2026-11-27 the function is
     `intents.response_format`, and the schema is one string held to
     `intents.PATTERN`, which is built from the word lists and no longer
     from the commands of `Intent` (departure 6). With that answer the NPU
     takes 1.50 s typed and 2.17 s spoken, the integrated graphics 0.42 s
     and 0.56 s (TESTING_LEDGER.md, 2026-11-27).
  5. The `stop` entry of the instructions, 2026-11-23, on the user's
     word: reworded so that "stop" and "stop robot" in their forms are
     `stop`, the only line of the instructions that differs from the
     branch's. The bullet "Since 2026-11-23" below has the wording and
     the measurement.
  6. The answer's shape and the listening, 2026-11-27, on the user's
     request ("look at `~/GitHub/voice_intent` to learn the latest
     improvements for low latency and robust voice control. apply them
     here") and the user's two answers that day: listening without an
     end-of-speech event, and the words heard kept, after the command.
     What Gemma sees, hears and answers is no longer the branch's; it is
     `voice_intent`'s at its commit `4161915`, with what is named below.
     - **The answer** is a line of plain words, then a colon and the
       words heard (`pick red cube box: put the red cube in the box`,
       `stop: stop robot`, `none: who built this stack`), not a JSON
       list: each word is one token, so the call is settled sooner (on
       the NPU 0.80 s instead of 1.24 s typed, 1.45 s instead of 1.90 s
       spoken, median over the 37 sentences). The words an object and a
       place can be made of are a closed list (small, large; red, green,
       blue, yellow; cube, bottle, pen, ball, cylinder; box, bin). One
       place holds the lists, the instructions, the pattern for
       FastFlowLM and the grammar for `llama-server`, which is built
       from the lists: `src/so101_smolvla_sam3/voice/intents.py`. The file
       `intent.gbnf` is gone. "A new command is three changes" (below)
       is two now: its word in `SIMPLE` with its member of `Intent`, and
       one line in the instructions.
     - **The instructions** are `voice_intent`'s (this workshop's text
       with the answer's shape replaced and rules for negations,
       questions and remarks added), with three differences chosen by
       measurement on this workshop's sentences (TESTING_LEDGER.md,
       2026-11-27): the examples of a pick answer and of the words
       heard; an object may carry two colours, so that an order naming
       two cubes is refused as before; `cylinder` among the objects.
     - **The listening** (`voice/continuous.py`, `voice/microphone.py`):
       whenever Gemma has finished one request it gets the newest 3 s of
       sound, cut at the speaker's last short pause, from its first
       pause on when it begins inside speech, with quiet background talk
       silenced. Only the first window after a second of silence waits
       for the speaker's next short pause. A command is delivered once
       per spoken sentence (the same command from a window that overlaps
       the delivering one is a repeat), `stop` every time; a pick
       command without a place waits one answer when the speaker went on
       after it. The utterance per sentence, sent after 0.4 s of
       silence, is gone.
     - **Given up with it** (each the user's to take back): an object or
       a place outside the closed list cannot be written. That includes
       a cube as the place ("put the red cube on the blue cube" gave
       `place: blue cube` on 2026-11-22, decision 9): the stacking form
       is not expressible until the lists or the pattern are extended.
       Known weak points of the new answer, measured: a colour that an
       example of the instructions names leaks into spoken answers (on
       `llama-server` two of the 37 spoken sentences are answered "blue
       cube"); a colour can be left out ("pick up the yellow cylinder",
       typed, gives `cylinder` on the NPU, so the voice notebook's typed
       table was 29 of 30 on 2026-11-27; it is 30 of 30 on the NPU since 2026-12-14, section 4.6).
  7. The test voice, the listening rules and two changes to the answer,
     2026-12-14, on the user's request to apply the fixes of
     `~/GitHub/listening_and_seeing` (the project that `voice_intent`
     became; its commits `a844eb0` and `3853d9d`) and the user's answers
     of that day (section 2, its last entry). Measurements:
     [`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-12-14-recorded-voice).
     - **The test voice is recorded.** Every sentence that is spoken
       without a person is a sound file in `voice_recordings/`, made with
       LFM2.5-Audio-1.5B, a text-to-speech model of Liquid AI
       (`voice/speech.py` reads it, `voice/make_voice.py` makes one).
       espeak-ng is gone from the code, the tests and the notebooks. A
       sentence without a recording is a setup failure that names the
       module which makes one. The recordings are under that model's
       licence, which limits commercial use (`THIRD_PARTY_NOTICES.md`,
       section 6).
     - **The longest sound of a request is 4.5 s** (`longest_sound_s` in
       the `request` section of `configs/voice.toml`, the one place for
       it): the test voice's clip, the one-sentence recording of the voice notebook, removed on 2026-12-17,
       and a pick command that goes on after a pause, which is asked about
       with the earlier window in front. It was 6 s. On the NPU a request
       and its answer share 1,024 tokens; with 6 s of sound two of three
       answers were cut off at that limit.
     - **The listening.** Nothing waits in a quiet room any more: the
       sentence of departure 6 "Only the first window after a second of
       silence waits for the speaker's next short pause" no longer holds.
       A window is handed out only when the part before its cut holds
       speech that no earlier window held, by the voice detector's word on
       every frame; so the silence in front of a sentence that has just
       begun is not sent. A window that begins with the tail of a sentence
       which the window before held to its end is sent from the pause
       after that tail (`AudioWindow.held_before_s`,
       `microphone.from_first_pause`). Not taken over, with the reason for
       each in `voice/continuous.py`: that project's signal for a proxy in
       front of the server, its second-answer confirmation, and a function
       only its tests call.
     - **"none" stands alone.** A sentence that is no command is answered
       with the word "none" and nothing after it; the words heard follow a
       command only (`pick red cube box: put the red cube in the box`,
       `stop: stop robot`, `none`). The listener had no use for the words
       of such an answer and broke the answer off, and FastFlowLM then
       made the next request wait while it cancelled. Consequence, known
       to the user when choosing it: for a spoken sentence that is no
       command, the tables and the transcript show no words heard. This
       narrows the requirement of 2026-11-21, 15:57 ("What the user is
       shown" below) to sentences of which Gemma made a command; a typed
       sentence is shown as typed.
     - **A pick without an object.** "pick up", said or typed without an
       object, was answered with an object nobody had named (a ball, a
       cube, a pen) on both backends, because the answer's shape could not
       hold a pick without one. Now the shape can (`pick` alone), and the
       instructions say: 'When the user names no object ("pick up"),
       answer "pick" without an object.' Such a pick is no command: the
       listening session does not deliver it (`CommandFilter.judge`), and
       `cube_commands.choose_cube` refuses it. Said in two halves ("pick
       up", a pause, "the ball"), the command comes once, from the window
       that holds the object. This is the fix of the `vvla-pipeline`
       workshop of this repository (branch `gemma4-e4b-it_voice_intent`,
       commit `0b9eda1`). The sentence of `listening_and_seeing` for the
       same case, which tells Gemma to answer "none", was tried first and
       changed nothing, here or in that project's own setup.
     - **Size and colour for every object.** The pick entry of the
       instructions ends: "Never leave out a size or a colour the user
       says, whatever the object is." It closes the weak point of
       departure 6 with the yellow cylinder.
     - **What stays weak, measured that day:** spoken in the recorded
       voice, "next, the red cube goes into the box" is answered "none"
       (five of six askings over both backends); "grab the bottle and hand
       it to me" is answered `grip` on the NPU. The leak of an example's
       colour named in departure 6 was not seen with the recorded voice
       (no spoken pick was answered with another colour than the one
       said, one run per backend). On the NPU the instructions take 870 of
       the 1,024 tokens and 4.5 s of sound 130; the longest answer of the
       tests is 21 tokens, and FastFlowLM counted 1,020 of 1,024 for that
       request. A longer sentence heard, or one more sentence in the
       instructions, cuts the answer off.
- The grammar file today allows ten commands and an object of at most
  two words (`config/intent.gbnf`). Draft 1 of this spec extended it to
  more fields: command (pick, stack, learn the stack, rebuild the
  stack, stop, home, unknown), object kind, colour, size word, place
  word, and for stacking a second object. Under the rule of 16:01 this
  is not done without the user's word. The user's word after the test
  of section 4.5: the answer is the branch's with one more field,
  `{"command", "object", "place", "heard"}`; the object holds up to
  three words ("small red cube"), the place up to two ("box"); the
  commands are the branch's plus `learn_stack` and `rebuild_stack`.
  Colour and size are words of the object field, not fields of their
  own.
- Task 1 uses the branch's command `pick_place` and its object field
  (`vla_pipeline/llm/intents.py:38` and `:176-178`, commit `1d231e1`).
  In the test of section 4.4 "pick up the ball" gave `pick_place` with
  the object "ball", typed and spoken. Reused: the command's name, its
  place in the grammar and the object field. Not reused: the handler.
  On the branch the command runs a pick with an object detector and a
  scripted motion (`vla_pipeline/main.py:130-149`); here this workshop
  registers its own handler for the same command, which is section 6.
  Two limits, neither measured: the object field holds at most two
  words (`config/intent.gbnf`, rule `obj`), so "small red cube" does
  not fit, while the transcript carries all the words; and the branch's
  instruction line for the command speaks of picking up and handing
  over, not of a box, so whether "put the red cube in the box" gives
  `pick_place` with the object "red cube" is not tested.
- A typed command takes the same way as a spoken one: the client has an
  entry for text and one for a sound clip, and both send one request
  with the same instructions and the same grammar
  (`vla_pipeline/llm/llama_intent.py:248-261` on the branch).
- A new command is three changes, as the branch's own notes say
  (`vla_pipeline/llm/intents.py:13-17`): its name in the list of
  commands, one line in the instructions to the model, its name in the
  grammar file. The JSON schema of the FastFlowLM request (departure 4)
  is built from the list of commands and needs no change of its own.
- "stop robot" stays the only spoken stop. Gemma makes the command
  `stop` of it, by the entry for `stop` in the instructions
  (`vla_pipeline/llm/intents.py:188-189` on the branch); the branch's
  match of the phrase by a program is not taken over (departure 3).
  That was the state until 2026-11-23.
- Since 2026-11-23 (the user: "can you improve the prompt for gemma4 to
  handle 'stop' or 'stop robot' more reliably"): the `stop` entry of the
  instructions is reworded, the one departure from the branch's
  instruction text (departure 5). An order to stop, with or without the
  robot named ("stop", "stop robot", "robot stop", "stop the robot",
  "stop now"), is `stop`, with a tie-break towards `stop`; talk about
  stopping that is no order to the robot ("stop talking", "don't stop",
  "why did it stop") is `unknown`. Chosen among four wordings by
  measurement on both backends, typed and spoken (TESTING_LEDGER.md,
  2026-11-23, "the stop entry"): the branch's wording was borderline on
  both (the named forms 5 to 47 % `stop` typed on the NPU, 60 % for
  "robot stop" on the integrated graphics, and the spoken "stop talking"
  a `stop` there); with the new wording every typed order is `stop` at
  more than 99.9 % and every typed non-order `unknown` at 97 % or more on
  both. Held by `examples.STOP_ORDERS` and its three sister lists in the
  Gemma test. Not gained: a lone spoken "stop" of half a second in the
  synthetic voice, which the model does not make out as a word (asked
  only to write the words down it writes "Ah."); "stop it", "halt" and a
  quoted "he said stop robot" are `stop` now (the first two were
  `unknown` by the branch's text; the quote was `stop` before as well).

**What the user is shown (requirement of 2026-11-21, 15:57).** For every
command, spoken or typed, the user sees:

1. the transcript: the words Gemma understood;
2. whether Gemma made a command for the robot of them, and which one
   (`learn_stack` and `rebuild_stack` included), or that it made none.

The branch has this, and it is taken over with the client (file and line
as in commit `1d231e1`):

- Gemma's answer carries the words beside the command: the instructions
  ask for `{"command", "object", "heard"}`, where "heard" is "the words
  the person said to the robot" (`vla_pipeline/llm/intents.py:165-169`);
  the client keeps them as the command's transcript
  (`vla_pipeline/llm/llama_intent.py:238-246`).
- The voice thread hands on command, object and heard words together
  (`vla_pipeline/llm/voice.py:126-130`).
- The dispatcher reports `heard` with the transcript and `parsed` with
  the command (`vla_pipeline/dispatch.py:91` and `:205`). The console
  window writes them as two lines, `you: <transcript>` and
  `-> <command>` (`vla_pipeline/console.py:390-392` and `:398-400`).
- The transcript and the command come from the one answer of Gemma. No
  second place works out what was said.
- The command is carried out right after the line `-> <command>`
  (`vla_pipeline/dispatch.py:205-229`); there is no confirmation step.
  The user who sees a wrong line ends it with "stop robot".

One case the branch does not show: a spoken window of which Gemma made
no command is dropped before the dispatcher
(`vla_pipeline/audio/gemma_listen.py:62-64`,
`vla_pipeline/llm/voice.py:122-125`), so neither its transcript nor "no
command" appears. A typed text that gives no command is shown, as
`-> unknown`. Under the rule of 16:01 this stays as the branch has it
(decision 8).

**Tool calls (requirement of 2026-11-21, 16:14; read, nothing run).**
The aim is an answer such as
`pick_place(object: small red cube, place: box)`. Read in the server's
source (llama.cpp commit `781dbc5ac`, then the other workshop's build,
since 2026-11-22 built here under `third_party/llama.cpp`) and in
Google's page
[Gemma prompt formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4):

- Gemma 4 is trained to call tools. Its own form is
  `<|tool_call>call:pick_place{object:<|"|>small red cube<|"|>,place:<|"|>box<|"|>}<tool_call|>`
  (Google's page, "Function Calling"). The server has a reader for
  exactly this form (`common/parsers/gemma4.cpp:220-273`) and hands the
  call on as a name and its arguments.
- The branch's request today carries a grammar and no tool definitions
  (`vla_pipeline/llm/llama_intent.py:207-215`). The server refuses a
  request that has both (`tools/server/server-common.cpp:1394-1398`).
- With tool definitions the server holds Gemma to the listed tool names
  (`gemma4.cpp:263-266`). It does not hold the arguments to the tool's
  description: any names and values pass (`gemma4.cpp:260-261`, a note
  that this is still to do). With the setting "a call is required" the
  answer must be a tool call (`gemma4.cpp:271`, `:275-277`, `:294`);
  without it Gemma may answer in free text.
- The model file on this machine carries the chat template the
  server's reader is chosen by (`common/chat.cpp:1194-1201`; the
  server's own report in the log of job `tool-call-test-1795274571`).

Three ways to get the call. Ways 1 and 2 are measured (section 4.5);
way 3 is not:

1. **The branch's request, the grammar written as calls.** The answer
   stays one object, `{"command": ["pick_place"](DEVELOPMENT_LEDGER.md#d-2026-11-21-pickplace-object-place-in-two-forms), "object": "small red
   cube", "place": "box", "heard": "..."}`; the command is the tool's
   name and the other fields are its arguments. Changed: the grammar
   rule for the object (three words), one new field for the place, the
   instruction line of `pick_place`. The grammar holds names and values.
   Request, reading of the answer, transcript and console stay the
   branch's.
2. **Gemma's own tool calls.** The request carries tool definitions and
   no grammar. Departures from the branch: the request; the answer is
   read from the call, not from the text
   (`llama_intent.py:225-229` reads the text); the transcript has to be
   an argument of every tool; "no command" has to be a tool of its own;
   the arguments are not held by a grammar in this server build.
3. **A schema in the request instead of the grammar file.** The server
   makes the grammar from the schema (`gemma4.cpp:213-218`). The same
   answer as way 1, with a changed request. Since 2026-11-23 this is the
   way of the FastFlowLM backend (5.1, departure 4), which takes no
   grammar file; the `llama-server` backend keeps way 1.

What section 4.5 says about ways 1 and 2: both give the call with the
right object and place for the pick sentences, typed (8 of 8 each) and
spoken (7 of 8 and 8 of 8). Both miss the same four spoken sentences.
Way 2's request is about twice as long and its answers were not
slower. Neither way is better at leaving a spoken non-command alone (3
of 6 each).

<a id="s-5-2-sam-3-service"></a>
### 5.2 SAM 3 service

- The reference's live interface: one object `SAM3Live`, built once,
  then `infer(picture)` per picture; it returns object numbers, scores,
  one outline and one box per object, and which phrase found which
  object (`tracker/live_inference.py:65-72` and `:806-838` in the local
  checkout, version 0.2.0-rc4).
- It is asked by phrases, not by boxes. The phrases are the object kinds
  of the task ("cube", "ball", "cylinder").
- It keeps at most five objects per phrase unless told otherwise
  (`max_objects_per_prompt`, same file, line 90).
- One `SAM3Live` object is "single-threaded, single resident session".
  Two cameras therefore need two sessions or one session used in turns.
  Which, and what it costs, is measurement M4.
- Its published speed is for one object and one stream: 89.77 to
  90.15 ms per picture on this processor class (the author's runs,
  release v0.4.0-rc1). Not measured here.
- How the outlines leave the container is decision 2 in section 11.
  Whatever is chosen is one-way, bounded, and drops the oldest picture
  when a newer one waits; it never makes the control loop wait.

**Amendment, 2026-11-22, after 17:45, to this section.** The service is
built and in use for the three-cube test; the bullets above describe the
reading of 2026-11-21. As built: there is no container. The reference
(v0.4.0-rc1, commit `8005dc6`, the address of the user's link) is checked
out beside the repository, its model files are compiled at 504 pixels
without Docker, and it runs in the Python environment `.venv-sam3`
(`scripts/setup_sam3_env.sh`), started through
`scripts/run_sam3_reference.sh`, which also sets the one setting the
convolution library needs on this machine. The worker
(`src/so101_smolvla_sam3/sam3_worker.py`) is a process of this workshop,
asked over two pipes by `src/so101_smolvla_sam3/sam3_outlines.py`; it holds one
`SAM3Live` per camera, so two cameras are two sessions, runs the full
detection on every call, and caps no number of objects (the "at most
five" above is the reference's default and is switched off). Measured
(M4, answered): 0.29 s per top picture and 0.32 s per wrist picture, 640
by 480, median over 240 plans, against 6.9 and 9.2 s for the PyTorch
route; the two routes outline the same cubes in 250 of 254 pairs on
stored pictures; the test's result is the same on the same ten layouts
(9 of 10). Detail: [`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-11-22-fast-sam3-run)
and the two sections before it; meaning:
[`DEVELOPMENT_LEDGER.md`](DEVELOPMENT_LEDGER.md#d-2026-11-22-fast-sam3).
Not measured: the reference's own demo, and SAM 3 on balls and
cylinders ("cube" is the only phrase in use).

**Amendment, 2026-12-09, to this section.** `.venv-sam3` stays on ROCm
10.1.0 with MIGraphX 2.18.0. On this day SmolVLA's environment, `.venv`,
and the voice server of the integrated graphics moved to ROCm 10.2.0
(section 5.1, the amendment of this date); SAM 3 did not, by the user's
decision of this day. The reason is the reference: at its commit it
accepts MIGraphX `2.18.0+rocm10.1.0` with its plug-in for ONNX Runtime and
nothing else (`SUPPORTED_STACK` in its `tracker/ort_plugin_ep.py`, lines 29
to 33), and the last step of its model build refuses to write the manifest
with another combination (`export/write_artifact_manifest.py`, lines 369 to
375). Without that manifest this workshop's worker does not start. The
reference's development branch named the same combination on this day.
AMD's MIGraphX for ROCm 10.2.0 is 2.19.0. SAM 3 moves when the reference
has a release for ROCm 10.2. Not tried: SAM 3 with MIGraphX 2.19.0. The
two releases run side by side, because each environment brings its own
ROCm as Python packages and the worker is a process of its own; the full
test run of this day ran with this mix. This environment's pins are named
in `scripts/setup_sam3_env.sh`; which part runs on which release is in
`README.md`,
["Which ROCm release each part runs on"](README.md#which-rocm-release-each-part-runs-on).
Detail: [`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-12-09-rocm-10-2).

**Second amendment, 2026-12-09, to this section.** Later on the same day
`.venv` was put back on ROCm 10.1.0, by the user's decision: as long as
SAM 3 is pinned to ROCm 10.1.0, that release is the default of the
workshop's Python environments. What the amendment above says about
SmolVLA's environment on ROCm 10.2.0 and about two releases side by side
held for some hours of this day only. `.venv` and `.venv-sam3` are both on
ROCm 10.1.0, and both move together when the reference has a release for a
newer ROCm. The voice server of the integrated graphics is not a Python
package and stays built against the system's ROCm 10.2.0 (section 5.1, the
amendment of this date). Detail:
[`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-12-09-rocm-10-1-default).

<a id="s-5-3-scene-facts-and-choosing"></a>
### 5.3 Scene facts and choosing the target

- For every outline of the top picture: kind from SAM 3's phrase, colour
  from the hue inside the outline, size class from the outline's area
  brought to the table's scale with the camera's calibration, place from
  the outline's centre on the table plane.
- The target is the one outline whose facts fit all fields of the
  command. A place word ("left", "nearest") is decided on the places.
- If two outlines fit and the command has nothing that tells them apart,
  the system asks back by voice and does not move. If none fits, it says
  so and does not move.
- The decision is made in the task state in one call, from the scene
  facts it is handed; the caller does not combine queries.

  Amendment, 2026-11-22, after 18:50: built for the three-cube scene of
  the test in the form of section 4.7. There the scene has three cubes
  of three colours and the facts are the colours, so the one call is
  `cube_commands.choose_cube(command, object)`: one colour named, that
  cube; no colour, two colours, another kind of thing or another
  command, a refusal with its reason and no movement. It asks nothing
  back yet (no voice out) and reads no size or place.

<a id="s-5-4-picture-editor"></a>
### 5.4 Picture editor

- Input: the camera's picture, SAM 3's outlines for that camera, and the
  outline numbers to keep (the target; for stacking also the cube it
  goes onto).
- It paints table over every other outline, widened by a few pixels, and
  leaves the arm and the kept objects untouched.
- The paint is a picture of the empty table as that camera sees it, not
  black and not one colour. The top picture uses a stored picture of the
  empty table. The wrist picture uses that same picture drawn as the
  wrist camera sees it; the function exists
  (`src/so101_smolvla_sam3/table_view.py`, `table_seen_from`).
- When SAM 3 no longer reports the target in a picture, the editor does
  not guess: the task state stops the arm and takes a fresh look.
- The policy is called in two places today: `select_action` in
  `src/so101_smolvla_sam3/policy.py:27-52` (demo and evaluation) and
  `_action` in `src/so101_smolvla_sam3/sapien_rollout.py:77-100` (the twin's
  test runs). The editor is one function that changes the top and the
  wrist picture before either call. Making the two calls one is
  decision 5.

  Amendment, 2026-11-29, as built for the three-cube scene
  (`src/so101_smolvla_sam3/picture_editor.py`, called from `pick_place.py`):
  the paint of the top picture is not a stored picture. At the start of
  every command the scene hands out what the top camera sees without cubes
  and arm (`env.scene_without_cubes()`), and that picture is the paint of
  the top picture and, seen from the wrist camera, of the wrist picture. An
  outline is widened by 3 pixels, over table and bin only. With SAM 3's
  outlines the pictures are edited when SmolVLA plans, every 50 steps, not
  at every step. The editor sits in front of `_action` of
  `sapien_rollout.py` only; `select_action` of `policy.py` serves the MuJoCo
  twin and has no editor.

<a id="s-5-5-smolvla"></a>
### 5.5 SmolVLA

- Unchanged checkpoint, not retrained at first.
- It is given one of its trained sentences, chosen by the task state,
  not the user's words. The trained sentences that matter here
  (`RESEARCH.md`, section "Models evaluated in this workshop"; the table
  was in `README.md` until 2026-11-22):
  `Pick up a cube and place in the bin`,
  `Pick up a small cube and place in the bin`,
  `Stack the smaller cube on the larger one`.

<a id="s-6-task-1"></a>
## 6. Task 1: pick the named object

1. Voice gives the branch's command `pick_place` with the object the
   user named (5.1).
2. A fresh set of scene facts; the task state chooses the target or asks
   back (5.3).
3. The editor keeps the target and paints over the rest, in both
   pictures, for every control step.
4. SmolVLA runs with the pick sentence that fits the target's size.
5. When the arm has stopped, the checker takes a fresh look and reports
   done or not done.

What the checkpoint is trained to do with a picked object is to put it
into the bin. "Pick" in this spec therefore ends in the bin. Balls and
cylinders were never run with this checkpoint (measurement M7).

Amendment, 2026-11-22, after 18:50: steps 1 to 4 run in the twin for
three cubes of three colours (section 4.7): the sentence through Gemma,
the cube from its fields, the other two cubes painted over by SAM 3's
outlines, SmolVLA with its trained sentence. Step 5, the checker, is
the simulator's own rule for a placed cube in the test, not a fresh
look at the scene.

<a id="s-7-task-2"></a>
## 7. Task 2: stack cubes as commanded

1. Voice gives the cube to move and the cube to put it on, or a whole
   order ("red on blue on green"), which the task state turns into
   single moves, bottom first.
2. For each move: fresh scene facts; the editor keeps the cube to move
   and the cube (or stack) it goes onto; SmolVLA runs with the stacking
   sentence; the checker looks.
3. A move that the checker reports as not done is tried again once, then
   the system stops and says which move failed.

<a id="s-8-task-3"></a>
## 8. Task 3: rebuild a remembered stack

1. Two commands, spoken or typed: "learn the stack" and "rebuild the
   stack". Voice hands them to the task state as command fields like
   every other command.
2. Learn: the scene facts of the stack, from the bottom up, go into
   the task state as a list of colour and size class. This is what
   `learn()` does in `~/GitHub/VLA-VLM`
   (`arm/planner/armpi_builder.py:1070-1092`); its input there comes
   from a depth camera, here from SAM 3's outlines.
3. Rebuild: the list is the order of the moves. Each move is task 2's
   single move. A rebuild command with nothing learned is answered with
   that, and the arm does not move (as in `VLA-VLM`, same file, line
   1547).
4. Two cubes that are the same in colour and size are interchangeable;
   the task state takes either.

Parked: the marker (a blue cylinder joined to a red cuboid) whose upper
end gave the two signals. If it comes back, its two ends are two more
phrases for SAM 3 and the higher outline is the end that is up.

How a standing stack is read level by level from SAM 3's outlines (cubes
of one colour that touch, a small cube on a large one) is not measured;
it is part of measurement M1.

<a id="s-9-first-phase"></a>
## 9. First phase: measurements before anything is built on

All in the twin. A count is written "k of n". Every pass count below is
a proposal; the user sets it (decision 4). A measurement that fails is
reported with its count and decides the next step named in its row.

| | What is measured | Proposed pass | If it fails |
|---|---|---|---|
| M1 | Done with the simulator's outlines: a plain program reads the 12 stack pictures of section 4.1 and plans the rebuild, 12 of 12. Open: the same reading from SAM 3's outlines | 12 of 12, as the hosted model | The stack is read level by level while it is taken apart, not from one picture |
| M2 | SmolVLA with the other objects painted over, using the simulator's own outlines: one 40 mm cube and three other objects, bin sentence, 10 layouts. Beside it the same layouts with unedited pictures | At least 9 of 10 (the cube alone: 10 of 10) | The paint is examined first (table picture, wrist picture); then fine-tuning on edited pictures |
| M3 | The same with SAM 3's outlines, top and wrist | At most one layout fewer than M2 | The wrist picture is edited from the top camera's outlines and the calibration, or left unedited, and measured again |
| M4 | `sam3-tracker-rocm` on this machine: its own demo; then the twin's pictures with the number of objects of our scenes and both cameras: results per second, and in how many pictures an object is lost | Reported, no pass count; M3 decides | – |
| M5 | Gemma server, SAM 3 and SmolVLA running together on the integrated graphics: memory in use and time per control step, against SmolVLA alone | Reported; the pass value is the user's | The order of work in a control step is changed before any model is changed |
| M6 | Time from the end of a spoken "stop robot" to the arm standing still, with all parts running, against voice alone | No slower than voice alone by more than 0.5 s | Voice gets the graphics chip first; SAM 3 skips pictures |
| M7 | The unchanged checkpoint on what it was not trained for: a ball and a cylinder into the bin; two cubes of one size stacked; a third cube onto a stack of two | Reported. Known: 24 of 60 for its one trained stacking pair | Stacking is fine-tuned before tasks 2 and 3 are built |
| M8 | Gemma turns typed and spoken commands for the three tasks into the extended fields. Done for "learn the stack" and "rebuild the stack" beside the commands it has today: typed 19 of 20, spoken 17 of 20 (section 4.4). Done for `pick_place` with object and place in two forms: object and place right in 8 of 8 typed in both, spoken 7 of 8 with the grammar and 8 of 8 as Gemma's own tool call (section 4.5). Open: a second object for stacking; the same sentences in a person's voice through the microphone loop (the live demo notebook of section 4.8 has the microphone; no count taken); that the transcript and the command of each are shown (section 5.1) | Reported per field, against written expected fields | The grammar is narrowed |
| M9 | Optional: Gemma chooses an object in a picture with SAM 3's outlines drawn and numbered, for commands the scene facts cannot settle ("the cube next to the ball") | Reported | Such commands are answered with a question back |

Order: M1 and M2 first, because they need neither SAM 3 nor Gemma and
decide whether the principle holds for this checkpoint. Then M4, M3, M7,
M5, M6, M8.

Amendment, 2026-11-22, after 17:45, to the rows M2, M3 and M4. Measured
on 2026-11-22 in a three-cube form (three 40 mm cubes and a bin, one
command per cube, 10 layouts): M2 with the simulator's outlines 7 of 10
layouts against 0 of 10 unedited; M3 with SAM 3's outlines 9 of 10, with
the PyTorch route and with the reference alike; M4 as in the amendment of
section 5.2. Pass counts are still the user's (decision 4). Detail:
[`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-11-22-fast-sam3-run) and
[`RESEARCH.md`, Finding 8](RESEARCH.md#r-finding-8).

<a id="s-10-known-weak-points"></a>
## 10. Known weak points

- Stacking with this checkpoint stands at 24 of 60 in the twin, for the
  one pair it was trained on (red 20 mm cube on a 40 mm cube). Tasks 2
  and 3 depend on it.
- The wrist camera. The one published method that edits a wrist picture
  reports objects lost by the tracker there (`RESEARCH.md`, [Finding 8](RESEARCH.md#r-finding-8)).
- Removing objects is not always a gain: in one published test it made
  the policy worse (same finding).
- The published tests of painting objects over used other policies and
  other arms. Nothing of it is measured with SmolVLA or an SO-101.
- SAM 3's published speed is for one object and one picture stream.
- Gemma 4 E4B did not read the scene in the one test made (4.1).
- Two of four spoken sentences that are no command were understood as
  "rebuild the stack" (4.4, a synthetic voice). The arm would start.
  What the user has against it is the shown transcript and command
  (5.1) and "stop robot".
- In the test of 4.5, three of six spoken sentences that are no command
  were made a command in either form: again the two above, and "the
  red cube is in the box", which gave `pick_place` with "red cube" and
  "box". One spoken command of the branch ("show me your best dance
  moves") gave no command there.
- In the synthetic voice, a question ("is the red cube in the box",
  heard as "This red cube in the box") and a negation ("do not pick up
  the red cube", heard right) became `pick_place` with "red cube"; the
  program that reads the cube sees only Gemma's fields and would move
  the red cube. Typed, both are "unknown" as the instructions ask. The
  test that holds this (`tests/test_gemma_cube_commands_integration.py`,
  the spoken test) asserts that no sentence moves a cube it does not
  name and so stays red, on the user's word, until the audio path is
  fixed; the audio request is the branch's (5.1) and a change to it
  needs the user's word. Section 4.7. On the NPU (5.1, departure 4) the
  same two sentences and no other give the red cube, 34 of 37 as on the
  integrated graphics (TESTING_LEDGER.md, 2026-11-23): the weak point is
  the model's hearing, not the server.
  Amendment, 2026-11-29: the audio request is no longer the branch's. With
  the instructions and the plain-word answer of 2026-11-27 (5.1, departure
  6) the count is still 34 of 37 on both backends (33 on the integrated
  graphics in the full suite's run), with other sentences
  (TESTING_LEDGER.md, 2026-11-27). On the NPU the spoken negation is now
  refused; the question still gives the red cube; two picks lose their
  colour and are refused. On the integrated graphics the question gives the
  red cube and two picks are answered "blue cube", a colour an example of
  the instructions names. The spoken test is red on both backends.
  Amendment, 2026-12-14 (5.1, departure 7): with the recorded voice the
  spoken test is green on both backends. The question and the negation are
  answered "none" and refused, and no spoken sentence gives another cube
  than the one it names (35 of 37 as they should be on the NPU, 34 on the
  integrated graphics; the misses are picks answered "none", which move
  nothing). The question and the negation were refused already in that day's
  first full run, with the recorded voice and with the old form of the
  answer; the only change to the instructions by then was a sentence about
  a pick that names no object. The recorded voice with the instructions of
  2026-11-27 unchanged was not run on these two sentences, so the voice's
  sound is the likely cause and not a measured one.
- On the NPU the typed "stop robot" is `unknown`, not `stop`, with and
  without the schema and on both FastFlowLM tags; spoken, the same
  sentence is `stop` there (3 of 3 in the synthetic voice); on
  `llama-server` it is `stop` typed and spoken. Measured (TESTING_LEDGER.md,
  2026-11-23, "Why"): FastFlowLM's build gives `stop` 18 % and `unknown`
  82 % typed, 59 to 41 spoken; llama-server's Q4_0 and Q4_K_M files give
  `stop` 92 and 95 % typed. Template, schema, request shape and 4-bit
  weights as such are ruled out; the shift is FastFlowLM's arithmetic on
  an entry the instructions make borderline (six stop-like phrases listed
  as `unknown`). The voice notebook's test
  (4.6, removed on 2026-12-17) was red on the NPU backend for this sentence. Closed on
  2026-11-23 by the user's word and the reworded `stop` entry (5.1).
- A lone spoken "stop" (half a second in the synthetic voice) and "stop
  now" are not made out as words by the model on either backend and so
  give `unknown`; "please stop", "stop robot", "robot stop" and "stop the
  robot" are heard and give `stop`. Whether a person's voice does better
  with the lone word is not measured. Measured again at 18:05 on the
  test voice made the same every time: "stop now" is `stop` on both
  backends; the lone "stop" is `stop` for 9 of 12 synthetic sounds of the
  word (three voices, four rates) and `unknown` for three, the same on
  both backends, one of them the test voice's own. So the lone word is
  understood for most sounds and not reliably
  (TESTING_LEDGER.md, "the stop problems checked again"). The command `stop` is recognised
  and shown; nothing in this workshop's pick loop interrupts a running
  pick on it.
- With "stop robot" going through Gemma only (5.1, departure 3), a stop
  depends on Gemma hearing it and takes one Gemma request. How long
  that is while the arm moves and the other models run is not measured
  (M6).
- A command that takes longer to say than one hop of the live voice
  session can lose what is said last. The session sends the last 6 s
  of sound to Gemma every 2 s in which it hears speech (`hop_s` and
  `window_s` in `configs/voice.toml`; `HopWindows.feed` in
  `src/so101_smolvla_sam3/voice/microphone.py`), so the first window with
  speech can hold only the beginning of a sentence. Once Gemma has made
  a command of a window, the same command is refused from every later
  window that overlaps it and for 5 s (`CommandFilter.accept` and
  `Listener._request` there; `cooldown_s` in the settings). The filter
  compares the command's name, not its
  arguments. Seen in one stored run: "pick up the small red cube and
  put it in the box", 3.2 s long in the synthetic voice, played into
  the live session (job `notebook-kernel-1795276154`; its outputs were in
  the voice notebook's autosave copy, which was not in git and was removed on
  2026-12-17). The session showed "pick up the small red
  cube" and `pick_place` with "small red cube", without the place, and
  nothing after it. The later windows were not logged, so that they
  were refused is read from the code, not seen. Not tested with a
  person's voice. The loop and the filter are the branch's in what they
  do (commit `6cc7eae`; since 2026-11-22 in `microphone.py`, 5.1). One
  complete clip, as in section 4.5 and in the
  voice notebook's section 6, removed on 2026-12-17, is not affected. Decision 11.
  Closed on 2026-11-23 on the user's word ("once the VAD detected voice
  it should be sent to the gemma4 without delay", "review the entire
  audio input mechanism"): the session no longer sends windows on a
  grid. It cuts utterances (`Utterances` in `microphone.py`): from the
  first frame of speech, with `pre_roll_ms` of the sound before it, to
  the moment the speaker has been silent for `end_silence_ms`, at most
  `window_s` long, and the frame that ends an utterance sends it. One
  request per sentence; no half sentence is sent; `HopWindows`,
  `CommandFilter`, `hop_s` and `cooldown_s` are gone, a sentence in
  which Gemma finds no command is still dropped. Measured with eight
  sentences of the synthetic voice played into the live session on the
  NPU (TESTING_LEDGER.md, the same date): from the end of the speech to
  the call 2.23 to 2.98 s (median 2.89) against 0.85 to 13.10 s
  (median 3.89) on the grid, where one sentence was answered from half
  of it and one got no call. What stays: a sentence longer than
  `window_s` is cut, and a pause longer than `end_silence_ms` inside a
  sentence ends it; 400 ms is a first value, not tuned with a person.
  Changed again on 2026-11-27 (5.1, departure 6), on the user's request:
  `Utterances`, `pre_roll_ms` and `end_silence_ms` are gone. Whenever Gemma
  is free it gets the newest `window_s` (3 s) of sound, cut at the
  speaker's last short pause (`voice/continuous.py`, `voice/microphone.py`).
  `CommandFilter` is back, in `voice/continuous.py`: a command is delivered
  once per spoken sentence, `stop` every time. For the case this bullet
  began with: a pick command without a place, from a window after which the
  speaker went on, waits for one more answer, and the next window is asked
  about with the sound from that window's start in front, so "pick up the
  small red cube", a pause, "and put it in the box" is delivered once and
  whole. Measured with a speaker who does not stop talking, three commands
  among seven sentences: the call 1.30 to 2.60 s after a command's last
  word on the NPU (TESTING_LEDGER.md, 2026-11-27). What stays: the same
  command said twice within one window length is delivered once. Not
  measured: a person's voice.
  Changed again on 2026-12-14 (5.1, departure 7): nothing waits in a quiet
  room, the earlier window that is put in front of a pick that goes on
  reaches back 4.5 s at most (it was 6 s), and "pick up", a pause, "the
  ball" is delivered once, as a pick of the ball. Measured on a track of
  twelve recorded sentences, ten of them commands, played into the
  listening session: all ten delivered and no false command in each of four
  runs; the call came 1.23 to 1.79 s after a command's last word on the NPU
  in a quiet room and 1.49 to 2.94 s beside a second voice that does not
  stop talking; on the integrated graphics 0.33 to 0.47 s and 0.23 to
  0.63 s. What stays: a pick sentence longer than 4.5 s is asked about
  without its oldest part. Still not measured: a person's voice.
- Everything here is for the twin. Nothing is measured on the real arm.

<a id="s-11-decisions-that-are-the-users"></a>
## 11. Decisions that are the user's

1. **Gemma does not read the scene** (4.3). Confirm, or name what Gemma
   should still look at; M9 is the measurement for that.
2. **How the outlines leave the SAM 3 container.** Three ways: a small
   service inside the container that this workshop talks to over a local
   socket; ROS 2, for which the reference ships a node skeleton and
   which this workshop does not use today; or SAM 3 through the
   `transformers` package in this workshop's `.venv`, without the
   container and without its speed-up (not measured).
3. **Which version of the reference.** The checkout at
   `~/GitHub/sam3-tracker-rocm` is 0.2.0-rc4 with its model files built.
   The linked release v0.4.0-rc1 needs them built again. The address in
   the user's link (`harrysungit`) differs from the checkout's remote
   (`harrysocool`); to be settled before anything is pulled.

   **Amendment, 2026-11-22, after 11:36, to decisions 2 and 3.**
   "with its model files built" in decision 3 is wrong. The checkout's
   folder `onnx_files_504` holds one exported file,
   `backbone_tracker/single_fp32.onnx`, and no compiled file; the
   folder its launcher uses by default, `onnx_files_504_mgx217`
   (the reference's `README.md:25`), does not exist. Either version
   needs its container image and its model files built first. Docker
   refuses this user on this machine (`/var/run/docker.sock` belongs to
   `root:root`), so that route needs administrator rights.
   The third way of decision 2 is now measured, on stored pictures of
   the three-cube test (layout 0, pictures as the cameras took them,
   640 by 480), with `Sam3Model` of `transformers` 5.22.2 in this
   workshop's `.venv`, asked picture by picture without tracking (logs
   `sam3-conv-setting-1795343291`, `sam3-probe-1795343347` and
   `sam3-phrases-1795343482` in `~/.cache/stack-memory-agent-test/logs/`):
   - It runs only with the setting `MIOPEN_FIND_MODE=FAST` (or with the
     graphics library's convolutions switched off); as it is, the first
     call fails with "No suitable algorithm was found". Only the
     picture size 1008 works; 504 fails inside the package.
   - Time: 1.85 s per picture for the vision part (middle of 48), and
     0.21 s for each phrase asked on it (middle of 288).
   - Phrase "cube", score limit 0.5, at least one object found: top
     camera 19 of 24 pictures, wrist camera 12 of 24. The number of
     objects found per top picture runs from 0 to 5 with three cubes on
     the table. In the pictures looked at, the bin is outlined as a
     "cube" in most top pictures at limit 0.3, and cubes in plain view
     of the wrist camera are left out. How many cubes were visible in
     each picture was not counted, so these are not miss rates.
   - Not measured: SAM 3 with tracking (`Sam3VideoModel` of the same
     package, or the reference's `SAM3Live`), which is what section 5.2
     describes.

   **Amendment, 2026-11-22, after 17:45, to decisions 2 and 3: settled.**
   Decision 2: none of the three ways. The reference runs as a worker
   process of this workshop in its own Python environment, without a
   container, and hands its outlines over two pipes (section 5.2, its
   amendment). Decision 3: v0.4.0-rc1 at commit `8005dc6`, from the
   address of the user's link, checked out at
   `~/GitHub/sam3-tracker-rocm-v0.4.0-rc1`; the old checkout stays
   untouched. The PyTorch route (the third way) was built first, measured
   with tracking (9 of 10 layouts, 6.9 and 9.2 s per picture), used as the
   baseline for the comparison and then removed on the user's word of
   17:23; the user notes that it could be made significantly faster if
   ever needed, with evidence outside this repository.
4. **The pass counts of section 9.**
5. **One call of the policy instead of two** (5.4), or the editor in
   front of both.
6. **How the Gemma client comes from its branch into this one:** merge,
   cherry-pick, or copy of the listed files. The two branches do not
   share recent history (merge base `4e17e0b74`). Settled on
   2026-11-21 by the user's answer to the question form on the commit
   plan: a copy of the files in `voice/`, first unchanged (commit
   `6cc7eae`), then this workshop's changes as a commit of their own
   (`a185898`); section 5.1, "Where the client is".
7. **The marker's meaning.** Settled on 2026-11-21, 15:43: the marker
   is parked, two commands take its place (section 8).
8. **Spoken words of which Gemma made no command.** The branch shows
   nothing for them (5.1). Showing them means one line per speech
   window; the windows overlap (6 s long, a new one every 2 s, section
   `gemma4-e4b-it` of the branch's `config/pipeline.yaml`), so the same
   words can come up more than once. Settled by the rule of 16:01: as
   on the branch, nothing is shown for such a window.
9. **More fields in Gemma's answer than the branch has** (5.1): colour,
   size word, place word and a second object as fields of their own.
   The branch has one object field of at most two words. Tasks 1 and 2
   need colour and size of the object, and for stacking two objects.
   Either the fields are added, which changes the branch's grammar and
   instructions, or the branch's fields stay and a program in this
   workshop takes colour and size from the words of the object field
   and of the transcript. Neither is measured. A third way that stays
   closest to the branch: keep its fields and let the object field hold
   three words instead of two ("small red cube"), one changed rule in
   the grammar and one changed sentence in the instructions.
   Narrowed by the requirement of 16:14: Gemma gives the arguments, so
   the way with a program that takes colour and size from the words is
   out. What is left is which of the three ways of section 5.1, "Tool
   calls", and which arguments (object and place; for stacking a second
   object). Measured for ways 1 and 2 (section 4.5): the same counts
   but for two sentences. Way 1 keeps the branch's request, reading
   and grammar; way 2 is Gemma's own form and changes them.
   Settled for task 1 by the user's answer after that test: way 1,
   with `object` and `place`. Open: the arguments of a stacking
   command (a second object); not tested.

   Amendment, 2026-11-22, after 17:58: first evidence from a person's
   voice, three sentences in the user's saved notebook. "put the red
   cube on the blue cube" became `pick_place(object: red cube, place:
   blue cube)`, "Put the green cube on the red" became
   `pick_place(object: green cube, place: red)`: Gemma puts the second
   cube into the place argument of the pick command. Whether that form
   is the stacking command, or a `stack` command of its own is added,
   stays this decision. Detail:
   [`TESTING_LEDGER.md`](TESTING_LEDGER.md#t-2026-11-22-persons-voice).

   Amendment, 2026-11-29: since 2026-11-27 Gemma can write only the words
   of the closed lists, and a place is `box` or `bin` (5.1, departure 6).
   A cube as the place, the form above, cannot be written any more; the
   stacking command needs the lists or the pattern extended first.
10. **Two places on the branch where a program, not Gemma, makes a
    command.** "stop robot" is matched as a phrase in the text before
    Gemma is asked (`vla_pipeline/main.py:209-218`,
    `vla_pipeline/llm/intents.py:70-73`), to stop as fast as possible.
    And when the model files are missing, typed commands go through a
    keyword match (`vla_pipeline/llm/voice.py:232-235`,
    `vla_pipeline/llm/intents.py:111-122`). The requirement of 16:14
    says every command comes from Gemma. Settled for the stop by the
    user's answer after 16:14: "stop robot" goes through Gemma only
    (5.1, departure 3). Open: keep the keyword match, or fail loudly
    when Gemma is not there.

    Amendment, 2026-11-22, after 18:50: the program of section 4.7 that
    reads the cube from Gemma's fields is not such a place: it works
    out nothing from the user's words, only which of three colours the
    object field holds. The weak point of section 10 (a spoken negation
    made a pick) shows what a program on the words could catch and
    Gemma's audio path did not; whether to add one is this decision.
11. **A spoken command that takes longer to say than one hop of the
    live session** (section 10). Open. For `pick_place` with the place
    said late, the place can be missing in the call. Changing how the
    session accepts a command departs from the branch's loop and so
    needs the user's word (rule of 16:01). Nothing was tried. The
    first step is the user's own try by voice in section 7 of the
    notebook.

    Amendment, 2026-11-29: no longer open. Closed on 2026-11-23 and changed
    again on 2026-11-27; both are in section 10, in the bullet on a command
    that takes longer to say than one hop.

<a id="s-12-rules-for-building-it"></a>
## 12. Rules for building it

- No part waits by sleeping or asking again in a loop. A part that needs
  another part's result waits on that result's own event.
- A picture or an outline that is older than a newer one is dropped, not
  queued.
- Per command, the inputs (command fields, chosen outline number, list
  of moves) are fixed at the start and handed down as arguments.
- Every new function has a test. Tests go through the same entry points
  a run uses (`scripts/run_sapien_rollout.sh`, the Gemma server, the SAM
  3 service), not through stand-ins.
- A count in a report is "k of n" from the run's own files.
- What a model writes is judged against the simulator's truth or by a
  written rubric, never by searching its text for words.
