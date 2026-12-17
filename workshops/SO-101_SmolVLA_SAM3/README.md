# SO-101 SmolVLA digital twins

Two separate simulated SO-101 environments evaluate a SmolVLA checkpoint
fine-tuned in the upstream SAPIEN training environment.

## Quick start

On Ubuntu 24.04 with an AMD Ryzen AI Max+ (the integrated graphics `gfx1151` and the NPU), the NPU driver and
[`uv`](https://docs.astral.sh/uv/):

```bash
cd workshops/SO-101_SmolVLA_SAM3
make install-flm   # once: FastFlowLM, the NPU's Gemma 4 runtime. Asks for your sudo password; log out and in after it
make setup         # everything else the tests and the notebooks need; run it again any time, it skips what is done
make notebooks     # the notebooks in JupyterLab (runs make setup first)
make test          # the automated tests
```

SAM 3's weights are gated: `make setup` stops at its SAM 3 step and says so until your Hugging Face account has
accepted Meta's SAM License at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) and is signed in
(`hf auth login`); run `make setup` again then.

`make setup` builds SAM 3's model once on the integrated graphics and needs about 36 GB of disk (measured on
2026-12-15,
[the ledger](TESTING_LEDGER.md#t-2026-12-15-setup-and-suite-on-a-second-machine): the three Python environments 15 GB, Gemma 4's model 8.5 GB, SAM 3's weights and compiled model 10 GB,
SmolVLA's checkpoint and its language model 3 GB). It refuses to start a first setup with less than 45 GB free. On that
day the run that set up SAM 3 took 25 minutes, with the Python environment, Gemma's model and the SAPIEN twin already
in place; a whole first run was not timed. A run with everything in place takes about 25 seconds. `make check` says in
seconds what is set up and what is missing, and `make help` lists the targets.

**In VS Code or Cursor** open this folder. Opening it runs `make open-check` in a terminal tab: it registers the notebooks'
kernel when `.venv` exists and says what is missing. It never starts the long setup; run `make setup` (or the task
"SO-101 setup") once. Then open a notebook and select the kernel **SO-101 SmolVLA notebooks**. A notebook whose
setup is missing, or still running, says so in its first cell and names the command to run.

## Models evaluated

What works and what does not, model by model, is in `RESEARCH.md`, section
["Models evaluated in this workshop: what works and what does not"](RESEARCH.md#r-models-evaluated-what-works-and-what-does-not),
with the literature it follows from. In short: the checkpoint puts one cube
into the bin (10 of 10 in the SAPIEN twin), stacks its one trained pair
unreliably (24 of 60), and cannot choose between objects by the sentence.

## Use case: pick the cube the user names and place it in the bin

Three cubes, red, green and blue, lie on the table beside a bin. The user says
or types which cube goes next, in their own words: "grab the green one and
drop it in the box". The arm picks that cube, places it in the bin and waits
for the next command.

### Why SAM 3 is needed

The VLA (SmolVLA, the checkpoint as published) is
confused by a picture with several objects to choose from: the sentence does
not steer it, and a second cube pulls the gripper towards itself. It works
when it sees a single object. Measured here with two and with three cubes
(`RESEARCH.md`, ["Models evaluated in this workshop"](RESEARCH.md#r-models-evaluated-what-works-and-what-does-not);
`DEVELOPMENT_LEDGER.md`, ["Several objects in one scene"](DEVELOPMENT_LEDGER.md#d-2026-11-20-several-objects-in-one-scene))
and the same in the published work on this class of model
(`RESEARCH.md`, [Finding 1](RESEARCH.md#r-finding-1)). The way out that the
literature supports is to decide outside the VLA which object is meant and to
paint every other object over with background before the pictures reach it
([Main conclusion](RESEARCH.md#r-main-conclusion), [Finding 6](RESEARCH.md#r-finding-6),
[Finding 8](RESEARCH.md#r-finding-8)). SAM 3 provides the outlines that make
that painting possible: it finds every cube in both camera pictures, and the
colour inside each outline says which cube it is. Nothing in the checkpoint
was changed and nothing was fine-tuned. Built and measured in the SAPIEN twin
on 2026-11-22; the design is `SPEC.md`, sections 3, 4.7 and 6.

### Flow diagram

```mermaid
flowchart TD
  UV(["🎤 User voice:<br/>'put the green<br/>cube in the bin'"]):::input
  UT(["⌨️ User text:<br/>'put the green<br/>cube in the bin'"]):::input
  L["<b>1. Listening to<br/>the environment</b><br/>Silero VAD and<br/>the audio buffer,<br/>on the CPU"]:::model
  G["<b>2. Command<br/>to fields</b><br/>Gemma 4 E4B,<br/>FastFlowLM<br/>on the NPU"]:::model
  F["fields:<br/>pick_place,<br/>object<br/>green cube,<br/>place bin"]
  C["<b>3. Which cube</b><br/>cube_<br/>commands.py:<br/>the green cube"]:::program
  T(["📷 top camera"]):::input
  W(["📷 wrist camera"]):::input
  M["<b>4. Outlines</b><br/>SAM 3,<br/>sam3-tracker-<br/>rocm"]:::model
  O["outlines of red,<br/>green and blue"]
  E["<b>5. Editing</b><br/>picture_editor.py"]:::program
  P["pictures with<br/>the green cube<br/>only"]
  X["sentence:<br/>'Pick up a cube<br/>and place<br/>in the bin'"]
  VLA["<b>6. Motion</b><br/>SmolVLA,<br/>so101-smolvla-<br/>sim-real-10task"]:::model
  J["50 joint targets<br/>per plan"]
  A(["🦾 arm:<br/>green cube<br/>into the bin"]):::input
  UV --> L --> G
  UT --> G
  G --> F --> C --> E
  T --> M
  W --> M
  M --> O --> E
  E --> P --> VLA
  X --> VLA
  VLA --> J --> A
  classDef model fill:#efdcff,stroke:#7b3fa0,stroke-width:2px,color:#000
  classDef program fill:#dff0df,stroke:#3b7a3b,stroke-width:2px,color:#000
  classDef input fill:#fffbe6,stroke:#8a7a2a,color:#000
```

Purple boxes are the stages an AI model runs (four models: Silero VAD, Gemma 4,
SAM 3 and SmolVLA), green boxes the two stages that are programs, yellow
rounded boxes the inputs and the output; the plain boxes are what passes
between them. The numbers are the stages of the table below. A typed sentence
skips stage 1.

| Stage | Input | What happens | Model or program |
|---|---|---|---|
| 1. Listen to the environment | The microphone's sound, in frames of 20 ms | Silero's network, convolution layers followed by an LSTM (long short-term memory, a recurrent layer), does VAD (voice activity detection): it gives every frame a probability of speech. A buffer keeps the newest sound and which speech no request has held yet. Nothing waits for the speaker to stop: whenever Gemma is free it gets the newest 3 s, cut at the speaker's last short pause, and only when that part holds speech no earlier request held. The silence in front of a sentence that has just begun is not sent. (The batch runner's test voice, one recording per sentence, sends one 4.5 s clip per sentence instead.) | Silero VAD 6.2.3, on the CPU (ONNX Runtime), `src/so101_smolvla_sam3/voice/microphone.py`; the buffer is a program, `src/so101_smolvla_sam3/voice/continuous.py` |
| 2. Understand the command | The sound from stage 1, or the typed sentence | Gemma 4 answers in one fixed shape, a line of plain words: the word `none` alone when the sentence is no command; otherwise the command with its object and place (`pick red cube box`), a colon, and what it heard. The words an object and a place can be made of are a closed list (`src/so101_smolvla_sam3/voice/intents.py`); the shape is held by a pattern in the request. A pick that names no object yet ("pick up") is written as `pick` alone and is no command: nothing is delivered until the object has been said. A command is delivered once per spoken sentence, `stop` every time. `stop` is recognised and shown; it does not interrupt a pick that is running (`SPEC.md`, section 10). | Gemma 4 E4B, run by FastFlowLM on the NPU (the neural processing unit), through this workshop's voice client, `src/so101_smolvla_sam3/voice/`. The integrated graphics is the other choice: [Configuration](#configuration) |
| 3. Choose the cube | Gemma's fields | The one colour in the object field selects the cube. "The cube", "red ball", two colours, a question or another command are refused and nothing moves. The place is recorded but not used, because a pick always ends in the bin. | `src/so101_smolvla_sam3/cube_commands.py` |
| 4. Outline the cubes | Both camera pictures, each time SmolVLA plans (every 50 steps) | SAM 3 outlines everything that matches the phrase "cube"; the colour inside an outline tells which cube it is. | SAM 3, `sam3-tracker-rocm` compiled with MIGraphX, in `.venv-sam3` |
| 5. Hide the other cubes | The chosen cube and SAM 3's outlines | The two cubes the command does not name are painted over with the empty table and bin, in the top and the wrist picture. | `src/so101_smolvla_sam3/picture_editor.py` |
| 6. Move the arm | The edited pictures and the trained sentence | SmolVLA predicts 50 joint targets per plan, 400 steps per command. The simulator's rule decides when the cube counts as placed. | SmolVLA `Harrysunshine/so101-smolvla-sim-real-10task`, SAPIEN twin |

### Automated testing

The first layout of the run of 2026-11-22, 17:12, with the fast SAM 3
(`vla_testing/random-three-cubes-sapien-others-painted-sam3-fast-20261122-171213`,
seed 0, the cubes commanded as colours in the order blue, red, green, all
three placed). The moving picture is the run's video at 1280 pixels wide and
10 frames per second; on GitHub a click on it pauses and resumes it. The
video itself, 1920 pixels wide at 30 frames per second, is
[media/three-cubes-sam3-fast/seed-00000-feeds.mp4](media/three-cubes-sam3-fast/seed-00000-feeds.mp4);
GitHub shows no player for a video file in a repository, only a download.

![The three-cube run, seed 0: both cameras, SAM 3's outlines and the pictures given to SmolVLA](media/three-cubes-sam3-fast/seed-00000-feeds.gif)

Each row is one camera, top and wrist, with three pictures: the scene as the
camera takes it at every step; the outlines SAM 3 gave when SmolVLA last
planned, tinted by what was done with each (target, painted over, not used);
and the picture SmolVLA was given. The caption carries the command. The run
commanded by typed sentences through Gemma ended identically, step for step,
on this layout and the nine others.

Measured on ten random layouts (three commands each, `TESTING_LEDGER.md`,
[the fast SAM 3 run](TESTING_LEDGER.md#t-2026-11-22-fast-sam3-run) and
[the run commanded by sentences](TESTING_LEDGER.md#t-2026-11-22-gemma-commands)):

| Pictures given to SmolVLA | Layouts with all three cubes in the bin | Commands whose cube was in the bin |
|---|---:|---:|
| as the cameras take them (no SAM 3, no editing) | 0 of 10 | 1 of 30 |
| the other two cubes painted over by SAM 3's outlines, cubes given as colours | 9 of 10 | 29 of 30 |
| the same, each cube named by a typed sentence through Gemma 4 | 9 of 10 | 29 of 30 |

Typed, all 30 phrasings (ten per colour: pick up, put, grab, place, move,
take; box, bin, container or no place; with fillers) gave their cube, and all
7 sentences that should move nothing were refused. Spoken in the test's
recorded voice (one sound file per sentence in `voice_recordings/`, made with
LFM2.5-Audio-1.5B, a text-to-speech model of Liquid AI; no person spoke
them), 35 of the 37 give what they should on the NPU and 34 on the integrated
graphics (the full suite's run of 2026-12-14,
[the ledger](TESTING_LEDGER.md#t-2026-12-14-recorded-voice)). The sentences
that fail are of one wording, "next, the red cube goes into the box": it is
answered "none" for all three colours on the integrated graphics and for red
and blue on the NPU, so no cube moves. No spoken sentence moved a cube it does
not name: the question ("is the red cube in the box") and the negation ("do
not pick up the red cube") are refused on both backends. Until 2026-12-14 the
test voice was the espeak-ng synthesiser; with it 34 of the 37 were right on
both backends, and that question was read as a pick of the red cube
([the ledger](TESTING_LEDGER.md#t-2026-11-27-plain-words-and-continuous-listening)).

To run it (after `make setup`; with `--sentences` the Gemma server is started
on port 8083 and stopped by the run):

```bash
# the cubes commanded as colours, no Gemma: the run of the video above
./scripts/run_sapien_rollout.sh --task pick-place-three-cubes --pictures others-painted \
  --outlines sam3 --count 10
# the cubes named by the test's own sentences through Gemma 4
./scripts/run_sapien_rollout.sh --task pick-place-three-cubes --pictures others-painted \
  --outlines sam3 --sentences built-in --count 10
# your own sentences: a JSON list of layouts, each a list of sentences
./scripts/run_sapien_rollout.sh --task pick-place-three-cubes --pictures others-painted \
  --outlines sam3 --sentences my_sentences.json --count 1
# the same sentences said by the test's recorded voice. A sentence of your own needs its
# recording first (the run stops before anything is loaded and names the sentence):
# src/so101_smolvla_sam3/voice/make_voice.py makes one
./scripts/run_sapien_rollout.sh --task pick-place-three-cubes --pictures others-painted \
  --outlines sam3 --sentences built-in --spoken --count 1
```

The run folder under `vla_testing/` holds, per layout, a `feeds.mp4` with a
row per camera: the picture as taken, SAM 3's outlines with what was done with
each, and the picture SmolVLA was given; its `REPORT.md` lists every sentence,
what Gemma heard, its call and the cube chosen.

### Live demo

`notebooks/pick_place_demo.ipynb` runs the same use case with a person at the
microphone: say which cube goes next and watch the six pictures of the feeds
video live, with a voice meter, the transcript of what Gemma heard and called,
the command's progress and the gripper's jaw opening, beside the utilization
and power window. A kernel without a display, as with the editor connected
to the machine over SSH, has no such window: the demo says so and runs
without it. Under the text box and the button the live view prints
three example commands, one per cube (`EXAMPLE_COMMANDS` in
`src/so101_smolvla_sam3/demo_view.py`). The pick-and-place loop is the one the test runs
(`src/so101_smolvla_sam3/pick_place.py`); the notebook, the batch runner and the
tests share it. `notebooks/run_notebooks.sh` runs `make setup` and opens
JupyterLab; `tests/test_demo_notebook.py` runs the notebook against the real
Gemma, SAM 3 and SAPIEN.

The live cell shows the picture, the text box and a "new layout" button in one of two
ways: in JupyterLab as an ordinary output that asks a server inside the
kernel, and in a kernel that VS Code or Cursor started as notebook widgets
(the paragraph after the next one).

In JupyterLab they are no notebook widgets. A small
server inside the notebook's kernel (`src/so101_smolvla_sam3/demo_page.py`, on
127.0.0.1 only, its address guarded by a random token) streams the picture,
each frame pushed when it is drawn and followed at once by the line that
separates it from the next and by the head of the next part (a browser draws
a frame when what follows it has arrived: Firefox at that line, Chromium,
the engine of Chrome and of the notebook page of VS Code and Cursor, at that
head; until 2026-12-16 both came with the next frame, every picture showed
one frame late, and the last one, the one that says "stopped", never
showed), and takes the typed command and the button; the cell shows an ordinary output that points
at it. Running
the live cell a second time is safe, in JupyterLab and in the editor: it
shows the same picture again and opens no second microphone.

That server's address, 127.0.0.1, is the machine the kernel runs on, and a
browser on another computer does not reach it there (2026-12-16: JupyterLab
started in a terminal of an editor connected over SSH; the live view showed
"The picture is not being served"). So the JupyterLab that
`notebooks/run_notebooks.sh` starts relays it: in a JupyterLab page the output
asks JupyterLab's own server for the picture and the actions, and that server
passes them on (`DemoPageRelay` in `src/so101_smolvla_sam3/notebook_server.py`,
for a signed-in user only). A browser on another computer therefore needs the
one port it already shows JupyterLab through.

In a kernel that VS Code or Cursor started, the live cell shows the same
picture, text box, button and line of example commands as notebook widgets
(`DemoView.widgets` in `src/so101_smolvla_sam3/demo_view.py`: an `Image`, a
`Text` and a `Button` of `ipywidgets`). Nothing stops the demo in either kind of
kernel: it ends with its kernel (see below). The editor's Jupyter
extension carries widgets between the kernel and
the notebook page over the kernel's own connection. They open no port, so
they are the same with the editor's window on the kernel's machine and on
another computer. The kernel's server is not asked there, because the
editor's notebook page runs on the computer of the editor's window, and
127.0.0.1 in that page is that computer (2026-12-17, Cursor connected to the
kernel's machine over SSH: the live view showed "The picture does not reach
this page"; the picture's address answered on the kernel's machine and was
refused in Cursor's browser, `ERR_CONNECTION_REFUSED`). The makers of the
editor and of its Jupyter extension give this way
([vscode-jupyter issue 11368](https://github.com/microsoft/vscode-jupyter/issues/11368)):
"it's not safe to rely on automatic port forwarding for programmatic access
to forwarded ports", and "With IPyWidgets, there are no custom ports open,
IPyWidgets communicate over the Jupyter protocol". The demo takes a kernel
for the editor's when its environment holds `VSCODE_CWD` or `VSCODE_PID` and
the notebooks' server does not relay it (`by_kernel_connection` in
`src/so101_smolvla_sam3/demo_page.py`); Panel reads the same two variables
to know that VS Code started a kernel. Four things differ there from
JupyterLab:

- After the notebook was moved into another editor window, the picture, the
  text box and the button are gone in it while the demo runs on (the
  extension loads widgets from the notebook, never from a running
  kernel): run the live cell again.
- A command typed, or a button pressed, while another cell runs is taken
  when that cell has ended. The picture goes on meanwhile.
- The text box sends its text at Enter, and also when the box is left with
  a text in it.
- Every picture drawn, up to 10 a second, is sent to the notebook page; the
  kernel's server sends a slow connection the newest picture only.

Not measured: that VS Code or Cursor draws these widgets.
`tests/test_demo_view_in_an_editors_kernel.py` starts a kernel with
`VSCODE_CWD` set and reads what that kernel sends to a notebook page; no
editor runs in it.

Whose microphone the demo listens to is decided once, when the live cell
calls `stack.listen()`, and holds until the demo ends (`DemoStack.listen` in
`src/so101_smolvla_sam3/demo.py`). In a kernel of the JupyterLab that
`notebooks/run_notebooks.sh` starts it is the microphone of the browser that
shows the live view (`BrowserMicrophone` in
`src/so101_smolvla_sam3/voice/microphone.py`): the person sits at that
browser, which may run on another computer, where the microphone of the
kernel's machine does not hear them (2026-12-16, in the browser of another
computer: the typed command worked, the spoken one was not heard). In every
other kernel (VS Code, Cursor, a terminal) it is the microphone of the
machine the kernel runs on (`MachineMicrophone`); without one, commands are
typed. The listener reads the one microphone from its start to its stop and
never changes over to the other.

The browser's microphone starts by itself, in a JupyterLab page: nothing is
pressed, and the live view has no button for it. The picture's first frame
from the demo starts it. The page asks the browser for its microphone
(`getUserMedia`), with the browser's echo cancellation, noise suppression
and gain control on, and the browser asks its user once whether this page
may use it. Then the page makes an audio context at the 16 kHz the demo
listens at, in which the browser resamples the sound, takes the samples in
an audio worklet, and sends them, in the listener's frames of 20 ms, on a
WebSocket to JupyterLab's own server, which passes them on to the kernel
(`DemoSoundRelay` in `src/so101_smolvla_sam3/notebook_server.py`, for a
signed-in user and a page of that server only).

That order is the one the browsers' makers give, and it is why no key and
no click is needed. `getUserMedia` asks for none
([W3C, Media Capture and Streams](https://www.w3.org/TR/mediacapture-streams/#dom-mediadevices-getusermedia)):
the browser's own question is its user's word. A browser holds an audio
context back on a page that has had no key and no click
([W3C, Web Audio API, "allowed to start"](https://www.w3.org/TR/webaudio-1.1/#allowed-to-start)),
but not on a page that captures a microphone: Chrome, "while there is an
active capture session, autoplay will be allowed"
([Web Audio, Autoplay Policy and Games](https://developer.chrome.com/blog/web-audio-autoplay));
Firefox, a page that is "actively capturing" (`IsActivelyCapturingOrHasAPermission`
in its `dom/media/autoplay/AutoplayPolicy.cpp`); WebKit, the engine of Safari,
has the same rule in its source (`shouldDocumentAllowWebAudioToAutoPlay` in
`Source/WebCore/Modules/webaudio/AudioContext.cpp`: a document that is
capturing) and was not measured here.
Measured on 2026-12-16 with a sound device of this machine, on a page that
had had no key and no click: the audio context ran at once in Chrome for
Testing 158 and in Firefox 161 (`tests/test_browser_microphone_device.py`).
A browser that holds the context back all the same is met as Chromium's
[page on autoplay](https://www.chromium.org/audio-video/autoplay/) says:
the line under the picture reads "The browser holds the microphone's sound
back until you press a key or click on this page.", and the next key or
click anywhere on the page starts the sound. Firefox does that with its
stand-in microphone unless a preference counts the stand-in as a capture,
which is how the tests reach this case.

A line under the picture says what the microphone does: "Asking the browser
for its microphone: allow it when the browser asks.", then "This browser's
microphone is sent to the demo.", or why it is off, with "To turn the
microphone on, run this cell again.". The voice meter's line reads
"microphone off: see under the picture" until sound arrives, and then ends
in "(browser)". The microphone is turned off with the browser's own control
for it (the microphone symbol in the address bar), after which the browser
ends the page's microphone and the line says so. One output
holds the microphone of a window, the one drawn last: when the live cell is
run again, the earlier output's start or sending ends there and leaves
nothing behind that would send. One browser sends at a time: when a second
one begins (another tab, the page loaded again), the first is ended, so
that no sentence reaches Gemma twice. A failure in the browser (the user
answered the browser's question with "no", or the browser has no
microphone) stands in the line under the picture and in the picture's
transcript, and the relay writes each connection's start, end and refusal
into JupyterLab's terminal. A browser gives a page its microphone in a
secure context only: `http://localhost`, the address of a forwarded port,
is one; the machine's name or address with `http://` is not.

**VS Code and Cursor hear no microphone of another computer.** In a kernel
that VS Code or Cursor started, the demo hears only the microphone of the
machine the kernel runs on. With the editor connected to that machine from
another computer, for example over SSH, the microphone of the computer the
person sits at is not heard: the person types, or uses the JupyterLab of
`notebooks/run_notebooks.sh` in a browser there. The notebook's page in the
editor cannot open a microphone. VS Code grants such a page, a webview, the
clipboard permissions only, and the permission for a microphone (`media`)
to its own window alone (`allowedPermissionsInWebview` and
`allowedPermissionsInCore` in `src/vs/code/electron-main/app.ts`, read on
2026-12-17 from VS Code's main branch; Cursor's build of that file was not
read). The page's policy also allows an output images only, so a sound
could not be sent from it either, and the widgets of the live view carry no
sound. The notebook says this under its prerequisites and in section 2.

Measured with the start described here and a stand-in for Gemma
(2026-12-16, `tests/test_browser_microphone_device.py`): the recorded
voice's "put the green cube in the bin", played into a sound device of
48 kHz that Firefox 161 and Chromium 158 capture, reaches the listener
without a break in the sound and with nothing pressed, and the green cube
ends in the bin. Measured with the start described here and the real Gemma
on the NPU (2026-12-16, one run of the third test of
`tests/test_demo_notebook.py`): the recorded voice's "pick up the red
cube", "pick up the green cube" and "pick up the blue cube", each played
into that sound device and captured by Chromium 158 and by Firefox 161 with
nothing pressed, after each browser's echo cancellation, noise suppression
and gain control, were heard by the real Gemma as spoken, and the cube each
sentence names ended in the bin: 6 scenarios, 6 passed, 0 failed, one
sample of each. Not measured: a person's voice at a real
microphone, and a browser on another computer. The notebook says in section
2 and in a line its live cell prints that the microphone starts by itself.

The notebook has no stop button and no stop cell: the demo ends when its
kernel ends, whether the kernel is restarted, shut down or killed, or the
JupyterLab that holds it is stopped. "Run All" therefore leaves the demo
running. (Until 2026-12-17 the notebook's last cell stopped the demo when it
was run; "Run All" ran it last, so it ended the demo it had just started and
the live view read "stopped". Before that the cell showed a "stop everything"
button, which in an editor's kernel stayed on "stopping everything" and said
nothing, and the live view had a "stop" button of its own.)

What ends each part is the operating system, not code in the kernel: a killed
kernel runs nothing, no `finally` and no `atexit`
(`src/so101_smolvla_sam3/process_lifetime.py`). Gemma's server is started
through `setpriv --pdeathsig TERM`, which makes the operating system send it
SIGTERM when the thread that started it ends. The SAM 3 worker and the
simulator's worker end when the stream they read from the kernel ends. Closing
a notebook or a browser tab may leave the kernel, and with it the demo,
running.

What an earlier start left is ended by the next start (`DemoStack.begin`,
called by the first cell). First the demo this kernel started before, as
`DemoStack.close` ends it: the live view with the browser's microphone, the
listener, the session, the SAM 3 worker, the scene, Gemma's client and Gemma's
server, with a line for each ("stopped", or "not running" for a part that was
not started or is stopped already); a part that does not stop is named, and
the others are stopped all the same. Then every process that the file
`demo-processes.json` in the log folder (`notebooks/logs/`) names and that still runs as the very process it
names, each said as "left over from an earlier start": the file holds each
part's process number and the time that process started, so a number that the
system has given to another program since is left alone. The utilization table
is a program of its own that outlives kernels, on purpose; it is closed with
its own "×".

One thing the demo does and the batch runner does not: a command whose 400
steps end while the cube is still in the gripper goes on until the
simulator's rule says the cube is placed, and ends there. A command that ends
without its cube placed, after its 400 steps with the gripper empty or at
1000 steps, has given up: a program, not SmolVLA, opens the gripper and
drives the arm back to the pose the layout started in, and the transcript
says so. The batch
runner's commands stay 400 steps, so its measurements are unchanged.

## Summary of employed AI methods and models

The demo chains five AI methods on one AMD Ryzen AI Max+ PRO 395 processor.
Silero VAD, a small neural network for voice activity detection (VAD),
detects on the CPU when someone speaks. Gemma 4 E4B, a multimodal language
model, turns the spoken or typed sentence directly into a robot command on
the NPU. SAM 3, a promptable segmentation model, outlines every cube in both
camera pictures on the integrated GPU. A picture editor then hides the cubes
that the command does not name, so the object is selected outside the policy.
SmolVLA, a vision-language-action model (VLA) trained by imitation learning,
moves the arm from the edited pictures on the integrated GPU. Each method is
state of the art (SOTA) by its authors' published results; the list below
gives the key fact for each, with its source under [References](#references).

- **Voice activity detection: Silero VAD.** A convolution and LSTM network
  gives every frame of microphone sound a probability of speech, so the demo
  listens hands-free. Silero VAD version 6 scores 0.95 to 0.97 on three test
  sets where the WebRTC detector scores 0.73 to 0.86 (area under the ROC
  curve; 1.0 is perfect) ([References, Models](#models)).
- **Spoken language understanding: Gemma 4 E4B.** One model takes the sound
  itself and writes the command, with no separate speech recognition step, so
  users speak in their own words. Google DeepMind designs the family "to
  deliver frontier-level performance at each size" and its small models for
  "efficient local execution on laptops and mobile devices"
  ([References, Models](#models)).
- **Promptable concept segmentation: SAM 3.** Given the noun phrase "cube",
  it outlines every matching object, without any training in this workshop.
  Its paper reports that it "doubles the accuracy of existing systems" in
  this task ([References, Models](#models)).
- **Selecting the object outside the policy: the picture editor.** It paints
  the cubes that the command does not name over with background before the
  pictures reach the policy. Here 29 of 30 commands placed their cube with
  it, against 1 of 30 without it. The approach follows the published work of
  2024 to 2026
  ([References, Published work the design follows](#published-work-the-design-follows)).
- **Visuomotor control: SmolVLA, a VLA.** Trained by imitation learning on
  3,698 recorded episodes, it predicts the next 50 joint targets as one
  continuous trajectory, so a skill is taught by demonstration instead of
  programmed. Its paper reports "performance comparable to VLAs that are 10x
  larger" from 450 million parameters ([References, Models](#models)).

Three limits that this workshop measured:

- SmolVLA alone does not choose between objects by the sentence
  ([Why SAM 3 is needed](#why-sam-3-is-needed)).
- 35 of 37 spoken test sentences are understood correctly on the NPU, 34 on
  the integrated graphics ([Automated testing](#automated-testing)).
- In the MuJoCo twin the joint targets jitter inside a chunk of 50
  (`RESEARCH.md`, [Finding 9](RESEARCH.md#r-finding-9)).

## Compute placement

A run is four processes: the main one (`.venv`: the runner, the Gemma client,
the picture editing and SmolVLA), the Gemma server (FastFlowLM's `flm serve`),
the SAM 3 worker (`.venv-sam3`) and the SAPIEN worker (`.venv-sapien`). Gemma
runs on the NPU (the neural processing unit); SAM 3 and SmolVLA share the
integrated graphics processor (iGPU). The simulator, the picture editing and
the video encoding are on the processor cores. The machine (AMD Ryzen AI Max+
PRO 395) has 16 cores with two threads each, so 32 logical processors, in two
L3 cache complexes: processors 0 to 15 and 16 to 31, and an XDNA 2 NPU. The
utilization table shows the NPU held at 97 to 99 % and about 2.2 W for as long
as the server holds the model, between requests as well as during one; it does
not show the requests themselves.

This is the placement of the settings as they are in git: `backend = "npu"` in
`configs/models.toml`. Gemma can run on the integrated graphics instead, beside
SAM 3 and SmolVLA; that is one line of that file ([Configuration](#configuration)).

The launchers pin nothing yet: every process may use all 32 processors.
Measured on one full layout (`TESTING_LEDGER.md`,
[the measurement](TESTING_LEDGER.md#t-2026-11-22-core-placement)): with the
default thread pools the run keeps about 16 processors busy, twelve of them
torch's worker threads spinning in the main process while the policy runs on
the graphics processor. Pinned to five physical cores (processors 0 to 9) with
the pools capped to four threads (`OMP_NUM_THREADS=4`), the same layout
finished 12 s sooner, with the same result step for step, on 1.7 processors'
worth of work. The column "Dedicated CPUs" is that measured placement.

<table style="border-collapse: collapse">
<thead>
<tr><th style="background-color: rgba(128, 128, 128, 0.2); border: 1px solid rgba(128, 128, 128, 0.4)">Task</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Model or algorithm</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">What it does</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Runs on</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Runtime and process</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Dedicated CPUs (measured, to be applied)</th></tr>
</thead>
<tbody>
<tr><td rowspan="3" valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Voice command</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">Microphone and VAD (voice activity detection): 20 ms frames, Silero's network (convolution layers and an LSTM, on ONNX Runtime) gates each frame; nothing waits for the speaker to stop: whenever Gemma is free it gets the newest 3 s of sound, cut at the speaker's last short pause, with quiet background talk silenced (the demo and the voice tests)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">hears the room, decides which sound is speech</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">Python, the microphone thread of the main process (<code>so101_smolvla_sam3.voice.microphone</code>)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, with the run; a fraction of one processor</td></tr>
<tr><td style="border: 1px solid rgba(128, 128, 128, 0.4)">Gemma 4 E4B with its audio encoder</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">understands user intent and produces robot commands</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">NPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">FastFlowLM <code>flm serve gemma4e-flash:e4b</code> (Q4_1, XDNA 2 through the <code>amdxdna</code> driver and XRT), a child of the main process, on a port of <code>configs/voice.toml</code> (8082 for the demo, 8083 for the batch runner and the tests). The answer is read as it is written, and the call (command, object, place) comes first in it: the pick starts when the call is complete, the words Gemma heard follow; "none" has no words after it. Seconds over 37 sentences, median (<a href="TESTING_LEDGER.md#t-2026-12-14-recorded-voice">the ledger</a>): to the call 0.79 typed, 1.38 spoken; to the end of the answer 1.49 and 2.16. Heard through the listening session, on a track of twelve recorded sentences, a command's call came 1.23 to 1.79 s after its last word in a quiet room (median 1.38 s) and 1.49 to 2.94 s beside a second voice that does not stop talking (median 1.85 s); all ten commands arrived and no false one, one run each. A request and its answer share 1,024 tokens: the instructions take 870, 4.5 s of sound 130, and the longest answer of the tests 21. The NPU decodes at 13 to 14 tokens per second; the answer is a line of plain words whose call is three to seven tokens</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, with the run; at most two threads busy</td></tr>
<tr><td style="border: 1px solid rgba(128, 128, 128, 0.4)">The test's recorded voice (one sound file per sentence, <code>voice_recordings/</code>) and the Gemma client</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">puts a test sentence's recording into a quiet clip, sends text or speech to Gemma</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">Python, the main process (<code>so101_smolvla_sam3.voice</code>, <code>.venv</code>)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, with the run</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Choosing the cube</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">a program, <code>cube_commands.py</code></td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">picks the cube the command names; refuses a command that names no single cube</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">Python, the main process</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, with the run</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Outlines</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">SAM 3 (<code>sam3-tracker-rocm</code>, 504 px, compiled with MIGraphX; mask decoder and memory encoder in PyTorch)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">finds every cube in both camera pictures</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">iGPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">ONNX Runtime MIGraphX EP and torch (ROCm), the SAM 3 worker (<code>.venv-sam3</code>)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9; a quarter of one processor</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Picture editing</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">a program, <code>picture_editor.py</code></td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">hides the cubes that were not named, in both camera pictures</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">NumPy, the main process</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, with the run</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Motion</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">SmolVLA, <code>Harrysunshine/so101-smolvla-sim-real-10task</code></td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">moves the arm: 50 joint targets per plan from the edited pictures</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">iGPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">torch (ROCm) through LeRobot, the main process (<code>.venv</code>)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, torch capped to 4 threads: 0.6 of a processor instead of 12 spinning</td></tr>
<tr><td rowspan="2" valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Digital twin</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">SAPIEN with PhysX</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">simulates the arm, the cubes and the bin; renders both cameras; judges a placed cube</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU (SAPIEN's GPU path needs CUDA)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">the SAPIEN worker (<code>.venv-sapien</code>), framed pipe protocol</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9, capped to 4 threads: 0.3 of a processor instead of 3.6</td></tr>
<tr><td style="border: 1px solid rgba(128, 128, 128, 0.4)">MuJoCo (the default one-cube twin)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">simulates the arm and the table scene</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU (rendering through EGL: <code>MUJOCO_GL=egl</code> in <code>sim.py</code> and the scripts)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">MuJoCo, the main process</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9 when it is the twin of a run</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Videos</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">x264, preset ultrafast</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">writes the video clips of a layout and of the whole run</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)"><code>ffmpeg</code>, a child of the main process, at the end of a layout</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">0 to 9; about four processors for a few seconds, while the twin is idle</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Utilization table</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">the sampler and a Qt Quick scene</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">shows utilization and power of CPU, iGPU and NPU, twice a second</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU (drawn by the iGPU, 0.02 % of it)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">PySide6, its own process (<code>utilization_window.py</code>)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">10 to 31, outside the run, with the desktop</td></tr>
</tbody>
</table>

Why five cores are enough: the run's useful work is 1.7 processors' worth,
plus four for a few seconds of video encoding per layout. The rest of what
the default configuration consumes is worker threads spinning: torch opens 32
OpenMP threads in the main process and PhysX 16 in the SAPIEN worker, and the
spinning threads of each process fight over the processors. Pinned to five
cores without the cap, the layout took 202 s instead of 142 s; with the cap,
130 s. The other eleven cores, the whole second L3 complex among them, stay
free for the desktop, your own Gemma server and anything else. One layout
cannot claim the 12 s gain, which is within the spread between layouts; the
drop in processor load is certain. To apply it: `taskset -c 0-9` and
`OMP_NUM_THREADS=4` in `scripts/run_sapien_rollout.sh`, then a ten-layout run.

## Configuration

Which model does what, and on which processor, is set in one file:
`configs/models.toml`. It is TOML (the format of `pyproject.toml`), with the
reason for each value as a comment beside it. Nothing else decides it: there
is no command-line switch and no environment variable for it in the demo, the
runner or the notebooks.

```toml
[command]                # Gemma 4 E4B: the sentence, spoken or typed, to fields
backend = "npu"          # "npu" or "igpu": which of the two sections below is used

[command.npu]            # FastFlowLM (flm serve) on the NPU
model = "gemma4e-flash:e4b"

[command.igpu]           # llama-server (llama.cpp) on the integrated graphics
repo = "ggml-org/gemma-4-E4B-it-GGUF"
model = "gemma-4-E4B-it-Q4_0.gguf"

[outlines]               # SAM 3: the cubes in both camera pictures
device = "igpu"
checkout = "~/GitHub/sam3-tracker-rocm-v0.4.0-rc1"

[motion]                 # SmolVLA: the arm
device = "igpu"
checkpoint = "Harrysunshine/so101-smolvla-sim-real-10task"
```

| Section of `configs/models.toml` | What it sets |
|---|---|
| `[command]` `backend` | where Gemma 4 E4B runs: `npu` (as in git) or `igpu` |
| `[command.npu]` | FastFlowLM: the model tag, the program, the lowest version that works, the power mode, how long a start may take |
| `[command.igpu]` | `llama-server`: the Hugging Face repository and the two model files, the context length, the request slots, how long a start may take |
| `[command.igpu.build]` | the llama.cpp build of `scripts/setup_voice.sh`: repository, commit, the release of the system ROCm it is built against, the graphics target |
| `[outlines]` | SAM 3: the checkout of `sam3-tracker-rocm`, its commit, the model directory, the compiled model files; `device` |
| `[motion]` | SmolVLA: the checkpoint; `device` |

Gemma is the one model with a choice of processor. To move it to the
integrated graphics: set `backend = "igpu"`, then run
`./scripts/setup_voice.sh` once (it builds `llama-server` and downloads the two
model files if they are not there). The two sections use the same names for
the same things (`model`, `context`, `ready_timeout_s`). Measured side by side
over the same 37 sentences, the spoken ones in the recorded voice
([the ledger](TESTING_LEDGER.md#t-2026-12-14-recorded-voice)):
the NPU answers a typed sentence in 1.49 s (median) and a spoken one in
2.16 s, with the command known after 0.79 s and 1.38 s; the integrated
graphics answers in 0.39 s and 0.49 s, with the command known after 0.20 s
and 0.31 s. Through the listening session, in a quiet room, a command's call
came 1.38 s after its last word on the NPU and 0.36 s on the integrated
graphics (median of ten commands). On the integrated graphics Gemma shares
the processor with SAM 3 and SmolVLA. (The first measurement, of 2026-11-23, with a longer answer:
3.13 s and 3.76 s on the NPU, 0.93 s and 1.07 s on the integrated graphics,
[the ledger](TESTING_LEDGER.md#t-2026-11-23-gemma-npu).)

`device` of `[outlines]` and `[motion]` states where SAM 3 and SmolVLA run,
the integrated graphics. It is not a switch: neither runs on the NPU today,
and another value is refused when the file is read.

Who reads the file: `src/so101_smolvla_sam3/models.py` (`load_models`, the only
reader in Python: the voice settings, the checkpoint loader, the tests and
through them the demo, the batch runner and the notebooks),
`scripts/setup_voice.sh` and `scripts/sam3_reference_settings.sh` (one
`setting` function each). `./scripts/setup_voice.sh --check` says whether
everything the chosen backend needs is on the machine; `--backend igpu|npu`
sets up or checks the other one without changing the file.

The other settings of the workshop:

| File | What it holds | Read by |
|---|---|---|
| `configs/voice.toml` | the voice path around the model: the Gemma server's address and ports (`[server]`), one request's temperature, answer length, time limit and the longest sound it carries (`[request]`), the microphone session (`[listening]`), the test's recorded voice (`[synthetic_voice]`) | `src/so101_smolvla_sam3/voice/settings.py` (`load_settings`) |
| `configs/sim.toml` | the MuJoCo twin: the two cameras, the task sentence, cube places | `vla_test.py`, `record.py`, `export_episodes.py` |
| `configs/contract.yaml` | a record, not a setting: what `scripts/write_contract.py` measured of the SmolVLA base checkpoint | written by that script |
| `configs/sapien_stack_recording_rig.json`, `configs/sapien_stack_initial_states.json` | measured data of the stacking scene: the recording rig's cameras and joint zero points, the start states of the recordings. The rig file names the picture of the real table the stacking twin shows behind the arm, `assets/sapien_stack_recording_table.png` | `stack_recording_rig.py`, `stack_initial_states.py` |
| `src/so101_smolvla_sam3/sapien_config.py` | the SAPIEN twin: the pinned commit, where its checkout lies, the tasks, picture sizes | the SAPIEN worker and client, `scripts/setup_sapien_env.sh`, `notebooks/run_notebooks.sh` |

## Environment

Run these commands from this directory.

### Which ROCm release each part runs on

The workshop's Python environments are on ROCm (Radeon Open Compute, AMD's compute stack) 10.1.0, and stay on it as long as SAM 3 is pinned to it.

| Part | Runs in | ROCm release | Where that ROCm comes from |
|---|---|---|---|
| SmolVLA (the arm's motion) and the rest of the main process | `.venv` | 10.1.0 | Python packages: the install commands below |
| SAM 3 (the outlines) | `.venv-sam3` | 10.1.0, with MIGraphX 2.18.0 | Python packages: `scripts/setup_sam3_env.sh` |
| Gemma 4 on the integrated graphics (the `igpu` voice backend, not the one set in git) | `llama-server`, built under `third_party/` | 10.2.0 | the ROCm installed on the system, found through `hipconfig` |

Gemma 4 on the NPU (FastFlowLM, the backend as it is in git) and the SAPIEN twin (`.venv-sapien`, on the CPU) do not use ROCm.

Why 10.1.0: the reference `sam3-tracker-rocm` v0.4.0-rc1 accepts exactly one combination, MIGraphX 2.18.0 for ROCm 10.1.0 with its plug-in for ONNX Runtime (`SUPPORTED_STACK` in its `tracker/ort_plugin_ep.py`), and refuses to finish a model build with any other. Its development branch named the same combination on 2026-12-09. So that both Python environments are on one release, `.venv` is on ROCm 10.1.0 as well. Both move together when the reference has a release for a newer ROCm. On 2026-12-09 `.venv` was tried on ROCm 10.2.0 and put back the same day (`DEVELOPMENT_LEDGER.md`, that date); SAM 3 on ROCm 10.2.0 was not tried.

In `.venv-sam3` the order of imports decides whether a process survives
them. With `migraphx` imported before `torch`, the import of Python's
`sqlite3` module ends the process with a segmentation fault (measured on
2026-12-16: `import migraphx, torch, sqlite3` ends with status 139,
`import torch, migraphx, sqlite3` does not;
[the ledger](TESTING_LEDGER.md#t-2026-12-16-sam3-environment-check)). The
cause is two copies of SQLite in the environment's wheels: `libmigraphx.so`
of the wheel `migraphx-libs` has one compiled in and exports its 270
`sqlite3_` functions under their plain names, and ROCm's own copy,
`librocm_sysdeps_sqlite3.so` (SQLite 3.51.3), calls its own functions
through the dynamic linker. When `libmigraphx.so` was loaded first, those
calls land in its copy: Python's `sqlite3` starts ROCm's copy, whose
`sqlite3_initialize` calls `sqlite3_mutex_enter` of the other copy, which
was never started, and the process jumps to address 0. When `torch` is
imported first, it loads ROCm's libraries first and every caller uses
ROCm's copy. `transformers` imports `sqlite3` through `huggingface_hub`
and `filelock` 3.32.4, the version the reference's constraints name. The
SAM 3 worker imports `torch` first
(`src/so101_smolvla_sam3/sam3_worker.py`) and does not meet the fault; it
runs in every test with the real SAM 3. `make setup-sam3` finds the
environment present when its packages load, imported in the worker's order,
`torch` first (step 3 of `scripts/setup_sam3_ref.sh`; until 2026-12-16 it
imported `migraphx` first and discarded the error output, so it never found
the environment present).

The `igpu` voice backend is on another release because it is not a Python package: `scripts/setup_voice.sh` builds llama.cpp's server against the ROCm installed on the system, which on this machine is 10.2.0, and the server is a process of its own. The Python environments do not read a system ROCm. No command here changes the system's ROCm. This machine's integrated GPU is gfx1151. TorchCodec, LeRobot's video decoder, needs the system `ffmpeg` package.

### The main environment, `.venv`, and the voice path

The pins come from the [ROCm 10.1.0 pip install](https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html) and the [PyTorch for ROCm 10.1.0](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.1.0) page for gfx1151. The constraint file keeps those wheels when LeRobot is installed.

`make setup` runs these steps, each a make target of its own that skips what is done:

| Target | What it does |
|---|---|
| `make setup-env` | `scripts/setup_env.sh`: `.venv` with the ROCm 10.1.0 packages and Torch for gfx1151 (from AMD's index; `--prerelease=allow`, because the torchvision pin 0.29.0a0 and its device package are pre-releases), LeRobot held to `constraints.txt` (without the pins uv takes the PyPI Torch with NVIDIA's CUDA stack), Qt 6 for the utilization table, the packages of `pyproject.toml` (MuJoCo, PyYAML, the voice and notebook packages, pytest with pytest-timeout), and a check that Torch sees the graphics. |
| `make setup-voice` | `scripts/setup_voice.sh`, for the backend of `configs/models.toml`. `npu` (the default): FastFlowLM 1.0.10 or later, which `make install-flm` installs, and its Gemma 4 model in `~/.config/flm/models` (8.5 GB; `FLM_MODEL_PATH` moves the base folder `~/.config/flm`). `igpu`: llama.cpp built with HIP under `third_party/` against the system ROCm 10.2.0 for this machine's graphics, and the two Gemma files in the Hugging Face cache. No model is stored in the workshop. `--check` only says what is missing; `--backend igpu\|npu` sets up the other one. |
| `make setup-sapien` | `scripts/setup_sapien_env.sh`: the SAPIEN twin's source in `third_party/` and `.venv-sapien`. |
| `make setup-motion` | `scripts/setup_motion.sh`: the SmolVLA checkpoint of `configs/models.toml` (`[motion]`, 1 GB) and the language model its config names (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`) in the Hugging Face cache. |
| `make setup-sam3` | `scripts/setup_sam3_ref.sh`: the SAM 3 reference at the commit of `configs/models.toml`, its weights (`facebook/sam3` is gated: accept Meta's SAM License at huggingface.co/facebook/sam3 and sign in with `hf auth login`), `.venv-sam3` (`scripts/setup_sam3_env.sh`), and the model compiled once for this machine's graphics at 504 pixels, which needs the performance power profile (it sets it with `powerprofilesctl`). |
| `make setup-kernel` | The notebooks' kernel, "SO-101 SmolVLA notebooks": a file under `~/.local/share/jupyter/kernels` that names this `.venv` and `src/`. It stays through restarts of the machine and a rebuilt `.venv`. |

`make setup` keeps its status in `.setup/status.json` (which step it is at) and its log in `.setup/setup.log`; the notebooks read the status, and only one setup runs at a time.

The live demo notebook, `notebooks/pick_place_demo.ipynb`, runs in this same
environment; `notebooks/run_notebooks.sh` runs `make setup` and starts
JupyterLab there.

`constraints.txt` is in git with the pins of Torch, torchvision, torchaudio, numpy and triton; `make setup-env` reads them.

What the three-cube use case and the live demo need beside this:

- **The test's voice** needs nothing installed: its recordings are in the
  workshop, `voice_recordings/` (until 2026-12-14 it was the espeak-ng
  synthesiser, a system package). A sentence that has no recording cannot be
  spoken: the program stops and names
  `python -m so101_smolvla_sam3.voice.make_voice`, which makes the recording
  from a running speech server for LFM2.5-Audio-1.5B (llama.cpp's
  `llama-liquid-audio-server`; the first lines of
  `src/so101_smolvla_sam3/voice/make_voice.py` say how). No script here sets
  that server up.
- **The SAPIEN twin**: `make setup-sapien` (section
  [SAPIEN policy backend](#sapien-policy-backend)). The simulator's source is
  checked out in the workshop, under `third_party/` (not in git), where a
  restart of the machine leaves it.
- **SAM 3**: `make setup-sam3` checks out the reference `sam3-tracker-rocm`
  v0.4.0-rc1 where the `[outlines]` section of `configs/models.toml` says
  (`~/GitHub/sam3-tracker-rocm-v0.4.0-rc1`) at the commit named there, links
  the weights, builds its Python environment, `.venv-sam3`, without Docker, on
  ROCm 10.1.0 with MIGraphX 2.18.0
  ([why](#which-rocm-release-each-part-runs-on)), and compiles the model once
  for this machine's graphics, at 504 pixels; the build's commands, what failed
  first and the fix are in `TESTING_LEDGER.md`,
  ["The fast SAM 3 model built"](TESTING_LEDGER.md#t-2026-11-22-fast-sam3-built).
  `scripts/run_sam3_reference.sh` is how every command of the reference is
  run.

## Tests

```bash
make test   # which runs, on $DISPLAY (:0 if unset; a virtual display from xvfb-run if there is no desktop):
env DISPLAY=:0 PYTHONPATH=src .venv/bin/python -m pytest tests -v --tb=short -rA -s
```

The whole suite takes about 23 minutes (1377 s for its 627 tests on
2026-12-17, on the second machine named below; 963 s for the 512 tests of
2026-12-14) and uses the real Gemma 4, SAM 3, SmolVLA and the SAPIEN twin where a test is
about them; such a test is skipped, with the reason, when its setup is not on
the machine. It opens the microphone and, for a few of its tests, the small
utilization window on the screen: leave that window alone while the suite
runs, a click on its "×" fails the test that opened it. The desktop may be in
use: the test of the table's graphics row starts a load of its own and asks
that the graphics are at least 50 % busy inside it, at least 30 points more
than before it, and draw more power. (Until 2026-12-14 it asked for less than
10 % before the load and failed whenever an editor or a browser was drawing.)

The last full run, on 2026-12-14
([the ledger](TESTING_LEDGER.md#t-2026-12-14-recorded-voice)): 512 tests,
511 passed, 1 expected failure, none failed and none skipped. The expected
failure is a known defect that its test keeps on record: the bin tasks of
the SAPIEN twin place the cube where the resting hand is on 12 of 200 seeds
with the 40 mm cube and on 3 of 200 with the 20 mm cube
(`tests/test_sapien_env_integration.py`).

On a second machine with the same processor, where the workshop was set up
on 2026-12-15 with `make setup`
([the ledger](TESTING_LEDGER.md#t-2026-12-15-setup-and-suite-on-a-second-machine)),
the full run of 2026-12-17
([the ledger](TESTING_LEDGER.md#t-2026-12-17-the-whole-suite-at-a307143)):
627 tests, 605 passed, 21 skipped, 1 expected failure (the same), none
failed, in 1377 s. The full run before it there, on 2026-12-16
([the ledger](TESTING_LEDGER.md#t-2026-12-16-suite-on-the-second-machine)),
before the tests with a browser in them were written: 546 tests, 524
passed, 21 skipped, the same expected failure, none failed, in 923 s.
Skipped in both: 11 tests of the `igpu` voice backend, whose
`llama-server` `make setup` does not build while `backend = "npu"`, and 10
tests of the utilization table, which need that machine's thresholds in
`tests/utilization_machines.py`. One test file was added after the run of
2026-12-17, `tests/test_demo_view_in_an_editors_kernel.py` (8 tests,
described below); the suite collects 635 tests in 55 test files with it and
was not run whole since. The new file ran with the fifteen other test files
that need no model
([the ledger](TESTING_LEDGER.md#t-2026-12-17-the-live-view-in-an-editors-kernel)):
333 tests, 333 passed, none failed, in 216 s.

The demo notebook is run in two situations, because on 2026-12-16 it failed
twice for a person at another computer while its one test passed
([the ledger](TESTING_LEDGER.md#t-2026-12-16-the-two-errors-put-back)).
`tests/test_demo_notebook.py` runs it once on the machine itself, on a
display, and once the way it failed: in the launcher's JupyterLab without a
display, with the picture and a typed command asked on
JupyterLab's port only. The first run runs all the cells and then its start
cell and live cell a second time, as "Run All" run twice in one kernel (the
second start has to end the first demo and say what stopped, and the demo is
running when the cells end), and nbconvert then shuts the kernel down; the
second run ends by killing the kernel with SIGKILL. In both, Gemma's server,
the SAM 3 worker and the simulator's worker have to end, each awaited on its
own, and no Gemma server may answer on its port
(`tests/test_process_lifetime.py` has the same with no model, and the tests of
the registry of leftovers). Since 2026-12-16 that second run also speaks a
command the way the live view's output sends a browser's microphone: the
recorded voice says "put the green cube in the bin" in frames of 20 ms on a
WebSocket to JupyterLab's port, the real Gemma has to hear it, and the green
cube has to end in the bin, read from the browser's sound
([the ledger](TESTING_LEDGER.md#t-2026-12-16-the-browsers-microphone)). No
browser is in that run. A third test of the file has one
([the ledger](TESTING_LEDGER.md#t-2026-12-16-a-browser-in-front-of-the-real-gemma)):
the notebook runs the same way, then Chromium and Firefox, one after the
other, draw the live cell's output in JupyterLab's page, with nothing
pressed, and a recorded sentence is played into a sound device of 48 kHz
that the browser captures; the real Gemma has to hear what the browser sends.
The sentence is "pick up the <colour> cube", once for the red, the green and
the blue cube, each on the layout of the start, and the cube it names has to
end in the bin: six cases, three cubes in two browsers. Until 2026-12-16 it
spoke one sentence, for the green cube; that day a person said "pick up the
green cube" three times and the arm picked the blue cube, then none, then
the green one. It is skipped without PipeWire's programs, and each browser's
case without that browser. Without a model,
`tests/test_meters_without_display.py` runs the start cell's own lines without
a display, and `tests/test_demo_page_relay.py` asks the real JupyterLab for a
page's picture and actions the way a browser on another computer does. With
either error put back, these two files fail, and so does the second run of
the notebook.

Since 2026-12-16 three test files have a browser in them
([the ledger](TESTING_LEDGER.md#t-2026-12-16-the-browsers-microphone)).
`tests/test_demo_view_in_firefox.py` draws the live view's output in the page
of the launcher's JupyterLab, in Firefox without a window (driven through
geckodriver; skipped where either is not installed), and uses it as a person
does: the picture has to load from JupyterLab's port, a typed command and "new
layout" have to reach the demo, and the output, with nothing
pressed, has to send Firefox's stand-in microphone, a tone of 1000 Hz,
which has to arrive as that tone in the listener's frames. Its first runs
found two defects that no other test had seen: the microphone's script named
`URL`, which in the script of an attribute is the document's address, and
Firefox never drew the picture's last frame.
`tests/test_demo_view_in_chromium.py` draws the same output in Chromium
without a window (driven through its DevTools protocol; skipped where no
Chromium is found: none is installed by `make setup`, and on the machine of
the ledger it is the Chrome that the Node package puppeteer keeps in its
cache). It reads the picture's pixels from the page: after each frame the
demo shows, and after the view is closed (as `DemoStack.close` does), the picture on the page has to be that frame.
Chromium, too, never drew the last frame, and drew every other one frame
late. The output has to send Chromium's stand-in microphone as well, with
nothing pressed. Both browsers keep their own autoplay policy, and the page
has to have had no key and no click when the sound arrives. In both
browsers the output is drawn a second time while the first one's start is
under way, once in each of the two steps the start waits for before its
connection (the browser's microphone, the audio worklet), and once while
the first one sends: the earlier output then has to hold no microphone, the
page has to have opened one connection, the later output's, and the demo
has to have been told of no failure. In Firefox four more cases: a browser
that holds the audio context back has to say so under the picture and to
start the sound at the next click or key; a browser that may not use its
microphone has to say why under the picture and in the picture's
transcript; when the browser ends the microphone, the sending has to end
and the line has to say what turns it on again; and an output whose demo is
gone has to ask for no microphone.
`tests/test_browser_microphone_device.py` plays the recorded voice into a
sound device (a PipeWire loopback that `tests/sound_device.py` makes;
skipped without PipeWire's programs) that each of the two browsers captures
at 48 kHz, with nothing pressed and the demo's own listener reading:
the green cube has to end in the bin. Without a browser,
`tests/test_browser_sound.py` and `tests/test_demo_page_relay.py` send the
recorded voice the way the output's script does, to a listener with the real voice
detector and a stand-in for Gemma, up to the cube in the bin. Not in any
automated test: the browser's own question whether the page may use the
microphone, a person's voice at a real microphone, JupyterLab's drawing of a
cell's output (the tests put the output's HTML into JupyterLab's page), a
browser other than Firefox and Chromium, and a browser on another computer
than the kernel's.

Since 2026-12-17 `tests/test_demo_view_in_an_editors_kernel.py` has the live
view in a kernel that VS Code or Cursor started
([the ledger](TESTING_LEDGER.md#t-2026-12-17-the-live-view-in-an-editors-kernel)).
It starts a kernel of its own with `VSCODE_CWD` in its environment, runs the
live cell on a stand-in session, and reads the messages the
kernel sends to a notebook page: the cell has to show widgets and no output
that names the kernel's server; the image widget has to hold the demo's
picture, and after `DemoStack.close` the one that says "stopped"; a text entered in the
box, as the page sends it, has to be taken as a command and the box emptied;
"new layout" has to act; and `DemoStack.close`, which the next start calls on
the demo before it, has to print a line for every part, show nothing to press,
and find nothing running when it is called again.
Five more cases set an environment in the test's own process, show the live
view there, and read which of the two ways each is shown:
widgets with `VSCODE_CWD` and with `VSCODE_PID`, the HTML output with
`VSCODE_IPC_HOOK_CLI` and neither of the two (a shell in the editor's
terminal), with none of the three, and with `VSCODE_CWD` in a kernel of the notebooks' server.
`tests/conftest.py` takes the two variables out of the environment of every
other test, so that the suite gives the same result from the editor's own
shell and from a terminal. Not in it: VS Code or Cursor itself.

The waits of these test files have four limits, named in `tests/limits.py`
and measured on 2026-12-16
([the ledger](TESTING_LEDGER.md#t-2026-12-16-the-test-run-that-did-not-end)):
10 s for an event of the machine's own programs (longest measured: 0.44 s),
20 s for one command to a browser (1.28 s), 20 s for a spoken sentence acted
on (2.89 s), 60 s for JupyterLab or a kernel started or ended (21.4 s). A
limit is of the whole wait, also where the wait is a loop of reads: on
2026-12-16 a test read a browser's sound until its end with a limit on each
read and none on the loop, and did not end. `tests/test_limits.py` puts a
sender that never stops, a program that never says the awaited line and a
page that keeps the browser busy in front of these waits; each has to end at
its limit. Beside its own waits every test of the suite has one limit,
1200 s for the test with its fixtures (pytest-timeout, `timeout` in
`pyproject.toml`; the whole suite ran with it on 2026-12-17 and no test
reached it): a test over
it fails at the line where it stands, and the run goes on to the next test.
Without the plugin pytest refuses to run; `make setup` installs it.

The three failures the suite had from 2026-11-27 to 2026-12-09 are gone:

- the spoken cube test, on the NPU and on the integrated graphics: with the
  recorded voice no spoken sentence moves a cube it does not name (the
  question "is the red cube in the box" picked the red cube before);
- the typed table of the voice notebook (removed on 2026-12-17) was 30 of 30 on the NPU, and `tests/test_gemma_voice_table_integration.py` now sends its typed sentences to the real Gemma on both backends (30 of 30 on the NPU and on the integrated graphics, 2026-12-17): "pick up the
  yellow cylinder" keeps its colour since Gemma's instructions say never to
  leave out a size or a colour.

A fault of this machine to know about: after the machine was suspended,
HIP's event timer reports zero until the next restart, on ROCm 10.1.0 as on
10.2.0 (an open report at AMD,
[ROCm/MIOpen issue 3964](https://github.com/ROCm/MIOpen/issues/3964)).
MIOpen, the convolution library PyTorch uses on AMD graphics, then cannot
time a convolution it meets for the first time and fails with "Invalid
elapsed time". A convolution MIOpen has stored a result for is not
affected: SmolVLA's is stored for ROCm 10.1.0 since November. On 2026-12-09
this failed the demo notebook's test while `.venv` was on ROCm 10.2.0 for a
trial ([the ledger](TESTING_LEDGER.md#t-2026-12-09-rocm-10-2)); the full run
above has that test passing. SAM 3's process sets MIOpen's fast mode, which
does not time (`scripts/run_sam3_reference.sh`).

## Utilization and power table

A small always-on-top table named "Utilization and power", three rows and two
columns, read twice a second from the kernel's own files on the machine it
runs on. Beside its name it shows the processor's name as the kernel reports
it (on this machine "AMD RYZEN AI MAX+ PRO 395"): the three rows are parts of
that one chip, the APU (accelerated processing unit). Its card is opaque, a
dark green close to black, so the table reads the same whatever lies behind
it; only the window around the card's rounded corners is see-through.

| Row | Utilization | Power |
|---|---|---|
| CPU | `/proc/stat`, the difference of two readings; busy is all time minus idle minus iowait (psutil's definition; `top` counts iowait as busy) | the firmware's `average_all_core_power`: the cores only, not the caches, memory controller or fabric |
| iGPU | the graphics driver's `gpu_busy_percent`: the share of the interval in which the graphics engine was not idle (graphics and compute; the video engine is not in it) | the firmware's `average_gfx_power` |
| NPU | the mean of the firmware's eight per-column busy values, one bar and one number like the other two rows | the firmware's `average_ipu_power` ("IPU" is the firmware's name for the NPU) |

The firmware values come from the platform firmware's metrics table, which the
`amdgpu` driver hands out as `/sys/class/drm/card<N>/device/gpu_metrics`
(format 3.0, `struct gpu_metrics_v3_0`). Three things to know when reading it:

- The three power rows do not add up to the whole chip: about 20 to 30 W go
  to the rest of the chip (memory controller, fabric, display, caches).
- Every value is filtered by the firmware over about one second, so the table
  lags a load by that much. "100 % busy" means the engine was never idle in
  the interval, not that it was saturated.
- The table cannot tell which program loads the graphics. With SAM 3 and
  SmolVLA on the graphics together (and Gemma too, on the `igpu` backend),
  each one's share has to come from timing its stage.
- The NPU row reads 97 to 99 % busy and about 2.2 W whenever FastFlowLM holds
  the Gemma model (the `npu` backend), whether a request runs or not: the
  firmware's busy values follow the held NPU context, not the work. A request
  shows as the seconds the transcript prints, not in this table.

```bash
./scripts/run_utilization_meters.sh                       # the table on this screen
PYTHONPATH=src .venv/bin/python -m so101_smolvla_sam3.utilization --once --json   # one reading, no window
PYTHONPATH=src python3 -m so101_smolvla_sam3.utilization_meters close             # end a running table
```

From a notebook or another Python program (standard library only, so any
Python on the machine):

```python
from so101_smolvla_sam3.utilization_meters import open_meters, close_meters
open_meters()    # starts the window program if none runs; returns its facts
close_meters()   # ends it, from any process
```

When the robot stack runs on a remote machine, start the table there through
an SSH connection with X11 forwarding; it draws on your screen, which needs an
X server (a Linux desktop has one; on GNOME with Wayland it is XWayland):

```bash
ssh -o ForwardX11=yes -o ForwardX11Trusted=yes <machine> <checkout>/workshops/SO-101_SmolVLA_SAM3/scripts/run_utilization_meters.sh
```

Trusted X11 forwarding gives programs on the remote machine full access to
your display; that is a property of the SSH connection, not of the table.
The window is used with the mouse only: the × closes it, a drag moves it. It
has no entry in the task bar, and on a monitor with fractional scaling under
GNOME 46 it is enlarged by the desktop and looks softer. Measured on this
machine (`TESTING_LEDGER.md`, [the section on the meters](TESTING_LEDGER.md#t-2026-11-22-utilization-meters)):
the window's own graphics time is 0.02 % of the interval with the
graphics-processor renderer, which it uses on a local display; on a forwarded
display it uses Qt Quick's software renderer.

## SAPIEN policy backend

MuJoCo and SAPIEN are two separate digital twins:

- The MuJoCo twin uses this repository's MJCF robot, scene, collision model,
  physics, position controller, cameras, and placement check.
- The SAPIEN twin uses the pinned upstream KIT URDF, independently constructed
  scene and collisions, PhysX physics, damped proportional-derivative
  controller, cameras, and native success check.

They share the checkpoint-facing six-value state/action convention and nominal
camera calibration. They do not share geometry, simulator state, controllers,
physics, or task state. MuJoCo remains the default. The complete original
`SO101PickPlaceCube40-v1` SAPIEN environment is available as an alternative
policy-evaluation backend:

```bash
./scripts/setup_sapien_env.sh
make random BACKEND=sapien COUNT=10 STEPS=300
make random BACKEND=mujoco COUNT=10 STEPS=300
```

Random regressions are written to timestamped `random-sapien-*` and
`random-MuJoCo-*` directories.

On this AMD machine the two engines run in separate processes:

- SmolVLA inference runs on the integrated GPU through ROCm.
- SAPIEN/PhysX physics, control, and rendering run on the CPU. SAPIEN GPU
  acceleration requires NVIDIA CUDA and is not used here.

The setup script checks out `Xbotics-SO101-Sim` at commit
`239b38e076387b11d5c0b0da29487edcbde5f905` in `third_party/Xbotics-SO101-Sim`
(in this folder, not in git) and creates `.venv-sapien`; the place and the
commit are named once, in `src/so101_smolvla_sam3/sapien_config.py`. A setup made
before 2026-11-30 has the checkout under `/tmp`, which a restart of the
machine empties: run the script once more, and it is set up in the new place.
The SAPIEN worker owns the complete simulation and
returns the state and both 640×480 camera observations to the ROCm policy
process through a versioned binary protocol.

For explicit output and seeds:

```bash
./scripts/run_sapien_rollout.sh \
  --count 1 \
  --steps 300 \
  --environment-seed-base 0 \
  --policy-seed-base 0 \
  --output vla_testing/sapien-seed0
```

Each completed episode contains `result.json`, `trajectory.npz`,
`policy-observations.npz`, top/wrist videos, a combined `rollout.mp4`, and a
`COMPLETE.json` marker written last. The batch directory also contains a report
and accumulated videos.

## Licences

This workshop's own code and documents are BSD 3-Clause, as the repository's
`LICENSE` and this folder's `pyproject.toml` say. Everything below is other
people's material. Each licence was read on 2026-11-29 from the place named
in its row; the licence of the test voice's recordings on 2026-12-14. This is
a record for readers, not legal advice.

**In this repository**

Five groups of files in this folder are other people's work or are made from
it, and keep their own licence: the SO-101 robot model (Apache-2.0), the
printed camera holders (Apache-2.0), two mesh files from the simulator
`Xbotics-SO101-Sim` (MIT), three files made from real-robot recordings
of a ModelScope data set (Apache-2.0), and the test voice's recordings, made
with Liquid AI's speech model (LFM Open License v1.0, which limits
commercial use: see the end of this section). Which files, where each comes from,
what was changed here and the notices their licences ask for are in one
place: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

**Downloaded or installed during setup; none of it is in this repository**

| What | Licence | Read from |
|---|---|---|
| The SmolVLA checkpoint [`Harrysunshine/so101-smolvla-sim-real-10task`](https://huggingface.co/Harrysunshine/so101-smolvla-sim-real-10task) | Apache-2.0 | its model card, revision `7d9501d` |
| Its base model [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base), and that model's language model [`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | Apache-2.0 | their model cards |
| The simulated training set [`Harrysunshine/so101-sim-pickplace-v2`](https://huggingface.co/datasets/Harrysunshine/so101-sim-pickplace-v2) (`scripts/training_frame.py` reads one frame of it) | Apache-2.0 | its card |
| The real-robot recordings the checkpoint was also trained on, as this workshop reads them: [`zhuzhuangtian/so101-pick-place-tasks`](https://modelscope.cn/datasets/zhuzhuangtian/so101-pick-place-tasks) on ModelScope. Not downloaded by any script here; three files made from them are in this repository (`THIRD_PARTY_NOTICES.md`, section 4) | Apache-2.0 | its licence field and card |
| LeRobot 0.7.0, MuJoCo, Hugging Face Hub, OpenCV | Apache-2.0 | each package's metadata in `.venv` |
| PyTorch (the ROCm build) | Apache-2.0, BSD and MIT parts, as the package declares | package metadata |
| The simulator [`Xbotics-SO101-Sim`](https://github.com/Xbotics-Embodied-AI-club/Xbotics-SO101-Sim), at the commit `scripts/setup_sapien_env.sh` checks out (named in `src/so101_smolvla_sam3/sapien_config.py`). Two of its mesh files are in this repository: `THIRD_PARTY_NOTICES.md`, section 3 | MIT, with a NOTICE for the parts taken from `squint` (MIT) | its `LICENSE` and `NOTICE` |
| SAPIEN 3.0.3 | MIT | package metadata in `.venv-sapien` |
| ManiSkill 3.0.1 | its code: Apache-2.0, with a third-party notice for PyTorch3D (BSD). Its assets: CC BY-NC 4.0, by the package's own description ("The assets are licensed under CC BY-NC 4.0"). The SAPIEN scenes use one of them at run time, the table model: see below the table | the files `LICENSE` and `LICENSE-3RD-PARTY` and the description in the installed package |
| [`sam3-tracker-rocm`](https://github.com/harrysungit/sam3-tracker-rocm) v0.4.0-rc1, the code | Apache-2.0 | its `LICENSE` |
| The SAM 3 model files | the SAM License, Meta's own terms (last updated 2025-11-19); its conditions were not analysed here | `model/sam3/LICENSE` in that checkout |
| The Gemma 4 E4B files [`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) (the `igpu` backend) | Apache-2.0 | its model card |
| FastFlowLM and its Gemma 4 build (the `npu` backend) | an AMD project (`github.com/ROCm/FastFlowLM`), so not counted as other people's material here. Its licence file was not read here | – |
| llama.cpp, at the commit of `configs/models.toml` | MIT | `third_party/llama.cpp/LICENSE` |
| Silero VAD 6.2.3, ONNX Runtime, sounddevice | MIT | package metadata |
| PySide6-Essentials (the utilization table) | LGPL-3.0-only, or GPL-2.0-only, or GPL-3.0-only | package metadata |

Two things follow for this repository. The files named in
`THIRD_PARTY_NOTICES.md` stay under their own licences: the BSD 3-Clause of
the workshop does not replace them. And the checkpoint's model card names its 2,200 real
recordings only as "SO-101 teleoperation data on ModelScope, nine tasks";
that they are `zhuzhuangtian/so101-pick-place-tasks` is this workshop's
reading of the tasks and counts (`DEVELOPMENT_LEDGER.md`, "The ten
sentences"), and the merged set the checkpoint was trained on,
`xbotics/so101-sim-real-10task`, is not public.

Two things restrict use more than the others, and both are in use: one row
of the table above and one group of files in this repository.

- **ManiSkill's assets, CC BY-NC 4.0 (no commercial use).** The SAPIEN
  scenes build their table with ManiSkill's `TableSceneBuilder`, which loads
  the model `table.glb` from the installed package: directly in
  `src/so101_smolvla_sam3/sapien_stack_env.py` for the stacking scenes, and through
  the simulator's `so101_sim/tasks/place.py` for the bin scenes, the
  three-cube scene of the use case among them. No file of ManiSkill is in
  this repository. The two recordings in `media/three-cubes-sam3-fast/` are
  recordings of such a scene. The model file carries no licence note of its
  own; whether "the assets" of ManiSkill's statement includes it, and what
  that means for this use, was not settled here.
- **The test voice's recordings, LFM Open License v1.0 (commercial use
  limited).** The sound files in `voice_recordings/` (88 in the speaker's
  voice, 6 in a second voice) are in this repository. They were made with
  LFM2.5-Audio-1.5B, a text-to-speech model of Liquid AI, and are kept under
  that model's licence, whose text lies beside them, as in the project they
  were taken over from. The licence grants
  commercial use only to a legal entity whose annual revenue is below 10
  million US dollars (its sections 1 and 5). Whether a sound the model made
  is "the Work or a Derivative Work" in the licence's sense, and what that
  means for this use, was not settled here. The recordings are used by the
  tests, by the batch runner's `--spoken` and by the
  listening measurement (`vla_testing/diagnostics/spoken_track_delays.py`).
  The readiness check that the demo notebook runs before it starts asks for
  them too, so the demo does not start without them, although it plays none:
  it listens to the microphone. Until 2026-12-14 the test voice was
  espeak-ng (GPL version 3 or later), a system package called at every run;
  nothing of it is used any more.

## References

The sources this workshop builds on and the published work its design
follows. Each entry was checked on 2026-12-01: every paper and page was
opened to confirm its title, authors and address, and every repository was
looked up by its address. What each paper measured, with the numbers read
from its text, is in `RESEARCH.md`; the licences are in
[Licences](#licences).

### Models

- **SmolVLA**, the policy that moves the arm. M. Shukor, D. Aubakirova,
  F. Capuano et al., "SmolVLA: A Vision-Language-Action Model for Affordable
  and Efficient Robotics", 2025.
  [arXiv:2506.01844](https://arxiv.org/abs/2506.01844). The checkpoint used
  here is
  [`Harrysunshine/so101-smolvla-sim-real-10task`](https://huggingface.co/Harrysunshine/so101-smolvla-sim-real-10task),
  fine-tuned from
  [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base).
- **SAM 3**, which outlines the cubes. N. Carion, L. Gustafson, Y.-T. Hu et
  al., "SAM 3: Segment Anything with Concepts", 2025.
  [arXiv:2511.16719](https://arxiv.org/abs/2511.16719). Code:
  [facebookresearch/sam3](https://github.com/facebookresearch/sam3). The build
  for AMD processors that this workshop runs:
  [harrysungit/sam3-tracker-rocm](https://github.com/harrysungit/sam3-tracker-rocm).
- **Gemma 4 E4B**, which turns a spoken or typed sentence into a command.
  Google DeepMind, "Gemma prompt formatting and control tokens" (covers
  function calling and audio input):
  [gemma.ai/get-started/prompt-formatting](https://gemma.ai/get-started/prompt-formatting/).
  Its model card, with the family's description and benchmark results:
  [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it).
  Model files for the integrated graphics:
  [`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF).
- **Silero VAD**, the voice activity detection in front of Gemma:
  [snakers4/silero-vad](https://github.com/snakers4/silero-vad). Its
  developers' comparison with other detectors:
  [Quality Metrics](https://github.com/snakers4/silero-vad/wiki/Quality-Metrics).

### Robot and simulators

- **SO-101 arm**: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100),
  the arm's open hardware repository; the printed camera holders in
  `assets/so_arm_mounts/` come from it. The robot model of the
  MuJoCo twin comes from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
  model `robotstudio_so101`.
- **SAPIEN twin**:
  [Xbotics-SO101-Sim](https://github.com/Xbotics-Embodied-AI-club/Xbotics-SO101-Sim),
  the simulator of the checkpoint's authors. It is built on ManiSkill 3:
  S. Tao, F. Xiang, A. Shukla et al., "ManiSkill3: GPU Parallelized Robotics
  Simulation and Rendering for Generalizable Embodied AI", 2024.
  [arXiv:2410.00425](https://arxiv.org/abs/2410.00425). Code:
  [mani-skill/ManiSkill](https://github.com/mani-skill/ManiSkill) and
  [haosulab/SAPIEN](https://github.com/haosulab/SAPIEN).
- **MuJoCo**, the default one-cube twin:
  [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco).
- **LeRobot**, the library the policy is loaded and run with:
  [huggingface/lerobot](https://github.com/huggingface/lerobot).

### Runtimes

- **FastFlowLM**, which runs Gemma on the NPU:
  [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM).
- **llama.cpp**, which runs Gemma on the integrated graphics
  (`llama-server`): [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
- **ONNX Runtime**, which runs Silero VAD and, with MIGraphX, SAM 3:
  [onnxruntime.ai](https://onnxruntime.ai/) and
  [ROCm/AMDMIGraphX](https://github.com/ROCm/AMDMIGraphX).
- **ROCm and PyTorch for ROCm**: the two install pages linked in
  [Environment](#environment).

### Published work the design follows

The design rests on one conclusion: something other than the policy decides
which object is meant, and the policy is shown only that object
(`RESEARCH.md`, [Main conclusion](RESEARCH.md#r-main-conclusion)).

- **A policy alone picks the named object unreliably.** D. Emukpere,
  R. Deffayet, J.-M. Renders et al., "Robust Skills, Brittle Grounding:
  Diagnosing Restricted Generalization in Vision-Language Action Policies via
  Multi-Object Picking", 2026.
  [arXiv:2602.24143](https://arxiv.org/abs/2602.24143).
  ([Finding 1](RESEARCH.md#r-finding-1))
- **Deciding outside the policy and handing it a mask works.** H. Yu, H. Lin,
  J. Zhang et al., "MaskWAM: Unifying Mask Prompting and Prediction for
  World-Action Models", 2026.
  [arXiv:2606.13515](https://arxiv.org/abs/2606.13515).
  ([Main conclusion](RESEARCH.md#r-main-conclusion))
- **The other objects can be removed from an unchanged policy's pictures at
  run time.** This is what the workshop does with SAM 3 and the picture
  editor. ([Finding 8](RESEARCH.md#r-finding-8))
  - S. Song, S. Kodagoda, M. Carmichael et al., "Overcoming Visual Clutter in
    Vision Language Action Models via Concept-Gated Visual Distillation"
    (CGVD), 2026. [arXiv:2603.10340](https://arxiv.org/abs/2603.10340).
  - A. J. Hancock, A. Z. Ren, A. Majumdar et al., "Run-time Observation
    Interventions Make Vision-Language-Action Models More Visually Robust"
    (called BYOVLA in `RESEARCH.md`), 2024.
    [arXiv:2410.01971](https://arxiv.org/abs/2410.01971).
  - R. Mirjalili, T. Jülg, F. Walter et al., "Augmented Reality for RObots
    (ARRO): Pointing Visuomotor Policies Towards Visual Robustness", 2025.
    [arXiv:2505.08627](https://arxiv.org/abs/2505.08627).
- **The same idea with a policy trained on the blanked-out pictures.** K. Vo,
  T. Hanyu, Y. Ikebe et al., "Clutter-Robust Vision-Language-Action Models
  through Object-Centric and Geometry Grounding" (called OBEYED-VLA in
  `RESEARCH.md`), 2025. [arXiv:2512.22519](https://arxiv.org/abs/2512.22519).
  ([Finding 6](RESEARCH.md#r-finding-6))
- **Measurements on a real SO-101.** T. Hickok, "SO-101 Bench: Accessible
  Spatial Manipulation", 2026.
  [arXiv:2610.36420](https://arxiv.org/abs/2610.36420).
  ([Finding 5](RESEARCH.md#r-finding-5),
  [SO-101 Bench](RESEARCH.md#r-so-101-bench))
- **How many of the 50 predicted actions to play before looking again.**
  K. Black, M. Y. Galliker, S. Levine et al., "Real-Time Execution of Action
  Chunking Flow Policies", 2025.
  [arXiv:2506.07339](https://arxiv.org/abs/2506.07339). LeRobot's page on it:
  [huggingface.co/docs/lerobot/rtc](https://huggingface.co/docs/lerobot/rtc).
  ([Finding 9](RESEARCH.md#r-finding-9))
