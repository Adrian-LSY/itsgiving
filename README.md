# It's giving...

<table>
  <tr>
    <td><img src="https://github.com/user-attachments/assets/aa5ed48f-70c2-4022-ac7f-87a4c3066a24" width="100%"></td>
    <td><img src="https://github.com/user-attachments/assets/c764c5eb-c17a-47f2-b4b0-49153c8cb3c0" width="100%"></td>
  </tr>
</table>

Pull a face at your webcam. It works out *which* face, and drops the matching
meme above your eyebrows, so your face stays visible as it follows you around
the frame. You can extend and add more memes to your heart's desire.

Point Zoom at its virtual camera and the whole call sees it.

```bash
python its_giving.py              # preview + virtual camera
python its_giving.py --no-vcam    # preview only
```

Thirteen reactions: time out, heart hands, hands over face, crashing out,
dancing, nose pinch, flirty, don't know, gasp, talking to the wall, spinning,
a thumbs up, and a Subway Surfers clip that only its key can show.

There's a second file, `its_giving_v2.py`, which is the same thing with the
expression thresholds calibrated to *your* face instead of to a number I
guessed. 

---

## Setup

Python 3.15 is the project default. The setup below uses [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.15
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

On macOS, install the Xcode Command Line Tools with `xcode-select --install`
if you don't already have them. The pinned pyvirtualcam release builds from
source on Python 3.15. On other platforms, it uses the local C++ toolchain.

The Python 3.15 stack is verified on Apple Silicon with MediaPipe 1.4.0,
OpenCV 5.1 and NumPy 2.5. Existing Python 3.11 and 3.12 environments use
the original dependency stack. MediaPipe model files are bundled and
downloaded on startup if missing: the face and pose landmarkers and the hand
gesture recogniser, which reads the hand landmarks and names a trained gesture.

---

## Running it

```bash
python its_giving_v2.py --calibrate   # once, seven seconds
python its_giving_v2.py
```

| key | does |
|---|---|
| `q` | quit |
| `d` | toggle the HUD |
| `c` | recalibrate |
| `1`–`9` `0` `-` `=` `]` | force a reaction on screen: 2 seconds, or one full loop for a key-only one |

### Where your calibration lives

`--calibrate` writes `calibration.json` next to the script. It is your face, so
it stays on your machine: the file is ignored by git and is not part of the
repository. Pressing `c` during a run recalibrates and replaces it.

A save is written to a temporary file and renamed into place, so a write that
fails leaves the calibration you already had intact. If the file is missing,
damaged, or holds values v2 cannot use, v2 says so and runs on the generic
baseline rather than failing; run `--calibrate` again to replace it.

### Upgrading with a calibration you already have

If you calibrated before updating and your checkout still tracks
`calibration.json`, back it up before updating. These commands preserve a
locally modified calibration and restore it after Git stops tracking the file.

```bash
backup=$(mktemp)
cp calibration.json "$backup" &&
  git restore --source=HEAD --staged --worktree -- calibration.json &&
  git pull --ff-only &&
  mv "$backup" calibration.json
```

If the update stops, your calibration is still at the path in `$backup`.
The file format stays the same.

---

## Using it in meetings

The virtual camera is on by default, and Zoom, Meet, Teams, Discord and OBS all
treat it as a normal webcam.

**1. Install a backend** (once):

| OS | do this |
|---|---|
| macOS | install [OBS Studio](https://obsproject.com) 30 or later, open it, click **Start Virtual Camera** then **Stop Virtual Camera**, and quit it. Allow the camera extension if macOS asks |
| Windows | install OBS Studio, or run its virtual-camera installer |
| Linux | `sudo apt install v4l2loopback-dkms` then `sudo modprobe v4l2loopback` |

**2. Run it.** It prints the device it's publishing to:

```
Virtual camera: 'OBS Virtual Camera'  <- pick this camera in Zoom / Meet
```

**3. Pick that device** in your meeting app — Zoom: Settings → Video → Camera.
Meet, Teams and Discord all have the same setting under Video.

**Start this before your meeting app.** Most of them scan for cameras once at
launch and won't notice a device that appeared later.

A few things worth knowing before you turn it on in front of colleagues. It
fires on its own. Everyone sees whatever it decides, so try it on a call with
someone who likes you first. 

---

## The reactions

| pose | key | do this |
|---|---|---|
| `time_out` | `1` | referee's T — one hand flat on top, one vertical underneath |
| `heart` | `2` | two hands, index tips together, thumb tips together |
| `cover_nose` | `3` | both hands over your nose and mouth |
| `crashing_out` | `4` | both hands to your head, mouth open |
| `dance` | `5` | both hands up behind your head, mouth closed |
| `nose_closed` | `6` | pinch your nose shut |
| `flirty` | `7` | one index fingertip on your lips |
| `dont_know` | `8` | both palms up, one hand each side of your face |
| `open_mouth` | `0` | jaw drops |
| `talking_to_wall` | `=` | both hands in frame, both moving |
| `spin` | `]` | leave the frame entirely |
| `thumbs_up` | `-` | one hand in a thumbs up |
| `subway_surfers` | `9` | key only, no gesture |

Each key forces that reaction on screen, for two seconds or one full loop of a
key-only clip, which is the quickest way to check a meme sits right.

Assets live in `assets/`, named after the pose — `heart.jpeg`, `spin.gif`.
Swap in your own by dropping a file with the right name; JPEG, PNG and animated
GIF all work, alpha channels composite properly, and GIF frame timings are read
from the file. A missing asset, or one that won't decode, gets you a red
placeholder and a line in the console, not a crash.

---
## Making it yours

### Swapping a meme (~30 seconds)

Drop a file in `assets/` named after the pose — `heart.png` replaces the heart
reaction. JPEG, PNG and animated GIF all work; transparency composites properly
and GIF timings are read from the file. Press that pose's test key to check it
sits right above your head.

Both scripts pick the file the same way, and the rules are short:

- The filename stem has to be the pose ID (`heart.png`) or end in `_` plus the
  pose ID (`2019_heart.jpeg`, so a `something_` prefix is ignored). Only `.jpg`,
  `.jpeg`, `.png` and `.gif` count, and a subfolder is never picked.
- An exact name beats a prefixed one, always. `2019_heart.png` can't shadow
  `heart.png`.
- Among exact names — or among prefixed names, if that's all you have — the
  most recently modified file wins. Dropping `heart.png` next to the bundled
  `heart.jpeg` puts the PNG on screen, whichever extension you arrived with.
- If two candidates have the same modification time, as they do straight after
  a fresh checkout, the order is `.png`, then `.gif`, then `.jpg`, then
  `.jpeg`. That keeps the `heart.png` swap working even on a filesystem with
  coarse timestamps.
- If the winning file can't be read, the console says so and that pose shows
  the red placeholder. Delete the file, or fix it, to get the reaction back.

### Adding a pose

**1.** Drop `assets/thinking.png` in place.

**2.** Add the name to `POSES`. The list is the set of reactions the asset loader
and the display loop work through, not a priority order, so the new name can go
anywhere. Leave the existing names alone.

**3.** Add a branch to `decide()`. That function is the priority order: it walks
its branches in the order they are written and returns the first match, so put
the new rule above any existing rule it could be mistaken for, and below any rule
that should win over it. `POSES` does not decide this.

For example:

```python
    for h in hands:
        if near(h.palm, face.chin, 0.5) and not h.open:
            return "thinking", d
```

You have `face` (`.nose` `.chin` `.mouth` `.w` `.h`, `.b("jawOpen")` for any
blendshape), `hands` (`.palm` `.thumb` `.index`, `.open`, `.normal` from the 3D
world landmarks, `.gesture` and `.gesture_score` from the recogniser), `body`
(`.elbows_up`), `m` for expressions in sigma, and `near(a, b, k)` for "within k
face widths" — which is what keeps it working at any distance from the camera.

The hand recogniser also names `Closed_Fist`, `Open_Palm`, `Pointing_Up`,
`Thumb_Down`, `Victory` and `ILoveYou`, each with a score, so one more rule in
`decide()` is all another trained gesture needs.

**4.** Give it an `ARM` count if it's twitchy, then tune it against the HUD.
Getting it to fire is easy; the work is *stopping* doing it, doing everything
nearby that might be confused with it, and watching the number stay low.

If your pose needs an expression channel that isn't measured yet, add it to `Z`,
`FLOOR` and `measure()`, then put it in `draw_hud()` - you can't tune a number
you can't see.

**5.** Optional: give it a preview key. Give the pose an unused key in `reaction_keys.py`. Both entry points use that mapping. A pose with
no entry has no force-show key and otherwise behaves normally, so you only need
this if you want to try the meme without performing the pose.

### A reaction only a key can show

Put the pose in `POSES` and give it a key in `reaction_keys.py`, then add its
name to `KEY_ONLY` there. Leave `decide()` and `ARM` alone: no gesture can set
it off, and a press shows one full loop of its image, at least the usual two
seconds. `subway_surfers` is the one to copy.

### Two gotchas

Preview keys live in `reaction_keys.py` and are bound to a pose by name, never by
position in `POSES`. Reordering the list, adding a pose without a key, or
removing a pose leaves every other key where it was, and a key whose pose is gone
does nothing when pressed. The tests check the thirteen existing bindings.

If a new pose never fires, look at where its branch sits in `decide()`, not at
`POSES`. An earlier branch matching first is the usual cause, and lowering `Z`
can't fix it.

---

## How it works

```
camera frame
     |
 1.  MediaPipe    face: 478 landmarks + 52 blendshapes
                  hands: gesture recogniser, 2 x 21 points, 3D world points,
                         and a named gesture with its score
                  body: shoulders, elbows, wrists
     |
 2.  Measures     face-relative geometry, palm direction in 3D, hand speed
     |
 3.  Baseline     expressions re-expressed in sigma above YOUR neutral face
     |
 4.  decide()     one ordered pass -- first pose that matches wins
     |
 5.  arm / hold   must persist N frames to fire, lingers 10 frames after
     |
  overlay         above the brow line, scaled to your face, alpha-composited, GIFs animated
```

### Where the meme appears

The meme is centred on your face from side to side and starts out about one face
height tall. Its bottom edge rests just above your eyebrows, so your eyes, nose
and mouth are never covered; only the forehead and hair are. It follows your
face as you move.

When your face is near the top of the frame there is less room above the brow
line, and the meme shrinks to fit. It stops at about a third of a face height.
Below that, rather than sliding down over your eyes, it keeps its minimum size
and its top runs off the top of the frame. A meme wider than the frame is
narrowed instead, by reducing its height, and it is kept inside the frame left
and right whatever your face does.

### Normalising away the camera

Landmarks come out as pixel coordinates, which depend on how far you're sitting
from the lens. So nothing is compared in pixels: every distance is divided by
the width of your face box first. `near(hand.index, face.mouth, 0.22)` means
"within 22% of a face width", and that means the same thing at 40 cm and at a
metre and a half. Hand speed gets the same treatment — face-widths per frame.

Head turn is the nose's position between the two edges of your face: 0 facing
the camera, about 0.4 in full profile. Already a ratio, so already scale-free.

### Why fixed thresholds don't work, and what to do instead

This is the interesting part.

MediaPipe's blendshape values are **not zero when your face is at rest**, and
the offset is very personal. Some faces idle at `jawOpen` 0.02; others sit at
0.19 doing nothing. If your mouth naturally turns up you can read `mouthSmile`
0.3 while thinking about absolutely nothing.

So `jawOpen > 0.5` is not one threshold — it's a different threshold for every
face that meets it. Too eager for some, physically unreachable for others. Any
constant you pick is a compromise between people, and no individual user is the
average of those people.

v2 fixes this by measuring your own neutral first. Seven seconds of a bored face
records the **mean and the standard deviation** of all 52 channels, and from
then on every expression is scored as:

```
z = (what the channel reads now - your resting mean) / your resting wobble
```

"6 sigma above your neutral jaw" means the same thing on every face. "Above 0.5"
doesn't. Same two gestures, on a face that idles low and sits still versus one
that idles high and fidgets:

```
                        still face        loose face
resting                 z  +0.1           z  +0.1        both quiet
gasp                    z +38.7           z  +8.7        both fire
nose scrunch            z +19.3           z  +5.5        both fire
```

---

## What's where

```
its_giving_v2.py   the calibrated version — the one to use
its_giving.py      v1: same poses, fixed thresholds
requirements.txt   pinned on purpose — read the comments before changing them
tests/             headless tests for calibration storage
assets/            the memes, named after their pose
models/            MediaPipe .task files (downloaded on first run)
tests/             headless checks, no camera needed: python -m unittest discover -s tests
```

`calibration.json` appears beside the scripts once you run `--calibrate`. It is
yours, it stays local, and git ignores it.

Inside the file: `POSES` / `Z` / `FLOOR` / `ARM` is the tuning block,
`PREVIEW_KEYS` binds a force-show key to a pose by name, `Baseline` and
`run_calibration()` are the seven-second sit-still, `measure()` turns a face into
sigma-above-your-neutral, and `decide()` is the ordered pose checks.

Want to change **what sets off what**? `decide()`.
Want to change **how easily it goes off**? `Z`, `FLOOR` and `ARM`.
