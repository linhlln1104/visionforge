<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Team tracking

Track every player in a team-sport video and tell the two teams apart by kit colour, without any
training or configured colours, then show where each team played. For soccer from a still camera
that sees the whole pitch it goes further: every player on a plan in metres, for the whole recording.

<p align="center"><img src="../../assets/team-tracking/demo.gif" alt="Team tracking demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 92 of 96 checked people on the right team | 8 frames by eye; 35 hand-labelled tracks | 46 s / 19 s | `yolo26n-seg.pt`, 6.7 MB |
| Soccer, 100 s: the right player 94 % of the time, 98 % once the questions are answered | shirt numbers read by eye, 20 outfield players | not run / 172 s with other programs running | `yolo26s-seg.pt`, 23 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person`) → multi-object tracking (ByteTrack) →
shirt colour of each player from the pixels **inside its mask** (CIE Lab, grass removed) →
two-kit k-means fitted on the first seconds → per-track majority vote. People far from both kits
(referees, stewards, spectators) become **other**. Team **A** is always the lighter kit.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The match review](#the-match-review) · [Soccer on the whole pitch](#soccer-on-the-whole-pitch) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/team-tracking/run.py
```

This processes the bundled 18-second rugby sevens sample, downloading the model weights on first
run, and writes to `outputs/team-tracking/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | masks and `#id A` / `#id B` / `#id other` labels coloured by team, and a live panel with the number of each team in view |
| `sample_summary.json` | the two learned kit colours, players tracked / mean / peak in view per team, tracks whose team vote changed, identity switches, and every track with its votes |
| `sample_summary.csv` | one row per team: `team,kit,kit_hex,players_tracked,mean_in_view,peak_in_view` |
| `sample_positions.png` | for coaches: one map per team, heat = where the team spent its time, dot = average position of each player |
| `sample_match.html` | the match review, a page to open in the browser: see [The match review](#the-match-review) |

Expected result on the sample (GPU shown). The CPU gives the same kits and the same team for
every track. The only differences are `mean_in_view` of 5.65 instead of 5.64 for B, because
detection differs in a few frames, and two late tracks numbered the other way round.

```
team    kit  kit_hex  players_tracked  mean_in_view  peak_in_view
-----  ----  -------  ---------------  ------------  ------------
A      blue  #4482c3               20          4.14             7
B       red  #a16179               16          5.64             7
other     -        -               10          1.93             5
```

`players_tracked` counts **tracker identities** that were on screen for at least 1 s, not
people: a player who leaves the frame and comes back, or who is hidden in a ruck, gets a new id.
At most 7 players per side are on the pitch, which `peak_in_view` matches. `kit_hex` is the
measured shirt colour (sunlit and shaded pixels together), so it looks duller than the kit.

## Interactive app

```bash
python projects/team-tracking/app.py
```

Opens a Gradio app (http://127.0.0.1:7860, or the port in `GRADIO_SERVER_PORT`): upload a video
or click the sample, optionally change how long the kits are learned, the "other" threshold, the
grass filter, the model and its input size, then get the annotated video, the position map, the
per-team table, the files and the match review. The second tab is for
[soccer on the whole pitch](#soccer-on-the-whole-pitch): the marks of the pitch and the colours of
the kits are a text there, to be changed for your own camera.

## The match review

<p align="center"><img src="../../assets/team-tracking/match.jpg" alt="The match review: the video with both teams marked, and the record of a red player joined from two tracks, with shirt number 5 typed in"></p>

Every run also writes `sample_match.html`, a page for whoever looks through the match afterwards:
one file with the video inside, opened with a double click. Click a player to open their record:
pictures of the first and the last time they were seen, when they were followed, and where in the
picture they were.

- **To check** holds what the program is unsure of. The tracker loses players in a ruck and gives
  them a new number, so the page asks "same player?" when one track ends and another of the same
  team begins within 1.5 s, less than 0.7 body heights away and at a similar size, with the movement
  of the camera taken out. It also asks about the team when fewer than 70 % of the pictures of a
  track show it. The sample starts with 18 questions: 17 pairs and one team (`#5`, 67 %).
- **Correct it yourself**: join two tracks, cut one in two where the tracker moved to somebody else,
  change the team, mark somebody as not a player, type a shirt number, a name or a note. The
  totals follow at once.
- **Squad lists**: paste one player per line, number first (`7 Ann Lee`), on the *Players* page. From
  then on a shirt number brings the name, and a table shows for everybody on the list how long they
  were followed, in which records and in how many moments. When a number is typed for a second
  record of the team, the page offers to join the two, or says that both are in the picture at the
  same time and one must be wrong.
- **Mark moments** with a tag (tackle, ruck, scrum, line-out, pass, kick, or your own word) and a
  note, and play them one after the other.
- **Compare** two stretches of the clip: where a team or one player was, how many were in view, how
  wide the team stood.

*Save my work* writes everything into a small file that *Open saved work* reads again; players and
moments can be saved as CSV. Without that, your work stays in this browser.

<p align="center"><img src="../../assets/team-tracking/squad.jpg" alt="The Players page with a squad list for the red team: shirts 1, 4 and 5 have records and seconds, shirt 7 has none yet"></p>

The program does not read shirt numbers; a person types them.

**How good are the suggestions?** All 21 pairs of the sample (17 of players, 4 of others, which are
offered in the records only) were looked at by eye on pictures of both ends: 17 are the same person,
1 is two different players (`#10` and `#2b`), and 3 cannot be told. With every question answered
"same player", 20 blue and 16 red become 12 and 12, still more than seven: who left the picture and
came back later is not suggested. Join them with a click if you know them.

**Limits.** Places and widths are measured in the picture, not in metres, and the camera turns and
zooms: compare them only while it stands still. A map in metres is not possible here: in the middle
of this clip only a few faint lines are in the picture, too few to say where on the pitch they are.
[A still camera](#soccer-on-the-whole-pitch) allows it. A number with a letter (`#2b`) is a tracker number
that went over to another person. The averages per team are 4.1, 5.7 and 1.9 here instead of the
4.14, 5.64 and 1.93 of the summary, and at most 4 others are in view instead of 5: the page counts a
track in its final team from its first picture, the summary in the team shown at that moment.
`--set page=null` leaves the page out.

## Soccer on the whole pitch

<p align="center"><img src="../../assets/team-tracking/pitch.jpg" alt="The match on the pitch: the panorama on top, both teams on a plan in metres below, and the question whether two red players changed places when they met"></p>

```bash
python projects/team-tracking/run.py --config projects/team-tracking/config-soccer.yaml
```

100 seconds of a match, taken by a camera that stands still and has the whole pitch in its picture,
4096 pixels wide. The result is `sample-soccer_pitch.html`, a page with the video inside, besides the
annotated video, a table of the players and a map per team in metres.

- **Match**: the video, and under it both teams on a plan, with the outline of each team, trails, and
  their length and width at that moment. Click a player for their record: shirt number, name, note, a
  close-up that follows them, and where they were.
- **To check** asks what the program is unsure of. *Still the right way round?* comes where two
  players of one team ran into each other, with pictures from before and after; *One player?* where
  somebody was lost and found again further away. The sample starts with 22 questions. One click
  exchanges two players from that moment on, and every figure follows. All of it can be undone.
- **Players**: everybody in a table with their average place, squad lists that bring the names, and
  two CSV files: one row per player, or one row per player and picture with the place in metres.
- **Shape**: length, width and middle of both teams over time. *Find where red is wide, over 40 m, for
  at least 2 s* lists every such stretch and plays them one after the other. Two stretches can be
  compared side by side.
- **Moments**: tag what happened (shot, corner, press, or your own word) and play them all.

<p align="center"><img src="../../assets/team-tracking/shape.jpg" alt="The length of both teams over 100 seconds, and the four stretches in which the grey team was longer than 40 metres"></p>

**What it needs.** A camera that does not move and shows the whole pitch, and three things in the
config, which `config-soccer.yaml` has for the sample:

| Key | Meaning |
|---|---|
| `pitch.marks` | where the painted lines cross, in pixels: `left-corner-near`, `half-far`, `circle-near` … ("near" is the side of the camera). 4 for a lens that keeps lines straight (`lens: flat`), 8 or more for a stitched panorama (`lens: panorama`). The summary says how many metres each mark is off |
| `pitch.length`, `pitch.width`, `pitch.margin` | size in metres (105 × 68 here), and how far outside the lines people still count |
| `kits.colours`, `kits.names` | the shirts of both teams, the goalkeepers and the officials as `#rrggbb`, several per kit for sun and shade. The page shows the measured colour of everybody, to copy |
| `follow.people` | how many people of each kind there are; pieces beyond that are put aside, and *Left over* shows them |
| `follow.sure` | a join dearer than this is asked about |
| `page.enough` | length and width need this many outfield players (8) |

**How it follows people.** ByteTrack compares boxes in the picture, where players at the far side are
30 pixels tall and cover each other; on this recording it moved a number to somebody else 56 times.
[`squad.py`](squad.py) works on the ground instead:

1. [`pitch.py`](pitch.py) fits the camera to the marks and gives every pair of feet a place in metres
   and how exact that place is: at the far side one pixel is half a metre.
2. Feet hidden behind somebody are placed from the head and the usual height at that spot.
3. A person is expected where their speed takes them, and price is distance, weighed with exactness,
   plus the difference in shirt colour. Where exchanging two of one team would cost nearly the same,
   the moment is noted: these are the questions of the page.
4. At the end the pieces are put together, all at once, so that the total price is lowest, nobody runs
   faster than 9.5 m/s, nobody is in two places, and no team has more players than told.

**Measured.** Pitch: the 22 marks are 0.36 m off in the middle and 2.24 m at worst (the far end of the
halfway line). The checks below use shirt numbers read by eye on enlarged pictures.

| 100 s of the sample, 10 + 10 outfield players | |
|---|---|
| right player, as the program leaves it | 94.4 % of the places with a known name |
| the same after the viewer has answered the questions about meetings correctly | 97.7 % |
| grey team | nobody mixed up |
| red team | three meetings after which players had changed places (10.6, 75.7 and 81 to 83 s); all three are among the 13 meetings the page asks about |
| outfield players found at the same time, on average | 9.7 of 10 grey, 9.6 of 10 red |

The rules were tuned on this part. On the 55 seconds that follow in the original recording, never used
for tuning, the grey team was again right throughout and the red team had one mix-up, at 128 s, which was
on the list of questions too. That was checked on sheets of pictures every 3.4 seconds, so a short
mix-up in between could have been missed. What is left after the answers comes from three red players
who meet between 81 and 83 s. One more exchange, made by hand with *Changed places with…* at 83.6 s,
brings the share to 99.4 %.

`yolo26s-seg.pt` is the smallest model that is enough: nano finds 22 to 24 of the 25 people, small 24 to
25 and medium about 25. At 4096 pixels it needs a GPU; the CPU was not tried.

**Limits.**

- The camera must not move, and the marks are set by hand, once per camera place.
- The kits are told, not learned: goalkeepers and officials have too few pictures for that.
- Places are for the shape of a team, not for fitness figures. A box that trembles by a pixel moves a
  far player by half a metre, so adding places up gives too much distance; the page shows none.
- Length and width jump when the outermost player is not found. The line is dotted where somebody has
  been missing for more than three seconds.
- Two players of one team who meet and turn together cannot be told apart by place and colour. The
  program asks instead of guessing; it does not read shirt numbers.
- The ball is not followed: it is a few pixels wide here.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys (soccer has [its own](#soccer-on-the-whole-pitch)):

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/team-tracking/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/team-tracking` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.imgsz` | `960` | inference size; raised from 640 because players far away are small |
| `model.confidence` | `0.25` | detection threshold |
| `teams.fit_seconds` | `3.0` | the kit colours are learned on this first part of the video, then fixed |
| `teams.band` | `[0.15, 0.5]` | the shirt: this vertical band of the box (from the top), inside the mask |
| `teams.drop_green` | `true` | ignore grass-coloured pixels; **set `false` if a team wears green** |
| `teams.lightness_weight` | `0.5` | below 1, sun and shade on the same kit stay close |
| `teams.outlier_factor` | `3.5` | farther than this × a kit's spread from both kits → `other` |
| `teams.min_share` | `0.2` | a colour cluster smaller than this share is not a team (it is set aside as `other`) |
| `teams.switch_seconds` | `1.0` | this long of votes (80 %) for another team = the tracker moved the id onto another person |
| `teams.min_track_seconds` | `1.0` | shorter tracks are not counted as players |
| `positions.sigma` | `0.025` | spread of each footprint on the map, as a fraction of the frame height |
| `page.title`, `page.note` | Match review, … | title of the match review and the line under it; the note is dropped with `--source` |
| `page.tags` | Tackle, Ruck, … | buttons for marking a moment |
| `page.join_seconds`, `page.join_heights` | `1.5`, `0.7` | suggest joining two tracks this near in time and place (body heights) |
| `page.unsure_share` | `0.7` | ask about the team below this share of a track's pictures |
| `page.embed_mb` | `40` | a larger video is written next to the page |
| `tracker.*`, `annotation.*` | | ByteTrack settings; masks / boxes / labels |

Command-line flags override the file:

```bash
python projects/team-tracking/run.py \
    --source my_match.mp4 \
    --fit-seconds 5 \
    --imgsz 1280 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set teams.drop_green=false          # any other config key
```

Run `python projects/team-tracking/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | YOLO26-seg pretrained on COCO, `person` only, at `imgsz` 960. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack. |
| Kit colour | [`logic.py`](logic.py) `colour_feature` | Shirt band of the mask → CIE Lab → grass removed by hue angle (112-175°, so yellow kits survive) → median of the more saturated half of the pixels (skin, white numbers and shadow fall in the other half). Lightness is down-weighted. |
| Two kits | `fit_teams` | k-means (numpy, k-means++ seeding, 8 restarts, fixed seed) on all features of the first `fit_seconds`. A cluster with less than 20 % of the samples (a referee in a loud colour) is set aside and the fit repeated. Each kit's spread is the median distance of its members after trimming. |
| Other | `TeamModel.assign` | farther than `outlier_factor` × spread from the nearest kit → `other`. Distance *beyond* a kit, away from the other kit (a red shirt in full sun is redder than the red centre), does not count. |
| One team per track | `TeamVoter`, `TeamAssigner` | majority vote of the per-frame labels; ties keep the previous team. During the warm-up the kits are refitted about 6 times a second and all votes recast, so the video is coloured from the first frame ("learning kits" in the panel). The kits are fixed at the end of `fit_seconds` once 40 features of at least 4 tracks were seen; with fewer people, at the latest after 3 × `fit_seconds`. When one second of votes says another team, the tracker has switched the id onto another person: the track restarts, and both people are counted. |
| Map | `PositionMap`, `tint` | feet positions per team on a ¼-resolution grid, weighted by time, blurred, painted over the median background. |

All decisions are in [`logic.py`](logic.py), which has no model dependency and is unit-tested
(red vs blue on grass, a yellow or black referee becomes `other`, a majority survives wrong frames,
an identity switch restarts a track, team names do not depend on cluster order or seed). Time is
counted from frame-index differences, so the in-view and map weights stay right when frames are
dropped (live sources).

**Ball tracking** is not included: the ball is tiny at this distance and COCO's `sports ball` is
unreliable on the nano model. It would be a separate detector.

## Measured on the sample video

540 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at `imgsz` 960, the default command end to end (decode + inference +
tracking + colour features + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 46 s | 11.7 fps |
| GPU - NVIDIA RTX 5070 Ti | 19 s | 29.1 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**Accuracy, by eye**, on 8 frames spread over the clip (0.9 s … 17.1 s), with boxes drawn instead
of masks. Rows are what the person is, columns what the pipeline shows:

| truth \ shown | A (blue) | B (red) | other |
|---|---|---|---|
| sky-blue player, 33 | **32** | 0 | 1 |
| red player, 48 | 1 | **46** | 1 |
| referee / touch judge / steward, 15 | 1 | 0 | **14** |

92 of 96 visible, separately detected people are right (96 %). The four errors: the referee during
the first second, while the kits are still being learned (shown as A); a red player inside a ruck
whose mask also covered other players (other); a red player who got the id of a blue player just
before (A, corrected 1 s later by the switch rule); a blue player lying flat on the grass
(other). There are no goalkeepers in rugby sevens. The referee and touch judges (white shirt,
black shorts) and the steward in a yellow vest are `other` once the kits are fixed. Players who
overlap in a ruck are often one mask: that mask votes for whichever kit dominates its shirt band
or, if mixed, `other`; players fully hidden in the ruck are not counted.

Track by track, against a hand-labelled set of 35 long tracks: all 15 blue and 11 red tracks get
the right team; 7 of 9 official/steward tracks are `other`, and the other two are ids that the
tracker moved from the referee onto a red player, which the pipeline detects (the referee part is
`other`, the red part `B`).

## Limitations

- **Rucks, scrums and tackles.** Overlapping players merge into one mask and get one (often
  `other`) label, and the tracker swaps ids there. The switch rule repairs the team within a
  second, but `players_tracked` is a count of ids, not of people.
- **A white referee next to a light kit.** Here the referee is closer to the sky-blue kit than to
  the red one; with a white kit they would need a different shirt colour to be told apart.
- **Spectators, stewards and substitutes** near the touchline are detected too. A steward in a
  yellow vest is `other`; a spectator in a team's colours would be counted for that team.
- **Green kits** are partly removed with the grass: set `teams.drop_green: false`.
- **Moving camera.** The sample camera pans and zooms, so the position map is in image
  coordinates and only roughly shows the field (left / right, near / far). A map in metres needs
  a camera that stands still.
- The kits must both be on screen during the first `fit_seconds`.
- Speed is bounded by full-resolution masks, per-player colour work and video encoding, not only
  by the network.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Coaches of amateur and youth teams | the shape of the team from one camera, without sensor vests |
| Match analysts | moments found by where the players stood |
| Clubs that stream their matches | both teams marked in the picture for viewers |

**Features a product needs**

1. **A file per match**: opponent, line-ups, halves and the two kits, confirmed with a click. The
   season is a list that can be searched. The page knows one recording.
2. **A map in metres.** Built for [a still camera](#soccer-on-the-whole-pitch). Next: find the marks
   of the pitch by itself, and follow the lines while the camera pans.
3. **Names on tracks.** The analyst names a player once and repairs the name after a ruck; time in
   view and usual position follow. Both pages have a first version with squad lists, for one recording
   and without a server. Reading shirt numbers would answer most of the questions about meetings.
4. **Search by shape**, such as "our line wider than 40 m", with a clip for each hit. The soccer page
   finds and plays them in one recording; a product searches a season.
5. **Two halves or two matches side by side**, the same team on the same map. The pages compare two
   stretches of one recording.
6. **Clips for the team talk.** The page plays the marked moments one after the other; a product
   cuts them out as videos and hands the tracks to the club's analysis program.

**Before it can be trusted**

- In the rugby clip 18 seconds produced 20 and 16 identities for sides of seven. In soccer from a still
  camera ids survive, but about two meetings a minute change something in one team until somebody
  answers. A half of 45 minutes was not tried.
- Players in a ruck or tackle merge into one mask, often labelled "other".
- One clip with two clearly different kits was measured. Green kits are partly removed with the
  grass, and a white referee is hard to tell from a light kit.

**First pilot.** Five home matches of one club, camera on a mast at the halfway line. An analyst
names all players by hand in four minutes of each match. Go on if one correction per minute of play
keeps the names right; stop if it takes more than five.

**Check first.** Settle who owns the pictures of a match: club, league or broadcaster. The sample is
CC BY-SA 4.0, so videos made from it must be shared alike. Positions per named player are personal
data, and in youth teams the parents decide. Do not offer distances or speeds as fitness data.

## Sample video

[“2024 World Rugby Sevens Challenger Montevideo - Men's Sunday V1”](https://commons.wikimedia.org/wiki/File:2024_World_Rugby_Sevens_Challenger_Montevideo_-_Men%27s_Sunday_V1.webm)
by NaBUru38 (own work), via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The file page does not name the
match; its Commons categories are the Uruguay and Chile national sevens teams, which fits the
sky-blue and red kits. Changes: the Commons 720p transcode was trimmed to the first 18 seconds, audio removed,
re-encoded to H.264 (`python -m core.media clip … --start 0 --duration 18 --height 720`). The
sample, the demo GIF and the annotated outputs are derived from it and are shared under the same
licence.

**Soccer:** match 118577 of [SoccerTrack v2](https://huggingface.co/datasets/trackbench/soccertrack_v2),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes to
`sample-soccer.mp4`: the first 100 seconds, cropped to the pitch (4096×672), every second picture
(12.5 a second), no sound. To keep the file under 10 MB, everything that does not move was replaced by one
still picture of the ground, and the surroundings of the pitch were blurred. The people on the pitch
are as in the original.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the
repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise
licence). According to the
[Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
Whether such terms reach weights trained on the data is not settled; check them for your use.
See also [Pretrained weights](../../README.md#pretrained-weights) in the main README.
