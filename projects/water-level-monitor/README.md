<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Water level monitor

Read a fixed staff gauge, plot the water level in centimetres and check the pointers against
the photo. A low-water reference helps distinguish real ticks from their reflections.
**Check the amber readings first.** The demo leaves uncertain levels blank and provides
no automated alerts or estimates of the rate of rise.

<p align="center"><img src="../../assets/water-level-monitor/demo.gif" alt="Rising water against a graduated staff. Teal or amber pointers mark the estimated level beside a time plot."></p>

| On the sample | Checked against | Time, CPU / GPU visible | Model |
|---|---|---|---|
| 31 of 32 read, 30 within 2 cm, mean absolute error 0.48 cm | all 32 manual readings plus 102 new photos and 67 pilot photos | 1.3 s / 0.9 s, both CPU | OpenCV and NumPy |

## Quickstart

After the [editable install](../../README.md#quickstart), run these commands from the repository root.

```bash
python projects/water-level-monitor/run.py
python projects/water-level-monitor/evaluate.py
python projects/water-level-monitor/app.py
```

Open the annotated video in `outputs/water-level-monitor/`. At 07:56 (frame 7), the original
contrast method read a reflection at 149.48 cm. Comparing the printed ticks to a low-water
photo gives **160.80 cm** against 160.9 cm by hand. At 14:56 (frame 21) both methods read too
low. The amber estimate is 163.55 cm against 167.8 cm. Frame 30 has an unclear edge and stays blank.

The summary JSON and CSV count estimates and gaps. The readings CSV records the playback
time, capture time when available, elapsed time, estimated height, confidence, reason,
alignment score, pattern drop, contrast-only cross-check and pointer coordinates. A blank
`level_cm` always means no estimate, even if the diagnostic `contrast_only_cm` has a value.
The final chart shows the entire run. The video shows up to the latest 300 processed frames.
The review PNG shows the first 48 frames by default, adjustable with `--set review_frames=100`
up to 120.

## Interactive app

Run the sample unchanged or choose **Calibrate my video** and upload a fixed view.

1. Open **Set two marks** and click **Show first frame and clear marks**. Use a clear,
   dry upper half. Click the centreline at a known high mark and then a known low mark
   at least 100 px below. A third click starts over.
2. Enter both heights in cm and the inner painted width in pixels. Add a low-water photo
   from the same camera at the same resolution. Enter the lowest dry mark in this photo.
   Leave the value blank only if the full calibrated span is dry.
3. Click **Preview readable band**. Keep the orange alignment rectangle dry and the
   expected waterline in the teal band. Click **Read water level** and inspect the chart,
   photos and reasons in the table.

**Without a low-water reference**, the app and CLI warn that they use only contrast.
Every returned estimate is marked for review. The first frame supplies the alignment patch.
Reflections can produce large errors in this mode.

For the CLI, copy [config.yaml](config.yaml), replace the `sample`, `dry_reference`,
`dry_to_cm` and `gauge` settings with the app's YAML, then set the video and reference paths
and output directory relative to your config file. Use `sample: false` for your own footage.

```bash
python projects/water-level-monitor/run.py --config my_staff.yaml --source lake.mp4
```

## Configuration and method

- `sample: true` checks the bundled clip's SHA-256 before using its capture clock. Other
  sources use playback seconds. There is no automatic recognition of time lapses.
- `gauge.start` and `end` are the high and low marks in `pixel` or `relative` units.
  `width_px` is always in pixels. Heights are linear between `upper_cm` and `lower_cm`.
  On the sample, 91 pixels span 10 cm and row 598 means 153 cm.
- [The reader](logic.py) aligns a dry patch by normalized template matching. The old
  contrast method measures the absolute vertical Sobel response relative to the dry area.
  It searches for a drop below 0.67 in this normalized signal and requires alignment of
  at least 0.65. Its readable band covers 47.2% to 93.6% of the staff span.
- The new method compares the actual pattern of dark and light ticks to the reference.
  Local normalized correlation of brightness (55%) and signed vertical edges (45%)
  gives a profile down the staff. A reflection can keep the ticks bright but reverse
  their order. The reader chooses the split with maximum cumulative excess above 0.45.
- The alignment must reach 0.50, dry-pattern similarity must average at least 0.60 and
  similarity must drop by 0.25 or more at the split. The reader reserves a margin above
  the lowest dry mark. Here `dry_to_cm: 153` narrows the supported band from about
  146.19–178.05 cm to **154.65–178.05 cm**. A continuing dry pattern, clipped strip,
  weak match or unsupported split leaves a gap.

| Confidence | How to interpret it |
|---|---|
| Strong, teal | Both estimates agree within 2 cm, alignment reaches 0.65 and pattern drop reaches 0.45. |
| Review, amber | The estimate has weaker support or the two methods disagree. The reason appears beside the reading. |
| None, red gap | No usable estimate. Values are never carried forward. |

These are rules for prioritising visual checks. Even a strong reading can be wrong.

## Measured on the sample video and separate photos

The table counts success against **all photos**, including blanks. Mean absolute error (MAE)
and maximum error use returned estimates only. All distances are in cm.

| Set | Method | Read | Blank | Within 2 cm | Over 5 cm | MAE | Worst |
|---|---|---:|---:|---:|---:|---:|---:|
| 102 new photos | Contrast | 93 | 9 | 60/102 | 15 | 2.87 | 25.14 |
| 102 new photos | Printed pattern | 86 | 16 | **84/102** | 2 | 0.70 | 6.81 |
| 32 decoded sample frames | Contrast | 27 | 5 | 15/32 | 8 | 3.03 | 11.42 |
| 32 decoded sample frames | Printed pattern | 31 | 1 | **30/32** | 0 | 0.48 | 4.25 |
| 67 pilot photos | Contrast | 66 | 1 | 54/67 | 7 | 1.87 | 29.01 |
| 67 pilot photos | Printed pattern | 59 | 8 | **57/67** | 0 | 0.60 | 2.56 |

**Trade-off on the new photos.** Of the 91 manual readings in the supported band, 86
received estimates and 84 were within 2 cm. The other 11 photos were all outside the band
and all returned blanks. Of 49 strong readings, all 49 were within 2 cm. Of 37 marked for
review, 35 were within 2 cm. On the pilot photos, 45 of 46 strong readings met the same test.

The new method fixed 23 wrong readings and recovered 8 blanks, keeping 53 correct readings.
Five previously correct readings became blanks and **two became wrong**. At 07:41 on
9 and 10 June, the new pointer fell in the mirrored pattern at 156.19 cm against 162 and
163 cm. Both were marked for review. All 102 comparison crops and all 32 video readings
were checked visually.

![Six examples showing corrections, missing readings and regressions](../../assets/water-level-monitor/comparison.jpg)

In this comparison the left amber number is the old estimate, the middle number is the
hand reading and the right teal number is the new estimate. The first pair shows corrections,
the middle pair shows blanks and the last pair shows the two regressions.

**Split and reproduction.** Development used 30 labelled photos from 27 May through 5 June
2023, including the 24 hourly readings on 1 June, and one separate low-water reference.
The earlier pilot and video had already exposed the reflection problem. Treat those as
repeat checks. The 102 new photos were selected by filename before scoring. We took each
available labelled image from 6 June onward at 03:41, 07:41, 13:41 and 17:41 local time,
excluding all prior sample and pilot images. The detector and both sets of predictions
were fixed before joining the manual readings. No thresholds were changed after scoring.
All photos come from one camera. Different times on the same day can be correlated.

To reproduce the comparison, first run the bundled video. Extract the original photos from
[Zenodo](https://doi.org/10.5281/zenodo.10812125) under any folder. The
[102 filenames](../../assets/water-level-monitor/held_out.csv) and
[67 pilot filenames](../../assets/water-level-monitor/other_images.csv) identify the two sets.
Both flags accept nested directories. Omit either one to skip that set.

```bash
python projects/water-level-monitor/evaluate.py --held-out path/to/photos --images path/to/photos
```

[Evaluation](evaluate.py) compares the old estimate in `contrast_only_cm` and the new
estimate against each manual label, writing `sample_errors.csv`, `held_out_errors.csv` and
`other_errors.csv`. The contrast column matched a separate run of the original method on all
102 images, including its blanks. Only the evaluation script reads manual levels.

The full video frame loop took 1.3 s with an RTX 5070 Ti hidden and 0.9 s with CUDA visible
on a Core i5-14600K running Windows. Wall times including interpreter startup and final files
were 2.14 s and 1.93 s. Both runs used OpenCV on CPU and produced byte-identical readings CSVs.

## Limitations

The camera and staff must be fixed, nearly frontal and well resolved. Alignment follows
only small translations. A change of viewpoint or zoom requires new calibration.
Reflections, worn marks, darkness, waves and occlusion can shift or hide the edge.
An apparent boundary inside the band is no guarantee the water itself is in range.
The authors read levels from the images. No independent physical sensor was checked.

## Sample video and licence

Chenqi Fang and Kai Duan (2024), [Staff gauge images and in-situ water levels](https://doi.org/10.5281/zenodo.10812125),
Sun Yat-sen University. The [Zenodo record](https://zenodo.org/api/records/10812125)
lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The video is a **time lapse made from stills** of an urban lake in southern China.
We used all available photos at minutes 26 and 56 from 04:26 through 19:56 on 2 July
2023 (UTC+8). Each 3840 × 2160 photo was cropped at (1640, 1000) to 768 × 720 and encoded
as H.264 at 2 fps without audio. The [time index](../../assets/water-level-monitor/sample_times.csv)
preserves the names and times. The low-water reference `dry.png` is the same greyscale crop
of `P23052711562410.jpg`. The original `reference.png` is its 65 × 171 alignment patch
at (1995, 1075) in the full image. The [sample labels](../../assets/water-level-monitor/manual.csv)
and additional labels are extracts from columns B and M of the accompanying workbook.
The GIFs show annotated video, with the larger one covering seconds 3–13. Comparison crops
add markers and labels. Dark photos in that comparison are brightened after inference.
Attribution and CC BY 4.0 apply to the source data and derivatives.

There are no pretrained weights. [OpenCV 5.1.0](https://github.com/opencv/opencv/blob/5.x/LICENSE)
uses Apache 2.0.

