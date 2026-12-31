# Mango detection with OpenCV

Find mango-shaped regions in orchard photographs using color masking, contour extraction and ellipse fitting. The [main example](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango4.py) processes **90 included images** with NumPy and OpenCV. It requires no training data download or model weights.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Tune the detector](#tune-the-detector) · [Other experiments](#other-experiments) · [Troubleshooting](#troubleshooting)

| Original photograph | Candidate regions |
| :---: | :---: |
| ![Mangoes hanging from a tree](https://raw.githubusercontent.com/ZibangNie/object-detection-mongo/main/mango/downloadfiles1/archive/data/shixunfiles/3a2b8256a18499c8b84a46b04cc63d8c_1705368625397/azure_rgb_5fps_2500expo_001.png) | ![Green ellipses around mangoes and a few leaves](https://raw.githubusercontent.com/ZibangNie/object-detection-mongo/main/final_output/azure_rgb_5fps_2500expo_001.png) |

The green outlines are proposals. Leaves near the top of the photograph also pass the filter. This makes the example useful for comparing shape rules and inspecting false positives.

## Quick start

> [!TIP]
> Each batch run creates a new folder and prints its path. The first run of `mango4.py` uses `runs/mango4-001/`. Subsequent runs use the next available number. The example images at the repository root stay untouched.

From the repository root, create a virtual environment. The example below uses Python 3.12.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Install the two packages needed for this script and run it.

```sh
python -m pip install numpy opencv-python-headless
python mango4.py
```

On the first run, open `runs/mango4-001/final_output/azure_rgb_5fps_2500expo_001.png`. The filename should match the original image shown above. This one-line check counts the output PNGs in a clean run.

```sh
python -c "from pathlib import Path; print(len(list(Path('runs/mango4-001/final_output').glob('*.png'))))"
```

A run with Python 3.12.10, NumPy 2.6.0 and OpenCV 5.1.0 produced 90 readable overlays. Of those, 85 matched the archived PNGs byte for byte. This checks reproducibility. Measuring detection accuracy would require annotated reference regions.

## How it works

[The processing function](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango4.py#L8-L99) suppresses green foliage in HSV space, converts the remaining image to grayscale and equalizes its histogram. Erosion, dilation, a brightness threshold and morphological closing produce the binary mask. The script approximates external contours and fits ellipses when a contour has at least five points.

| Intermediate output | What to inspect |
| --- | --- |
| [Binary mask](https://github.com/ZibangNie/object-detection-mongo/blob/main/output/azure_rgb_5fps_2500expo_001.png) | Are the fruit separated from leaves and branches? |
| [Contours](https://github.com/ZibangNie/object-detection-mongo/blob/main/output/contours/azure_rgb_5fps_2500expo_001.png) | Do neighboring fruit merge into one outline? |
| [Fitted ellipses](https://github.com/ZibangNie/object-detection-mongo/blob/main/output/ellipses/azure_rgb_5fps_2500expo_001.png) | Which candidates survive the area and shape filters? |
| [Final overlay](https://github.com/ZibangNie/object-detection-mongo/blob/main/final_output/azure_rgb_5fps_2500expo_001.png) | Do the surviving outlines match fruit in the source photograph? |

## Tune the detector

Place a single PNG or JPEG in a folder called `samples`. Run the following command with a new output path.

```sh
python mango4.py --input samples --output runs/trial-01
```

Look under `runs/trial-01/output/` for masks, `output/contours/` for outlines, `output/ellipses/` for fitted shapes and `final_output/` for overlays. To protect previous results, an explicit output directory must not already exist. Change one setting in the [command-line entry point](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango4.py#L102) at a time and use a fresh output path for each comparison.

| Setting | Default | Effect |
| --- | --- | --- |
| `threshold_value` | 230 | Raising it keeps fewer bright pixels. |
| `erode_kernel_size` / `dilate_kernel_size` | 7 × 7 / 3 × 3 | Control how much small regions shrink and regrow. |
| `morph_kernel_size` | 12 × 12 | Larger kernels close wider gaps and can merge nearby fruit. |
| `min_area` | 500 pixels² | Raising it removes smaller candidate contours. |

## Other experiments

- [mango3.py](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango3.py) writes Canny edges to its own run directory.
- [mango_multi_no_train_size.py](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango_multi_no_train_size.py) fits each candidate on the combined red, pink and purple mask once.
- [mango_no_train.py](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango_no_train.py) applies CLAHE to the brightness channel in HSV before combining color masks.
- `mango.py` and `mango-multi.py` use Otsu thresholding and require `scikit-image`. Use `--train` with `mango.py` to override the training image directory.
- [mango5.py](https://github.com/ZibangNie/object-detection-mongo/blob/main/mango5.py) opens interactive OpenCV windows. It requires a desktop build of OpenCV in a separate environment.

## Troubleshooting

**The input folder cannot be found.** The default dataset is located relative to the scripts under `mango/downloadfiles1/`. Keep that directory tree or pass `--input` with a directory containing PNG or JPEG files.

**The output directory already exists.** Omit `--output` to get a fresh numbered directory under `runs/` in your current working directory. Use `--output` only when you want to name a new directory yourself.
