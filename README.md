# photo-roll-fix

Stitches overlapping film-scanner roll scans back into one strip, then re-cuts the strip into
correctly framed pictures.

Roll-feed film scanners (here a Nikon LS-5000 ED driven by VueScan) often misalign frames when they
scan a whole roll: frame lines drift and pictures get cut in half. The workaround is to scan the
roll as fixed-step, **overlapping** chunks instead of frames. `rollfix` then:

1. aligns every chunk to its neighbours by image content (phase correlation on the overlap),
2. fits in any extra rescans you made of problem areas, choosing the best-matching chain of scans,
3. finds the thin dark lines between frames (uneven camera spacing is fine),
4. tells you whether anything needs rescanning, and
5. writes one TIFF per frame at the original bit depth, with metadata and ICC profile carried over.

It works for any roll length. Scans are loaded one at a time, so memory use stays at roughly three
scans.

## Install

Needs Linux (or any system with bash) and Python 3.9+ with `venv`
(Debian/Ubuntu: `sudo apt install python3-venv`).

```
git clone https://github.com/alvinjiang/photo-roll-fix.git
cd photo-roll-fix
./install.sh
```

This creates `.venv/` and a `./rollfix` command in the folder. Dependencies: numpy, tifffile,
pillow.

## Scanning (VueScan + Nikon LS-5000 ED)

- Input: frame offset 0, **frame spacing 32 mm** (about 5–6 mm of overlap per step), frame
  alignment off, batch list long enough to cover the roll (e.g. 1–58 for a 36–46 frame roll).
- Crop: **Crop size = Maximum** so every scan is the same size. Multi crop off.
- Colour: **Color balance = None** (and Lock film base color for negatives), exposure locked.
  Every scan then gets the same processing, so overlaps match. VueScan's auto colour modes
  (Neutral, White balance, ...) set levels per scan, which shows as brightness/colour steps at
  the joins. Let rollfix do that grading per frame instead (`--grade`). For scans that already
  have steps, `--match-tone` evens them out.
- Output: 48-bit TIFF, raw file off, one TIFF per scan in the folder.

## Run

```
./rollfix SCANS -o FRAMES --axis y --dry-run    # 1. align, rescan check, preview.jpg only
./rollfix SCANS -o FRAMES --axis y --rotate 0   # 2. write frame_NN.tif
```

`--axis y` is needed when the film runs vertically in the TIFFs, which is how VueScan writes
LS-5000 scans (e.g. 3944 wide × 5952 tall).

**Do step 1 first.** It ends with a VERDICT:
- `OK - every seam aligned`: nothing to worry about.
- `OK - unmatched seams are in frame gaps`: a seam fell in blank film between frames. At worst a
  thin sliver at that frame edge is lost or repeated. The affected frames are listed.
- `RESCAN NEEDED`: a seam with no detail to align (e.g. plain sky) runs through a picture, or part
  of the film was never scanned. The affected frames are listed.

Exit code: 0 = OK, 2 = rescan recommended.

## Fixing bad joins and bad scans: `--add`

Rescan the problem area with the same settings and spacing into a **separate folder** (any
filenames). Then:

```
./rollfix SCANS -o FRAMES --axis y --add RESCANS --dry-run
```

- Each added scan is matched against the whole roll by image content (it needs at least 3 mm of
  overlap with something) and placed where it belongs.
- The scan chain with the best-matching joins is used: old or new, whichever joins better.
  Redundant, aborted or bad scans are dropped, e.g.
  `chain: 48 scans; dropped 0015, 0023; using added +0001`.
- Added scans show with a `+` in the frame list and the preview.

## Output

- `preview.jpg`: the stitched strip with a mm ruler. Green/red lines mark frame cuts; blue ticks
  mark scan joins, labelled with the two source files.
- `frame_01.tif`, ...: same bit depth and dpi as the input (48-bit stays 48-bit). The infrared
  channel is dropped unless you pass `--keep-ir`.
- `--jpeg`: also writes half-resolution 8-bit JPEGs to `FRAMES/jpg/` (`--jpeg-quality`,
  default 92).
- Metadata is copied from the scan contributing most to each frame: description, software, date,
  make/model, artist/copyright, ICC colour profile and XMP.

## Options

| Option | Meaning |
|---|---|
| `--axis y` | Film runs vertically in the TIFFs. |
| `--reverse` | Each scan overlaps the previous one's left edge instead of its right. |
| `--rotate 0\|90\|180\|270` | Write frames as they look in `preview.jpg`, rotated clockwise by that much. Without it, frames keep the scans' orientation. |
| `--mirror` | Flip frames left-right. |
| `--pitch-mm P --offset-mm O` | Manual cut at a fixed pitch instead of auto frame detection. |
| `--cut MM [MM ...]` | Force a frame line at these positions (mm on the preview ruler); each replaces the nearest auto cut. |
| `--keep-partial` | Also write cut-off frames at the roll ends (e.g. a half frame at the end of the roll). |
| `--width-mm W` | Crop every frame to a fixed width, centred in its cell. |
| `--keep-blank` | Keep blank frames at the start/end of the roll. |
| `--grade neutral` | Grade each frame as if it was scanned on its own, like VueScan's Neutral: black/white points in linear light, one stretch for all channels (colour cast kept, good for sunsets and night). `--black-pct` / `--white-pct` set the clipping (0.1 / 0.5 %). |
| `--grade wb` | As neutral, plus white balance: per-channel black point and the brightest unclipped 2% pulled towards neutral by `--wb-strength` (0.7). |
| `--match-tone` | Even out brightness/colour steps between scans: fits a tone curve in each overlap, chained from the middle scan, and cross-fades joins over 2 mm. |
| `--blend-mm B` | Cross-fade width at each join (default 0, or 2 with `--match-tone`). |
| `--step-mm S` | Scan step used for unmatched joins (default: median of matched joins). |

Run `./rollfix --help` for the full list.

## Notes

- Scans are taken in natural filename order (`scan2` before `scan10`); gaps in the numbering are
  fine. Put only one roll's sequential scans in the scan folder and all rescans in the `--add`
  folder.
- Auto frame detection looks for a 1–1.5 mm band darker than the 8 mm around it. If a line can't
  be seen (two dark frames together) it is placed halfway.
- Rotation (skew) between a reloaded film strip and the original scans is not modelled yet.

## License

Free to use, modify and share with credit; **not** to be used to train AI/ML models. See
[LICENSE](LICENSE).
