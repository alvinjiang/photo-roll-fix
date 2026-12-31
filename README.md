# photo-roll-fix

Stitches overlapping film-scanner roll scans back into one strip, then re-cuts the strip into
correctly framed pictures.

Roll-feed film scanners (here a Nikon LS-5000 ED driven by VueScan) often misalign frames when they
scan a whole roll: frame lines drift and pictures get cut in half. The workaround is to scan the
roll as fixed-step, **overlapping** chunks instead of frames. `rollfix` then:

1. aligns every chunk to its neighbours by image content (phase correlation on the overlap),
2. fits in any extra rescans you made of problem areas, choosing the best-matching chain of scans,
3. finds the frame lines: thin dark lines, or on rolls without them the narrow band where two
   frames meet (uneven camera spacing is fine),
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
- Exposure: put the brightest, thinnest frame of the roll in the scanner, keep the crop inside
  the picture (sprocket holes and film edges let light straight through and would make every
  frame dark), preview with Lock exposure off, then tick **Lock exposure** and scan the roll.
- Filters: infrared clean, grain reduction and sharpening off; leave that to later steps.
- Output: 48-bit TIFF (64-bit RGBI to keep the infrared channel), raw file off, one TIFF per
  scan in the folder.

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

## Rolls too long for one batch: `--tail`

If VueScan or the scanner can't take the whole roll in one go, scan it in two rounds:

1. **Front round:** feed the roll in from the start and scan as far as it goes, into one folder.
2. **Back round:** feed the roll in from the other end and scan back towards the middle, into a
   second folder. Keep the emulsion side the same way up, as before.
3. Make the two rounds **overlap by at least a frame or two**. The join between them is found by
   image content, like any other join.

```
./rollfix FRONT -o FRAMES --axis y --tail BACK --dry-run
```

The back-round scans are turned 180° and put in roll order (their last scan is the one nearest
the middle of the roll), then joined onto the end of the front round. Where the rounds overlap,
the best-joining scans are used. They show with a `~` in the log and the preview. If the rounds
don't overlap, rollfix stops with an error; rescan a few frames where they meet.

**Keep both rounds on identical settings,** or the second half of the roll will look different:

- After the front round, save the settings with **File | Save options**. Before the back round,
  load the same file with **File | Load options**.
- Check that **Lock exposure** is still ticked and the exposure value (RGB exposure) is the same
  as in the front round. Never preview with Lock exposure off between the rounds: that sets a
  new exposure.
- Keep Lock film base color on and Color balance on None, as for the front round.
- Don't use VueScan's rotate setting for the back round. rollfix turns the scans itself, so
  both rounds go through VueScan the same way.
- Any small difference left at the join is evened out by `--match-tone`.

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
| `--even-spacing` | For cameras that advance the film exactly (most SLRs): fit one frame spacing to the clearest frame gaps and cut the whole roll on that grid, also through dark stretches (night shots, black frames) where no frame line is visible. Falls back to normal detection if fewer than 3 clear gaps agree. |
| `--cut MM [MM ...]` | Force a frame line at these positions (mm on the preview ruler); each replaces the nearest auto cut. |
| `--tail BACK` | Second scan round made from the far end of the roll: turned 180° and joined onto the end of the main scans (see above). |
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
- Each line is then centred on its boundary band: the pair of straight edges, running the full
  picture height, on either side of it. This also works where frames touch or overlap slightly
  and there is no dark line. Lines with no clear band move with their neighbours. The log says
  how many were centred (`frame lines: N centred on their boundary band, M moved with their
  neighbours`); check the moved ones in the preview and fix any with `--cut`.
- On dark rolls (night shots, fireworks) dark picture areas can pass for frame lines and the
  cuts wander. If the camera advances the film evenly (an SLR), use `--even-spacing`: it only
  trusts narrow strips of unexposed film with picture on both sides, fits one spacing to them
  and prints how many agreed (`even spacing: pitch 37.669 mm, fitted to 8 of 15 clear frame
  gaps`).
- Rotation (skew) between a reloaded film strip and the original scans is not modelled yet.

## License

Free to use, modify and share with credit; **not** to be used to train AI/ML models. See
[LICENSE](LICENSE).
