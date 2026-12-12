# Restore missing source vertices before tifxyz resampling

On PHercParis4, June 23, 2026, winding range 038–045, a single lost vertex in the normalized grid can widen into an eight-column gap at 4×. The coordinates still exist one stage earlier. This NumPy function copies a verified subset of those earlier coordinates into a **new** grid. A second return value records exactly which positions came from that source.

**Result on the June mesh.** 17,527 vertices restored across 43 columns. All 1,249,927 previously valid positions stayed bit-identical. A 4× validity simulation predicts 578,144 additional usable grid positions. No CT or ink images were rendered and no text was inferred.

## Use before the 4× step

```python
from restore import restore

# H × W × 3 float32 arrays in x, y, z order from the same mesh generation.
# Pass each grid in its original orientation.
repaired, from_source = restore(normalized, flattened)
# Feed repaired into the resampler. Keep from_source as provenance.
```

The supported inputs are the unmasked normalized and flattened intermediates listed below. The caller must exclude datasets with external mask files or intentional cuts, check matching voxel coordinates and use the 20-voxel spacing preset. The comparison loader rejects a mask sidecar. The library works in memory without changing its inputs.

1. Remove the single border from the flattened grid and reverse both axes. Every valid destination must have a valid match within 0.01 source voxels. Reject the pair on disagreement or insufficient overlap.
2. Consider only all-minus-one positions with valid horizontal neighbors. Require recurrence at the same column across at least `max(5, height // 5)` rows. Exclude borders, wide holes, sparse defects and incomplete neighborhoods.
3. Require both flanks to be intact for two steps on three adjacent rows. Reject inconsistent spacing, curvature, tangent changes and near-collinear axes. The thresholds are conservative heuristics for this pair. They cannot establish physical continuity in a scan.
4. Copy the earlier source coordinate exactly. Newly restored positions are never used as evidence for other changes in the same pass.

## Reproduce

Use a clean Python 3 CPU environment. The core and offline checks need only NumPy. The full comparison reads about 300 MB of public TIFFs over HTTPS and keeps them in memory. No API key, GPU, Drive mount or write access to the dataset is needed.

```sh
python -m pip install -r requirements.txt
python checks.py
python compare.py
```

Alternatively, run [reproduce.ipynb](reproduce.ipynb) with NumPy, OpenCV and Requests installed. Do not disable assertions. Measurements were obtained on a hosted CPU with NumPy 2.4.6, OpenCV 4.14.0 and Requests 2.34.2. The public bucket is mutable. A failed reference-count check is a reason to inspect the inputs.

## Measurements

| Measurement | Result |
| --- | ---: |
| Valid normalized vertices matched to source | 1,249,927 / 1,249,927 |
| Maximum 3D mismatch on those vertices | 0.003597 voxels |
| Single-column interior gaps with a source position | 20,489 |
| Accepted / rejected | 17,527 / 2,962 |
| Previously valid vertices modified | 0 |
| Additional complete four-corner cells | 36,134 |
| Published / predicted original 4× support | 19,554,616 / 19,554,616 |
| Mismatches with published support | 0 / 22,020,768 |
| Predicted support after repair | 20,132,760 |
| Predicted gain / loss | 578,144 / 0 |

For the 4× check, extend validity by one vertex using edge replication, require all four corners, repeat each cell four times per axis and remove two outer samples per side. The baseline was compared position by position with the published 2.4 µm grid. The gain is a geometric prediction under that rule. It does not imply that ink, letters or readings have been recovered.

### Hidden-coordinate comparison

To measure error where a reference exists, hide whole columns seven places left of each of the 43 affected columns. Keep the earlier flattened input available, as in the intended repair. Score both methods at the **same** 20,475 accepted positions out of 23,884 formerly valid hidden positions. The remaining 3,409 were left unscored. Error is Euclidean distance to the withheld normalized vertex, in input voxels.

| Method | Mean | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Horizontal midpoint | 0.471535 | 0.339087 | 1.400781 | 2.394015 |
| Earlier source | 0.0000504 | 0 | 0.000488 | 0.002013 |

This tests consistency between two processing stages of one surface. It is not independent CT ground truth or a direct benchmark of the published post-resampling workaround. The actual missing coordinates have no normalized ground truth. In the July 1 replacement the maximum isolated gap count per column was two, below the recurrence criterion. Its shape also fails the June pairing check. No performance claim extends to other scrolls.

Safety checks cover wrong orientation, a shifted source, the wrong generation, wider holes, boundaries, sharp steps, isolated defects, unchanged original vertices and repeat application on the June pair. Prefer the newer mesh when available. The use case is retaining the existing June UV lattice in a pipeline that depends on it.

## Provenance and prior work

- [ScrollPrize/villa issue 2923](https://github.com/ScrollPrize/villa/issues/2923) records the original report and linear workaround by apoorvdarshan, the recurrence analysis by Tommy1er, and the follow-up identifying the normalized source and correcting the count to 43. The discussion also raises the idea of source-backed repair. Those observations and the resampling explanation predate this code.
- The contribution here is the tested grid correspondence, guarded transfer before resampling, provenance mask, same-support holdout comparison and measured change in predicted support.
- [Tifxyz format](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/lasagna/tifxyz_format.md) and [official data and citation instructions](https://scrollprize.org/data#how-to-cite).
- Data from Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge.
- [Public data bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/) under `PHercParis4/segments/`. June `20260623143441-w038-045/mesh/` uses `intermediate/tifxyz_flattened/`, `intermediate/tifxyz_normalized/` and `20260623143441-on-20260411134726-2.4um.tifxyz/`. July `20260701183126-w038-045/mesh/` uses only `intermediate/tifxyz_normalized/`. Each grid uses x.tif, y.tif and z.tif.

MIT applies to original code and documentation. Scans and meshes remain subject to the [data terms](https://scrollprize.org/data#licenses), generally CC BY-NC 4.0. No input meshes or derivative coordinates are distributed.
