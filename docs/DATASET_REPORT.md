# Dataset report

## Scope and provenance

The repository contains one local COCO-format export in dataset/train, dataset/valid, and dataset/test. Its source metadata says “Exported from roboflow.ai”, version 2, year 2022, with date_created 2022-08-30T15:10:59+05:30. The contributor is blank and the source URL ends in /object-detection/undefined.

All three JSON files contain a license entry named CC BY 4.0. This is recorded metadata, not independently verified provenance or a completed attribution record. Recover the actual project, creator, version, and attribution information before redistributing the dataset. Do not infer that the dataset's license automatically licenses the project code.

Five video-like filename prefixes are present. A single export may aggregate multiple sources, so the original number of source datasets remains unknown.

Sources: [train annotations](../dataset/train/_annotations.coco.json), [validation annotations](../dataset/valid/_annotations.coco.json), [test annotations](../dataset/test/_annotations.coco.json).

## Size and class distribution

| Split | Images | Objects | Images with no annotations |
|---|---:|---:|---:|
| Train | 2,634 | 31,905 | 1 |
| Validation | 966 | 13,450 | 3 |
| Test | 458 | 6,222 | 4 |
| Total | 4,058 | 51,577 | 8 |

All image records declare width 640 and height 480. These are metadata dimensions; decoded image dimensions were not checked. All annotations have iscrowd=0.

| ID | Category | Train objects | Validation objects | Test objects |
|---|---|---:|---:|---:|
| 0 | vehicles (grouping entry) | 0 | 0 | 0 |
| 1 | big bus | 433 | 273 | 110 |
| 2 | big truck | 1,822 | 1,162 | 648 |
| 3 | bus-l- | 390 | 8 | 0 |
| 4 | bus-s- | 120 | 12 | 16 |
| 5 | car | 19,083 | 8,537 | 4,021 |
| 6 | mid truck | 359 | 257 | 87 |
| 7 | small bus | 191 | 49 | 23 |
| 8 | small truck | 3,294 | 1,721 | 827 |
| 9 | truck-l- | 1,701 | 433 | 144 |
| 10 | truck-m- | 2,760 | 629 | 283 |
| 11 | truck-s- | 1,111 | 221 | 31 |
| 12 | truck-xl- | 641 | 148 | 32 |

Cars comprise approximately 59.8% of training objects, 63.5% of validation objects, and 64.6% of test objects. Aggregate object counts therefore emphasize car performance. Report per-class results and support counts.

The test split cannot establish bus-l- performance because it contains no annotated examples. Its recall/AP must not be described as a reliable measured class score. Several other categories have very few examples. Labels such as big bus versus bus-l- may have source-specific definitions; do not merge them without the labeling specification.

## Structural audit results

Read-only checks on 2026-12-19 found:

| Check | Result across all three splits |
|---|---|
| Missing referenced image files | 0 |
| Extra unreferenced JPEGs in split folders | 0 |
| Duplicate image IDs within a split | 0 |
| Duplicate annotation IDs within a split | 0 |
| Annotation references to unknown image IDs | 0 |
| Annotation references to unknown category IDs | 0 |
| Category-0 annotations | 0 |
| Boxes with wrong length or non-positive width/height | 0 |
| Negative box origins or boxes beyond declared image bounds | 0 |
| Area inconsistent with box width × height | 0 |
| Duplicate JPEG byte content, within or across splits | 0 groups |
| Duplicate filename stems after stripping .rf.<export-id> | 0 groups |

Bounds and area checks used a 0.01 tolerance for arithmetic comparisons. IDs were checked within their respective COCO files; independent splits can reuse numeric IDs legitimately.

The byte-content check computed SHA-256 for all 4,058 referenced images. Unique byte content does not rule out visually similar frames, recompressed duplicates, or duplicate pixels with different metadata.

## Shared source-video groups

The following groups are inferred from the filename prefix before the frame number:

| Apparent source video | Train images | Validation images | Test images |
|---|---:|---:|---:|
| adit_mp4 | 1,025 | 488 | 226 |
| aditganteng_mp4 | 453 | 129 | 65 |
| malam_04112021_mp4 | 429 | 127 | 63 |
| pagi_16112021_mp4 | 471 | 147 | 66 |
| siang_15112021_1_mp4 | 256 | 75 | 38 |

**All five groups span all three splits.** Sorting numeric frame suffixes within each group found **1,781 adjacent pairs with consecutive numbers assigned to different splits**. This is a pair count, not a count of unique affected images.

For example, adit_mp4 frame 3 is in training, frame 4 in validation, frame 5 in test, and frame 6 in training. These names strongly suggest temporal relatedness, but original videos and frame extraction intervals were not available to confirm timing.

The split therefore does not provide a held-out source-video assessment. Similar backgrounds, viewpoints, and nearby appearances can make validation/test results optimistic for new videos. The magnitude of this effect has not been measured.

## Label-head mismatch

The actual annotations use IDs 1–12, with ID 0 reserved by the detector for background. A new correctly configured model for these labels would ordinarily use 13 outputs including background. Current notebook constructors and model_layers.txt show 14 outputs. Class-name lists only cover IDs 0–12.

Consequences: an unused output class exists; a prediction of label 13 can exceed the visualization label list. This audit does not establish whether such a prediction occurred. Do not simply change the head size while loading current 14-output checkpoints; resolve checkpoint compatibility and mapping deliberately.

## What remains to check

1. Decode all images and verify pixel dimensions and corrupt-file handling.
2. Review representative annotations visually, including the eight empty images; empty images may be valid negatives or missing labels.
3. Check perceptual similarity and temporal overlap beyond byte identity.
4. Recover dataset origin, class definitions, attribution, and split-generation method.
5. Assess diversity in camera location, weather, lighting, occlusion, and object size.
6. Design an additional source-disjoint evaluation set, with adequate class coverage.

Do not move already-trained-on images into a new “test” split and call it unseen evaluation. Existing checkpoints have already learned from those images. A genuinely held-out assessment requires unseen data, or a new training run under a revised group-based split.

## Audit method for reproduction

Parse each _annotations.coco.json. Build image-ID and category-ID lookup tables; validate annotation references, IDs, bbox length and positive extents, declared image boundaries, and bbox area. Count objects per category and images without annotations. Compare referenced filenames against split JPEG inventories.

Hash each referenced JPEG with SHA-256 and group by digest. Independently strip the .rf.<export-id> filename segment to check repeated source stems. Extract video prefixes and numeric frame suffixes, group by video, then compare split assignments and consecutive frame-number pairs. This audit used read-only PowerShell JSON parsing and file hashing; it did not execute notebook code or modify annotations.
