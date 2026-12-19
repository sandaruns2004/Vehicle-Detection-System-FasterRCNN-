# File guide and connections

Paths below are relative to the repository root. Cell references use one-based stored positions.

## Main notebook map

| File | Inputs | Work performed | Outputs / consumers |
|---|---|---|---|
| [model.ipynb](../notebooks/archive/model.ipynb) | Local dataset, torchvision pretrained detector | Dataset adapter; 14-output head; freeze/unfreeze setup; ten-epoch Adam training | Original fasterrcnn_resnet50_fpn.pth; consumed by testing.ipynb and version_2.ipynb |
| [testing.ipynb](../notebooks/archive/testing.ipynb) | Original checkpoint; local dataset; example path z.jpg | Original-model custom test metric, parameter inspection, plotting | Saved test score and plots; z.jpg is absent from current root |
| [version_2.ipynb](../notebooks/archive/version_2.ipynb) | Original checkpoint and dataset at Colab Drive paths | Two four-epoch stages for v2, then deeper four-epoch fine-tuning for v3 | Writes v2 twice and v3 once; v3 feeds version_3.ipynb |
| [version_3.ipynb](../notebooks/archive/version_3.ipynb) | Local v3 checkpoint and dataset | Tests v3; four more training epochs; validation and test4.jpg visualization | Writes v4, which feeds version_5.ipynb |
| [version_5.ipynb](../notebooks/archive/version_5.ipynb) | Colab Drive v4 and dataset; Drive mount | Three four-epoch stages; custom validation precision/recall; attempted PR sweep | Writes v5 twice and v6 once; v6 feeds version_6.ipynb |
| [version_6.ipynb](../notebooks/archive/version_6.ipynb) | Local v6 checkpoint, dataset, test4.jpg | Test-only evaluation and prediction visualization | Saved custom test metrics and plots; no training stage |
| [Scratch.ipynb](../notebooks/archive/Scratch.ipynb) | Pretrained ResNet-50; undefined train_dataloader | Hand-written backbone, RPN, anchors, proposals, ROI pooling, head, loss sketches | Saved NameError; no demonstrated checkpoint output |

## Dependency diagram

```mermaid
flowchart TD
    D["dataset: train / valid / test"] --> M["model.ipynb"]
    P["torchvision pretrained Faster R-CNN"] --> M
    M --> B["original .pth"]
    B --> T["testing.ipynb"]
    B --> V2["version_2.ipynb"]
    V2 --> C2["v2 .pth: saved twice"]
    V2 --> C3["v3 .pth"]
    C3 --> V3["version_3.ipynb"]
    V3 --> C4["v4 .pth"]
    C4 --> V5["version_5.ipynb"]
    V5 --> C5["v5 .pth: saved twice"]
    V5 --> C6["v6 .pth"]
    C6 --> V6["version_6.ipynb"]
    D --> T
    D --> V2
    D --> V3
    D --> V5
    D --> V6
    S["Scratch.ipynb: incomplete separate experiment"]
```

The notebook names are not a one-to-one mapping to checkpoint names. The absence of version_4.ipynb is explained by v4 being saved inside version_3.ipynb.

## Checkpoint inventory

| Filename | Bytes | Save source | Interpretation |
|---|---:|---|---|
| fasterrcnn_resnet50_fpn.pth | 165,978,196 | model.ipynb, cell 11 | Original trained state dictionary |
| fasterrcnn_resnet50_fpn_v2.pth | 165,979,528 | version_2.ipynb, cells 13 and 16 | Later save replaces earlier v2 at the same path |
| fasterrcnn_resnet50_fpn_v3.pth | 165,979,528 | version_2.ipynb, cell 21 | Adds deeper backbone fine-tuning |
| fasterrcnn_resnet50_fpn_v4.pth | 165,979,093 | version_3.ipynb, cell 13 | Continues v3 fine-tuning |
| fasterrcnn_resnet50_fpn_v5.pth | 165,979,528 | version_5.ipynb, cells 12 and 15 | Later save replaces earlier v5 at the same path |
| fasterrcnn_resnet50_fpn_v6.pth | 165,979,528 | version_5.ipynb, cell 19 | Latest named checkpoint, not a proven best checkpoint |

Save calls use model.state_dict(). They do not include optimizer/scaler state, epoch number, dataset identity, label mapping, environment versions, or metrics. Trainability flags are not a reliable part of this saved state-dictionary history. Local files were inventoried but not deserialized; equivalence to historical Colab outputs remains unverified.

## Dataset and supporting files

| File / directory | Purpose and status |
|---|---|
| dataset/train/ | Training JPEGs and _annotations.coco.json |
| dataset/valid/ | Validation JPEGs and _annotations.coco.json |
| dataset/test/ | Test JPEGs and _annotations.coco.json; repeatedly evaluated during experiments |
| Each _annotations.coco.json | images, annotations, categories, export information, and license metadata; see dataset report |
| test1.jpg–test4.jpg | Four standalone example images; no corresponding ground-truth annotations found in root |
| model_layers.txt | Parameter names, trainable flags, and shapes from an unspecified runtime state; confirms a recorded 14-output classifier and 56-output box regressor |
| README.md | Existing project overview; says model.ipynb only loads/inspects a model, but that notebook trains it; omits later experiment history |
| .gitattributes | Configures .pth and .jpg for LFS; this alone does not verify historical LFS storage or remote availability |
| .ipynb_checkpoints/Untitled-checkpoint.ipynb | Empty notebook with zero cells; tracked editor artifact |
| .vscode/extensions.json | Recommends codeium.codeium; editor convenience, not an ML runtime dependency |
| .git/ | Repository metadata/history; not application input |
| docs/ | This audit's new Markdown documentation |

## Reading or running the project later

Read model.ipynb, then version_2.ipynb, version_3.ipynb, version_5.ipynb, and version_6.ipynb to follow the experiment sequence. testing.ipynb explains the original evaluation; Scratch.ipynb is optional historical exploration.

Do not use “Run All” as a harmless inspection step: training cells execute and save cells overwrite checkpoint paths. Local and Colab notebooks also require different path setups. A future standalone inference entry point should load the selected checkpoint without running training.

The repeated dataset adapter and evaluation functions should eventually move into shared Python modules. Preserve original notebooks as historical evidence when doing that refactor.


## Reorganized paths

Notebook table names above now resolve under notebooks/archive/. Checkpoints are in models/; sample images are in examples/. Shared inference lives in src/vehicle_detection/ and app/streamlit_app.py is the initial dashboard. The original file-role descriptions remain historical evidence. See REPRODUCIBILITY.md for current commands.
