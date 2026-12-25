# OV-Augment-US

Controlled experimental study of conventional and generative data augmentation (`A0`, `A0-R`, `A1`, `A2`, `A3-R`, `A3`, `A4`, `A5`, and `100%` real reference) for 5-class ovarian ultrasound classification (`ucimachinelearning/ovarian-ultrasound-image-dataset`) across `TinyCNN2D` and ImageNet-pretrained `ResNet-18`.

## Benchmark Scope
- No patient identifiers are present in the public dataset; exact-byte duplicates (`6,876 → 2,284` unique images) are deduplicated and clustered into `923` derived flip/rotation/near-duplicate families before splitting (`70%` train / `15%` val / `15%` test, plus a fixed `25%` subset of train).
- This is an **exploratory image-level (derived-family-grouped) benchmark**, not unseen-patient validation.

