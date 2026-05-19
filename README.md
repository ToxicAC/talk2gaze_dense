# Talk2Gaze-Dense

This folder contains an independent Talk2DINO-style branch for gaze prediction.

Compared with `gaze_text_align/`, the focus here is not only semantic label prediction. We instead learn a text query from SemGaze labels, align it with Gazelle head-conditioned dense features, and use the resulting text-guided response map as:

- training-time dense supervision
- oracle correction for analysis
- teacher signal for student distillation

The main practical target is `T3_student_text_distill`: train with text, infer with `image + head bbox` only.

The full Chinese documentation, experiment ordering, Mermaid diagram, commands, and caveats are in [README_CN.md](./README_CN.md).

