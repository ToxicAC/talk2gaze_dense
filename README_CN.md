# Talk2Gaze-Dense：基于 Talk2DINO 思路的文本-注视 dense alignment

## 1. 这条分支和 `gaze_text_align/` 的区别

`gaze_text_align/` 当前主线更偏向：

- semantic head
- semantic label prediction
- optional semantic correction

而 `talk2gaze_dense/` 的重点不是只预测一个语义 label，而是学习：

- CLIP text query
- Gazelle / DINOv2 head-conditioned dense feature
- 二者在空间上的 dense alignment

也就是说，我们希望文本不仅告诉模型“看的是谁/什么”，还要在空间上生成一张 **text-guided gaze response map**，记作 `S_text`，让这张 map 在真实注视目标附近响应更高。

这条分支更接近 Talk2DINO 的核心思想：

- 文本 embedding 先通过一个 learned mapping 映射到视觉 dense feature 空间
- 然后与每个 spatial position 的视觉特征做 cosine similarity
- 得到一张可监督的 dense similarity map

## 2. 当前主线目标

本分支的研究目标是：

1. 保留 Gazelle / Gaze-LLE 的主分支，让它继续从 `image + head bbox` 学习 gaze heatmap。
2. 使用 SemGaze 提供的 gaze target semantic label 构造文本 prompt。
3. 用 frozen CLIP text encoder + adapter 得到文本 query。
4. 用文本 query 与 `F_head` 做 dense alignment，得到 `S_text`。
5. 训练时把 `S_text` 作为辅助监督或 teacher。
6. 推理阶段默认仍然只用 `image + head bbox`，不需要 GT label text。

## 3. 核心结构

### 3.1 图像分支

`image + head bbox -> DINOv2 / Gazelle -> F_head -> H_main`

- `F_head` 是 Gazelle head-conditioned dense visual feature
- `H_main` 是 Gazelle 主分支预测的 gaze heatmap

### 3.2 文本分支

`semantic label -> prompt -> CLIP Text Encoder -> Text-to-Gaze Adapter -> q_text`

- `q_text` 是文本 query
- 它不包含坐标文本，不包含 raw x/y，不包含真实距离数字

### 3.3 Dense alignment

`q_text x F_head -> S_text`

更具体地说：

- 先把 `F_head` 通过 `W_v` 投影到文本对齐空间
- 再和 `q_text` 做 cosine similarity
- 得到 `S_text[h, w]`

`S_text` 不是 segmentation mask，也不是真实语义分割结果。  
它是一个 **learned text-guided gaze response map**，表示“当前文本 query 对应的注视目标，在这张 gaze-conditioned dense feature 上哪里更像它”。

### 3.4 Teacher / Student

- teacher: `GT semantic label -> q_text -> S_text`
- student: `F_head -> S_student`
- distillation: `S_student` 学习 `S_text`
- final: `H_final = H_main + alpha * S_student`

其中：

- `alpha` 初始化必须为 `0`
- 这样训练初期 `H_final` 退化为 `H_main`
- 不会一开始就破坏 Gazelle baseline

## 4. Mermaid 结构图

```mermaid
flowchart TD
    A[image + head bbox] --> B[DINOv2 / Gazelle]
    B --> C[F_head]
    C --> D[H_main]

    E[semantic label] --> F[prompt]
    F --> G[CLIP Text Encoder]
    G --> H[Text-to-Gaze Adapter]
    H --> I[q_text]

    C --> J[DenseAlignmentHead]
    I --> J
    J --> K[S_text]

    K --> L[teacher supervision by H_gt]

    C --> M[StudentCorrectionHead]
    M --> N[S_student]
    K --> O[distillation]
    N --> O

    D --> P[logit fusion]
    N --> P
    P --> Q[H_final = H_main + alpha * S_student]

    R[inference: image + head bbox only] --> B
```

## 5. 训练目标

总损失写成：

`L = L_gaze + lambda_dense * L_dense + lambda_contrast * L_contrast + lambda_struct * L_struct + lambda_distill * L_distill`

其中：

- `L_gaze`：主 gaze heatmap loss
- `L_dense`：让 `S_text` 对齐 GT gaze heatmap
- `L_contrast`：pooled visual feature 和 text query 的对比损失
- `L_struct`：借鉴 MVP 的结构一致性约束
- `L_distill`：让 `S_student` 学习 `S_text`

## 6. 为什么不把坐标写进文本

这点是这条分支的一个硬约束。

我们不把坐标写进 CLIP prompt，原因有三点：

1. CLIP 对 raw coordinate 这种连续数值空间并不擅长。
2. 如果写入 `x=0.73, y=0.42` 之类文本，会造成明显的 GT 信息泄漏。
3. 我们真正想测试的是“语义文本能否帮助 gaze dense alignment”，而不是让文本直接抄答案。

所以本分支默认只允许：

- object semantic label
- gaze-relation wording
- 可选 coarse relation token ablation

不允许：

- raw x/y
- pixel location
- head bbox coordinate
- distance number

如果要用几何信息，也只能作为：

- coarse bin
- learnable token
- ablation

而不是主方案。

## 7. Prompt 模板

默认模板如下：

- `the queried person is looking at a {label}`
- `a gaze target of {label}`
- `the attended object is {label}`
- `the object being looked at is {label}`

支持三种 `prompt_mode`：

- `object_only`
- `gaze_relation`
- `mixed`

其中：

- `object_only` 只用 `a gaze target of {label}`
- `gaze_relation` 只用 `the queried person is looking at a {label}`
- `mixed` 对多个模板的 CLIP embedding 取平均

## 8. 数据要求

本分支直接复用已经处理好的 SemGaze JSON，不重新写复杂预处理。

需要以下文件：

- `train_semgaze_preprocessed.json`
- `val_semgaze_preprocessed.json`
- `test_semgaze_preprocessed.json`
- `vocabulary_semgaze.json`
- `clip_semantic_text_embeddings.pt`

Dataset 每个 sample 至少返回：

- `image`
- `image_path`
- `head_bbox`
- `head_bbox_norm`
- `gaze_heatmap`
- `gaze_points_norm`
- `semantic_label`
- `semantic_label_id`
- `semantic_multi_label_ids_eval`
- `prompt_texts`
- `is_other`

其中：

- train / val 通常只有一个 gaze point
- test 保留多个 gaze points，用于 `Avg L2 / Min L2`
- `semantic_multi_label_ids_eval` 用于 `MultiAcc@1` 一类的多标签评估扩展
- `other` 逻辑沿用当前清洗后的 SemGaze 版本

## 9. 三种主模式

### 9.1 `mode=baseline`

只训练 Gazelle 主分支：

`L = L_gaze(H_main, H_gt)`

这一步的目的不是做新方法，而是确认：

- 新文件夹
- 新 dataset wrapper
- 新训练脚本

不会把原始 Gazelle baseline 跑偏。

### 9.2 `mode=text_dense_aux`

这是 `T1` 的主逻辑。

流程：

- `label -> prompt -> CLIP -> adapter -> q_text`
- `q_text x F_head -> S_text`

训练时：

- `H_main` 仍然是主预测
- 文本只进 loss，不直接参与 `H_final`

也就是说：

- 文本在训练期辅助主分支
- 推理期不需要 GT text

### 9.3 `mode=text_oracle_correction`

这是 `T2`。

这里我们允许使用 GT semantic label text 直接构造 `S_text`，再做：

`H_final = H_main + alpha * S_text`

这个实验的目的不是最终部署，而是回答一个更基础的问题：

如果我已经知道目标语义 label，那么 `S_text` 本身有没有纠偏潜力？

所以：

- `T2` 必须明确标注为 `oracle`
- 不能当正式最终结果

### 9.4 `mode=student_distill`

这是最终主方案 `T3`。

训练时：

- teacher：`GT label text -> S_text`
- student：`F_head -> S_student`
- `S_student` 蒸馏 `S_text`

推理时：

- 不再需要 GT label text
- 只用 `image + head bbox`
- final correction 由 `S_student` 提供

只有当 `T3` 提升时，我们才可以说：

文本信息真的被转移到了视觉分支里，而不是只停留在 teacher text branch。

## 10. 可选 relation token，不是主方法

`T5_relation_token_ablation` 只是可选 ablation。

它只做一件事：

- 根据 head center 到 gaze point 的方向
- 离散成 8 个 coarse direction
- 用一个 learnable embedding 作为 relation token

注意：

- 不使用 distance token
- 不使用真实物理距离
- 不使用坐标文本

所以 `T5` 的作用只是验证：

“粗粒度的 head-target 方向关系”有没有额外帮助

不是主方法。

## 11. 实验顺序

建议按下面顺序跑：

1. `A`: Gazelle no text baseline
2. `T1`: object text dense auxiliary
3. `T2`: text oracle correction
4. `T3`: student distillation for text-free inference
5. `T4`: contrastive only
6. `T5`: optional relation token ablation
7. `R / L`: random / learnable embedding ablation

这条顺序的意义很重要：

- `A` 先确认 baseline
- `T1` 看 dense auxiliary 能不能真正帮主分支
- `T2` 看已知 label 的 text map 是否有纠偏潜力
- `T3` 才是最终可报告版本

## 12. 结果解释

### `T1_text_dense_aux`

这个实验回答：

文本 dense alignment 能不能作为训练期辅助监督改善 `H_main`？

如果 `H_main` 不提升，说明：

- 文本 branch 学到的 dense signal
- 没有有效迁移到主 gaze branch

### `T2_text_oracle_correction`

这个实验回答：

如果我已经知道目标语义 label，那么 `S_text` 能不能纠偏？

如果 `H_final` 相比 `H_main` 提升，说明：

- 已知语义 label 的 text map 确实有纠偏潜力

但它仍然是 oracle，不能当最终方法。

### `T3_student_text_distill`

这是最终主方案。

它回答：

- teacher text map 的信息
- 能不能通过 student distillation
- 转移到只看图像的视觉分支中

只有 `T3` 提升，并且推理阶段不需要 GT text，才是最终可以报告的方法。

### `T5_relation_token_ablation`

这个实验只验证：

- coarse head-target direction token
- 是否有额外帮助

不是主线，也不允许引入距离 token 或坐标文本。

## 13. 为什么借鉴这些工作

### 13.1 为什么借鉴 Gazelle / Gaze-LLE

Gazelle / Gaze-LLE 的启发是：

- frozen DINOv2 backbone
- head prompt
- lightweight transformer decoder

已经足以把 gaze target localization 做得很强。  
所以这条分支不应该一开始就大改主 backbone，而应该尽量保留这条强基线。

### 13.2 为什么借鉴 Talk2DINO

Talk2DINO 给我们的关键启发是：

- CLIP text embedding 可以先经过 learned mapping
- 再投影到 DINOv2 dense patch feature space
- 文本与局部视觉特征可以直接做 similarity

这正好适合我们把“gaze target semantic label”转成“text-guided dense response map”。

### 13.3 为什么借鉴 SemGaze

SemGaze 的关键价值在于：

- 它告诉我们 gaze task 不只是 `where`
- 还可以包含 `what`

也就是：

- 注视点在哪里
- 注视目标是什么

本分支不是直接复制它的 semantic classification 结构，而是利用它的 semantic label 去构建文本 query。

### 13.4 为什么借鉴 MVP

MVP 的启发不在于它的具体 view-bias 任务，而在于：

- 语言分支可以在训练阶段承载一种结构约束
- 推理时再把语言分支拿掉
- 最终只保留视觉分支

这里我们只借鉴两点：

- two-stage guidance
- similarity structure consistency

不照搬它的原始任务设定。

## 14. 运行命令

### 14.1 检查数据

```bash
python3 talk2gaze_dense/scripts/check_talk2gaze_setup.py \
  --train_json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_semgaze_preprocessed.json \
  --val_json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/val_semgaze_preprocessed.json \
  --test_json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json \
  --vocab /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/vocabulary_semgaze.json \
  --clip_text_embeddings /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/clip_semantic_text_embeddings.pt
```

### 14.2 构建 prompt cache

```bash
python3 talk2gaze_dense/scripts/build_prompt_cache.py \
  --vocab /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/vocabulary_semgaze.json \
  --clip_text_embeddings /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/clip_semantic_text_embeddings.pt \
  --prompt_mode mixed \
  --output /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/prompt_cache_mixed.pt
```

### 14.3 跑 baseline

```bash
python3 talk2gaze_dense/train_talk2gaze.py \
  --config talk2gaze_dense/configs/A_gazelle_no_text.yaml
```

### 14.4 跑 text dense auxiliary

```bash
python3 talk2gaze_dense/train_talk2gaze.py \
  --config talk2gaze_dense/configs/T1_text_dense_aux.yaml
```

### 14.5 跑 text oracle correction

```bash
python3 talk2gaze_dense/train_talk2gaze.py \
  --config talk2gaze_dense/configs/T2_text_oracle_correction.yaml
```

### 14.6 跑 student distillation

```bash
python3 talk2gaze_dense/train_talk2gaze.py \
  --config talk2gaze_dense/configs/T3_student_text_distill.yaml
```

### 14.7 评估

```bash
python3 talk2gaze_dense/eval_talk2gaze.py \
  --config ./experiments_talk2gaze/T3_student_text_distill/config.yaml \
  --checkpoint ./experiments_talk2gaze/T3_student_text_distill/checkpoints/best.pt \
  --test_json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json \
  --output_dir ./experiments_talk2gaze/T3_student_text_distill/eval_test
```

### 14.8 可视化

```bash
python3 talk2gaze_dense/visualize_talk2gaze.py \
  --checkpoint ./experiments_talk2gaze/T3_student_text_distill/checkpoints/best.pt \
  --image demo.jpg \
  --head_bboxes "120,60,180,140" \
  --output_dir outputs/talk2gaze_demo
```

## 15. 日志与指标

训练与评估阶段会保存并输出以下信息：

### Localization

- `AUC_main`
- `AvgL2_main`
- `MinL2_main`
- `AUC_final`
- `AvgL2_final`
- `MinL2_final`
- `delta_final_vs_main_MinL2`

### Text map diagnostics

- `S_text_AUC`
- `S_text_AvgL2`
- `S_text_MinL2`
- `text_pos_mean`
- `text_neg_mean`
- `text_margin`

### Student diagnostics

- `S_student_AUC`
- `S_student_AvgL2`
- `S_student_MinL2`
- `distill_loss`

### Text-visual alignment

- `contrastive_loss`
- `dense_loss`
- `structure_loss`
- `positive_similarity`
- `negative_similarity`

### Fusion

- `gate_alpha`

### Oracle flag

- `is_oracle_text_correction`

## 16. 最后两点提醒

1. `T2` 必须始终标注为 oracle  
   它只能说明“已知 semantic label 时，text map 是否有纠偏潜力”，不能作为最终部署结果。

2. 只有当 `T3` 提升时，才说明这条路线真的成立  
   因为 `T3` 才满足：
   - 训练时用文本帮助
   - 推理时不需要 GT text
   - 最终只输入 `image + head bbox`
