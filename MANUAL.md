# AI or Real? Lab manual

## Goal

By the end of the lab you will have an agreement report, a documented human reference, a ViT trained on the class data, and a comparison with an OpenAI classifier on the same held-out items. You will also be able to score a new image and explain the limits of doing so.

The seminar study asks whether coders **perceived the visual content of a TikTok video as AI-generated**. They watched the whole video and could use motion, scene changes, and disclosures shown in the clip. This lab uses a single midpoint image per video. The models estimate agreement with the class judgments from less information than the coders saw. A prediction does not establish a video's production history.

## 1. Set up on JupyterHub

1. Start a **CPU workspace** and clone the GitHub repository in the JupyterLab terminal.
2. Open [00 Setup](00_setup.ipynb) from JupyterLab and run all cells. This checks the course release at `/models/teaching/ai-or-real-v1` and copies the input JSON and frozen test IDs into `~/ai-or-real-course/v1`. The course release is read-only. Each workspace writes to its own directory.
3. Keep the notebook files in the cloned directory so they can find `local-settings.toml` if you create one. By default you can start without this file. To override a setting such as the number of epochs, copy [local-settings.example.toml](local-settings.example.toml) to `local-settings.toml` and edit the copy. Git ignores the copy.
4. Keep PyTorch from the server image. Notebook 00 installs only missing packages. If newly installed packages are missing from other kernels, restart that kernel and rerun its setup cells.

Every notebook starts with the class path and your private working path. The default flow uses all the released study data and an existing GPU-trained class model as a fallback for evaluation and single-image scoring.

## 2. Measure agreement before discussing cases

Run [08 Agreement](08_agreement.ipynb). The input is the ordinary study **Export**, with the latest independent response for each coder–video pair. The release replaces coder identifiers with stable pseudonyms. Read both rows of the final summary.

| Field | Scale | Measure |
| --- | --- | --- |
| `ai_generated` | `yes`, `no` | Nominal Krippendorff’s α |
| `extend` | Ordered responses `"1"` through `"5"` | Ordinal Krippendorff’s α |

Notebook 08 reports the number of coders, contributing videos, and overlap for each field. An item contributes to overlap if at least two people answered that field. Compare both reports before drawing conclusions about agreement.

Explain the distinction between α and unanimity. α adjusts for agreement expected from the observed ratings and ordinal α also uses the ordering of the scale. The unanimity fraction only asks whether everyone who responded to an item gave the same answer. Use the disagreement table to identify cases for discussion. The reported agreement always comes from independent ratings.

## 3. Review differences and export the human reference

Run [09 Review and gold](09_review_and_gold.ipynb). Inspect each shortlisted item's yes/no count and the distribution of ordinal responses. Discuss which codebook evidence could explain the disagreement. For a live adjudication, someone with reviewer access opens **Services → Annotation Studies → AI or Real? → Review**, replays the complete video, discusses the case and saves the decision in the service. When discussing a decision, cite observable evidence and record what the group agreed to.

The teaching run reproduces the release's **binary majority-assisted reference**. It uses adjudicated labels or consensus when available. For other items it requires at least three eligible binary votes and a strict majority. Ties remain unresolved. The gold manifest reports how many items were included through each rule. A joint dashboard disagreement can arise from either field. The binary majority rule does not resolve the five-point answer.

Notebook 09 checks that the two exports refer to the same original rating records. It saves the selected labels to `reference/gold.jsonl` and records statuses, counts, and input hashes in `reference/manifest.json`. Inspect the manifest along with the gold file. A reference can be complete for the binary task while disagreements remain on the ordinal field.

For an authorized new review round, use a fresh private `work_dir` and run setup there. Export the updated final JSON from Review and place it in that directory's `inputs/` as `ai-or-real-adjudicated-live.json`. Keep the original regular export alongside it. If independent submissions changed, the instructor must provide a matching updated regular export. Preserve the existing split for a comparable rerun, then regenerate the gold reference and rerun ViT and evaluation against that exact file. The default held-out split expects all original reference IDs. If a stricter rule drops some labels, plan and document how to assess that subset before running the models. Keep any re-analysis separate from the released class results.

## 4. Prepare the visual inputs and reserve the test videos

Run [10 Frames and split](10_frames_and_split.ipynb). It verifies the frame hashes, creates an image index in your work directory, and checks that the fixed split covers the labeled items. There are 60 training, 20 validation, and 20 test videos. Each video's original study ID is preserved. The notebook keeps every video in one partition.

The frame time is half the duration reported by FFprobe. FFmpeg decodes a frame at that time, fits it within 768 × 768 pixels while preserving its aspect ratio, and saves a JPEG. The class release already contains these images. Set `REEXTRACT = True` in Notebook 10 to reproduce them from the registered videos. Re-extraction checks the original file against the study's registered content hash before using it. Keep the original test IDs even if you experiment with a different preprocessing method.

Training updates the weights. Validation helps select an epoch or setting. Test is for the final comparison. Use training or validation examples when developing a prompt. Repeatedly choosing prompts or model settings from the test results turns the test set into development data.

## 5. Use OpenAI as a zero-shot baseline

Open [11 OpenAI](11_openai.ipynb) and read the supplied prompt and structured `yes`/`no` schema. The same test images are used by both classifiers. The prompt does not include coder decisions, class labels for the examples, or videos outside the held-out list. The class recording is available in Notebook 12 by default, so everybody can compare results without an API key.

To make live requests, confirm that your project is approved to process these frames. Copy the example settings to the ignored `local-settings.toml`, set `run_openai = true`, and choose the model ID available to your API project. Rerun Notebook 11 from the top. Enter your key at the hidden prompt, or use an environment variable that your kernel already has. Never paste a key into a cell, notebook output, or Git commit. The live notebook checks access before the batch and saves the requested model, prompt, frame manifest hash, returned model IDs, and row-level failures. If the preflight returns a 404, check the exact model ID and your project’s access. A new complete run can replace the recorded OpenAI baseline in the evaluation notebook.

The images go to the configured OpenAI API during a live run. Setting `store=False` is part of the request configuration. Follow the data-handling rules of your course and API project.

## 6. Fine-tune ViT locally

Open a GPU workspace if available, then run [14 ViT](14_vit.ipynb). You can close the CPU workspace through the Hub control panel when switching. The notebook loads the pretrained ViT weights and image processor from the server model mount, initializes a classifier for `yes` and `no`, and updates model weights on training images. The default run is one epoch with a small batch. It can also run on CPU, with slower training.

### Class weights and augmentation

The notebook starts from the shared pretrained ViT checkpoint. During fine-tuning, the loss also uses class weights by default. These weights are a separate setting from the pretrained parameters. They are computed only from the training labels as `N / (K × class count)`, where `N` is the number of training images and `K` is the number of labels. A rare-class mistake contributes more to the loss per image. The test-set class balance and the evaluation metrics stay as observed.

Try these `local-settings.toml` settings while keeping the split and seed fixed.

| Trial | `vit_class_weights` | `vit_augmentation` |
| --- | --- | --- |
| Unweighted baseline | `false` | `false` |
| Class weighting only, the default | `true` | `false` |
| Class weighting plus light augmentation | `true` | `true` |

Augmentation changes brightness and contrast by up to 5% on randomly perturbed training images. The preview shows what that can look like. Validation and test frames are unchanged. Cropping, mirroring, or strong color changes can alter study cues such as text and visual artifacts. Change one setting at a time and inspect validation macro-F1 and per-class errors. Save the held-out comparison for the selected setting. [Torchvision ColorJitter](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.ColorJitter.html)

Training loss measures fit to the training labels during optimization. Validation macro-F1 is used to choose the epoch. After choosing it, the notebook predicts every test item and saves weights, processor configuration, predictions, and the settings used for that run. Use the same split and documented settings when you rerun it. To compare several settings fairly, choose among them with validation before reading the test results.

Notebook 14 prints the run location under `~/ai-or-real-course/v1/vit-runs/`. Notebook 12 and Notebook 15 discover your latest saved run. If the GPU is busy, the previously trained class model remains available through the class release.

## 7. Evaluate and interpret the comparison

Open [12 Evaluation](12_evaluate.ipynb). It uses your saved runs when available and labels recorded class runs explicitly. Both methods are evaluated on the frozen test IDs and joined by original study item ID. With the default settings, 20 whole-video judgments are available for comparison.

- **Coverage** is the fraction of reference items with a valid prediction.
- **Accuracy** gives credit only to correct predictions and divides by all scorable reference items.
- **Macro-F1** averages F1 across the classes represented in the reference, so a less frequent class contributes as much to that average as the more frequent class.
- **Confusion matrix** rows are the reference labels and columns are predicted labels. The last column shows missing or invalid predictions. Sum a row to get that class's test support.
- **Common coverage** uses the subset where every method made a valid prediction. Compare it with the full-test result to see whether failures changed the comparison.

Look at the per-class metrics and error table. The image gallery shows up to four distinct wrong-label cases, with the midpoint frame, human reference, and each available model prediction. Use the test split's majority-label rate as a simple descriptive comparison. Check whether a model often predicts the dominant class. Discuss at least one error where the available frame may have omitted evidence and one where the classifier appears to have misread the frame. The test set is small and the reference records perceived generation. Report the test size, support, coverage, model versions, frame rule and reference construction alongside scores.

## 8. Score another image

Run [15 Score an image](15_score_image.ipynb). Choose **Upload image** to open the file picker. For drag-and-drop or clipboard paste, choose **Paste or drop image**. Click the drop area before pressing Ctrl+V or Cmd+V. If JupyterLab was already open when Notebook 00 installed the extension, reload the browser tab and rerun Notebook 15. The standard file picker also works in a tab that has yet to load the paste widget. You can also choose **Corpus image ID** and enter an exact `Image ID` from the seminar's `images.csv`; a study video ID selects its frozen midpoint frame. IDs remain strings. The widget shows the selected image and the binary ViT result. It uses your saved ViT when available, otherwise the released class checkpoint.

For a side-by-side GPT result, set `enable_gpt_image_widget = true` in your local settings, rerun the notebook, and then select **Also send this image to OpenAI** before pressing **Score image**. The checkbox controls the selected image only. For an exploratory upload, the two predictions are model outputs without a reference label and do not enter the test metrics. The ViT probability is its softmax output; it has not been calibrated as a probability of actual AI generation.

### Explain an individual ViT prediction

Select **Explain the ViT prediction** in Notebook 15. The notebook masks one tile at a time in the resized model input, using the image's mean color as the replacement. It measures the change in the score for the label chosen on the original image. The **Pro** panel boxes up to three regions where masking lowered that score. The **Con** panel boxes up to three regions where masking raised it. Each box gives the score change after masking in percentage points. Very small changes below 0.1 points are omitted. [Occlusion method](https://captum.ai/api/occlusion.html)

Take a ViT error from Notebook 12 and score its `item_id` in Notebook 15 with the same model. Compare it with a correct case. Inspect whether the strongest tiles contain the subject, a watermark, subtitles, or background. Check the original video if the frame omits relevant context. The highlighted regions can suggest what to investigate. Its result depends on the mask and grid, and it does not establish a video's production history or explain GPT's decision.

## 9. Share code and results responsibly

The GitHub repository is for notebooks, documentation, and the example settings file. The JupyterHub class bundle contains the real exports, source mappings, frame images, and recorded predictions and weights. Keep them on the course server. A corpus ID can identify a real post. A stable coder pseudonym also remains linkable across items, so keep item-level rating tables private.

When contributing code, use **Edit → Clear Outputs of All Cells**, then review the diff before pushing. Check notebook metadata, cell outputs and attachments as well as visible prose. The repository ignores local settings, generated outputs and other new paths by default. When preparing a report for an outside audience, share aggregate results and methodological detail at the level approved for the course. Use screenshots only after checking for real images, visible IDs, coder information and credentials.
