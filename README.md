# AI or Real? From annotation to image classification

Run the seminar's real **AI or Real?** study from independent coding to a held-out comparison of OpenAI and ViT. This repository contains the notebooks and teaching material. The JupyterHub provides the class data and cached model files separately on a read-only mount.

## Start on the seminar server

1. Open a CPU workspace in JupyterHub and open **Terminal**.
2. Clone the repository.

   ```bash
   git clone https://github.com/michaelachmann/ai-or-real-notebook-demo.git
   ```

3. Open `ai-or-real-notebook-demo/00_setup.ipynb` in the JupyterLab file browser and choose **Run All Cells**.
4. Follow the [manual](MANUAL.md). [Notebook 12](12_evaluate.ipynb) can show the recorded class comparison immediately. When you reach [Notebook 14](14_vit.ipynb), use a GPU workspace if a slot is free.

The default workflow uses the instructor's recorded OpenAI run. A live API run needs your own authorized API key and a deliberate opt-in. The local ViT and the existing OpenAI results are available without an API key.

## Notebooks

| Notebook | What you do |
| --- | --- |
| [00 Setup](00_setup.ipynb) | Copy the class inputs to your private work directory and install missing notebook packages. |
| [08 Agreement](08_agreement.ipynb) | Report nominal and ordinal Krippendorff’s α from independent ratings. |
| [09 Review and gold](09_review_and_gold.ipynb) | Inspect disputed videos and export the binary reference. |
| [10 Frames and split](10_frames_and_split.ipynb) | Verify the midpoint images and reuse the fixed 60/20/20 video split. |
| [11 OpenAI](11_openai.ipynb) | Inspect the zero-shot prompt and run the live classifier if authorized. |
| [14 ViT](14_vit.ipynb) | Fine-tune a Vision Transformer and save predictions for the test videos. |
| [12 Evaluation](12_evaluate.ipynb) | Compare performance and confusion matrices, then inspect misclassified test frames. |
| [15 Score an image](15_score_image.ipynb) | Score an upload or corpus image, inspect regions that support or oppose the ViT decision, and optionally compare GPT. |

This repo uses the actual class study and requires its JupyterHub mount. Keep study data, notebook outputs, and credentials in your private workspace. Notebook code is adapted from [fs-vsma-26](https://github.com/michaelachmann/fs-vsma-26) and distributed under the [GNU GPL v3](LICENSE).
