# Handwritten Digit Recognition

Professional Training in AI 1 final project. A PyTorch model recognizes individual handwritten digits, from 0 to 9. The Streamlit app can read a spaced row of digits from left to right.

[Open the hosted Streamlit demo](https://handwritten-digit-recognition1.streamlit.app/). Streamlit sign-in is required.

## 1. Choose and explore the dataset

The UCI *Optical Recognition of Handwritten Digits* dataset contains **5,620** labeled samples. Each sample has **64 input features**, arranged in an 8 × 8 grayscale image. Each feature is an integer from 0 to 16 that counts active pixels in a 4 × 4 block of the original 32 × 32 bitmap. The target is **one digit from 0 to 9**. [UCI dataset and citation](https://doi.org/10.24432/C50P49)

| Digit | Training | Validation | Official test |
| --- | ---: | ---: | ---: |
| 0 | 301 | 75 | 178 |
| 1 | 311 | 78 | 182 |
| 2 | 304 | 76 | 177 |
| 3 | 311 | 78 | 183 |
| 4 | 310 | 77 | 181 |
| 5 | 301 | 75 | 182 |
| 6 | 302 | 75 | 181 |
| 7 | 310 | 77 | 179 |
| 8 | 304 | 76 | 174 |
| 9 | 306 | 76 | 180 |
| **Total** | **3,060** | **763** | **1,797** |

The classes are close to balanced. View the [training examples](results/training_examples.png) to see how the low resolution compresses strokes and makes different digits look similar.

The UCI development file contains 3,823 examples from 30 people. The code reserves about 20% of each digit for validation with seed 42. The official test file contains samples from 13 other writers. Within the original development file, stratification is by digit. The project checks pixel and label ranges, divides pixels by 16, then standardizes them with the mean **0.30751** and standard deviation **0.37717** fitted on the training split alone. The saved checkpoint carries both values to the app.

## 2. Build the deep learning model

| Stage | Output shape per example |
| --- | --- |
| Input | 1 × 8 × 8 |
| 3 × 3 convolution, ReLU, 2 × 2 max pooling | 32 × 4 × 4 |
| 3 × 3 convolution, ReLU, 2 × 2 max pooling | 64 × 2 × 2 |
| Flatten, linear, ReLU, dropout at 0.20 | 64 |
| Linear classifier | 10 logits |

The [CNN](model.py) has **35,914** trainable parameters. Convolutions learn reusable features such as edges and stroke junctions. ReLU adds nonlinearity and pooling reduces the spatial resolution. Cross-entropy uses the model's raw logits and the true digit label during training. Softmax converts the logits into the class scores shown in the app.

## 3. Choose an optimizer and scheduler

The [training script](train.py) uses **AdamW** with a learning rate of **0.002**, weight decay of **0.01**, and batches of **64**. `ReduceLROnPlateau` monitors validation loss, with patience 3 and a factor of 0.5. The epoch cap is 35. Early stopping ended the run after **30 epochs**. It restored the checkpoint from **epoch 22** after eight epochs without a validation loss improvement larger than 0.0001.

## 4. Plot and interpret training and validation loss

View the [two loss curves on one graph](results/loss_curves.png) and the [per-epoch history](results/history.csv). Both losses dropped sharply in the first five epochs. At epoch 22, training loss was **0.0046** and validation loss was **0.0258**. After that, training loss continued falling while validation loss fluctuated above its minimum. This modest late gap suggests some overfitting and explains the choice to restore epoch 22.

## 5. Evaluate once on the official test set

| Metric | Score |
| --- | ---: |
| Accuracy | **98.61%** |
| Macro precision | **98.64%** |
| Macro recall | **98.60%** |
| Macro F1 | **98.61%** |

The checkpoint got **1,772 of 1,797** test images right. In the [confusion matrix](results/confusion_matrix.png), rows are true labels and columns are predictions. The largest individual error pair is true **8** predicted as **9**, with five images. Macro scores give equal weight to each digit. The [evaluation results](results/metrics.json) include each class's support and scores.

## 6. Run the Streamlit app

On this computer, open the [local demo](http://127.0.0.1:8501), or double-click [launch_demo.cmd](launch_demo.cmd) to start it. Choose a held-out example or upload a PNG, JPEG, or WebP containing one row of handwritten digits on a plain background. Leave a visible gap between adjacent digits. The app separates the image at the gaps, scales each digit to an 8 × 8 grid, and joins the predictions from left to right. Try [demo_digit.png](demo_digit.png) for a single digit or [demo_multiple_digits.png](demo_multiple_digits.png) for the sequence **427**.

For uploads, when the CNN's top two scores are less than 10 percentage points apart, the app also compares that digit with its five closest training images. A majority of at least three examples decides the label. The app shows the number of examples that agreed when it uses this check. Try [81467025](demo_digits_81467025_tight.png) to see it on the final digit.

The **Model results** tab shows the CNN's held-out metrics. The app loads [digit_cnn.pt](results/digit_cnn.pt) and runs inference on CPU.

The official test figures are for UCI images. Upload performance can vary with handwriting, image cropping and backgrounds.

### Deploy to Streamlit Community Cloud

In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from this repository. Select branch `main`, enter `app.py` as the main file path, and select **Python 3.12** in **Advanced settings**. The requirements install the CPU build of PyTorch. The checkpoint, test results, and reference data are included in the repo. [Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

### Reproduce on another Windows computer

Open PowerShell in this folder with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --output results_reproduction
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Training with `--output results_reproduction` keeps the delivered run in `results/`. To deploy a retrained model, run the app with the new checkpoint and matching results together in `results/`.

## 7. Present and demonstrate

Open **Handwritten Digit Recognition**, the presentation attached to this project. Show the 8 × 8 samples, explain why the test writers are held out, and trace one input through the CNN. Use the learning curves to explain checkpoint selection. Show the test matrix and point out the 8-to-9 errors.

1. In the [hosted app](https://handwritten-digit-recognition1.streamlit.app/), upload [427](demo_multiple_digits.png). Point out the three extracted grids and the left-to-right prediction.
2. Upload the tightly spaced [81467025](demo_digits_81467025_tight.png). For position eight, explain that the CNN had close scores and three of the five closest training images voted for **5**.
3. Distinguish the live sequence examples from the reported **98.61% accuracy** on individual digits in the UCI test set.

Dataset credit to Ethem Alpaydin and Cenk Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, CC BY 4.0. [Original dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
