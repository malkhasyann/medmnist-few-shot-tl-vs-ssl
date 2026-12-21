# medmnist-few-shot-tl-vs-ssl
Deep networks need thousands of labelled images. In medicine, every label costs the time of a specialist, while unlabelled images are plentiful. This project measures, on three medical imaging domains, which of the known remedies works best when labels are scarce.

## Research Questions

- **RQ1**: How does test performance depend on the number of labelled examples per class (5, 10, 25, 50, 100) for each strategy, in each domain?<br>
We have several methods to train a classification model for 3 medical image datasets: `PathMNIST` (main), `BloodMNIST` (secondary), and `DermaMNIST` (for checking ImageNet transfer ability). As labels need to be scarce, we choose several low label budgets per class (5, 10, 25, 50, 100) to train the model on.

- **RQ2**: At what label budget does self-supervision on in-domain unlabelled data beat ImageNet transfer, and does the answer change between a domain that looks like natural photos (dermatoscopy) and domains that do not (histology, blood microscopy)?<br>
The model trained on ImageNet is trained on various objects that can appear in images (cars, dogs, houses, ...). So, ImageNet features are far more general than the features obtained from self-supervised training. The label budget mainly influences the fine-tuning. More labels mean the ImageNet transfer has more data to specialize from general features.

- **RQ3**: Does self-supervised pretraining transfer between medical domains (histology → microscopy, microscopy → dermatoscopy, …), and how does it compare with ImageNet transfer?<br>
Images from histology and blood-cell microscopy are similar, and if the SSL transfers these domains, we can train a model in one domain and use it in another one. The dermatoscopy images are more similar to ImageNet than the others, so maybe ImageNet transfer will work well out-of-box.


- **RQ4**:  When methods are compared at equal GPU time rather than equal epochs, which one is the best use of a fixed compute budget?<br>
We also need to consider the cost of the methods in terms of GPU usage time, as one method can outperform another method with 2 points of F1 score, while cost 50x GPU time.

## Papers

### 1. [Deep Residual Learning for Image Recognition](https://arxiv.org/pdf/1512.03385)

...

### 2. [MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification](https://arxiv.org/pdf/2110.14795)

This is a large-scale MNIST-like dataset collection of standardized biomedical images, including 12 datasets for 2D (including the datasets we are interested in: `PathMNIST`, `BloodMNIST`, `DermaMNIST`) and 6 datasets for 3D. All images are pre-processed into a small size of 28×28 (2D) or 28×28×28 (3D) with the corresponding classification labels so that no background knowledge is required for users. It is designed to be:
- **Diverse**: It covers diverse data modalities, dataset scales, and tasks (binary/multi-class, multi-label, and ordinal regression).
- **Standardized**: Each sub-dataset is pre-processed into the same format. Also standard train-test-val splits are provided.
- **Lightweight**: It provides images of size 28x28, though we will use 64x64 image size in our project. The 64x64 image size is provided by MedMNIST+.

The three datasets in MedMNIST we are going to work with are `PathMNIST`, `BloodMNIST`, and `DermaMNIST`.

| Name | Source | Data Modality | Task (# Classes / Labels) | # Samples | # Training / Validation / Test |
| --- | --- | --- | --- | --- | --- |
| PathMNIST | Kather et al. | Colon Pathology | MC (9) | 107,180 | 89,996 / 10,004 / 7,180 |
| DermaMNIST | Tschandl et al., Codella et al. | Dermatoscope | MC (7) | 10,015 | 7,007 / 1,003 / 2,005 |
| BloodMNIST | Acevedo et al. | Blood Cell Microscope | MC (8) | 17,092 | 11,959 / 1,712 / 3,421 |

#### PathMNIST

The PathMNIST is based on a prior study for predicting survival from colorectal cancer histology slides, providing a dataset (NCT-CRC-HE-100K) of 100,000 non-overlapping image patches from hematoxylin & eosin stained histological images, and a test dataset (CRC-VAL-HE-7K) of 7,180 image patches from a different clinical center. The dataset is comprised of 9 types of tissues, resulting in a multi-class classification task.

#### BloodMNIST

The BloodMNIST is based on a dataset of individual normal cells, captured from individuals without infection, hematologic or oncologic disease and free of any pharmacologic treatment at the moment of blood collection. It contains a total of 17,092 images and is organized into 8 classes. We split the source dataset with a ratio of 7:1:2 into training, validation and test set.

#### DermaMNIST

The DermaMNIST is based on the HAM10000, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. The dataset consists of 10,015 dermatoscopic images categorized as 7 different diseases, formulized as a multi-class classification task. We split the images into training, validation and test set with a ratio of 7:1:2. 

#### Baseline

The ResNet models are implemented as baseline methods, for MedMNIST2D. For all model training, the CE loss and batch size of 128 are used. The training starts with initial 0.001 learning rate, and after 100 epochs, the learning rate is decayed by 0.1 after 50 and 75 epochs.

Area under ROC curve (AUC) and Accuracy (ACC) are used as the evaluation metrics.


| Methods | PathMNIST (AUC / ACC) | BloodMNIST (AUC / ACC) | DermaMNIST (AUC / ACC) |
| :--- | :--- | :--- | :--- |
| ResNet-18 (28) | 0.983 / 0.907 | 0.998 / 0.958 | 0.917 / 0.735 |
| ResNet-18 (224) | 0.989 / 0.909 | 0.998 / 0.963 | 0.920 / 0.754 |
| ResNet-50 (28) | 0.990 / 0.911 | 0.997 / 0.956 | 0.913 / 0.735 |
| ResNet-50 (224) | 0.989 / 0.892 | 0.997 / 0.950 | 0.912 / 0.731 |

#### Summary

The paper gives us two things:
1. The descriptions of datasets.
2. The benchmarks of ResNet-18 over `PathMNIST`, `BloodMNIST`, and `DermaMNIST`. These numbers will be the reference numbers for further evaluations.

If we look at the majority voting model from the EDA of MedMNIST notebook for `DermaMNIST`, which always predicts `melanocytic nevi`, we see that it already gives 0.67 ACC, while the reported ResNet-18 from the paper gives only 0.735 ACC, slightly better. 

### 3. [How transferable are features in deep neural networks?](https://arxiv.org/pdf/1411.1792)

...

### 4. [Transfusion: Understanding Transfer Learning for Medical Imaging](https://arxiv.org/pdf/1902.07208)

...

### 5. [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/pdf/2002.05709)

...

### 6. [Big Self-Supervised Models Advance Medical Image Classification](https://arxiv.org/pdf/2101.05224)

...

### 7. [Unsupervised Representation Learning by Predicting Image Rotations](https://arxiv.org/pdf/1803.07728)

...

### 8. [How Well Do Self-Supervised Models Transfer?](https://arxiv.org/pdf/2011.13377)

...

