# medmnist-few-shot-tl-vs-ssl
Deep networks need thousands of labelled images. In medicine, every label costs the time of a specialist, while unlabelled images are plentiful. This project measures, on three medical imaging domains, which of the known remedies works best when labels are scarce.

## Research Questions

- **RQ1**: How does test performance depend on the number of labelled examples per class (5, 10, 25, 50, 100) for each strategy, in each domain?<br>
We have several methods to train a classification model for 3 medical image datasets: `PathMNIST` (main), `BloodMNIST` (secondary), and `DermaMNIST` (for checking ImageNet transfer ability). As labels need to be scarce, we choose several low label budgets per class (5, 10, 25, 50, 100) to train the model on.

- **RQ2**: At what label budget does self-supervision on in-domain unlabelled data beat ImageNet transfer, and does the answer change between a domain that looks like natural photos (dermatoscopy) and domains that do not (histology, blood microscopy)?<br>
The model trained on ImageNet is trained on various objects that can appear in images (cars, dogs, houses, ...). So, ImageNet features are far more general than the features obtained from self-supervised training. The label budget mainly influences the fine-tuning. More labels mean the ImageNet transfer has more data to specialize from general features.

- **RQ3**: Does self-supervised pretraining transfer between medical domains (histology → microscopy, microscopy → dermatoscopy, …), and how does it compare with ImageNet transfer?<br>
Images from histology and microscopy are similar, and if the SSL transfers these domains, we can train a model in one domain and use it in another one. The dermatoscopy images are more similar to ImageNet than the others, so maybe ImageNet transfer will work good out-of-box.


- **RQ4**:  When methods are compared at equal GPU time rather than equal epochs, which one is the best use of a fixed compute budget?<br>
We also need to consider the cost of the methods in terms GPU usage time, as one method can outperform another method with 2 points of F1 score, while cost 50x GPU time.