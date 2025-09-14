This project implements a Singular Value Decomposition (SVD)-based classifier for recognizing handwritten digits from the MNIST dataset. The method leverages dimensionality reduction to capture the most significant features of digit images for efficient and accurate classification.

Singular Values Analysis:
The first singular value dominates, capturing the majority of the image information.

Subsequent singular values capture finer details and noise.



Classification Accuracy:
Overall accuracy improves as more singular vectors are included (increasing k).

Best overall accuracy reaches ~94.5% with k=13.

Digit 1 is easiest to classify (~98% accuracy), while digit 8 is the most challenging (~90%).
