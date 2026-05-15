# Handwritten Digit Recognition using CNN (PyTorch)

##  Project Description
This project implements a Deep Learning model for handwritten digit recognition using the MNIST dataset.  
A Convolutional Neural Network (CNN) was developed and trained using PyTorch to classify handwritten digits from 0 to 9.

The project also includes performance comparison between two optimizers:
- Adam
- SGD

---

#  Problem Statement
The objective of this project is to build a CNN model capable of accurately recognizing handwritten digits from grayscale images.

---

#  Dataset
Dataset Used: MNIST Handwritten Digits Dataset

- 60,000 training images
- 10,000 testing images
- Image size: 28×28 grayscale

Dataset Link:  
[MNIST Dataset Documentation](https://keras.io/api/datasets/mnist/?utm_source=chatgpt.com)

#  Technologies Used
- Python
- PyTorch
- TorchVision
- Matplotlib

---

#  Data Preprocessing
The following preprocessing steps were applied:

- Normalization
- Conversion to Tensor format
- Splitting into training and testing datasets

---

#  Model Architecture
The CNN model contains:

- Convolutional Layers
- Max Pooling Layers
- Fully Connected Layers
- Dropout Layer

### Architecture Overview
```python
Conv2D(1 → 32)
MaxPooling
Conv2D(32 → 64)
MaxPooling
Flatten
Dense(128)
Dropout(0.5)
Dense(10)


 Training Configuration
Parameter	        Value
Epochs	            5
Batch Size	        64
Loss Function   	CrossEntropyLoss
Optimizers	        Adam / SGD


 Experiments
Two experiments were conducted using different optimizers:

Experiment	Optimizer
Experiment 1	Adam
Experiment 2	SGD


📊 Results
Model	          Accuracy	Loss
Adam Optimizer	  98%	    0.05
SGD Optimizer	  96%	    0.09

▶ How to Run the Project
1. Clone Repository
git clone https://github.com/yara235/MNIST-CNN-Project.git
2. Install Requirements
pip install torch torchvision matplotlib
3. Run Project
python mnist_cnn.py


 Project Structure
MNIST_Project/
│
├── mnist_cnn.py
├── README.md
├── graphs/
└── results/


 Conclusion
The CNN model achieved high accuracy on the MNIST dataset.
The Adam optimizer showed better performance and faster convergence compared to SGD.



👩‍💻 Author
Yara Salah