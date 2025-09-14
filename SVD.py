import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd

# Load data
TrainDigits = np.load('TrainDigits.npy')
TrainLabels = np.load('TrainLabels.npy')
TrainLabels = np.reshape(TrainLabels, -1)

digits_of_interest = [3, 8]
U_matrices = {}
S_matrices = {}
Vt_matrices = {}

for i in digits_of_interest:
    index = (TrainLabels == i)
    digit_i_images = TrainDigits[:, index][:, :400]
    U_i, S_i, Vt_i = svd(digit_i_images)
    U_matrices[i] = U_i
    S_matrices[i] = S_i
    Vt_matrices[i] = Vt_i

# Plot singular values
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for idx, i in enumerate(digits_of_interest):
    axes[idx].plot(S_matrices[i], marker='o')
    axes[idx].set_title(f'Singular Values for Digit {i}')
    axes[idx].set_xlabel('Index')
    axes[idx].set_ylabel('Singular Value')
    axes[idx].grid()

plt.tight_layout()
plt.savefig('singular_values_digits_3_8.png')
plt.show()

# Plot first three singular images for each digit
for i in digits_of_interest:
    plt.figure(figsize=(9, 3))
    U_digit = U_matrices[i]
    for idx in range(3):
        plt.subplot(1, 3, idx + 1)
        plt.imshow(U_digit[:, idx].reshape(28, 28).T, cmap='gray', aspect='auto')
        plt.title(f'U{idx + 1} (Digit {i})', fontsize=10)
        plt.axis('off')
    plt.subplots_adjust(wspace=0.3)
    plt.tight_layout()
    plt.savefig(f'singular_images_digit_{i}.png', format='png')
    plt.show()

    import numpy as np
from scipy.linalg import svd
import matplotlib.pyplot as plt

def compute_svd_per_digit(digit_matrices):
    U_matrices, S_matrices, Vt_matrices = {}, {}, {}
    for i in digit_matrices:
        U, S, Vt = svd(digit_matrices[i], full_matrices=False)
        U_matrices[i] = U
        S_matrices[i] = S
        Vt_matrices[i] = Vt
    return U_matrices, S_matrices, Vt_matrices

def calculate_residuals(U_matrices, TestDigits, k):
    num_images = TestDigits.shape[1]
    residuals = np.zeros((10, num_images))
    for i, U in U_matrices.items():
        U_k = U[:, :k]
        projection_matrix = U_k @ U_k.T
        residual_matrix = np.eye(U_k.shape[0]) - projection_matrix
        residuals[i, :] = np.linalg.norm(residual_matrix @ TestDigits, axis=0)
    return np.argmin(residuals, axis=0)

def plot_accuracy(k_values, accuracies, accuracies_per_digit):
    plt.figure(figsize=(10, 5))
    plt.plot(k_values, accuracies, marker='o')
    plt.title('SVD-based Classification Overall Accuracy')
    plt.xlabel('Number of Basis Functions (k)')
    plt.ylabel('Accuracy (%)')
    plt.xticks(k_values)
    plt.grid()
    plt.savefig('overall_accuracy.png')
    plt.show()

    plt.figure(figsize=(10, 6))
    for digit, acc in accuracies_per_digit.items():
        plt.plot(k_values, acc, marker='o', label=f'Digit {digit}')
    plt.title('SVD-based Classification Accuracy Per Digit')
    plt.xlabel('Number of Basis Functions (k)')
    plt.ylabel('Accuracy (%)')
    plt.xticks(k_values)
    plt.legend(title="Digits")
    plt.grid()
    plt.savefig('accuracy_per_digit.png')
    plt.show()

# Load data
TrainDigits = np.load('TrainDigits.npy')
TestDigits = np.load('TestDigits.npy')
TrainLabels = np.load('TrainLabels.npy')
TestLabels = np.load('TestLabels.npy')
TrainLabels = np.reshape(TrainLabels, -1)
TestLabels = np.reshape(TestLabels, -1)

# Prepare digit matrices
digit_matrices = {}
for i in range(10):
    index = (TrainLabels == i)
    digit_matrices[i] = TrainDigits[:, index][:, :400]

# Compute SVD for each digit
U_matrices, S_matrices, Vt_matrices = compute_svd_per_digit(digit_matrices)

# Test for k from 5 to 15
k_values = list(range(5, 16))
accuracies = []
accuracies_per_digit = {i: [] for i in range(10)}

for k in k_values:
    predictions = calculate_residuals(U_matrices, TestDigits, k)
    overall_accuracy = np.mean(predictions == TestLabels) * 100
    accuracies.append(overall_accuracy)
    for digit in range(10):
        digit_indices = TestLabels == digit
        digit_accuracy = np.mean(predictions[digit_indices] == TestLabels[digit_indices]) * 100
        accuracies_per_digit[digit].append(digit_accuracy)
    print(f'k={k}, Overall Accuracy: {overall_accuracy:.2f}%')

plot_accuracy(k_values, accuracies, accuracies_per_digit)

for digit in range(10):
    best_accuracy = max(accuracies_per_digit[digit])
    print(f'Best accuracy for digit {digit}: {best_accuracy:.2f}%')
