# ============================================
# MNIST CNN PROJECT 
# ============================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# ===== 1. DEVICE =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== 2. LOAD DATA =====
transform = transforms.Compose([
    transforms.ToTensor(),  # converts to [0,1]
])

train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform)

test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=64, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=64, shuffle=False)

# ===== 3. MODEL =====
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, 3)
        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, 3)

        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.view(-1, 64 * 5 * 5)

        x = torch.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)
        return x

# ===== 4. TRAIN FUNCTION =====
def train_model(optimizer_name='adam'):
    model = CNN().to(device)

    criterion = nn.CrossEntropyLoss()

    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=0.001)
    else:
        optimizer = optim.SGD(model.parameters(), lr=0.01)

    train_loss_history = []
    train_acc_history = []

    for epoch in range(5):
        model.train()
        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total

        train_loss_history.append(epoch_loss)
        train_acc_history.append(epoch_acc)

        print(f"{optimizer_name} Epoch {epoch+1}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.2f}%")

    return model, train_loss_history, train_acc_history

# ===== 5. EVALUATION =====
def evaluate_model(model):
    model.eval()
    correct = 0
    total = 0
    loss_total = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_total += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    loss_avg = loss_total / len(test_loader)

    return accuracy, loss_avg

# ===== 6. EXPERIMENT 1 =====
model_adam, loss_adam, acc_adam = train_model('adam')
test_acc_adam, test_loss_adam = evaluate_model(model_adam)

# ===== 7. EXPERIMENT 2 =====
model_sgd, loss_sgd, acc_sgd = train_model('sgd')
test_acc_sgd, test_loss_sgd = evaluate_model(model_sgd)

# ===== 8. RESULTS =====
print("\n=== FINAL RESULTS ===")
print(f"Adam -> Accuracy: {test_acc_adam:.2f}%, Loss: {test_loss_adam:.4f}")
print(f"SGD  -> Accuracy: {test_acc_sgd:.2f}%, Loss: {test_loss_sgd:.4f}")

# ===== 9. VISUALIZATION =====
def plot(history1, history2, title):
    plt.plot(history1, label="Adam")
    plt.plot(history2, label="SGD")
    plt.title(title)
    plt.legend()
    plt.show()

plot(acc_adam, acc_sgd, "Training Accuracy")
plot(loss_adam, loss_sgd, "Training Loss")