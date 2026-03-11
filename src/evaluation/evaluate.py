import torch
import matplotlib.pyplot as plt
import numpy as np

classes = [
    'airplane','automobile','bird','cat','deer',
    'dog','frog','horse','ship','truck'
]


def evaluate(model, test_loader):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total

    print(f"Test Accuracy: {accuracy:.4f}")


def show_predictions(model, test_loader):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    images, labels = next(iter(test_loader))

    images = images[:9].to(device)
    labels = labels[:9]

    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

    images = images.cpu()

    fig, axes = plt.subplots(3,3)

    for i, ax in enumerate(axes.flat):

        img = images[i].permute(1,2,0).numpy()

        ax.imshow(img)
        ax.set_title(classes[preds[i]])
        ax.axis("off")

    plt.tight_layout()
    plt.show()