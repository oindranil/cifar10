from src.data.dataloader import get_dataloaders
from src.models.cnn import SimpleCNN
from src.training.train import train_model
from src.evaluation.evaluate import evaluate, show_predictions


def main():

    train_loader, test_loader = get_dataloaders()

    model = SimpleCNN()

    train_model(model, train_loader, test_loader)

    evaluate(model, test_loader)

    show_predictions(model, test_loader)


if __name__ == "__main__":
    main()