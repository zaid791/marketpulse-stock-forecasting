import os
import tempfile
import mlflow
import mlflow.pytorch
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from model import LSTMModel
from dataset import stock_sentiment_Dataset
from load_data import prepare_final_dataset


def dir_acc(y_pred, y_true):
    return (torch.sign(y_pred) == torch.sign(y_true)).float().mean()



def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_acc = 0.0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        preds = model(x)

        loss = criterion(preds, y)
        acc = dir_acc(preds, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += acc.item()

    return total_loss / len(loader), total_acc / len(loader)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc = 0.0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x)

        loss = criterion(preds, y)
        acc = dir_acc(preds, y)

        total_loss += loss.item()
        total_acc += acc.item()

    return total_loss / len(loader), total_acc / len(loader)



def main():


    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )

    mlflow.set_experiment("sentiment_stock_prediction")

    checkpoint_path = "model_weights.pt"

    train_df, test_df = prepare_final_dataset()

    train_ds = stock_sentiment_Dataset(train_df)
    test_ds = stock_sentiment_Dataset(test_df)

    batch_size = 64
    epochs = 20
    lr = 1e-3

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = train_ds.get_col_no()
    model = LSTMModel(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_val_loss = checkpoint["best_val_loss"]


    with mlflow.start_run(run_name="LSTM_training"):

        mlflow.pytorch.autolog(log_models=False)


        mlflow.set_tags({
            "project": "stock_prediction",
            "model_type": "LSTM",
            "framework": "pytorch",
            "dataset": "sentiment_v1"
        })

        mlflow.log_params({
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "optimizer": "Adam",
            "loss": "MSE",
            "input_dim": input_dim,
            "device": str(device)
        })


        mlflow.log_text(str(model), "model_architecture.txt")

        best_val_loss = float("inf")
        best_state_dict = None

        train_losses, val_losses = [], []

        for epoch in range(epochs):

            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, criterion, device
            )

            val_loss, val_acc = eval_epoch(
                model, test_loader, criterion, device
            )

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.6f} | "
                f"val_loss={val_loss:.6f} | "
                f"val_acc={val_acc:.3f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = model.state_dict()


        model.load_state_dict(best_state_dict)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
            },
            checkpoint_path,
        )

        mlflow.log_artifact(checkpoint_path, artifact_path="checkpoints")

        mlflow.log_metric("best_val_loss", best_val_loss)


        plt.figure()
        plt.plot(train_losses, label="train")
        plt.plot(val_losses, label="val")
        plt.legend()
        plt.title("Loss curve")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        plt.savefig("loss_curve.png")
        mlflow.log_artifact("loss_curve.png")


        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name="StockSentimentLSTM"
        )


if __name__ == "__main__":
    main()
