import mlflow
import torch
from torch.utils.data import DataLoader
from model import LSTMModel
import sys
from dataset import stock_sentiment_Dataset
from load_data import prepare_final_dataset

def dir_acc(y_pred, y_true):
    pred_sign = torch.sign(y_pred)
    true_sign = torch.sign(y_true)
    return (pred_sign == true_sign).float().mean()

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    total_acc = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        preds = model(x)
        loss = criterion(preds, y)
        acc = dir_acc(preds, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += acc.item()

    return (
        total_loss / len(loader),
        total_acc / len(loader),
    )

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_acc = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        preds = model(x)
        loss = criterion(preds, y)
        acc = dir_acc(preds, y)

        total_loss += loss.item()
        total_acc += acc.item()

    return (
        total_loss / len(loader),
        total_acc / len(loader),
    )

def main():
    mlflow.set_tracking_uri("http://localhost:5000/")
    mlflow.set_experiment("sentiment_stock_prediction")

    train_df, test_df = prepare_final_dataset()

    train_ds = stock_sentiment_Dataset(train_df)
    test_ds = stock_sentiment_Dataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = train_ds.get_col_no()
    model = LSTMModel(input_dim=input_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    with mlflow.start_run():

        mlflow.log_param("model", "LSTM")
        mlflow.log_param("lr", 1e-3)
        mlflow.log_param("batch_size", 64)

        best_val_loss = float("inf")

        for epoch in range(20):

            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, criterion, device
            )

            val_loss, val_acc = eval_epoch(
                model, test_loader, criterion, device
            )

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} "
                f"val_acc={val_acc:.3f}"
            )

            # zapis tylko najlepszego modelu
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                mlflow.pytorch.log_model(model, "best_model")


if __name__=="__main__":
    main()