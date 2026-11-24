import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from dataset import prepare_dataloaders
from model import MultimodalICUMortalityModel

def train_and_evaluate(epochs=8, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, raw_splits = prepare_dataloaders()
    X_tab_train, X_tab_test, y_train, y_test = raw_splits

    # --- 1. Baseline: Structured Data Only (Random Forest) ---
    rf_baseline = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf_baseline.fit(X_tab_train, y_train)
    rf_probs = rf_baseline.predict_proba(X_tab_test)[:, 1]
    print("\n--- Baseline (Structured Data Only) ---")
    print(f"Test AUROC: {roc_auc_score(y_test, rf_probs):.4f} | Test AUPRC: {average_precision_score(y_test, rf_probs):.4f}\n")

    # --- 2. Multimodal Fusion Model ---
    model = MultimodalICUMortalityModel().to(device)
    
    # Handle class imbalance using pos_weight
    num_pos = sum(y_train)
    num_neg = len(y_train) - num_pos
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_auroc = 0.0

    print("--- Training Multimodal Cross-Attention Network ---")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            tabular = batch["tabular"].to(device)
            labels = batch["label"].to(device)

            logits, _ = model(input_ids, attention_mask, tabular)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Evaluation pass
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                tabular = batch["tabular"].to(device)
                
                logits, _ = model(input_ids, attention_mask, tabular)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(batch["label"].numpy())

        auroc = roc_auc_score(all_labels, all_probs)
        auprc = average_precision_score(all_labels, all_probs)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {total_loss/len(train_loader):.4f} | Test AUROC: {auroc:.4f} | Test AUPRC: {auprc:.4f}")

        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(model.state_dict(), "best_multimodal_model.pt")

    print(f"\nTraining complete! Best Multimodal AUROC: {best_auroc:.4f} (Saved to best_multimodal_model.pt)")

if __name__ == "__main__":
    train_and_evaluate()