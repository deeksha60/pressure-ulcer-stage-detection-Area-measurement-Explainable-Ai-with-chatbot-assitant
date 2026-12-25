import os
import sys
# Add project root so python can find the 'src' module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from src.data.dataset import create_dataloaders

def build_model(num_classes):
    # Use pre-trained ResNet50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    
    # Freeze earlier layers
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace final fully connected layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

def train_model(data_dir, num_epochs=10, batch_size=32, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    train_loader, val_loader, classes = create_dataloaders(data_dir, batch_size)
    if train_loader is None or len(classes) == 0:
        print("Data could not be loaded. Please ensure dataset is correctly structured and contains images.")
        return
        
    num_classes = len(classes)
    print(f"Found {num_classes} classes: {classes}")
    
    model = build_model(num_classes)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    # Only optimizing the final classification layer
    optimizer = optim.Adam(model.fc.parameters(), lr=lr)
    
    os.makedirs('models', exist_ok=True)
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Train Loss: {epoch_loss:.4f}")
        
        # Validation
        if val_loader:
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item() * inputs.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    
            if total > 0:
                epoch_val_loss = val_loss / len(val_loader.dataset)
                val_acc = 100 * correct / total
                print(f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
                
                if epoch_val_loss < best_val_loss:
                    best_val_loss = epoch_val_loss
                    torch.save(model.state_dict(), 'models/ulcer_resnet_best.pth')
                    print("Saved best model.")
                
    print("Training complete.")
    torch.save(model.state_dict(), 'models/ulcer_resnet_final.pth')

if __name__ == '__main__':
    train_model('data/raw')
