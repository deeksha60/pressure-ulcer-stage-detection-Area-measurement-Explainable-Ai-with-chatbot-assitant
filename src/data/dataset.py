import os
import json
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_transforms(img_size=224):
    """
    Returns training and validation transforms.
    Applies data augmentation to the training set.
    """
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transforms, val_transforms

def create_dataloaders(data_dir, batch_size=32, img_size=224):
    """
    Creates PyTorch DataLoaders for training and validation.
    Expects data_dir to have 'train' and 'val'/'valid' subdirectories.
    """
    train_dir = os.path.join(data_dir, 'train')
    
    # Support both 'val' and 'valid' folder names (Roboflow uses 'valid')
    val_dir = os.path.join(data_dir, 'valid')
    if not os.path.exists(val_dir):
        val_dir = os.path.join(data_dir, 'val')
    
    train_transforms, val_transforms = get_transforms(img_size)
    
    # Handle cases where the dataset isn't split yet
    if not os.path.exists(train_dir):
        print(f"Warning: '{train_dir}' not found. Falling back to whole directory as dataset.")
        if not any(os.scandir(data_dir)):
             print(f"Data directory {data_dir} is completely empty. Please add images.")
             return None, None, []
             
        full_dataset = datasets.ImageFolder(data_dir, transform=train_transforms)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Save class names for later use
        save_class_names(full_dataset.classes)
        return train_loader, val_loader, full_dataset.classes
        
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Save class names for later use in the Streamlit app
    save_class_names(train_dataset.classes)
    return train_loader, val_loader, train_dataset.classes

def save_class_names(classes):
    """Save discovered class names to JSON so the app can load them."""
    os.makedirs('models', exist_ok=True)
    with open('models/class_names.json', 'w') as f:
        json.dump(classes, f)
    print(f"Saved {len(classes)} class names to models/class_names.json")

def load_class_names():
    """Load saved class names from JSON."""
    path = 'models/class_names.json'
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

if __name__ == '__main__':
    # Quick test with the actual dataset
    train_loader, val_loader, classes = create_dataloaders('data/raw')
    if classes:
        print(f"Found {len(classes)} classes: {classes}")
    else:
        print("No data found.")
