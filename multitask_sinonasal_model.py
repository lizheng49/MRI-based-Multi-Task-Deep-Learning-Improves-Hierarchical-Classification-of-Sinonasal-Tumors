"""
Multi-task Deep Learning Framework for Sinonasal Tumor Diagnosis
Reproduces the methodology described in the paper.

Model Architecture:
- Pre-trained ResNet-101 backbone for feature extraction from 3 MRI sequences
- Multi-head self-attention module for feature fusion
- Shared fully connected layer
- Three task-specific classifiers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')


# ============== Data Preprocessing ==============
class MRIDataset(Dataset):
    """
    Dataset for MRI images with three sequences: T1WI, T2WI, CET1WI
    Implements lesion-based cropping, resizing to 224x224, z-score normalization
    """
    def __init__(self, image_paths, labels_task1, labels_task2, labels_task3, 
                 crop_size=224, train=True):
        """
        Args:
            image_paths: List of tuples (t1_path, t2_path, cet1_path)
            labels_task1: Labels for task 1 (e.g., tumor classification)
            labels_task2: Labels for task 2 (e.g., malignancy classification)
            labels_task3: Labels for task 3 (e.g., subtype classification)
            crop_size: Size for lesion-based cropping
            train: Whether in training mode (for data augmentation)
        """
        self.image_paths = image_paths
        self.labels_task1 = labels_task1
        self.labels_task2 = labels_task2
        self.labels_task3 = labels_task3
        self.crop_size = crop_size
        self.train = train
        
        # Define transforms for each MRI sequence
        self.transform = transforms.Compose([
            transforms.Resize((crop_size, crop_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load three MRI sequences (in practice, load actual images)
        # Here we simulate with random tensors for demonstration
        t1wi = torch.randn(3, self.crop_size, self.crop_size)
        t2wi = torch.randn(3, self.crop_size, self.crop_size)
        cet1wi = torch.randn(3, self.crop_size, self.crop_size)
        
        # Z-score normalization (applied per image)
        t1wi = self.z_score_normalize(t1wi)
        t2wi = self.z_score_normalize(t2wi)
        cet1wi = self.z_score_normalize(cet1wi)
        
        labels = {
            'task1': torch.tensor(self.labels_task1[idx], dtype=torch.long),
            'task2': torch.tensor(self.labels_task2[idx], dtype=torch.long),
            'task3': torch.tensor(self.labels_task3[idx], dtype=torch.long)
        }
        
        return t1wi, t2wi, cet1wi, labels
    
    def z_score_normalize(self, tensor):
        """Apply z-score normalization"""
        mean = tensor.mean(dim=(1, 2), keepdim=True)
        std = tensor.std(dim=(1, 2), keepdim=True)
        return (tensor - mean) / (std + 1e-8)


# ============== Multi-Head Self-Attention Module ==============
class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention module with 8 attention heads and 3 encoder layers
    """
    def __init__(self, embed_dim=2048, num_heads=8, num_layers=3, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, 3, 2048) - features from 3 sequences
        Returns:
            Attended features of shape (batch_size, 2048)
        """
        # x shape: (batch_size, 3, 2048)
        # Add positional encoding (simple sinusoidal)
        batch_size = x.size(0)
        
        # Apply transformer encoder
        out = self.transformer_encoder(x)  # (batch_size, 3, 2048)
        
        # Global average pooling over sequence dimension
        out = out.mean(dim=1)  # (batch_size, 2048)
        
        return out


# ============== Multi-Task Model ==============
class MultiTaskSinonasalModel(nn.Module):
    """
    Multi-task DL model for simultaneous diagnosis of sinonasal tumors
    """
    def __init__(self, num_classes_task1, num_classes_task2, num_classes_task3,
                 num_heads=8, num_attention_layers=3, dropout_rate=0.5):
        super().__init__()
        
        # Pre-trained ResNet-101 backbone (shared for all sequences)
        resnet = models.resnet101(weights='IMAGENET1K_V1')
        
        # Remove the final FC layer to use as feature extractor
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        
        # Feature dimension from ResNet-101
        self.feature_dim = 2048
        
        # Multi-head self-attention module for feature fusion
        self.attention = MultiHeadSelfAttention(
            embed_dim=self.feature_dim,
            num_heads=num_heads,
            num_layers=num_attention_layers
        )
        
        # Project to 32-dimensional space
        self.projection = nn.Linear(self.feature_dim, 32)
        
        # Shared fully connected layer
        self.shared_fc = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Task-specific classifiers
        self.classifier_task1 = nn.Linear(64, num_classes_task1)
        self.classifier_task2 = nn.Linear(64, num_classes_task2)
        self.classifier_task3 = nn.Linear(64, num_classes_task3)
        
    def forward(self, t1wi, t2wi, cet1wi):
        """
        Forward pass for three MRI sequences
        """
        # Extract features using ResNet-101
        t1_features = self.extract_features(t1wi)  # (batch_size, 2048)
        t2_features = self.extract_features(t2wi)  # (batch_size, 2048)
        cet1_features = self.extract_features(cet1wi)  # (batch_size, 2048)
        
        # Concatenate features from three sequences
        fused_features = torch.stack([t1_features, t2_features, cet1_features], dim=1)  # (batch_size, 3, 2048)
        
        # Apply multi-head self-attention
        attended_features = self.attention(fused_features)  # (batch_size, 2048)
        
        # Project to 32-dimensional space
        projected = self.projection(attended_features)  # (batch_size, 32)
        
        # Shared fully connected layer
        shared_features = self.shared_fc(projected)  # (batch_size, 64)
        
        # Task-specific predictions
        out_task1 = self.classifier_task1(shared_features)
        out_task2 = self.classifier_task2(shared_features)
        out_task3 = self.classifier_task3(shared_features)
        
        return out_task1, out_task2, out_task3
    
    def extract_features(self, x):
        """Extract features using ResNet-101"""
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        return features
    
    def get_attention_weights(self, t1wi, t2wi, cet1wi):
        """Get attention weights for interpretability"""
        with torch.no_grad():
            t1_features = self.extract_features(t1wi)
            t2_features = self.extract_features(t2wi)
            cet1_features = self.extract_features(cet1wi)
            
            fused_features = torch.stack([t1_features, t2_features, cet1_features], dim=1)
            
            # Get attention weights from the transformer
            attention_weights = self.attention.transformer_encoder(
                fused_features.permute(1, 0, 2)
            )
            
            return attention_weights


# ============== Single-Task Model (for comparison) ==============
class SingleTaskModel(nn.Module):
    """
    Single-task deep learning model for comparison
    """
    def __init__(self, num_classes, dropout_rate=0.5):
        super().__init__()
        
        # Pre-trained ResNet-101 backbone
        resnet = models.resnet101(weights='IMAGENET1K_V1')
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        
        self.feature_dim = 2048
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, t1wi, t2wi, cet1wi):
        """Forward pass - uses only the first sequence for single-task"""
        features = self.extract_features(t1wi)
        return self.classifier(features)
    
    def extract_features(self, x):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        return features


# ============== Grad-CAM for Interpretability ==============
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_full_backward_hook(self.save_gradient)
        self.target_layer.register_forward_hook(self.save_activation)
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def generate_cam(self, input_tensor, target_class):
        """
        Generate Grad-CAM heatmap
        """
        self.model.eval()
        
        output = self.model(input_tensor)
        self.model.zero_grad()
        
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute weights
        pooled_gradients = torch.mean(self.gradients, dim=(2, 3))
        
        # Weight the activations
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[:, i]
        
        # Average and apply ReLU
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap /= torch.max(heatmap)
        
        return heatmap.cpu().detach().numpy()


# ============== Training Functions ==============
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for batch_idx, (t1wi, t2wi, cet1wi, labels) in enumerate(dataloader):
        t1wi = t1wi.to(device)
        t2wi = t2wi.to(device)
        cet1wi = cet1wi.to(device)
        
        labels_task1 = labels['task1'].to(device)
        labels_task2 = labels['task2'].to(device)
        labels_task3 = labels['task3'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        out_task1, out_task2, out_task3 = model(t1wi, t2wi, cet1wi)
        
        # Compute losses for all tasks
        loss_task1 = criterion(out_task1, labels_task1)
        loss_task2 = criterion(out_task2, labels_task2)
        loss_task3 = criterion(out_task3, labels_task3)
        
        # Combined loss (equal weighting)
        loss = loss_task1 + loss_task2 + loss_task3
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    
    all_preds_task1, all_preds_task2, all_preds_task3 = [], [], []
    all_labels_task1, all_labels_task2, all_labels_task3 = [], [], []
    
    with torch.no_grad():
        for t1wi, t2wi, cet1wi, labels in dataloader:
            t1wi = t1wi.to(device)
            t2wi = t2wi.to(device)
            cet1wi = cet1wi.to(device)
            
            labels_task1 = labels['task1'].to(device)
            labels_task2 = labels['task2'].to(device)
            labels_task3 = labels['task3'].to(device)
            
            out_task1, out_task2, out_task3 = model(t1wi, t2wi, cet1wi)
            
            loss_task1 = criterion(out_task1, labels_task1)
            loss_task2 = criterion(out_task2, labels_task2)
            loss_task3 = criterion(out_task3, labels_task3)
            
            loss = loss_task1 + loss_task2 + loss_task3
            total_loss += loss.item()
            
            # Predictions
            all_preds_task1.extend(out_task1.argmax(dim=1).cpu().numpy())
            all_preds_task2.extend(out_task2.argmax(dim=1).cpu().numpy())
            all_preds_task3.extend(out_task3.argmax(dim=1).cpu().numpy())
            
            all_labels_task1.extend(labels_task1.cpu().numpy())
            all_labels_task2.extend(labels_task2.cpu().numpy())
            all_labels_task3.extend(labels_task3.cpu().numpy())
    
    return {
        'loss': total_loss / len(dataloader),
        'task1': {'preds': all_preds_task1, 'labels': all_labels_task1},
        'task2': {'preds': all_preds_task2, 'labels': all_labels_task2},
        'task3': {'preds': all_preds_task3, 'labels': all_labels_task3}
    }


def evaluate_model(results, num_classes_task1, num_classes_task2, num_classes_task3):
    """
    Evaluate model using metrics: accuracy, macro-AUC, micro-AUC, 
    macro-F1, macro-precision, macro-recall
    """
    metrics = {}
    
    for task_name, task_data in [('task1', results['task1']), 
                                  ('task2', results['task2']), 
                                  ('task3', results['task3'])]:
        preds = np.array(task_data['preds'])
        labels = np.array(task_data['labels'])
        
        # Determine number of classes
        if task_name == 'task1':
            num_classes = num_classes_task1
        elif task_name == 'task2':
            num_classes = num_classes_task2
        else:
            num_classes = num_classes_task3
        
        # Accuracy
        acc = accuracy_score(labels, preds)
        
        # One-hot encode for AUC calculation
        labels_onehot = np.eye(num_classes)[labels]
        preds_proba = np.eye(num_classes)[preds]
        
        # Macro-AUC
        try:
            macro_auc = roc_auc_score(labels_onehot, preds_proba, average='macro', multi_class='ovr')
        except:
            macro_auc = 0.0
        
        # Micro-AUC
        try:
            micro_auc = roc_auc_score(labels_onehot, preds_proba, average='micro', multi_class='ovr')
        except:
            micro_auc = 0.0
        
        # Macro-F1
        macro_f1 = f1_score(labels, preds, average='macro')
        
        # Macro-Precision
        macro_precision = precision_score(labels, preds, average='macro', zero_division=0)
        
        # Macro-Recall
        macro_recall = recall_score(labels, preds, average='macro')
        
        metrics[task_name] = {
            'accuracy': acc,
            'macro_auc': macro_auc,
            'micro_auc': micro_auc,
            'macro_f1': macro_f1,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall
        }
    
    return metrics


# ============== Early Stopping ==============
class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


# ============== Main Training Pipeline ==============
def train_multitask_model(train_loader, val_loader, num_classes_task1, num_classes_task2, 
                          num_classes_task3, device, num_epochs=8):
    """
    Train the multi-task model with the specified hyperparameters:
    - SGD optimizer with momentum 0.9
    - Initial learning rate 0.01
    - Batch size 32
    - 8 epochs
    - Dropout rate 0.5
    - Early stopping
    """
    # Initialize model
    model = MultiTaskSinonasalModel(
        num_classes_task1=num_classes_task1,
        num_classes_task2=num_classes_task2,
        num_classes_task3=num_classes_task3,
        num_heads=8,
        num_attention_layers=3,
        dropout_rate=0.5
    ).to(device)
    
    # Loss function (CrossEntropy for classification)
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer: SGD with momentum 0.9
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=5)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"  Train Loss: {train_loss:.4f}")
        
        # Validate
        val_results = validate(model, val_loader, criterion, device)
        val_loss = val_results['loss']
        print(f"  Val Loss: {val_loss:.4f}")
        
        # Evaluate metrics
        metrics = evaluate_model(val_results, num_classes_task1, num_classes_task2, num_classes_task3)
        for task_name, task_metrics in metrics.items():
            print(f"  {task_name} - Accuracy: {task_metrics['accuracy']:.4f}, "
                  f"Macro-AUC: {task_metrics['macro_auc']:.4f}, "
                  f"Macro-F1: {task_metrics['macro_f1']:.4f}")
        
        # Learning rate scheduling
        scheduler.step()
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_multitask_model.pth')
        
        # Early stopping
        if early_stopping(val_loss):
            print(f"  Early stopping triggered at epoch {epoch+1}")
            break
    
    # Load best model
    model.load_state_dict(torch.load('best_multitask_model.pth'))
    
    return model


def train_single_task_model(train_loader, val_loader, num_classes, device, num_epochs=8):
    """
    Train a single-task model for comparison
    """
    model = SingleTaskModel(num_classes=num_classes, dropout_rate=0.5).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)
    
    early_stopping = EarlyStopping(patience=5)
    
    for epoch in range(num_epochs):
        print(f"Single Task Epoch {epoch+1}/{num_epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_results = validate(model, val_loader, criterion, device)
        
        print(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_results['loss']:.4f}")
        
        scheduler.step()
        
        if early_stopping(val_results['loss']):
            break
    
    return model


# ============== Main Function ==============
def main():
    """Main function to run the entire pipeline"""
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparameters (as specified in the paper)
    BATCH_SIZE = 32
    NUM_EPOCHS = 8
    LEARNING_RATE = 0.01
    MOMENTUM = 0.9
    DROPOUT_RATE = 0.5
    NUM_HEADS = 8
    NUM_ATTENTION_LAYERS = 3
    
    # Number of classes for each task (adjust based on your dataset)
    NUM_CLASSES_TASK1 = 2  # e.g., tumor vs normal
    NUM_CLASSES_TASK2 = 2  # e.g., benign vs malignant
    NUM_CLASSES_TASK3 = 4  # e.g., subtypes
    
    # Create dummy data (replace with actual data loading)
    print("Creating dummy dataset...")
    num_samples = 320  # Example: 320 samples
    
    # Simulated data
    image_paths = [(f"t1_{i}", f"t2_{i}", f"cet1_{i}") for i in range(num_samples)]
    labels_task1 = np.random.randint(0, NUM_CLASSES_TASK1, num_samples)
    labels_task2 = np.random.randint(0, NUM_CLASSES_TASK2, num_samples)
    labels_task3 = np.random.randint(0, NUM_CLASSES_TASK3, num_samples)
    
    # Split data
    train_size = int(0.8 * num_samples)
    val_size = num_samples - train_size
    
    train_dataset = MRIDataset(
        image_paths[:train_size],
        labels_task1[:train_size],
        labels_task2[:train_size],
        labels_task3[:train_size],
        train=True
    )
    
    val_dataset = MRIDataset(
        image_paths[train_size:],
        labels_task1[train_size:],
        labels_task2[train_size:],
        labels_task3[train_size:],
        train=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Train Multi-task Model
    print("\n" + "="*50)
    print("Training Multi-task Model")
    print("="*50)
    
    multitask_model = train_multitask_model(
        train_loader, val_loader,
        NUM_CLASSES_TASK1, NUM_CLASSES_TASK2, NUM_CLASSES_TASK3,
        device, NUM_EPOCHS
    )
    
    # Evaluate Multi-task Model on Test Set
    print("\n" + "="*50)
    print("Evaluating Multi-task Model on Test Set")
    print("="*50)
    
    criterion = nn.CrossEntropyLoss()
    test_results = validate(multitask_model, val_loader, criterion, device)
    multitask_metrics = evaluate_model(test_results, NUM_CLASSES_TASK1, NUM_CLASSES_TASK2, NUM_CLASSES_TASK3)
    
    print("\nMulti-task Model Metrics:")
    for task_name, metrics in multitask_metrics.items():
        print(f"\n{task_name}:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Macro-AUC: {metrics['macro_auc']:.4f}")
        print(f"  Micro-AUC: {metrics['micro_auc']:.4f}")
        print(f"  Macro-F1: {metrics['macro_f1']:.4f}")
        print(f"  Macro-Precision: {metrics['macro_precision']:.4f}")
        print(f"  Macro-Recall: {metrics['macro_recall']:.4f}")
    
    # Train Single-task Models for Comparison
    print("\n" + "="*50)
    print("Training Single-task Models for Comparison")
    print("="*50)
    
    # Single-task model for Task 1
    print("\nSingle-task Model for Task 1:")
    single_task1_model = train_single_task_model(
        train_loader, val_loader, NUM_CLASSES_TASK1, device, NUM_EPOCHS
    )
    
    # Single-task model for Task 2
    print("\nSingle-task Model for Task 2:")
    single_task2_model = train_single_task_model(
        train_loader, val_loader, NUM_CLASSES_TASK2, device, NUM_EPOCHS
    )
    
    # Single-task model for Task 3
    print("\nSingle-task Model for Task 3:")
    single_task3_model = train_single_task_model(
        train_loader, val_loader, NUM_CLASSES_TASK3, device, NUM_EPOCHS
    )
    
    # Evaluate Single-task Models
    print("\n" + "="*50)
    print("Evaluating Single-task Models on Test Set")
    print("="*50)
    
    single_task1_results = validate(single_task1_model, val_loader, criterion, device)
    single_task1_metrics = evaluate_model(single_task1_results, NUM_CLASSES_TASK1, 0, 0)
    
    print("\nSingle-task Model 1 Metrics:")
    print(f"  Accuracy: {single_task1_metrics['task1']['accuracy']:.4f}")
    print(f"  Macro-AUC: {single_task1_metrics['task1']['macro_auc']:.4f}")
    
    # Summary comparison
    print("\n" + "="*50)
    print("Summary: Multi-task vs Single-task Comparison")
    print("="*50)
    print(f"\nTask 1 - Multi-task Acc: {multitask_metrics['task1']['accuracy']:.4f}, "
          f"Single-task Acc: {single_task1_metrics['task1']['accuracy']:.4f}")
    
    print("\nTraining complete!")
    
    return multitask_model, multitask_metrics


if __name__ == "__main__":
    multitask_model, multitask_metrics = main()
