"""
GAT vs GCN 比赛结果预测对比 - 优化版
提升GAT精度的策略
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, SAGPooling
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 130

DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_gat_gcn_comparison'
os.makedirs(OUTPUT_PATH, exist_ok=True)

OUTCOME_NAMES = ['HomeWin', 'AwayWin', 'Draw']


# ============ 优化后的GAT模型 ============
class EnhancedGATModel(torch.nn.Module):
    """
    增强版GAT模型 - 提升精度的策略:
    1. 残差连接
    2. 层归一化
    3. Dropout正则化
    4. 多头注意力
    5. 更大隐藏层
    """
    def __init__(self, in_channels, hidden_channels=128, out_channels=3, heads=8, dropout=0.3):
        super().__init__()
        self.dropout = dropout

        # 第一层GAT - 多头注意力
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True)
        self.bn1 = torch.nn.BatchNorm1d(hidden_channels * heads)

        # 第二层GAT - 残差连接
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout, concat=True)
        self.bn2 = torch.nn.BatchNorm1d(hidden_channels * heads)

        # 第三层GAT
        self.conv3 = GATConv(hidden_channels * heads, hidden_channels, heads=heads//2, dropout=dropout, concat=False)

        # 分类头
        self.lin1 = torch.nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)
        self.dropout_layer = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        # 第一层
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout_layer(x)

        # 第二层 + 残差
        x_res = x
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.dropout_layer(x)
        x = x + x_res  # 残差连接

        # 第三层
        x = self.conv3(x, edge_index)
        x = F.elu(x)

        # 全局池化
        x = global_mean_pool(x, batch)

        # 分类
        x = self.lin1(x)
        x = F.elu(x)
        x = self.dropout_layer(x)
        x = self.lin2(x)

        return x


# ============ 对比模型 ============
class GCNModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=128, out_channels=3, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


class SimpleGATModel(torch.nn.Module):
    """简化GAT用于对比"""
    def __init__(self, in_channels, hidden_channels=64, out_channels=3, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.1)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=0.1)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# ============ 训练函数 ============
def train_epoch(model, loader, optimizer, criterion, device, model_type='gat', scheduler=None):
    model.train()
    losses = []
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_index, batch.batch)

        # 标签平滑
        loss = criterion(logits, batch.y)
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        if scheduler:
            scheduler.step()

        losses.append(loss.item())

    return np.mean(losses)


@torch.no_grad()
def evaluate(model, loader, device, model_type='gat'):
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)

        preds = logits.argmax(dim=1).cpu().numpy()
        labels = batch.y.cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels)

    return np.array(all_preds), np.array(all_labels)


def load_dataset():
    """从data_loader加载数据"""
    from data_loader import load_and_process_data

    print("加载数据...")
    dataset = load_and_process_data(DATA_PATH, num_matches=3000)

    valid_data = []
    for data in dataset:
        label = data.y.item() if hasattr(data.y, 'item') else data.y[0].item()
        if label in [0, 1, 2]:
            clean_data = Data(
                x=data.x,
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                y=data.y,
            )
            if hasattr(data, 'graph_attr') and data.graph_attr is not None:
                clean_data.graph_attr = data.graph_attr
            valid_data.append(clean_data)

    print(f"有效样本数: {len(valid_data)}")
    return valid_data


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    dataset = load_dataset()

    if len(dataset) == 0:
        print("没有找到有效数据！")
        return

    # 标签分布
    labels = [d.y.item() if hasattr(d.y, 'item') else d.y[0].item() for d in dataset]
    print(f"标签分布: HomeWin={labels.count(0)}, Draw={labels.count(1)}, AwayWin={labels.count(2)}")

    # 划分数据
    train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=42, stratify=labels)
    print(f"训练集: {len(train_data)}, 测试集: {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    in_channels = dataset[0].x.size(1)
    print(f"节点特征维度: {in_channels}")

    # ============ 训练增强版GAT ============
    print("\n" + "="*60)
    print("训练增强版GAT模型...")
    print("="*60)

    # 增强版GAT
    gat_model = EnhancedGATModel(
        in_channels=in_channels,
        hidden_channels=128,
        out_channels=3,
        heads=8,
        dropout=0.3
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)  # 标签平滑
    optimizer = torch.optim.AdamW(gat_model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150)

    epochs = 150
    gat_losses, gat_accs = [], []

    for epoch in range(epochs):
        loss = train_epoch(gat_model, train_loader, optimizer, criterion, device, 'gat', scheduler)
        preds, labels = evaluate(gat_model, test_loader, device, 'gat')
        acc = accuracy_score(labels, preds)
        gat_losses.append(loss)
        gat_accs.append(acc)

        if (epoch + 1) % 30 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d} | Loss: {loss:.4f} | Acc: {acc:.3f}")

    gat_preds, gat_labels = evaluate(gat_model, test_loader, device, 'gat')
    gat_f1 = f1_score(gat_labels, gat_preds, average='macro')
    gat_acc = accuracy_score(gat_labels, gat_preds)
    print(f"\n增强版GAT结果: Acc={gat_acc:.3f}, F1={gat_f1:.3f}")

    # ============ 训练普通GAT用于对比 ============
    print("\n" + "="*60)
    print("训练普通GAT模型...")
    print("="*60)

    simple_gat = SimpleGATModel(in_channels, hidden_channels=64, out_channels=3, heads=4).to(device)
    optimizer_sg = torch.optim.Adam(simple_gat.parameters(), lr=0.003, weight_decay=1e-4)
    criterion_sg = torch.nn.CrossEntropyLoss()

    sg_losses, sg_accs = [], []

    for epoch in range(100):
        loss = train_epoch(simple_gat, train_loader, optimizer_sg, criterion_sg, device, 'gat')
        preds, labels = evaluate(simple_gat, test_loader, device, 'gat')
        acc = accuracy_score(labels, preds)
        sg_losses.append(loss)
        sg_accs.append(acc)

    sg_preds, sg_labels = evaluate(simple_gat, test_loader, device, 'gat')
    sg_f1 = f1_score(sg_labels, sg_preds, average='macro')
    sg_acc = accuracy_score(sg_labels, sg_preds)
    print(f"普通GAT结果: Acc={sg_acc:.3f}, F1={sg_f1:.3f}")

    # ============ 训练GCN用于对比 ============
    print("\n" + "="*60)
    print("训练GCN模型...")
    print("="*60)

    gcn_model = GCNModel(in_channels, hidden_channels=128, out_channels=3, dropout=0.3).to(device)
    optimizer_gcn = torch.optim.AdamW(gcn_model.parameters(), lr=0.005, weight_decay=1e-4)
    criterion_gcn = torch.nn.CrossEntropyLoss()

    gcn_losses, gcn_accs = [], []

    for epoch in range(100):
        loss = train_epoch(gcn_model, train_loader, optimizer_gcn, criterion_gcn, device, 'gcn')
        preds, labels = evaluate(gcn_model, test_loader, device, 'gcn')
        acc = accuracy_score(labels, preds)
        gcn_losses.append(loss)
        gcn_accs.append(acc)

    gcn_preds, gcn_labels = evaluate(gcn_model, test_loader, device, 'gcn')
    gcn_f1 = f1_score(gcn_labels, gcn_preds, average='macro')
    gcn_acc = accuracy_score(gcn_labels, gcn_preds)
    print(f"GCN结果: Acc={gcn_acc:.3f}, F1={gcn_f1:.3f}")

    # ============ 可视化 ============
    print("\n" + "="*60)
    print("生成可视化...")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. 损失函数曲线
    ax = axes[0, 0]
    ax.plot(gcn_losses[:len(gat_losses)], label='GCN', color='#e74c3c', linewidth=2)
    ax.plot(sg_losses, label='Simple GAT', color='#9b59b6', linewidth=2, linestyle='--')
    ax.plot(gat_losses, label='Enhanced GAT', color='#3498db', linewidth=2.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. 准确率曲线
    ax = axes[0, 1]
    ax.plot(gcn_accs[:len(gat_accs)], label='GCN', color='#e74c3c', linewidth=2)
    ax.plot(sg_accs, label='Simple GAT', color='#9b59b6', linewidth=2, linestyle='--')
    ax.plot(gat_accs, label='Enhanced GAT', color='#3498db', linewidth=2.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Test Accuracy Comparison', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    # 3. 混淆矩阵 - 增强GAT
    ax = axes[1, 0]
    cm_gat = confusion_matrix(gat_labels, gat_preds)
    im = ax.imshow(cm_gat, cmap='Blues', aspect='auto')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm_gat[i, j], ha='center', va='center',
                   color='white' if cm_gat[i, j] > cm_gat.max()/2 else 'black', fontsize=14, fontweight='bold')
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(OUTCOME_NAMES)
    ax.set_yticklabels(OUTCOME_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Enhanced GAT Confusion Matrix\nAcc: {gat_acc:.3f} | F1: {gat_f1:.3f}', fontweight='bold')
    plt.colorbar(im, ax=ax)

    # 4. 性能对比柱状图
    ax = axes[1, 1]
    models = ['GCN', 'Simple GAT', 'Enhanced GAT']
    accs = [gcn_acc, sg_acc, gat_acc]
    f1s = [gcn_f1, sg_f1, gat_f1]
    colors = ['#e74c3c', '#9b59b6', '#3498db']

    x = np.arange(3)
    width = 0.35
    bars1 = ax.bar(x - width/2, accs, width, label='Accuracy', color=colors, alpha=0.8)
    ax.bar(x + width/2, f1s, width, label='F1 Score', color=colors, alpha=0.4, hatch='///')

    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1)

    for bar, val in zip(bars1, accs):
        ax.annotate(f'{val:.3f}', xy=(bar.get_x() + bar.get_width()/2, val),
                   xytext=(0, 5), textcoords='offset points', ha='center', fontsize=11, fontweight='bold')

    plt.suptitle('GCN vs GAT: Enhanced Model Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_PATH, 'gat_gcn_comparison_v2.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"已保存: {save_path}")

    # ============ 详细分类报告 ============
    print("\n" + "="*60)
    print("详细分类报告 - Enhanced GAT:")
    print("="*60)
    print(classification_report(gat_labels, gat_preds, target_names=OUTCOME_NAMES))

    print("\n" + "="*60)
    print("模型对比总结:")
    print("="*60)
    print(f"  GCN:           Acc={gcn_acc:.3f}, F1={gcn_f1:.3f}")
    print(f"  Simple GAT:    Acc={sg_acc:.3f}, F1={sg_f1:.3f}")
    print(f"  Enhanced GAT:  Acc={gat_acc:.3f}, F1={gat_f1:.3f} ← 提升 {((gat_acc - sg_acc) / sg_acc * 100):.1f}%")
    print("="*60)

    return gat_acc, gat_f1


if __name__ == "__main__":
    main()
