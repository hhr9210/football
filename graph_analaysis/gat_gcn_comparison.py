"""
GAT vs GCN 比赛结果预测对比
生成混淆矩阵和损失函数下降曲线
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# OpenMP fix
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 设置
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 130

DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_gat_gcn_comparison'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# 标签名
OUTCOME_NAMES = ['HomeWin', 'AwayWin', 'Draw']
COLORS = {'HomeWin': '#4e79a7', 'AwayWin': '#e15759', 'Draw': '#59a14f'}

# ============ 模型定义 ============
class GCNModel(torch.nn.Module):
    """GCN模型 - 预测比赛结果"""
    def __init__(self, in_channels, hidden_channels, out_channels=3):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


class GATModel(torch.nn.Module):
    """GAT模型 - 预测比赛结果"""
    def __init__(self, in_channels, hidden_channels, out_channels=3, heads=4):
        super().__init__()
        # GAT需要更多参数空间
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.1)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=0.1)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch, return_attention=False):
        x = F.elu(self.conv1(x, edge_index))
        if return_attention:
            x, (edge_index_out, attn_w) = self.conv2(x, edge_index, return_attention_weights=True)
        else:
            x = self.conv2(x, edge_index)
            attn_w = None
        x = F.elu(x)
        x = global_mean_pool(x, batch)
        return self.lin(x), attn_w


# ============ 训练函数 ============
def train_epoch(model, loader, optimizer, criterion, device, model_type='gcn'):
    model.train()
    losses = []
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        if model_type == 'gcn':
            logits = model(batch.x, batch.edge_index, batch.batch)
        else:
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
        
        # 三分类：主胜/客胜/平局
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    
    return np.mean(losses)


@torch.no_grad()
def evaluate(model, loader, device, model_type='gcn'):
    model.eval()
    all_preds, all_labels = [], []
    
    for batch in loader:
        batch = batch.to(device)
        if model_type == 'gcn':
            logits = model(batch.x, batch.edge_index, batch.batch)
        else:
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
        
        preds = logits.argmax(dim=1).cpu().numpy()
        labels = batch.y.cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels)
    
    return np.array(all_preds), np.array(all_labels)


# ============ 加载数据 ============
def load_dataset():
    """从data_loader加载数据"""
    from data_loader import load_and_process_data
    
    print("加载数据...")
    dataset = load_and_process_data(DATA_PATH, num_matches=2000)  # 使用部分数据加速
    
    # 过滤掉标签为0.0的样本（二分类版本），保留三分类
    # 并只保留PyG标准字段，移除自定义字段
    valid_data = []
    for data in dataset:
        # 检查标签
        label = data.y.item() if hasattr(data.y, 'item') else data.y[0].item()
        if label in [0, 1, 2]:  # 有效的三分类标签
            # 创建干净的Data对象，只包含必要字段
            clean_data = Data(
                x=data.x,
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                y=data.y,
            )
            # 如果有graph_attr
            if hasattr(data, 'graph_attr') and data.graph_attr is not None:
                clean_data.graph_attr = data.graph_attr
            valid_data.append(clean_data)
    
    print(f"有效样本数: {len(valid_data)}")
    return valid_data


# ============ 主程序 ============
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    dataset = load_dataset()
    
    if len(dataset) == 0:
        print("没有找到有效数据！")
        return
    
    # 划分训练/测试集
    train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=42)
    print(f"训练集: {len(train_data)}, 测试集: {len(test_data)}")
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
    
    # 获取特征维度
    in_channels = dataset[0].x.size(1)
    print(f"节点特征维度: {in_channels}")
    
    # 创建模型
    hidden_dim = 64  # GCN用64
    
    gcn_model = GCNModel(in_channels, hidden_dim, out_channels=3).to(device)
    gat_model = GATModel(in_channels, hidden_dim, out_channels=3, heads=4).to(device)  # GAT用64/4=16 * 4头
    
    criterion = torch.nn.CrossEntropyLoss()
    gcn_optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.005, weight_decay=1e-4)
    gat_optimizer = torch.optim.Adam(gat_model.parameters(), lr=0.003, weight_decay=1e-4)
    
    # 训练
    epochs = 100
    gcn_losses, gat_losses = [], []
    gcn_accs, gat_accs = [], []
    
    print(f"\n开始训练 {epochs} 轮...")
    
    for epoch in range(epochs):
        # GCN训练
        gcn_loss = train_epoch(gcn_model, train_loader, gcn_optimizer, criterion, device, 'gcn')
        gcn_preds, gcn_labels = evaluate(gcn_model, test_loader, device, 'gcn')
        gcn_acc = accuracy_score(gcn_labels, gcn_preds)
        gcn_losses.append(gcn_loss)
        gcn_accs.append(gcn_acc)
        
        # GAT训练
        gat_loss = train_epoch(gat_model, train_loader, gat_optimizer, criterion, device, 'gat')
        gat_preds, gat_labels = evaluate(gat_model, test_loader, device, 'gat')
        gat_acc = accuracy_score(gat_labels, gat_preds)
        gat_losses.append(gat_loss)
        gat_accs.append(gat_acc)
        
        if (epoch + 1) % 30 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d} | GCN Loss: {gcn_loss:.4f} Acc: {gcn_acc:.3f} | "
                  f"GAT Loss: {gat_loss:.4f} Acc: {gat_acc:.3f}")
    
    # 最终评估
    gcn_preds_final, gcn_labels_final = evaluate(gcn_model, test_loader, device, 'gcn')
    gat_preds_final, gat_labels_final = evaluate(gat_model, test_loader, device, 'gat')
    
    gcn_f1 = f1_score(gcn_labels_final, gcn_preds_final, average='macro')
    gat_f1 = f1_score(gat_labels_final, gat_preds_final, average='macro')
    
    print(f"\n{'='*50}")
    print("最终结果:")
    print(f"  GCN - Accuracy: {accuracy_score(gcn_labels_final, gcn_preds_final):.3f}, F1: {gcn_f1:.3f}")
    print(f"  GAT - Accuracy: {accuracy_score(gat_labels_final, gat_preds_final):.3f}, F1: {gat_f1:.3f}")
    print(f"{'='*50}")
    
    # ============ 可视化 ============
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. 损失函数曲线
    ax = axes[0, 0]
    ax.plot(gcn_losses, label='GCN', color='#e74c3c', linewidth=2)
    ax.plot(gat_losses, label='GAT', color='#3498db', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, epochs)
    
    # 2. 准确率曲线
    ax = axes[0, 1]
    ax.plot(gcn_accs, label='GCN', color='#e74c3c', linewidth=2)
    ax.plot(gat_accs, label='GAT', color='#3498db', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Test Accuracy Comparison', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, epochs)
    ax.set_ylim(0, 1)
    
    # 3. GCN混淆矩阵
    ax = axes[1, 0]
    cm_gcn = confusion_matrix(gcn_labels_final, gcn_preds_final)
    im = ax.imshow(cm_gcn, cmap='Blues', aspect='auto')
    
    for i in range(3):
        for j in range(3):
            text = ax.text(j, i, cm_gcn[i, j], ha='center', va='center', 
                         color='white' if cm_gcn[i, j] > cm_gcn.max()/2 else 'black', fontsize=14)
    
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(OUTCOME_NAMES)
    ax.set_yticklabels(OUTCOME_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'GCN Confusion Matrix\nAcc: {accuracy_score(gcn_labels_final, gcn_preds_final):.3f} | F1: {gcn_f1:.3f}', 
                fontweight='bold')
    plt.colorbar(im, ax=ax)
    
    # 4. GAT混淆矩阵
    ax = axes[1, 1]
    cm_gat = confusion_matrix(gat_labels_final, gat_preds_final)
    im = ax.imshow(cm_gat, cmap='Oranges', aspect='auto')
    
    for i in range(3):
        for j in range(3):
            text = ax.text(j, i, cm_gat[i, j], ha='center', va='center',
                         color='white' if cm_gat[i, j] > cm_gat.max()/2 else 'black', fontsize=14)
    
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(OUTCOME_NAMES)
    ax.set_yticklabels(OUTCOME_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'GAT Confusion Matrix\nAcc: {accuracy_score(gat_labels_final, gat_preds_final):.3f} | F1: {gat_f1:.3f}', 
                fontweight='bold')
    plt.colorbar(im, ax=ax)
    
    plt.suptitle('GCN vs GAT: Match Outcome Prediction', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = os.path.join(OUTPUT_PATH, 'gat_gcn_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    # plt.show()
    print(f"\n已保存: {save_path}")
    
    # ============ 单独保存各指标 ============
    # 损失曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(gcn_losses, label='GCN', color='#e74c3c', linewidth=2.5, alpha=0.8)
    ax.plot(gat_losses, label='GAT', color='#3498db', linewidth=2.5, alpha=0.8)
    ax.fill_between(range(len(gcn_losses)), gcn_losses, alpha=0.2, color='#e74c3c')
    ax.fill_between(range(len(gat_losses)), gat_losses, alpha=0.2, color='#3498db')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss: GCN vs GAT', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, epochs)
    
    # 添加最终值标注
    ax.annotate(f'GCN: {gcn_losses[-1]:.4f}', xy=(len(gcn_losses)-1, gcn_losses[-1]),
               xytext=(len(gcn_losses)-30, gcn_losses[-1]+0.1),
               arrowprops=dict(arrowstyle='->', color='#e74c3c'),
               fontsize=10, color='#e74c3c')
    ax.annotate(f'GAT: {gat_losses[-1]:.4f}', xy=(len(gat_losses)-1, gat_losses[-1]),
               xytext=(len(gat_losses)-30, gat_losses[-1]-0.1),
               arrowprops=dict(arrowstyle='->', color='#3498db'),
               fontsize=10, color='#3498db')
    
    plt.tight_layout()
    loss_path = os.path.join(OUTPUT_PATH, 'loss_curves.png')
    plt.savefig(loss_path, dpi=150, bbox_inches='tight', facecolor='white')
    # plt.show()
    print(f"已保存: {loss_path}")
    
    # 混淆矩阵对比（并排）
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # GCN
    ax = axes[0]
    im = ax.imshow(cm_gcn, cmap='Reds', aspect='auto')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm_gcn[i, j], ha='center', va='center', 
                   color='white' if cm_gcn[i, j] > cm_gcn.max()/2 else 'black', fontsize=14, fontweight='bold')
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(OUTCOME_NAMES)
    ax.set_yticklabels(OUTCOME_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'GCN\nAcc: {accuracy_score(gcn_labels_final, gcn_preds_final):.3f}', fontweight='bold')
    plt.colorbar(im, ax=ax)
    
    # GAT
    ax = axes[1]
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
    ax.set_title(f'GAT\nAcc: {accuracy_score(gat_labels_final, gat_preds_final):.3f}', fontweight='bold')
    plt.colorbar(im, ax=ax)
    
    # 准确率对比柱状图
    ax = axes[2]
    accs = [accuracy_score(gcn_labels_final, gcn_preds_final), 
            accuracy_score(gat_labels_final, gat_preds_final)]
    f1s = [gcn_f1, gat_f1]
    x = np.arange(2)
    width = 0.35
    
    bars1 = ax.bar(x - width/2, accs, width, label='Accuracy', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x + width/2, f1s, width, label='F1 Score', color='#9b59b6', alpha=0.8)
    
    ax.set_ylabel('Score')
    ax.set_title('Performance Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['GCN', 'GAT'])
    ax.legend()
    ax.set_ylim(0, 1)
    
    for bar, val in zip(bars1, accs):
        ax.annotate(f'{val:.3f}', xy=(bar.get_x() + bar.get_width()/2, val),
                   xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
    for bar, val in zip(bars2, f1s):
        ax.annotate(f'{val:.3f}', xy=(bar.get_x() + bar.get_width()/2, val),
                   xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
    
    plt.tight_layout()
    cmp_path = os.path.join(OUTPUT_PATH, 'accuracy_confusion.png')
    plt.savefig(cmp_path, dpi=150, bbox_inches='tight', facecolor='white')
    # plt.show()
    print(f"已保存: {cmp_path}")
    
    print("\n" + "="*50)
    print("所有可视化已保存到:", OUTPUT_PATH)
    print("="*50)


if __name__ == "__main__":
    main()
