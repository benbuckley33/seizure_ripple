import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch import optim
import json
from sklearn.model_selection import train_test_split
#================================================================================
#Load in data
#================================================================================
candidate_len = 150

recordings = [
    {'path': '/media/ben3X/(C)LFP_Ripples/REAL_TESTING_SCOTT', 'hpc_ch': 0, 'labels': 'labels.json' },
    {'path': '/media/ben3X/(C)LFP_Ripples/REAL_TESTING_BEN', 'hpc_ch': 0, 'labels': 'labels.json' }
]


x = []
y=  []
recording_ids = []

for rec_idx, rec in  enumerate(recordings):
    lfp = np.load(rec['path'] + '/lfp.npy')
    rip_filt = np.load(rec['path'] + '/ripple_filtered.npy')
    cort_env = np.load(rec['path'] + '/cort_env.npy')
    with open(rec['path'] + '/validated_ripples.json') as file:
        candidates = json.load(file)
    with open(rec['path'] + '/labels.json') as file:
        labels = json.load(file)

    for i, value in labels.items():
        lbl = value['label']
        if lbl == -1:
            continue
        cand = candidates[int(i)]
        cand_center = (cand['start_sample'] + cand['end_sample']) / 2
        cand_start = round(cand_center - (candidate_len / 2))
        cand_end = round(cand_center + (candidate_len / 2))
        if cand_start < 0 or cand_end > lfp.shape[0]:
            continue

        cand_lfp = lfp[cand_start:cand_end, rec['hpc_ch']]
        zlfp = (cand_lfp - np.mean(cand_lfp)) / np.std(cand_lfp)
        cand_filt = rip_filt[cand_start:cand_end, rec['hpc_ch']]
        zfilt = (cand_filt - np.mean(cand_filt)) / np.std(cand_filt)
        cand_cort = cort_env[cand_start:cand_end]
        zcort = (cand_cort - np.mean(cand_cort)) / (np.std(cand_cort) + 1e-8)
        x.append(np.stack([zlfp, zfilt, zcort], axis = 0))
        y.append(lbl)
        recording_ids.append(rec_idx)
x = np.array(x)
y = np.array(y)
recording_ids = np.array(recording_ids)

from sklearn.model_selection import train_test_split

within_rec = 1  # which recording to use for the within-recording test (0 = SCOTT, 1 = BEN)
mask = recording_ids == within_rec
x_within = x[mask]
y_within = y[mask]

x_train, x_val, y_train, y_val = train_test_split(
    x_within, y_within, test_size=0.25, random_state=42, stratify=y_within
)
epochs = 100
#================================================================================
#Dataset class
#================================================================================
class Data(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype = torch.float32)
        self.y = torch.tensor(y, dtype = torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = self.x[i]
        y = self.y[i]
        return x, y

#================================================================================
#Feed to Dataloader
#================================================================================
train = Data(x_train, y_train)
val = Data(x_val, y_val)
train_loader = DataLoader(train, batch_size= 32, shuffle = True)
val_loader = DataLoader(val, batch_size= 32, shuffle = False)
#================================================================================
#Define CNN architecture
#================================================================================
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 8, 7)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.AdaptiveAvgPool1d(50)
        self.conv2 = nn.Conv1d(8, 16, 5)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.AdaptiveAvgPool1d(8)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(128, 2)
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x
#================================================================================
#Train and test model
#================================================================================
model = CNN() 
pos = (y_train == 1).sum()
neg = (y_train == 0).sum()
weight = torch.tensor([pos/neg, 1.0], dtype=torch.float32)
criterion = nn.CrossEntropyLoss(weight = weight)  #loss function
optimizer = optim.Adam(model.parameters(), lr = 1e-3) #function that decides how to use gradient to update weights

best_f1 = 0
for i in range(epochs):
    model.train()
    train_loss_total = 0
    for x, y in train_loader:
        optimizer.zero_grad() #zero gradient
        predictions = model(x)    #sending a batch through to the model to get predictions
        loss = criterion(predictions, y)  #tests to see how different predictions are from true labels (y)
        loss.backward()   #makes gradient
        optimizer.step() #adjusts weights in the direction of the gradient that reduces loss.
        train_loss_total += loss.item() * x.size(0)
    train_loss_avg = train_loss_total / len(train)

    pred_bool = []
    real_bool = []
    val_loss_total = 0
    model.eval()
    with torch.no_grad():
        for x, y in val_loader:
            val_predictions = model(x)
            predicted_class = val_predictions.argmax(dim = 1)
            val_loss = criterion(val_predictions, y)
            val_loss_total += val_loss.item() * x.size(0)
            pred_bool.append(predicted_class)
            real_bool.append(y)
    val_loss_avg = val_loss_total / len(val)
#================================================================================
#Testing the algorithm
#================================================================================
    pred_bool = torch.cat(pred_bool)
    real_bool = torch.cat(real_bool)
    tp = ((pred_bool == 1) & (real_bool == 1)).sum()
    fp = ((pred_bool == 1) & (real_bool == 0)).sum()
    fn = ((pred_bool == 0) & (real_bool == 1)).sum()
    tn = ((pred_bool == 0) & (real_bool == 0)).sum()
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    F1 = 2*(precision * recall) / (precision + recall)
    if F1 > best_f1:
        best_f1 = F1
        torch.save(model.state_dict(), f'/media/ben3X/(C)LFP_Ripples/model_fold{within_rec}.pt')

    print(f'Epoch {i}: Train loss: {train_loss_avg:.4f}  Val loss: {val_loss_avg:.4f}')
    print(f'Accuracy: {accuracy}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'Specificity: {specificity}')
    print(f'F1 score: {F1}')

new_model = CNN()
state_dict = torch.load(f'/media/ben3X/(C)LFP_Ripples/model_fold{within_rec}.pt')
new_model.load_state_dict(state_dict)

thresholds = np.arange(0, 1, 0.01)
probs = []
real_vals = []
new_model.eval()
with torch.no_grad():
    for x, y in val_loader:
        model_preds = new_model(x)
        probs.append(model_preds.softmax(dim = 1))
        real_vals.append(y)
    probs = torch.cat(probs)
    real_vals = torch.cat(real_vals)
    results = []

    for i in thresholds:
        new_pred = i < probs[:,1]
        tp = ((new_pred == 1) & (real_vals == 1)).sum()
        fp = ((new_pred == 1) & (real_vals == 0)).sum()
        fn = ((new_pred == 0) & (real_vals == 1)).sum()
        tn = ((new_pred == 0) & (real_vals == 0)).sum()
        accuracy = (tp + tn) / (tp + fp + fn + tn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        specificity = tn / (tn + fp)
        results.append([i, precision, recall, specificity])
print(results)
               
import matplotlib.pyplot as plt

results_arr = np.array(results)  # columns: threshold, precision, recall, specificity

plt.figure(figsize=(8,5))
plt.plot(results_arr[:,0], results_arr[:,2], label='Recall', marker='o')
plt.plot(results_arr[:,0], results_arr[:,3], label='Specificity', marker='o')
plt.axhline(0.95, color='gray', linestyle='--', linewidth=0.8, label='95% target')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Recall / Specificity vs Threshold')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('/media/ben3X/(C)LFP_Ripples/threshold_sweep.png', dpi=150)
plt.show()


#================================================================================
#Run and save on all events
#================================================================================
# rec = recordings[test_rec]
# lfp = np.load(rec['path'] + '/lfp.npy')
# rip_filt = np.load(rec['path'] + '/ripple_filtered.npy')
# with open(rec['path'] + '/validated_ripples.json') as file:
#     candidates = json.load(file)
# ch = rec['hpc_ch']

# z = []
# valid_idx = []
# for idx, cand in enumerate(candidates):
#     event_center = (cand['start_sample'] + cand['end_sample']) / 2
#     event_start = round(event_center - (candidate_len / 2))
#     event_end  = round(event_center + (candidate_len / 2))
#     if event_start < 0 or event_end > lfp.shape[0]:
#         continue
#     event_lfp = lfp[event_start:event_end, ch]
#     zevent_lfp = (event_lfp - np.mean(event_lfp)) / np.std(event_lfp)
#     event_band = rip_filt[event_start:event_end, ch]
#     zevent_band = (event_band - np.mean(event_band)) / np.std(event_band)
#     z.append(np.stack([zevent_lfp,zevent_band]))
#     valid_idx.append(idx)
# z = np.array(z)

# z_tensor = torch.tensor(z, dtype = torch.float32)
# model.eval()
# with torch.no_grad():
#     rip_pred = model(z_tensor)
#     rip_class = rip_pred.argmax(dim = 1)
#     final_labels = np.zeros(len(candidates), dtype = int)
#     final_labels[valid_idx] = rip_class.numpy()

#     with open(rec['path'] + '/final_labels.json', 'w') as file:
#         json.dump(final_labels.tolist(), file)

# print(f'Train class balance: {y_train.sum()} positives / {len(y_train)} total')
# print(f'Val class balance: {y_val.sum()} positives / {len(y_val)} total')