"""
transfer learning: ciceklerin siniflandirmasi 102 farkli etiketten olusan bir siniflandirma
mobilnet ile transfer learning
"""

# import

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as  datasets
import torchvision.models as models
from torch.utils.data import DataLoader
from tqdm import tqdm      # egitim surecini izlemek icin kullandigimiz bir ilerleme cubugu
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# %% veri yukleme and data augmentation

# cihaz secimi
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# veri donusum
# 1 klasik donusumler: normalizasyon, tensor donusumu
# 2 mobilenet'e uygun giris boyutunun ayarlanmasi
# 3 data augmentation (yatay cevirme, dondurme, renk oynatma)

transform_train = transforms.Compose([
    transforms.Resize((224, 224)) ,       # mobilenet input size
    transforms.RandomHorizontalFlip(),    # goruntuleri yatay cevirerek veri arttirimi
    transforms.RandomRotation(10),        # goruntuleri 10 dereceye kadar dondurur
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # renk varyasyonlari
    transforms.ToTensor(),                # goruntuleri tensore cevir
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))      # piksel degerlerini normalize et
])

transform_test = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
])

# oxford flowers 102 veri seti yukleme
train_dataset = datasets.Flowers102(root = './data', split='train', transform=transform_train, download=True)
test_dataset  = datasets.Flowers102(root = './data', split='val',   transform=transform_test,  download=True)

# rastgele 5 ornek secimi
indices = torch.randint(len(train_dataset), (5,))   # 0..len-1 arasindan 5 indeks sec
sample = [train_dataset[i] for i in indices]        # secilen ornekleri al (image, label) tuple'lari

# gorsellestirme
# DÜZELTME: plt.subplot(...) tek bir Axes dondurur ve (fig, axes) bekleyen atama TypeError verir.
# Bu nedenle toplu eksen olusturmak icin plt.subplots(1,5, ...) kullanilmali.
fig, axes = plt.subplots(1, 5, figsize=(15, 5))   # <-- HATA GIDERME: subplot -> subplots

for i, (image, label) in enumerate(sample):
    # Tensor(C,H,W) -> Numpy(H,W,C) donusumu
    image = image.numpy().transpose((1,2,0))
    # Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)) tersine cevir: x_norm = (x-0.5)/0.5 => geri almak icin x = x_norm*0.5 + 0.5
    image = (image * 0.5) + 0.5

    axes[i].imshow(image)
    axes[i].set_title(f"Label: {label}")
    axes[i].axis('off')

plt.tight_layout()
plt.show()

# data loader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
                                   


# %% transfer learning tanimla ve fine tuning ve model kaydetme


# mobilnet v2 yukleme
model = models.mobilenet_v2(pretrained = True)  # pretrained=true onceden egitilmis agirliklari kullan


# siniflandirici katmani ekleme
num_ftrs = model.classifier[1].in_features   # mevcut siniflandiricinin giris ozelliklerini aliyoruz
model.classifier[1] = nn.Linear(num_ftrs, 102)  # son katman oxford flower 102 icin degistir
model = model.to(device)

# kayi fonksiyonu ve optimizer tanimlama
criterion = nn.CrossEntropyLoss()   # cok siniflandirma icin capraz entropi kullanimi
optimizer = optim.Adam(model.classifier[1].parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)    # step lr


# model training 
epochs = 3
for epoch in tqdm(range(epochs)):
    model.train()     # modeli egitim moduna alalim
    running_loss = 0.0   # toplam kayip degeri
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()     # onceki gradyanlari sifirla
        outputs = model(images)   # model ile tahmin yapiyoruz
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    scheduler.step()
    print(f"Epoch: {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")   # epoch sonunda ortalama kaybi yazdiriyoruz 


# save model
torch.save(model.state_dict(), 'mobilenet_flowers102.pth')



# %% test ve degerlendirme

model.eval()
all_preds = []
all_labels = []


with torch.no_grad():
    for images, labels in tqdm(test_loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
# confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(12,12))
sns.heatmap(cm, annot = False, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Confusion Matrix')
plt.show()

print(classification_report(all_labels, all_preds))
        
                               



