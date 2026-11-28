import os, glob, random, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training Multi-Head ResNet50 on:", device)

mp_all = [p for p in glob.glob("MPIDB/**/*.*", recursive=True) if p.lower().endswith((".jpg", ".png", ".tif")) and "gt" not in p.lower() and "mask" not in p.lower()]
mp_crops = [p for p in mp_all if "/crops/" in p.replace("\\", "/").lower() or "malariae" in p.lower() or "ovale" in p.lower()]
mp = mp_crops if len(mp_crops) > 50 else mp_all

sp_fn = lambda s: 0 if "falciparum" in s else 1 if "vivax" in s else 2 if "malariae" in s else 3 if "ovale" in s else -1
ph_fn = lambda p: 0 if "/r/" in p or "-r" in p or "_r" in p else 1 if "/t/" in p or "-t" in p or "_t" in p else 2 if "/s/" in p or "-s" in p or "_s" in p else 3 if "/g/" in p or "-g" in p or "_g" in p else 0
samples = [(p, 1, sp_fn(p.replace("\\", "/").lower()), ph_fn(p.replace("\\", "/").lower())) for p in mp if sp_fn(p.replace("\\", "/").lower()) != -1]

pn = glob.glob("cell_images/Parasitized/*.png")
hn = glob.glob("cell_images/Uninfected/*.png")
random.shuffle(pn)
random.shuffle(hn)
samples += [(p, 1, -1, -1) for p in pn[:4000]] + [(p, 0, 4, 4) for p in hn[:4500]]
random.shuffle(samples)
print("Curated MP-IDB crops:", len(mp), "| Total training samples:", len(samples))

tfm = transforms.Compose([transforms.Resize((160, 160)), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(25), transforms.ColorJitter(0.25, 0.25, 0.3, 0.08), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

get_item = lambda it, i: (lambda p, st, sp, ph: (tfm(Image.open(p).convert("RGB")), st, sp, ph))(*tuple(it)[i])
MultiDS = type("MultiDS", (Dataset,), {"__init__": lambda s, it: setattr(s, "it", it), "__len__": lambda s: len(s.it), "__getitem__": lambda s, i: get_item(s.it, i)})
loader = DataLoader(MultiDS(samples), batch_size=32, shuffle=True, num_workers=2)

b = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
f = b.fc.in_features
b.fc = nn.Identity()
MultiNet = type("MultiNet", (nn.Module,), {"__init__": lambda s: (nn.Module.__init__(s), setattr(s, "bb", b), setattr(s, "h1", nn.Linear(f, 2)), setattr(s, "h2", nn.Linear(f, 5)), setattr(s, "h3", nn.Linear(f, 5))) and None, "forward": lambda s, x: (lambda z: (s.h1(z), s.h2(z), s.h3(z)))(s.bb(x))})

model = MultiNet().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
c1 = nn.CrossEntropyLoss()
c2 = nn.CrossEntropyLoss(ignore_index=-1)

step = lambda x, st, sp, ph: (opt.zero_grad(), (lambda o1, o2, o3: (lambda loss: (loss.backward(), opt.step(), (loss.item() * x.size(0), (o1.argmax(1) == st).sum().item(), x.size(0)))[2])(c1(o1, st) + c2(o2, sp) + c2(o3, ph)))(*model(x)))[1]
run_ep = lambda ep: (model.train(), (lambda res: print(f"Epoch {ep}/6 | Loss: {sum(r[0] for r in res)/sum(r[2] for r in res):.4f} | Screening Acc: {100*sum(r[1] for r in res)/sum(r[2] for r in res):.2f}%"))([step(x.to(device), st.to(device), sp.to(device), ph.to(device)) for x, st, sp, ph in loader]))

list(map(run_ep, range(1, 7)))
torch.save(model.state_dict(), "erythrosight_v2_multinet.pth")
print("SAVED:", os.path.getsize("erythrosight_v2_multinet.pth"), "bytes")
