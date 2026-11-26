"""
Oxford-IIIT Pet: three MobileNetV3-Small transfer-learning strategies.
Run from project root: python src/experiment.py --data-dir data --output-dir results
The script saves split indices, class counts, validation-selected checkpoints,
test metrics, confusion matrices, and representative predictions.
"""
import argparse, json, os, random, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
PATIENCE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Strict deterministic mode can fail for some ops on some devices.
    torch.use_deterministic_algorithms(True, warn_only=True)

def make_transforms():
    weights = MobileNet_V3_Small_Weights.DEFAULT
    # Weight recipe: RGB, resize 256, center crop 224, ImageNet mean/std.
    mean, std = weights.transforms().mean, weights.transforms().std
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.80, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    eval_tf = weights.transforms()
    return train_tf, eval_tf

class TransformSubset(Dataset):
    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, list(indices), transform
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        image, label = Image.open(self.base._images[self.indices[i]]).convert('RGB'), int(self.base._labels[self.indices[i]])
        return self.transform(image), label, self.indices[i]

def build_model(trainable_head=False):
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 37)
    if trainable_head:
        for p in model.features.parameters(): p.requires_grad = False
        for p in model.classifier.parameters(): p.requires_grad = True
    else:
        for p in model.parameters(): p.requires_grad = True
    return model

def loaders(trainval, train_idx, val_idx, test, batch):
    train_tf, eval_tf = make_transforms()
    train_ds = TransformSubset(trainval, train_idx, train_tf)
    val_ds = TransformSubset(trainval, val_idx, eval_tf)
    test_ds = TransformSubset(test, range(len(test)), eval_tf)
    gen = torch.Generator().manual_seed(SEED)
    kw = dict(batch_size=batch, num_workers=0, pin_memory=torch.cuda.is_available())
    return (DataLoader(train_ds, shuffle=True, generator=gen, **kw),
            DataLoader(val_ds, shuffle=False, **kw),
            DataLoader(test_ds, shuffle=False, **kw))

def evaluate_nn(model, loader, criterion=None):
    model.eval(); ys=[]; ps=[]; loss_sum=0.; n=0
    with torch.no_grad():
        for x,y,_ in loader:
            x,y=x.to(DEVICE),y.to(DEVICE)
            z=model(x)
            if criterion:
                loss_sum += criterion(z,y).item()*len(y); n += len(y)
            ys.extend(y.cpu().numpy()); ps.extend(z.argmax(1).cpu().numpy())
    return (np.asarray(ys), np.asarray(ps), loss_sum/max(n,1) if criterion else None)


def train_nn(name, head_only, train_loader, val_loader, outdir, epochs, lr):
    model = build_model(trainable_head=head_only).to(DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1
    best_epoch = 0
    bad = 0
    history = []

    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()

        # Keep frozen feature extractor and BatchNorm layers fixed.
        if head_only:
            model.features.eval()

        running = 0.0
        seen = 0

        for x, y, _ in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            running += loss.item() * len(y)
            seen += len(y)

        vy, vp, vl = evaluate_nn(model, val_loader, criterion)
        vf1 = f1_score(vy, vp, average="macro")

        history.append({
            "epoch": epoch,
            "train_loss": running / seen,
            "val_loss": vl,
            "val_accuracy": accuracy_score(vy, vp),
            "val_macro_f1": vf1
        })

        print(f"{name} epoch {epoch}: val_f1={vf1:.4f}")

        if vf1 > best_f1:
            best_f1 = vf1
            best_epoch = epoch
            bad = 0
            torch.save(model.state_dict(), outdir / f"{name}.pth")
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    elapsed = time.perf_counter() - start

    pd.DataFrame(history).to_csv(
        outdir / f"{name}_history.csv", index=False
    )

    model.load_state_dict(
        torch.load(
            outdir / f"{name}.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    return model, elapsed, best_epoch, sum(p.numel() for p in params)


def extract_features(model, loader):
    model.eval(); feats=[]; labels=[]; indices=[]
    with torch.no_grad():
        for x,y,idx in loader:
            x=x.to(DEVICE)
            z=model.avgpool(model.features(x))
            z=torch.flatten(z,1)
            feats.append(z.cpu().numpy()); labels.extend(y.numpy()); indices.extend(idx.numpy())
    return np.concatenate(feats), np.asarray(labels), np.asarray(indices)

def save_eval(name, y, pred, class_names, outdir, trainable, elapsed, details):
    acc=accuracy_score(y,pred); mf1=f1_score(y,pred,average="macro")
    cm=confusion_matrix(y,pred,labels=np.arange(37))
    pd.DataFrame(cm,index=class_names,columns=class_names).to_csv(outdir/f"{name}_confusion_matrix.csv")
    plt.figure(figsize=(16,14))
    sns.heatmap(cm,xticklabels=class_names,yticklabels=class_names,cmap="Blues",cbar=True)
    plt.xlabel("Predicted breed"); plt.ylabel("True breed"); plt.title(f"{name}: test confusion matrix")
    plt.xticks(rotation=90); plt.yticks(rotation=0); plt.tight_layout()
    plt.savefig(outdir/f"{name}_confusion_matrix.png",dpi=180); plt.close()
    pd.DataFrame(classification_report(y,pred,target_names=class_names,output_dict=True)).T.to_csv(outdir/f"{name}_class_report.csv")
    wrong=np.where(y!=pred)[0]; right=np.where(y==pred)[0]
    examples=[]
    for kind, arr in [("correct",right[:8]),("incorrect",wrong[:12])]:
        for i in arr:
            examples.append({"type":kind,"true":class_names[int(y[i])],"predicted":class_names[int(pred[i])]})
    pd.DataFrame(examples).to_csv(outdir/f"{name}_examples.csv",index=False)
    return {"approach":name,"test_accuracy":acc,"test_macro_f1":mf1,
            "trainable_parameters":int(trainable),"training_or_extraction_seconds":elapsed,**details}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="data"); ap.add_argument("--output-dir",default="results")
    ap.add_argument("--epochs",type=int,default=EPOCHS); ap.add_argument("--batch-size",type=int,default=BATCH_SIZE)
    args=ap.parse_args(); seed_everything()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    ck=Path("checkpoints"); ck.mkdir(exist_ok=True)
    trainval=OxfordIIITPet(args.data_dir,split="trainval",target_types="category",download=True)
    test=OxfordIIITPet(args.data_dir,split="test",target_types="category",download=True)
    y=np.asarray(trainval._labels)
    tr,va=train_test_split(np.arange(len(y)),test_size=0.20,random_state=SEED,stratify=y)
    np.savez(out/"split_indices.npz",train=tr,val=va)
    # Get the breed names from the Oxford-IIIT Pet dataset.
    class_names = getattr(trainval, "classes", None)

    if class_names is None:
        class_names = getattr(trainval, "_breed_names", None)

    if class_names is None:
        raise RuntimeError("Could not find Oxford-IIIT Pet breed names.")

    if len(class_names) != 37:
        raise ValueError(
            f"Expected 37 breeds, but found {len(class_names)}."
        )

    print("Number of classes:", len(class_names))
    print("First five classes:", class_names[:5])

    # Count images in each breed for every data split.
    counts = []

    for split, labels in [
        ("train", y[tr]),
        ("validation", y[va]),
        ("test", np.asarray(test._labels))
    ]:
        vals = np.bincount(labels, minlength=37)

        for i, breed in enumerate(class_names):
            counts.append({
                "split": split,
                "class_id": i,
                "breed": breed,
                "images": int(vals[i])
            })

    pd.DataFrame(counts).to_csv(
        out / "class_counts.csv", index=False
    )

    train_loader,val_loader,test_loader=loaders(trainval,tr,va,test,args.batch_size)
    results=[]
    for name,head,lr in [("full_finetuning",False,1e-4),("classifier_head",True,1e-3)]:
        model,secs,epoch,nparams=train_nn(name,head,train_loader,val_loader,ck,args.epochs,lr)
        # Training metrics are computed on deterministic eval transforms, not augmented views.
        tr_eval=DataLoader(TransformSubset(trainval,tr,make_transforms()[1]),batch_size=args.batch_size,shuffle=False)
        ty,tp,_=evaluate_nn(model,tr_eval)
        ytest,ptest,_=evaluate_nn(model,test_loader)
        results.append(save_eval(name,ytest,ptest,class_names,out,nparams,secs,
                    {"selected_epoch":epoch,"train_accuracy_eval_transform":accuracy_score(ty,tp),
                     "train_macro_f1_eval_transform":f1_score(ty,tp,average="macro")}))
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    # Feature extraction uses frozen DEFAULT weights and the same deterministic evaluation transform.
    frozen=build_model(trainable_head=False).to(DEVICE)
    for p in frozen.parameters(): p.requires_grad=False
    # Remove dependence on the newly initialized 37-way head: features are taken before classifier.
    tr_eval=DataLoader(TransformSubset(trainval,tr,make_transforms()[1]),batch_size=args.batch_size,shuffle=False)
    feature_start=time.perf_counter()
    Xtr,ytr,_=extract_features(frozen,tr_eval)
    Xv,yv,_=extract_features(frozen,val_loader)
    Xt,yt,_=extract_features(frozen,test_loader)
    np.savez(out/"features_metadata.npz",train_labels=ytr,val_labels=yv,test_labels=yt)
    # Select C using validation macro-F1; scaler is fitted on training features only.
    start=time.perf_counter(); candidates=[]
    for c in [0.1,1,10,100]:
        clf=make_pipeline(StandardScaler(),SVC(C=c,kernel="rbf",gamma="scale",class_weight=None))
        clf.fit(Xtr,ytr); pv=clf.predict(Xv)
        candidates.append((f1_score(yv,pv,average="macro"),c,clf))
    best_score,best_c,best_clf=max(candidates,key=lambda t:t[0])

    elapsed=time.perf_counter()-feature_start
    pt=best_clf.predict(Xt)
    results.append(save_eval("frozen_features_rbf_svm",yt,pt,class_names,out,0,elapsed,
                             {"selected_C":best_c,"validation_macro_f1":best_score,
                              "feature_dimensions":int(Xtr.shape[1]),
                              "train_accuracy_eval_transform":accuracy_score(ytr,best_clf.predict(Xtr)),
                              "train_macro_f1_eval_transform":f1_score(ytr,best_clf.predict(Xtr),average="macro")}))
    pd.DataFrame(results).to_csv(out/"summary_metrics.csv",index=False)
    with open(out/"environment.json","w") as f:
        json.dump({"python":platform.python_version(),"pytorch":torch.__version__,
                   "torchvision":__import__("torchvision").__version__,
                   "numpy":np.__version__,"scikit_learn":__import__("sklearn").__version__,
                   "device":str(DEVICE),"seed":SEED,"deterministic_algorithms":"enabled, warn_only=True",
                   "epochs_max":args.epochs,"batch_size":args.batch_size},f,indent=2)
    print(pd.DataFrame(results).to_string(index=False))
    print("Results saved to",out.resolve())

if __name__=="__main__": main()